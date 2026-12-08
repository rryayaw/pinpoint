"""E09: severity-aware per-class confidence thresholds (no retraining).

Run from the project root, e.g.:
  source env.sh && python src/thresholds.py --id E09_E03 --weights runs/E03/weights/best.pt
  python src/thresholds.py --id E09_E08 --weights runs/E08/weights/best.pt --variant ref

Idea: missing an open or a short breaks the board; a mousebite or spur is mostly cosmetic.
So instead of one global confidence threshold, pick one per class on VAL:
  critical (open, short): the highest threshold that keeps val recall >= TARGET_RECALL
  other classes: the threshold that maximises val F1
Then report on TEST, next to global thresholds 0.25 and 0.5:
  per-class precision / recall (IoU >= 0.5, class must match),
  recall on the critical classes, and false alarms on the 500 clean templates.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from analyze import GRAY, NAMES, build_input, iou, load_gt, predict

ROOT = Path(__file__).resolve().parents[1]
CRITICAL = {"open", "short"}
TARGET_RECALL = 0.95
GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


def collect(model, rows, variant):
    """Predictions at a low threshold + ground truth for every row (computed once)."""
    return [(predict(model, build_input(m, variant), 0.05), load_gt(m)) for m in rows]


def match_counts(data, thr):
    """Per-class TP / FP / FN with per-class thresholds thr[c] (greedy by confidence)."""
    tp, fp, fn = np.zeros(6), np.zeros(6), np.zeros(6)
    for preds, gts in data:
        preds = sorted((p for p in preds if p[1] >= thr[p[0]]), key=lambda p: -p[1])
        used = set()
        for c, _, pb in preds:
            best, bj = 0.5, None
            for j, (gc, gb) in enumerate(gts):
                if gc == c and j not in used:
                    v = iou(pb, gb)
                    if v >= best:
                        best, bj = v, j
            if bj is None:
                fp[c] += 1
            else:
                used.add(bj); tp[c] += 1
        for j, (gc, _) in enumerate(gts):
            if j not in used:
                fn[gc] += 1
    return tp, fp, fn


def choose(val):
    thr = {}
    for c, name in enumerate(NAMES):
        best = None
        for t in GRID:
            tp, fp, fn = match_counts(val, {k: (t if k == c else 1.1) for k in range(6)})
            r = tp[c] / max(tp[c] + fn[c], 1)
            p = tp[c] / max(tp[c] + fp[c], 1)
            f1 = 2 * p * r / max(p + r, 1e-9)
            if name in CRITICAL:
                if r >= TARGET_RECALL:
                    best = t  # keep raising while recall holds
            elif best is None or f1 > best[1]:
                best = (t, f1)
        thr[c] = (best if best is not None else GRID[0]) if name in CRITICAL else best[0]
    return {c: float(t) for c, t in thr.items()}


def report(test, clean, thr):
    tp, fp, fn = match_counts(test, thr)
    per = {NAMES[c]: {"threshold": round(thr[c], 3),
                      "precision": round(tp[c] / max(tp[c] + fp[c], 1), 4),
                      "recall": round(tp[c] / max(tp[c] + fn[c], 1), 4)} for c in range(6)}
    crit = [c for c in range(6) if NAMES[c] in CRITICAL]
    n_false = [sum(1 for c, p, _ in preds if p >= thr[c]) for preds in clean]
    return {
        "per_class": per,
        "critical_recall": round(tp[crit].sum() / max(tp[crit].sum() + fn[crit].sum(), 1), 4),
        "overall_precision": round(tp.sum() / max(tp.sum() + fp.sum(), 1), 4),
        "overall_recall": round(tp.sum() / max(tp.sum() + fn.sum(), 1), 4),
        "clean_false_boxes_per_board": round(float(np.mean(n_false)), 3),
        "clean_pct_boards_flagged": round(100 * float(np.mean([n > 0 for n in n_false])), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variant", choices=["gray", "ref"], default="gray")
    args = ap.parse_args()
    out = ROOT / "results" / args.id
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(ROOT / args.weights))
    rows = list(csv.DictReader(open(GRAY / "manifest.csv")))
    val = collect(model, [m for m in rows if m["split"] == "val"], args.variant)
    test_rows = [m for m in rows if m["split"] == "test"]
    test = collect(model, test_rows, args.variant)
    clean = [predict(model, build_input(m, args.variant, clean=True), 0.05) for m in test_rows]

    thr = choose(val)
    res = {"id": args.id, "weights": args.weights, "variant": args.variant,
           "rule": f"critical {sorted(CRITICAL)}: highest val threshold with recall >= {TARGET_RECALL}; others: best val F1",
           "global_0.25": report(test, clean, {c: 0.25 for c in range(6)}),
           "global_0.5": report(test, clean, {c: 0.5 for c in range(6)}),
           "per_class_thresholds": report(test, clean, thr)}
    (out / "thresholds.json").write_text(json.dumps(res, indent=2))
    for k in ("global_0.25", "global_0.5", "per_class_thresholds"):
        r = res[k]
        print(f"{k:22s} critical R {r['critical_recall']:.3f}  P {r['overall_precision']:.3f}  "
              f"R {r['overall_recall']:.3f}  clean FA/board {r['clean_false_boxes_per_board']:.2f}  "
              f"boards flagged {r['clean_pct_boards_flagged']:.1f}%")
    print("thresholds:", {NAMES[c]: t for c, t in thr.items()})


if __name__ == "__main__":
    main()
