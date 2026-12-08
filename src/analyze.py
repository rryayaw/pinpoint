"""Phase 3 analysis of a trained DeepPCB model (reused for later models).

Run from the project root, e.g.:
  source env.sh && python src/analyze.py --id E03 --weights runs/E03/weights/best.pt
  python src/analyze.py --id E08 --weights runs/E08/weights/best.pt --variant ref

Writes results/<id>/analysis.json and figures:
  1. seen vs unseen layouts: test mAP on images whose board group was / wasn't in train
  2. clean-board false alarms: predictions on defect-free inputs (the 500 test templates)
     at conf 0.25 and 0.5: false boxes per image and % of boards with >= 1 false alarm
  3. template misalignment robustness (variant "ref" only): test mAP with the template
     shifted 1 px and 3 px
  4. speed: single-image latency on MPS (batch 1, end to end), median of 100
  5. error gallery: the 12 most confident false positives and 12 missed defects
     (shorts first), each as test | template crops

Variants (how a model input is built from a test/template pair):
  gray : the test image only (E03)
  ref  : 3 channels [test, template, |test - template|] (E08, src/prepare_deeppcb_ref.py)
"""
import argparse
import csv
import json
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
GRAY = ROOT / "data" / "yolo" / "deeppcb"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
SIZE = 640


# ---------- inputs ----------
def shift(img, d):
    if d == 0:
        return img
    m = np.float32([[1, 0, d], [0, 1, d]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def make_ref(test, temp):
    """3-channel reference-aware input, BGR order: B=test, G=template, R=|test-template|."""
    return cv2.merge([test, temp, cv2.absdiff(test, temp)])


def build_input(m, variant, clean=False, tshift=0):
    """Model input (BGR uint8) for one manifest row.
    clean=True: use the defect-free template as the board under test.
    tshift: shift the reference template by this many px in x and y (misalignment test)."""
    test = cv2.imread(str(GRAY / (m["template"] if clean else m["image"])), cv2.IMREAD_GRAYSCALE)
    if variant == "gray":
        return cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
    temp = cv2.imread(str(GRAY / m["template"]), cv2.IMREAD_GRAYSCALE)
    return make_ref(test, shift(temp, tshift))


def load_gt(m):
    out = []
    for line in (GRAY / m["label"]).read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = map(float, line.split())
            out.append((int(c), [(cx - w / 2) * SIZE, (cy - h / 2) * SIZE, (cx + w / 2) * SIZE, (cy + h / 2) * SIZE]))
    return out


# ---------- metrics helpers ----------
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def val_subset(model, rows, variant, tag, tshift=0):
    """Ultralytics mAP on a subset of test images. Writes the inputs to a temp YOLO dataset
    (PNG, lossless) so any variant/shift can be scored with the standard metric code."""
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache" / "tmp") as td:
        td = Path(td)
        (td / "images").mkdir(); (td / "labels").mkdir()
        for m in rows:
            cv2.imwrite(str(td / "images" / f"{m['id']}.png"), build_input(m, variant, tshift=tshift))
            (td / "labels" / f"{m['id']}.txt").write_text((GRAY / m["label"]).read_text())
        yaml = td / "data.yaml"
        yaml.write_text(f"path: {td}\ntrain: images\nval: images\nnames: {dict(enumerate(NAMES))}\n")
        r = model.val(data=str(yaml), split="val", imgsz=SIZE, batch=16, device="mps", rect=False,
                      plots=False, verbose=False, project=str(td / "runs"), name=tag)
    b = r.box
    return {"images": len(rows), "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4),
            "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
            "AP50_per_class": {NAMES[c]: round(float(b.ap50[i]), 4) for i, c in enumerate(b.ap_class_index)}}


def predict(model, img, conf):
    r = model.predict(img, imgsz=SIZE, conf=conf, device="mps", verbose=False)[0]
    return [(int(c), float(p), bx.tolist()) for c, p, bx in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]


def clean_false_alarms(model, rows, variant, tshift=0):
    """Every box on a defect-free board is a false alarm."""
    preds = [predict(model, build_input(m, variant, clean=True, tshift=tshift), 0.1) for m in rows]
    out = {}
    for conf in (0.25, 0.5):
        boxes = [[p for p in ps if p[1] >= conf] for ps in preds]
        n = [len(b) for b in boxes]
        out[f"conf{conf}"] = {
            "boards": len(rows),
            "false_boxes_per_board": round(float(np.mean(n)), 3),
            "pct_boards_with_false_alarm": round(100 * float(np.mean([k > 0 for k in n])), 1),
            "by_class": dict(Counter(NAMES[c] for b in boxes for c, _, _ in b)),
        }
    return out


def speed(model, rows, variant):
    imgs = [build_input(m, variant) for m in rows[:20]]
    for im in imgs[:5]:
        model.predict(im, imgsz=SIZE, device="mps", verbose=False)  # warm-up
    t = []
    for i in range(100):
        t0 = time.perf_counter()
        model.predict(imgs[i % len(imgs)], imgsz=SIZE, device="mps", verbose=False)
        t.append((time.perf_counter() - t0) * 1000)
    return {"batch1_end_to_end_ms_median": round(float(np.median(t)), 1),
            "fps": round(1000 / float(np.median(t)), 1)}


# ---------- error gallery ----------
def crop(img, box, pad=40, scale=2):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1]) / 2 + pad
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    x2, y2 = int(min(SIZE, cx + half)), int(min(SIZE, cy + half))
    c = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_GRAY2BGR)
    b = [int(box[0] - x1), int(box[1] - y1), int(box[2] - x1), int(box[3] - y1)]
    return c, b


def tile(m, box, color, text):
    panels = []
    for key in ("image", "template"):
        img = cv2.imread(str(GRAY / m[key]), cv2.IMREAD_GRAYSCALE)
        c, b = crop(img, box)
        cv2.rectangle(c, (b[0], b[1]), (b[2], b[3]), color, 1)
        panels.append(cv2.resize(c, (160, 160), interpolation=cv2.INTER_NEAREST))
    t = np.hstack([panels[0], np.full((160, 4, 3), 128, np.uint8), panels[1]])
    bar = np.full((22, t.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return np.vstack([bar, t])


def grid(tiles, cols=4):
    if not tiles:
        return None
    blank = np.full_like(tiles[0], 255)
    tiles = tiles + [blank] * (-len(tiles) % cols)
    rows = [np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def error_analysis(model, rows, variant, out):
    fps, fns = [], []
    fn_count, fp_count, confused, fp_kind = Counter(), Counter(), Counter(), Counter()
    for m in rows:
        preds = predict(model, build_input(m, variant), 0.25)
        gts = load_gt(m)
        used = set()
        for gi, (gc, gb) in enumerate(gts):
            # best same-class prediction at IoU >= 0.5
            best = max(((iou(gb, pb), pi) for pi, (pc, _, pb) in enumerate(preds)
                        if pc == gc and pi not in used), default=(0, None))
            if best[0] >= 0.5:
                used.add(best[1])
                continue
            fn_count[NAMES[gc]] += 1
            other = max(((iou(gb, pb), pc) for pc, _, pb in preds), default=(0, None))
            label = f"miss {NAMES[gc]}" + (f" (as {NAMES[other[1]]})" if other[0] >= 0.5 else "")
            if other[0] >= 0.5:
                confused[f"{NAMES[gc]}->{NAMES[other[1]]}"] += 1
            fns.append((0 if gc == 1 else 1, m, gb, label))
        test = changed = None
        for pi, (pc, p, pb) in enumerate(preds):
            if pi not in used:
                fp_count[NAMES[pc]] += 1
                fps.append((p, m, pb, f"FP {NAMES[pc]} {p:.2f} {m['group'][5:]}"))
                # Why is it a false positive?
                best_any = max((iou(pb, gb) for _, gb in gts), default=0)
                best_same = max((iou(pb, gb) for gc, gb in gts if gc == pc), default=0)
                if best_any >= 0.5:
                    kind = "wrong_class"            # right place, wrong defect type
                elif best_same >= 0.1:
                    kind = "loose_box"              # right defect, box IoU < 0.5
                else:
                    if changed is None:
                        test = cv2.imread(str(GRAY / m["image"]), cv2.IMREAD_GRAYSCALE)
                        temp = cv2.imread(str(GRAY / m["template"]), cv2.IMREAD_GRAYSCALE)
                        changed = cv2.morphologyEx((cv2.absdiff(test, temp) > 127).astype(np.uint8),
                                                   cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    x1, y1, x2, y2 = [int(v) for v in pb]
                    # test != template inside the box: a real change with no label (or misalignment)
                    kind = "unlabelled_change" if changed[y1:y2, x1:x2].sum() >= 20 else "nothing_there"
                fp_kind[kind] += 1
    fps.sort(key=lambda x: -x[0])
    fns.sort(key=lambda x: x[0])
    for name, items, color in (("gallery_false_positives.jpg", fps[:12], (0, 0, 255)),
                               ("gallery_missed.jpg", fns[:12], (0, 160, 0))):
        g = grid([tile(m, b, color, t) for _, m, b, t in items])
        if g is not None:
            cv2.imwrite(str(out / name), g, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"conf": 0.25, "iou": 0.5, "missed_by_class": dict(fn_count),
            "false_positives_by_class": dict(fp_count), "false_positive_kinds": dict(fp_kind),
            "misclassified": dict(confused),
            "note": "test images; a defect counts as found only with the right class at IoU >= 0.5"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variant", choices=["gray", "ref"], default="gray")
    args = ap.parse_args()
    out = ROOT / "results" / args.id
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / ".cache" / "tmp").mkdir(parents=True, exist_ok=True)

    model = YOLO(str(ROOT / args.weights))
    rows = [m for m in csv.DictReader(open(GRAY / "manifest.csv")) if m["split"] == "test"]
    seen = [m for m in rows if m["seen_layout"] == "True"]
    unseen = [m for m in rows if m["seen_layout"] != "True"]

    res = {"id": args.id, "weights": args.weights, "variant": args.variant}
    print("1/5 seen vs unseen")
    res["test_all"] = val_subset(model, rows, args.variant, "all")
    res["test_seen_layouts"] = val_subset(model, seen, args.variant, "seen")
    res["test_unseen_layouts"] = val_subset(model, unseen, args.variant, "unseen")
    res["test_by_group"] = {g: val_subset(model, [m for m in rows if m["group"] == g], args.variant, g)["mAP50"]
                            for g in sorted({m["group"] for m in rows})}
    print("2/5 clean-board false alarms")
    res["clean_false_alarms"] = clean_false_alarms(model, rows, args.variant)
    if args.variant == "ref":
        print("3/5 template misalignment")
        res["misalignment"] = {}
        for d in (1, 3):
            res["misalignment"][f"shift_{d}px"] = {
                "test": val_subset(model, rows, args.variant, f"shift{d}", tshift=d),
                "clean_false_alarms": clean_false_alarms(model, rows, args.variant, tshift=d),
            }
    print("4/5 speed")
    res["speed"] = speed(model, rows, args.variant)
    print("5/5 errors")
    res["errors"] = error_analysis(model, rows, args.variant, out)
    (out / "analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "test_by_group"}, indent=2))
    print("by group:", res["test_by_group"])


if __name__ == "__main__":
    main()
