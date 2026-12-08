"""E02: classical template-difference baseline (no training).

Run from the project root:  source env.sh && python src/baseline_opencv.py

Method, per image pair:
  diff = |test - template|  -> binary threshold -> morphological open (remove 1-px noise)
  -> dilate (merge fragments of one defect) -> external contours -> bounding boxes
  -> drop boxes smaller than MIN_AREA.
The method finds *where* something changed but cannot say *which* defect type,
so it is scored class-agnostically (a box matches any ground-truth defect).

Scoring: greedy one-to-one matching at IoU >= 0.5 (the same bar as mAP50) and at a
lenient IoU >= 0.1 (did it find the defect at all, even with a sloppy box?).
Precision, recall and F1 only: the method gives no confidence score, so no mAP.

Alignment test: shifting the template by 3 px simulates a slightly misaligned camera
or board, which happens on real lines. Settings (threshold kernel, dilation, min area)
are chosen on val (best F1 @ IoU 0.5, aligned) and then applied to test once.
"""
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo" / "deeppcb"
OUT = ROOT / "results" / "E02_opencv_diff"
SIZE = 640


def load_gt(label_path):
    boxes = []
    for line in Path(label_path).read_text().splitlines():
        if line.strip():
            _, cx, cy, w, h = map(float, line.split())
            boxes.append([(cx - w / 2) * SIZE, (cy - h / 2) * SIZE, (cx + w / 2) * SIZE, (cy + h / 2) * SIZE])
    return np.array(boxes).reshape(-1, 4)


def shift(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def detect(test, temp, open_k, dilate_k, min_area):
    diff = cv2.absdiff(test, temp)
    _, mask = cv2.threshold(diff, 127, 255, cv2.THRESH_BINARY)  # images are binarized; 127 is the natural cut
    if open_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    if dilate_k > 1:
        mask = cv2.dilate(mask, np.ones((dilate_k, dilate_k), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            boxes.append([x, y, x + w, y + h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(pred, gt, thr):
    """Greedy one-to-one matching by IoU. Returns number of true positives."""
    iou = iou_matrix(pred, gt)
    tp, used_p, used_g = 0, set(), set()
    for i, j in sorted(np.argwhere(iou >= thr).tolist(), key=lambda ij: -iou[ij[0], ij[1]]):
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); tp += 1
    return tp


def evaluate(rows, params, dx=0, dy=0):
    stats = {t: {"tp": 0} for t in (0.5, 0.1)}
    n_pred = n_gt = 0
    for m in rows:
        test = cv2.imread(str(DATA / m["image"]), cv2.IMREAD_GRAYSCALE)
        temp = cv2.imread(str(DATA / m["template"]), cv2.IMREAD_GRAYSCALE)
        if dx or dy:
            temp = shift(temp, dx, dy)
        pred, gt = detect(test, temp, **params), load_gt(DATA / m["label"])
        n_pred += len(pred); n_gt += len(gt)
        for t in stats:
            stats[t]["tp"] += match(pred, gt, t)
    res = {"images": len(rows), "pred_boxes": n_pred, "gt_boxes": n_gt,
           "pred_per_image": round(n_pred / len(rows), 2)}
    for t, s in stats.items():
        p = s["tp"] / n_pred if n_pred else 0.0
        r = s["tp"] / n_gt if n_gt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        res[f"iou{t}"] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return res


def draw_example(m, params, path):
    test = cv2.imread(str(DATA / m["image"]), cv2.IMREAD_GRAYSCALE)
    temp = cv2.imread(str(DATA / m["template"]), cv2.IMREAD_GRAYSCALE)
    panels = []
    for dx, label in ((0, "aligned"), (3, "template shifted 3 px")):
        t = shift(temp, dx, dx) if dx else temp
        vis = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
        for x1, y1, x2, y2 in load_gt(DATA / m["label"]).astype(int):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 3)          # green = ground truth
        for x1, y1, x2, y2 in detect(test, t, **params).astype(int):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 1)          # red = OpenCV boxes
        cv2.putText(vis, f"{label}: green=truth red=OpenCV", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        panels.append(vis)
    cv2.imwrite(str(path), np.hstack([panels[0], np.full((SIZE, 10, 3), 128, np.uint8), panels[1]]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader(open(DATA / "manifest.csv")))
    split = lambda s: [m for m in manifest if m["split"] == s]

    # 1. Tune on val (aligned), pick best F1 at IoU 0.5
    grid = [dict(open_k=o, dilate_k=d, min_area=a)
            for o, d, a in itertools.product([1, 3, 5], [1, 5, 9, 15], [0, 20, 50, 100])]
    tuning = []
    for params in grid:
        r = evaluate(split("val"), params)
        tuning.append({**params, **{k: r["iou0.5"][k] for k in ("precision", "recall", "f1")}})
    best = max(tuning, key=lambda t: t["f1"])
    params = {k: best[k] for k in ("open_k", "dilate_k", "min_area")}
    print("best val params:", best)

    # 2. Test once with the chosen params: aligned and shifted
    results = {"params_chosen_on_val": params, "val_aligned": evaluate(split("val"), params)}
    results["test_aligned"] = evaluate(split("test"), params)
    results["test_shift_3px"] = evaluate(split("test"), params, dx=3, dy=3)
    results["test_shift_1px"] = evaluate(split("test"), params, dx=1, dy=1)

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    with open(OUT / "val_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tuning[0])); w.writeheader(); w.writerows(tuning)
    for i, m in enumerate(split("test")[::125][:3]):
        draw_example(m, params, OUT / f"example_{i}_{m['id']}.jpg")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
