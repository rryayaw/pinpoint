"""PKU analysis for a trained model: clean-tile false alarms + full-board tiled inference.

Run from the project root:
  source env.sh && python src/pku_analysis.py --id E05 --weights runs/E05/weights/best.pt

1. Clean test tiles (no defect anywhere, boards 10-12): false boxes per tile and % tiles flagged
   at conf 0.25 and 0.5 (the colour-board version of the DeepPCB clean-template test).
2. Full boards: each kept test photo (data/yolo/pku/full_test, already downscaled x0.5) is cut
   into the same 640 / stride-512 tiles, predictions are shifted back to board coordinates and
   merged with class-wise NMS. Reports defects found (IoU >= 0.5 with the right class) and
   false boxes per board, wall time per board, and saves an annotated picture of each board
   (green = ground truth, red = prediction).
Output results/<id>/pku_analysis.json and results/<id>/board_*.jpg
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PKU = ROOT / "data" / "yolo" / "pku"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
TILE, STRIDE = 640, 512


def starts(length):
    if length <= TILE:
        return [0]
    return list(range(0, length - TILE, STRIDE)) + [length - TILE]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def predict_board(model, img, conf, device="mps"):
    boxes, scores, cls = [], [], []
    tiles, offs = [], []
    for y0 in starts(img.shape[0]):
        for x0 in starts(img.shape[1]):
            tiles.append(img[y0:y0 + TILE, x0:x0 + TILE]); offs.append((x0, y0))
    for r, (x0, y0) in zip(model.predict(tiles, conf=conf, verbose=False, device=device, batch=8), offs):
        b = r.boxes
        if len(b):
            xy = b.xyxy.cpu().numpy() + np.array([x0, y0, x0, y0])
            boxes.append(xy); scores.append(b.conf.cpu().numpy()); cls.append(b.cls.cpu().numpy().astype(int))
    if not boxes:
        return []
    boxes, scores, cls = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
    keep = torchvision.ops.batched_nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32), torch.tensor(cls), 0.5).numpy()
    return [(int(cls[i]), float(scores[i]), boxes[i].tolist()) for i in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    out = ROOT / "results" / args.id
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / args.weights))
    res = {"id": args.id, "weights": args.weights}

    clean = [m for m in csv.DictReader(open(PKU / "manifest.csv")) if m["split"] == "test" and m["kind"] == "clean"]
    imgs = [cv2.imread(str(PKU / m["image"])) for m in clean]
    preds = [r.boxes for r in model.predict(imgs, conf=0.25, verbose=False, device="mps", batch=16)]
    res["clean_tiles"] = {"tiles": len(clean)}
    for c in (0.25, 0.5):
        n = [int((b.conf >= c).sum()) for b in preds]
        res["clean_tiles"][f"conf{c}"] = {"false_boxes_per_tile": round(float(np.mean(n)), 3),
                                          "pct_tiles_flagged": round(100 * float(np.mean([k > 0 for k in n])), 1)}

    boards = []
    for jpg in sorted((PKU / "full_test").glob("*.jpg")):
        img = cv2.imread(str(jpg))
        gt = [(int(l.split()[0]), list(map(float, l.split()[1:])))
              for l in jpg.with_suffix(".txt").read_text().splitlines() if l.strip()]
        predict_board(model, img, 0.25)  # warm-up
        t = time.perf_counter(); p = predict_board(model, img, 0.25); dt = time.perf_counter() - t
        used, tp = set(), 0
        for c, s, b in sorted(p, key=lambda x: -x[1]):
            j = next((j for j, (gc, gb) in enumerate(gt) if gc == c and j not in used and iou(b, gb) >= 0.5), None)
            if j is not None:
                used.add(j); tp += 1
        vis = img.copy()
        for c, b in gt:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
        for c, s, b in p:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
            cv2.putText(vis, f"{NAMES[c]} {s:.2f}", (int(b[0]), int(b[1]) - 5), 0, 0.7, (0, 0, 255), 2)
        scale = 1400 / max(vis.shape[:2])
        cv2.imwrite(str(out / f"board_{jpg.stem}.jpg"), cv2.resize(vis, None, fx=scale, fy=scale),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        boards.append({"board": jpg.name, "size": list(img.shape[:2]), "defects": len(gt), "found": tp,
                       "false_boxes": len(p) - tp, "seconds": round(dt, 3)})
    res["full_boards_conf0.25"] = boards
    (out / "pku_analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
