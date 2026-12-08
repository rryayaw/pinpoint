"""E00: sanity-check the converted DeepPCB dataset.

Run from the project root:  source env.sh && python src/data_check_deeppcb.py

1. Draws 10 random images (seed 0) with their YOLO boxes, next to the template.
   If the conversion were wrong (class off by one, x/y swapped, bad normalisation)
   the boxes would visibly miss the defects.
2. Loads every split through Ultralytics' own label reader to confirm there are
   no corrupt or missing labels.
3. Writes per-split / per-class box counts and box-size stats to stats.json.
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.utils import check_det_dataset, verify_image_label

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo" / "deeppcb"
OUT = ROOT / "results" / "E00_data_check"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
# One distinct BGR colour per class
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255)]
SIZE = 640


def read_labels(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = line.split()
            rows.append((int(c), float(cx), float(cy), float(w), float(h)))
    return rows


def draw(m):
    img = cv2.cvtColor(cv2.imread(str(DATA / m["image"]), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    tmp = cv2.cvtColor(cv2.imread(str(DATA / m["template"]), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    for c, cx, cy, w, h in read_labels(DATA / m["label"]):
        x1, y1 = int((cx - w / 2) * SIZE), int((cy - h / 2) * SIZE)
        x2, y2 = int((cx + w / 2) * SIZE), int((cy + h / 2) * SIZE)
        for im in (img, tmp):  # same box on the template shows what "should" be there
            cv2.rectangle(im, (x1, y1), (x2, y2), COLORS[c], 2)
        cv2.putText(img, NAMES[c], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1)
    gap = np.full((SIZE, 10, 3), 128, np.uint8)
    panel = np.hstack([img, gap, tmp])
    title = f"{m['split']} {m['group']} {m['id']}  left: test (with defects)  right: template"
    cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    return panel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader(open(DATA / "manifest.csv")))

    # 1. Visual check
    random.seed(0)
    for i, m in enumerate(random.sample(manifest, 10)):
        cv2.imwrite(str(OUT / f"sample_{i:02d}_{m['split']}_{m['id']}.jpg"), draw(m),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

    # 2. Ultralytics label check (same function it uses when building its label cache)
    data = check_det_dataset(str(ROOT / "configs" / "deeppcb.yaml"))
    problems = []
    for m in manifest:
        im, lb = DATA / m["image"], DATA / m["label"]
        _, _, _, _, _, nm, nf, ne, nc, msg = verify_image_label((str(im), str(lb), "", False, len(NAMES), 0, 0, False))
        if nm or nc or ne or msg:
            problems.append({"id": m["id"], "missing": nm, "corrupt": nc, "empty": ne, "msg": msg})

    # 3. Stats
    stats = {"ultralytics_classes": data["names"], "problems": problems, "splits": {}}
    sides = []
    for split in ("train", "val", "test"):
        rows = [m for m in manifest if m["split"] == split]
        cls, per_img = Counter(), []
        for m in rows:
            labels = read_labels(DATA / m["label"])
            cls.update(NAMES[c] for c, *_ in labels)
            per_img.append(len(labels))
            sides += [max(w, h) * SIZE for _, _, _, w, h in labels]
        stats["splits"][split] = {
            "images": len(rows),
            "boxes": sum(per_img),
            "boxes_per_image": {"min": min(per_img), "mean": round(float(np.mean(per_img)), 2), "max": max(per_img)},
            "per_class": dict(cls),
            "groups": dict(Counter(m["group"] for m in rows)),
            "seen_layout_images": sum(m["seen_layout"] == "True" for m in rows),
        }
    s = np.array(sides)
    stats["box_long_side_px"] = {"min": float(s.min()), "median": float(np.median(s)),
                                 "p90": float(np.percentile(s, 90)), "max": float(s.max())}
    stats["total_boxes"] = int(sum(v["boxes"] for v in stats["splits"].values()))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "splits"}, indent=2))
    for k, v in stats["splits"].items():
        print(k, v["images"], v["boxes"], v["boxes_per_image"], "seen:", v["seen_layout_images"])
    print("DATA CHECK", "PASSED" if not problems and stats["total_boxes"] == 10013 else "FAILED")


if __name__ == "__main__":
    main()
