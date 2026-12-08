"""PKU-Market-PCB (colour) -> tiled YOLO dataset with a board-disjoint split.

Run from the project root:  source env.sh && python src/prepare_pku.py

Source: Hugging Face mirror KeenForgeAI/PKU-Market-PCB-corrected (693 photos of 10 boards,
YOLO labels). Images are streamed one at a time (download -> tile -> delete), so the
~1 GB of originals never sits on disk; only the tiles are kept (target <= 0.3 GB).

Steps per photo
  1. downscale by SCALE (0.5): median defect goes from ~79 px to ~40 px, about the
     DeepPCB scale (38 px), so DeepPCB-trained models see defects of a familiar size;
  2. cut 640x640 tiles with 20% overlap (stride 512; the last tile is flush with the edge);
  3. a box is kept in a tile if >= 50% of its area is inside (then clipped to the tile);
     tiles with only small slivers of a defect are dropped as ambiguous;
  4. keep every defect tile, plus clean tiles (no defect pixels at all) in a 1:1 ratio
     per split (seeded random sample), so false alarms on clean copper are measurable.

Board-disjoint split (no board in two splits):
  train 01 04 05 06 07 08 | val 09 | test 10 11 12  (test = the literature's held-out boards)

Classes are mapped onto the DeepPCB order so models are interchangeable:
  open_circuit->open, short->short, mouse_bite->mousebite, spur->spur,
  spurious_copper->copper, missing_hole->pin-hole (closest match; a missing *drilled*
  hole, not a hole in copper as in DeepPCB).
"""
import csv
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pku"          # labels + metadata (small)
OUT = ROOT / "data" / "yolo" / "pku"
TMP = ROOT / ".cache" / "tmp" / "pku_dl"
CFG = ROOT / "configs" / "pku.yaml"
REPO = "KeenForgeAI/PKU-Market-PCB-corrected"

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
PKU_TO_OURS = {0: 5, 1: 2, 2: 0, 3: 1, 4: 3, 5: 4}  # missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper
SPLIT_BOARDS = {"train": {"01", "04", "05", "06", "07", "08"}, "val": {"09"}, "test": {"10", "11", "12"}}
SCALE, TILE, STRIDE, MIN_VIS, CLEAN_RATIO, JPEG_Q, SEED = 0.5, 640, 512, 0.5, 1.0, 80, 0
FULL_BOARDS_KEPT = ["10_short_01.jpg", "11_open_circuit_01.jpg", "12_missing_hole_01.jpg"]


def board_split(name):
    b = name[:2]
    return next(s for s, bs in SPLIT_BOARDS.items() if b in bs)


def starts(length):
    if length <= TILE:
        return [0]
    s = list(range(0, length - TILE, STRIDE))
    return s + [length - TILE]


def process(name):
    """Download one photo, return its tiles (in memory) and delete the download."""
    for attempt in range(5):  # the HF CDN occasionally drops a connection
        try:
            path = hf_hub_download(REPO, f"images/{name}", repo_type="dataset", local_dir=TMP)
            break
        except Exception as e:
            if attempt == 4:
                raise
            print(f"  retry {name} ({type(e).__name__})")
            time.sleep(5 * (attempt + 1))
    img = cv2.imread(path)
    keep_full = name in FULL_BOARDS_KEPT
    Path(path).unlink()
    h0, w0 = img.shape[:2]
    img = cv2.resize(img, (round(w0 * SCALE), round(h0 * SCALE)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    if h < TILE or w < TILE:  # pad tiny images (none expected)
        img = cv2.copyMakeBorder(img, 0, max(0, TILE - h), 0, max(0, TILE - w), cv2.BORDER_CONSTANT)
    boxes = []
    for line in (RAW / "labels" / name.replace(".jpg", ".txt")).read_text().splitlines():
        if line.strip():
            c, cx, cy, bw, bh = map(float, line.split())
            boxes.append((PKU_TO_OURS[int(c)], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    tiles = []
    for y0 in starts(img.shape[0]):
        for x0 in starts(img.shape[1]):
            lines, touched = [], False
            for c, x1, y1, x2, y2 in boxes:
                ix1, iy1 = max(x1, x0), max(y1, y0)
                ix2, iy2 = min(x2, x0 + TILE), min(y2, y0 + TILE)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                touched = True
                if (ix2 - ix1) * (iy2 - iy1) >= MIN_VIS * (x2 - x1) * (y2 - y1):
                    lines.append(f"{c} {((ix1 + ix2) / 2 - x0) / TILE:.6f} {((iy1 + iy2) / 2 - y0) / TILE:.6f} "
                                 f"{(ix2 - ix1) / TILE:.6f} {(iy2 - iy1) / TILE:.6f}")
            kind = "defect" if lines else ("sliver" if touched else "clean")
            if kind != "sliver":
                ok, buf = cv2.imencode(".jpg", img[y0:y0 + TILE, x0:x0 + TILE], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                tiles.append({"x0": x0, "y0": y0, "kind": kind, "lines": lines, "jpg": buf.tobytes()})
    full = None
    if keep_full:
        full = (img, boxes)
    return name, tiles, full, (w0, h0)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    TMP.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name.replace(".txt", ".jpg") for p in (RAW / "labels").glob("*.txt"))
    print(f"{len(names)} photos; downloading and tiling (4 at a time)...")

    rng = random.Random(SEED)
    per_split = {s: {"defect": [], "clean": []} for s in SPLIT_BOARDS}
    fulls = []
    with ThreadPoolExecutor(4) as ex:
        for i, (name, tiles, full, size) in enumerate(ex.map(process, names), 1):
            split = board_split(name)
            for t in tiles:
                t["src"], t["board"], t["split"] = name, name[:2], split
                per_split[split][t["kind"]].append(t)
            if full:
                fulls.append((name, *full))
            if i % 50 == 0:
                print(f"  {i}/{len(names)}")

    manifest, counts = [], {}
    for split, d in per_split.items():
        for sub in ("images", "labels"):
            (OUT / sub / split).mkdir(parents=True, exist_ok=True)
        n_clean = min(len(d["clean"]), round(CLEAN_RATIO * len(d["defect"])))
        clean = rng.sample(d["clean"], n_clean)
        cls = Counter()
        for t in d["defect"] + clean:
            tid = f"{Path(t['src']).stem}_x{t['x0']}_y{t['y0']}"
            (OUT / "images" / split / f"{tid}.jpg").write_bytes(t["jpg"])
            (OUT / "labels" / split / f"{tid}.txt").write_text("\n".join(t["lines"]) + ("\n" if t["lines"] else ""))
            cls.update(NAMES[int(l.split()[0])] for l in t["lines"])
            manifest.append({"split": split, "id": tid, "board": t["board"], "source": t["src"],
                             "x0": t["x0"], "y0": t["y0"], "kind": t["kind"], "n_boxes": len(t["lines"]),
                             "image": f"images/{split}/{tid}.jpg", "label": f"labels/{split}/{tid}.txt"})
        counts[split] = {"defect_tiles": len(d["defect"]), "clean_tiles": n_clean,
                         "clean_available": len(d["clean"]), "boxes": dict(cls)}

    with open(OUT / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest[0])); wr.writeheader(); wr.writerows(manifest)

    # A few full (downscaled) test boards for tiled full-board inference demos
    (OUT / "full_test").mkdir(parents=True, exist_ok=True)
    for name, img, boxes in fulls:
        cv2.imwrite(str(OUT / "full_test" / name), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        (OUT / "full_test" / name.replace(".jpg", ".txt")).write_text(
            "\n".join(f"{c} {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f}" for c, x1, y1, x2, y2 in boxes) + "\n")
    shutil.rmtree(TMP, ignore_errors=True)

    CFG.write_text(
        "# PKU-Market-PCB tiles (colour), board-disjoint, generated by src/prepare_pku.py.\n"
        "# Class order matches DeepPCB. Relative path: run from the project root.\n"
        "path: data/yolo/pku\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e9
    for s, c in counts.items():
        print(s, sorted(SPLIT_BOARDS[s]), c)
    print(f"dataset size: {size:.3f} GB")


if __name__ == "__main__":
    main()
