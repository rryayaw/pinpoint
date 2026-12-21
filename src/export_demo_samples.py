"""Copy a small, fixed set of test images into app/samples/ for the web demo's "Load test sample"
button, so it works without the full datasets (for example on Vercel).

Run from the project root after preparing the data (src/prepare_deeppcb.py, src/prepare_pku.py):
  python src/export_demo_samples.py [--n 16]
DeepPCB: n test pairs picked with seed 0, plus labels and a manifest.csv, same layout as data/yolo/deeppcb.
PKU: the 3 full test boards (data/yolo/pku/full_test, already downscaled x0.5) and their labels.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEEPPCB, PKU = ROOT / "data/yolo/deeppcb", ROOT / "data/yolo/pku/full_test"
OUT = ROOT / "app/samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    n = ap.parse_args().n

    shutil.rmtree(OUT, ignore_errors=True)
    with open(DEEPPCB / "manifest.csv", newline="") as f:
        reader = csv.DictReader(f)
        rows = [m for m in reader if m["split"] == "test"]
    rows = sorted(random.Random(0).sample(rows, n), key=lambda m: m["id"])
    for m in rows:
        for key in ("image", "template", "label"):
            (OUT / "deeppcb" / m[key]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DEEPPCB / m[key], OUT / "deeppcb" / m[key])
    with open(OUT / "deeppcb/manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=reader.fieldnames)
        w.writeheader()
        w.writerows(rows)

    (OUT / "pku").mkdir(parents=True)
    boards = sorted(PKU.glob("*.jpg"))
    for jpg in boards:
        shutil.copy2(jpg, OUT / "pku")
        shutil.copy2(jpg.with_suffix(".txt"), OUT / "pku")
    print(f"{OUT.relative_to(ROOT)}: {len(rows)} DeepPCB test pairs, {len(boards)} PKU boards")


if __name__ == "__main__":
    main()
