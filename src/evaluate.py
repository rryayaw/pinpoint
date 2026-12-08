"""Evaluate a YOLO model on a dataset split and save metrics for the results table.

Run from the project root, e.g.:
  source env.sh && python src/evaluate.py --id E03 --weights runs/E03/weights/best.pt
  python src/evaluate.py --id E01 --weights yolo11n.pt --single-cls   # class-agnostic

Writes results/<id>/metrics_<split>.json (+ confusion matrix / PR curve copies).
--single-cls scores "is there a defect here?" regardless of class. It is used for the
COCO-only model, whose 80 classes (person, car, ...) can never match the 6 PCB classes.
Later phases add seen/unseen layouts and clean-template false alarms (Phase 3).
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".cache" / "weights"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="configs/deeppcb.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--single-cls", action="store_true")
    args = ap.parse_args()

    w = Path(args.weights)
    if not w.exists():
        w = WEIGHTS / args.weights
    out = ROOT / "results" / args.id
    out.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.id}_{args.split}" + ("_agnostic" if args.single_cls else "")

    model = YOLO(str(w))
    m = model.val(data=str(ROOT / args.data), split=args.split, imgsz=args.imgsz, batch=args.batch,
                  device=args.device, single_cls=args.single_cls, plots=True,
                  # rect=False: our inputs are all square 640 px. Ultralytics' default rect val pads
                  # them to 672 px, which lowered mAP50-95 by ~0.07 (mAP50 unchanged); see logs.md.
                  rect=False,
                  project=str(ROOT / "runs"), name=run_name, exist_ok=True)
    b = m.box
    res = {
        "id": args.id, "weights": str(w.relative_to(ROOT)) if w.is_relative_to(ROOT) else str(w),
        "data": args.data, "split": args.split, "class_agnostic": args.single_cls,
        "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4),
        "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
    }
    if not args.single_cls:
        res["per_class"] = {
            NAMES[c]: {"precision": round(float(b.p[i]), 4), "recall": round(float(b.r[i]), 4),
                       "AP50": round(float(b.ap50[i]), 4), "AP50-95": round(float(b.ap[i]), 4)}
            for i, c in enumerate(b.ap_class_index)
        }
    suffix = "_agnostic" if args.single_cls else ""
    (out / f"metrics_{args.split}{suffix}.json").write_text(json.dumps(res, indent=2))
    run_dir = Path(m.save_dir)
    for f in ("confusion_matrix_normalized.png", "BoxPR_curve.png", "PR_curve.png"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, out / f"{args.split}{suffix}_{f}")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
