"""Thin wrapper around Ultralytics training that records what was run.

Run from the project root, e.g.:
  source env.sh && python src/train.py --id E03 --data configs/deeppcb.yaml --epochs 20 --batch 8

Writes
  runs/<id>/            full Ultralytics output (weights, curves; gitignored)
  results/<id>/train_summary.json   config, wall-clock time, best epoch, val metrics (committed)
  results/<id>/results.csv + a few plots copied from the run (committed, small)
Extra Ultralytics arguments can be passed as key=value after the options, e.g. amp=False workers=0.
"""
import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".cache" / "weights"


def parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="experiment ID, e.g. E03")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n.pt", help="weights file name in .cache/weights or a path")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from runs/<id>/weights/last.pt")
    args, extra = ap.parse_known_args()
    extra = dict(e.split("=", 1) for e in extra)
    extra = {k: parse_value(v) for k, v in extra.items()}

    model_path = Path(args.model)
    if not model_path.exists():
        model_path = WEIGHTS / args.model
    run_dir = ROOT / "runs" / args.id
    out = ROOT / "results" / args.id
    out.mkdir(parents=True, exist_ok=True)

    cfg = dict(data=str(ROOT / args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
               patience=args.patience, seed=args.seed, deterministic=True, device=args.device,
               project=str(ROOT / "runs"), name=args.id, exist_ok=True, plots=True, **extra)
    print("training", model_path, cfg)

    t0 = time.perf_counter()
    if args.resume:  # Ultralytics restores the original arguments from the checkpoint
        YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True)
    else:
        YOLO(str(model_path)).train(**cfg)
    minutes = (time.perf_counter() - t0) / 60

    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]  # Ultralytics' fitness is mostly mAP50-95
    summary = {
        "id": args.id,
        "model": str(model_path.name),
        "config": {k: v for k, v in cfg.items() if k not in ("project", "name", "exist_ok")},
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "ultralytics": ultralytics.__version__, "device": args.device},
        # Ultralytics logs cumulative training seconds per epoch; this also covers resumed runs
        "train_minutes": round(float(df["time"].iloc[-1]) / 60 if "time" in df else minutes, 1),
        "resumed": args.resume,
        "epochs_run": int(len(df)),
        "best_epoch": int(best["epoch"]),
        "val_at_best": {
            "mAP50": round(float(best["metrics/mAP50(B)"]), 4),
            "mAP50-95": round(float(best["metrics/mAP50-95(B)"]), 4),
            "precision": round(float(best["metrics/precision(B)"]), 4),
            "recall": round(float(best["metrics/recall(B)"]), 4),
        },
        "weights": str((run_dir / "weights" / "best.pt").relative_to(ROOT)),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    for f in ("results.csv", "results.png", "args.yaml"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, out / f)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
