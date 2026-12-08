"""Demo: find defects on a PCB image and save an annotated copy.

Run from the project root (source env.sh first).

Binarized scan + golden template (DeepPCB style, reference-aware model):
  python src/predict.py --weights results/E-final/deeppcb_final.pt --image scan.jpg --template golden.jpg
Colour photo of a whole board (tiled, colour model):
  python src/predict.py --weights results/E-final/pku_final.pt --image board.jpg [--scale 0.5]

Options: --conf (default 0.25), --out (default <image>_pred.jpg), --device (default mps).
Prints one line per defect: class, confidence, box (x1 y1 x2 y2, pixels of the input image).
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pku_analysis import predict_board  # noqa: E402  (tiling + merge)

from ultralytics import YOLO  # noqa: E402

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--template", help="golden (defect-free) image, same size and aligned")
    ap.add_argument("--scale", type=float, default=0.5, help="colour mode: resize factor before tiling "
                    "(0.5 for PKU-sized photos, so defects are ~40 px)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out")
    args = ap.parse_args()
    model = YOLO(args.weights)

    if args.template:
        test = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        temp = cv2.imread(args.template, cv2.IMREAD_GRAYSCALE)
        if test is None or temp is None or test.shape != temp.shape:
            sys.exit("image and template must exist and have the same size")
        x = cv2.merge([test, temp, cv2.absdiff(test, temp)])
        r = model.predict(x, conf=args.conf, device=args.device, verbose=False)[0].boxes
        dets = [(int(c), float(s), b.tolist()) for c, s, b in zip(r.cls, r.conf, r.xyxy.cpu())]
        vis, k = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR), 1.0
    else:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"cannot read {args.image}")
        small = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        dets = predict_board(model, small, args.conf)
        vis, k = img.copy(), 1 / args.scale

    for c, s, b in sorted(dets, key=lambda d: -d[1]):
        x1, y1, x2, y2 = (int(v * k) for v in b)
        print(f"{NAMES[c]:10s} {s:.2f}  {x1} {y1} {x2} {y2}")
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"{NAMES[c]} {s:.2f}", (x1, max(12, y1 - 4)), 0, 0.5 * max(1, k), (0, 0, 255), 2)
    out = args.out or str(Path(args.image).with_name(Path(args.image).stem + "_pred.jpg"))
    cv2.imwrite(out, vis)
    print(f"{len(dets)} defects -> {out}")


if __name__ == "__main__":
    main()
