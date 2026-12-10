"""PinPoint: minimal local web demo (no extra dependencies, Python standard library server).

Run from the project root:
  source env.sh && python app/server.py        # then open http://127.0.0.1:8765

Two modes
  scan   binarized scan + golden template -> reference-aware model (results/E-final/deeppcb_final.pt)
  photo  colour photo of a board, tiled    -> colour model           (results/E-final/pku_final.pt)
"Random test sample" loads an image from the local test sets (data/yolo/...), and its
ground-truth boxes are drawn in green next to the predictions (red), so you can judge the result.
Only listens on 127.0.0.1; nothing leaves the machine.
"""
import base64
import csv
import json
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pku_analysis import predict_board  # noqa: E402  (tiling + merge)

from ultralytics import YOLO  # noqa: E402

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
WEIGHTS = {
    "scan": [ROOT / "results/E-final/deeppcb_final.pt", ROOT / "runs/E-final/weights/last.pt"],
    "photo": [ROOT / "results/E-final/pku_final.pt", ROOT / "runs/E05/weights/best.pt"],
}
DEEPPCB = ROOT / "data/yolo/deeppcb"
PKU_FULL = ROOT / "data/yolo/pku/full_test"
HOST, PORT = "127.0.0.1", 8765
_models = {}


def model(mode):
    if mode not in _models:
        path = next((p for p in WEIGHTS[mode] if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"no weights for '{mode}'; see results/E-final/MODEL_CARD.md (Reproduce)")
        _models[mode] = YOLO(str(path))
    return _models[mode]


def decode(data_url, flags=cv2.IMREAD_COLOR):
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), flags)
    if img is None:
        raise ValueError("could not read the image")
    return img


def encode(img, ext=".jpg"):
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 90] if ext == ".jpg" else [])
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def run(req):
    mode, conf = req["mode"], float(req.get("conf", 0.25))
    t0 = time.perf_counter()
    if mode == "scan":
        test = decode(req["image"], cv2.IMREAD_GRAYSCALE)
        if not req.get("template"):
            raise ValueError("scan mode needs a golden template image")
        temp = decode(req["template"], cv2.IMREAD_GRAYSCALE)
        if temp.shape != test.shape:
            temp = cv2.resize(temp, (test.shape[1], test.shape[0]))
        x = cv2.merge([test, temp, cv2.absdiff(test, temp)])
        r = model("scan").predict(x, conf=conf, device="mps", verbose=False)[0].boxes
        dets = [(int(c), float(s), b.tolist()) for c, s, b in zip(r.cls, r.conf, r.xyxy.cpu())]
        vis, k = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR), 1.0
    else:
        img = decode(req["image"])
        scale = float(req.get("scale", 0.5))
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        dets = predict_board(model("photo"), small, conf)
        vis, k = img, 1 / scale
    ms = (time.perf_counter() - t0) * 1000

    thick = max(2, round(max(vis.shape[:2]) / 400))
    for b in req.get("truth") or []:  # ground truth for samples, green
        cv2.rectangle(vis, (int(b[1]), int(b[2])), (int(b[3]), int(b[4])), (0, 200, 0), thick + 1)
    out = []
    for c, s, b in sorted(dets, key=lambda d: -d[1]):
        x1, y1, x2, y2 = (int(v * k) for v in b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), thick)
        cv2.putText(vis, f"{NAMES[c]} {s:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.25 * thick, (0, 0, 255), max(1, thick // 2))
        out.append({"class": NAMES[c], "confidence": round(s, 3), "box": [x1, y1, x2, y2]})
    return {"annotated": encode(vis), "detections": out, "ms": round(ms, 1)}


def sample(kind):
    """A random test image from the local datasets, with its ground-truth boxes in pixels."""
    if kind == "scan":
        rows = [m for m in csv.DictReader(open(DEEPPCB / "manifest.csv")) if m["split"] == "test"]
        m = random.choice(rows)
        truth = []
        for line in (DEEPPCB / m["label"]).read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                truth.append([int(c), (cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640])
        return {"mode": "scan", "name": m["id"], "truth": truth,
                "image": encode(cv2.imread(str(DEEPPCB / m["image"])), ".png"),
                "template": encode(cv2.imread(str(DEEPPCB / m["template"])), ".png")}
    jpg = random.choice(sorted(PKU_FULL.glob("*.jpg")))
    truth = [[int(v[0]), *map(float, v[1:])] for v in
             (l.split() for l in jpg.with_suffix(".txt").read_text().splitlines() if l.strip())]
    # full_test boards are already downscaled x0.5, so send them as-is with scale 1.0
    return {"mode": "photo", "name": jpg.stem, "truth": truth, "scale": 1.0,
            "image": encode(cv2.imread(str(jpg)))}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (ROOT / "app/index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path.startswith("/api/sample"):
            kind = "photo" if "photo" in self.path else "scan"
            try:
                return self._send(200, sample(kind))
            except Exception as e:  # e.g. datasets not prepared
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send(200, run(req))
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}")


if __name__ == "__main__":
    print(f"PinPoint demo on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
