"""PinPoint web app (Python standard library server, no extra web packages).

Run from the project root:
  source env.sh && python app/server.py        # then open http://127.0.0.1:8765
  (Windows: activate your venv, then `python app\\server.py`)
The same Handler also runs on Vercel through api/index.py (see vercel.json).

Two pages
  Results  training and test results of every experiment, read from results/
  Detect   upload your own image and run a trained model on it
             scan   binarized scan + golden template -> reference-aware model (deeppcb_final.onnx)
             photo  colour photo of a board, tiled    -> colour model           (pku_final.onnx)
           "Random test sample" loads an image from the test sets (data/yolo/... if prepared,
           else the small set in app/samples/), and its ground-truth boxes are drawn in green
           next to the predictions (red).

Inference runs the exported ONNX models on the CPU with onnxruntime (src/onnx_detect.py), which
gives the same boxes as the .pt models. Locally it only listens on 127.0.0.1.
"""
import base64
import csv
import importlib.util
import io
import json
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
WEIGHTS = {"scan": ROOT / "results/E-final/deeppcb_final.onnx", "photo": ROOT / "results/E-final/pku_final.onnx"}
RESULTS = ROOT / "results"
SAMPLES = ROOT / "app/samples"  # small copy of the test sets, made by src/export_demo_samples.py
DEEPPCB = next((d for d in (ROOT / "data/yolo/deeppcb", SAMPLES / "deeppcb") if d.exists()), SAMPLES / "deeppcb")
PKU_FULL = next((d for d in (ROOT / "data/yolo/pku/full_test", SAMPLES / "pku") if d.exists()), SAMPLES / "pku")
HOST, PORT = "127.0.0.1", 8765
MAX_BODY = 60 * 1024 * 1024  # uploads arrive as base64 data URLs
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

# Experiments shown on the Results page (descriptions from findings.md), in the order they were run.
EXPERIMENTS = [
    ("E01_coco_zeroshot", "COCO weights, no training", "DeepPCB", "metrics_test_agnostic.json"),
    ("E03a_earlystop", "Trained on scans, early-stopped (patience 5)", "DeepPCB", "metrics_test.json"),
    ("E03", "Trained on grayscale scans (first model)", "DeepPCB", "metrics_test.json"),
    ("E08", "Scan + template input", "DeepPCB", "metrics_test.json"),
    ("E08b", "E08 + random template shifts (up to 2 px)", "DeepPCB", "metrics_test.json"),
    ("E-final", "E08b recipe on train + val (final scan model)", "DeepPCB", "metrics_test.json"),
    ("E04", "Scan model (E03) on colour photos, no colour training", "PKU", "metrics_test.json"),
    ("E05", "COCO -> colour photos (final colour model)", "PKU", "metrics_test.json"),
    ("E06", "Scan model -> colour photos", "PKU", "metrics_test.json"),
]
FINAL = {"scan": "E-final", "photo": "E05"}

_models, _lock = {}, threading.Lock()


# ---------- model + inference ----------

def model(mode):
    with _lock:  # ThreadingHTTPServer: load each model once
        if mode not in _models:
            if not WEIGHTS[mode].exists():
                raise FileNotFoundError(
                    f"no weights for '{mode}' mode. Put the file at "
                    f"{WEIGHTS[mode].relative_to(ROOT).as_posix()} (see results/E-final/MODEL_CARD.md, Reproduce)")
            from onnx_detect import Detector
            _models[mode] = Detector(WEIGHTS[mode])
        return _models[mode]


def decode(data_url):
    from PIL import Image, ImageOps
    try:
        img = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[-1])))
        img.load()
        return ImageOps.exif_transpose(img)  # phone photos: apply the EXIF rotation, as OpenCV does
    except Exception:
        raise ValueError("could not read the image (use PNG, JPEG or BMP)") from None


def encode(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def file_url(path):
    return f"data:{IMAGE_TYPES[path.suffix.lower()]};base64," + base64.b64encode(path.read_bytes()).decode()


def run(req):
    import numpy as np
    from onnx_detect import predict_board  # tiling + merge
    from PIL import Image, ImageDraw, ImageFont

    mode = req.get("mode")
    if mode not in WEIGHTS:
        raise ValueError("mode must be 'scan' or 'photo'")
    if not req.get("image"):
        raise ValueError("no image")
    conf = min(max(float(req.get("conf", 0.25)), 0.01), 0.99)
    net = model(mode)
    t0 = time.perf_counter()
    if mode == "scan":
        if not req.get("template"):
            raise ValueError("scan mode needs a golden template image")
        test = decode(req["image"]).convert("L")
        temp = decode(req["template"]).convert("L")
        if temp.size != test.size:
            temp = temp.resize(test.size, Image.BILINEAR)
        t, g = np.asarray(test), np.asarray(temp)
        diff = np.abs(t.astype(np.int16) - g).astype(np.uint8)
        # trained on cv2.merge([test, template, diff]) read as BGR, so the RGB input is [diff, template, test]
        b, s, c = net.predict(np.dstack([diff, g, t]), conf)
        dets = [(int(ci), float(si), bi.tolist()) for ci, si, bi in zip(c, s, b)]
        vis, k = test.convert("RGB"), 1.0
    else:
        vis = decode(req["image"]).convert("RGB")
        scale = min(max(float(req.get("scale", 0.5)), 0.05), 2.0)
        size = (max(1, round(vis.width * scale)), max(1, round(vis.height * scale)))
        small = vis.resize(size, Image.BOX if scale < 1 else Image.BILINEAR)  # BOX = area average
        dets = predict_board(net, np.asarray(small), conf)
        k = 1 / scale
    ms = (time.perf_counter() - t0) * 1000

    draw = ImageDraw.Draw(vis)
    thick = max(2, round(max(vis.size) / 400))
    font = ImageFont.load_default(size=6 * thick)
    for b in req.get("truth") or []:  # ground truth for samples, green
        draw.rectangle([int(v) for v in b[1:5]], outline=(0, 200, 0), width=thick + 1)
    out = []
    for c, s, b in sorted(dets, key=lambda d: -d[1]):
        x1, y1, x2, y2 = (int(v * k) for v in b)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=thick)
        draw.text((x1, max(14, y1 - 5)), f"{len(out) + 1} {NAMES[c]} {s:.2f}", fill=(255, 0, 0), font=font, anchor="ls")
        out.append({"class": NAMES[c], "confidence": round(s, 3), "box": [x1, y1, x2, y2]})
    return {"annotated": encode(vis), "detections": out, "ms": round(ms, 1), "device": "cpu (onnxruntime)",
            "size": [vis.width, vis.height]}


def sample(kind):
    """A random test image from the test sets, with its ground-truth boxes in pixels."""
    if kind == "scan":
        if not (DEEPPCB / "manifest.csv").exists():
            raise FileNotFoundError("DeepPCB test set not found in data/yolo/deeppcb or app/samples "
                                    "(run src/prepare_deeppcb.py)")
        with open(DEEPPCB / "manifest.csv", newline="") as f:
            rows = [m for m in csv.DictReader(f) if m["split"] == "test"]
        m = random.choice(rows)
        truth = []
        for line in (DEEPPCB / m["label"]).read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                truth.append([int(c), (cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640])
        return {"mode": "scan", "name": m["id"], "truth": truth,
                "image": file_url(DEEPPCB / m["image"]), "template": file_url(DEEPPCB / m["template"])}
    boards = sorted(PKU_FULL.glob("*.jpg"))
    if not boards:
        raise FileNotFoundError("PKU test boards not found in data/yolo/pku/full_test or app/samples "
                                "(run src/prepare_pku.py)")
    jpg = random.choice(boards)
    truth = [[int(v[0]), *map(float, v[1:])] for v in
             (l.split() for l in jpg.with_suffix(".txt").read_text().splitlines() if l.strip())]
    # full_test boards are already downscaled x0.5, so send them as-is with scale 1.0
    return {"mode": "photo", "name": jpg.stem, "truth": truth, "scale": 1.0, "image": file_url(jpg)}


def status():
    rel = {m: p.relative_to(ROOT).as_posix() for m, p in WEIGHTS.items()}
    return {
        "ml_installed": all(importlib.util.find_spec(m) is not None for m in ("onnxruntime", "PIL", "numpy")),
        "models": {m: rel[m] if WEIGHTS[m].exists() else None for m in WEIGHTS},
        "expected_weights": rel,
    }


# ---------- results (read-only, standard library only) ----------

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def results():
    exps = []
    for eid, desc, data, metrics_file in EXPERIMENTS:
        m = read_json(RESULTS / eid / metrics_file)
        if not m:
            continue
        t = read_json(RESULTS / eid / "train_summary.json") or {}
        exps.append({"id": eid, "description": desc, "dataset": data,
                     "mAP50": m.get("mAP50"), "mAP50-95": m.get("mAP50-95"),
                     "precision": m.get("precision"), "recall": m.get("recall"),
                     "class_agnostic": m.get("class_agnostic", False),
                     "train_minutes": t.get("train_minutes"), "epochs": t.get("epochs_run")})
    models = {}
    for mode, eid in FINAL.items():
        d = RESULTS / eid
        models[mode] = {"id": eid, "metrics": read_json(d / "metrics_test.json"),
                        "train": read_json(d / "train_summary.json")}
    return {"models": models, "experiments": exps}


# ---------- HTTP ----------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json", cache=False):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        try:
            if url.path in ("/", "/index.html"):
                return self._send(200, (ROOT / "app/index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/results":
                return self._send(200, results())
            if url.path == "/api/status":
                return self._send(200, status())
            if url.path == "/api/sample":
                kind = "photo" if parse_qs(url.query).get("kind") == ["photo"] else "scan"
                return self._send(200, sample(kind))
        except Exception as e:  # e.g. datasets not prepared
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": f"request must be between 1 byte and {MAX_BODY // 2**20} MB"})
            self._send(200, run(json.loads(self.rfile.read(n))))
        except ModuleNotFoundError as e:
            self._send(500, {"error": f"{e}. Install the project requirements (requirements.txt) to run detection."})
        except FileNotFoundError as e:
            self._send(503, {"error": str(e)})
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}")


if __name__ == "__main__":
    print(f"PinPoint on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
