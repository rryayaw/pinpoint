"""Phase 0 smoke test: is the Apple GPU (MPS) usable, and does YOLO11n run on it?

Run:  source env.sh && python src/smoke_test.py
Writes results/P0_smoke_test/{smoke_test.json, prediction.jpg}
"""
import json
import platform
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ASSETS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "P0_smoke_test"
WEIGHTS_DIR = ROOT / ".cache" / "weights"   # *.pt are gitignored; keep them inside the project
OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

info = {
    "python": platform.python_version(),
    "machine": platform.machine(),
    "torch": torch.__version__,
    "ultralytics": ultralytics.__version__,
    "mps_built": torch.backends.mps.is_built(),
    "mps_available": torch.backends.mps.is_available(),
}
print(json.dumps(info, indent=2))
assert info["mps_available"], "MPS not available: training would fall back to CPU"

# 1. Raw tensor op on the GPU
x = torch.randn(2048, 2048, device="mps")
t = time.perf_counter()
y = (x @ x).sum().item()
torch.mps.synchronize()
info["matmul_2048_ms"] = round((time.perf_counter() - t) * 1000, 1)

# 2. YOLO11n (COCO weights) on a bundled sample image
model = YOLO(str(WEIGHTS_DIR / "yolo11n.pt"))  # downloads here on first run
img = str(ASSETS / "bus.jpg")
model.predict(img, device="mps", verbose=False)  # warm-up (first call compiles kernels)
times = []
for _ in range(10):
    t = time.perf_counter()
    res = model.predict(img, device="mps", imgsz=640, verbose=False)[0]
    times.append((time.perf_counter() - t) * 1000)
res.save(filename=str(OUT / "prediction.jpg"))

info["sample_image"] = "ultralytics/assets/bus.jpg"
info["detections"] = [
    {"class": res.names[int(c)], "conf": round(float(p), 3)}
    for c, p in zip(res.boxes.cls, res.boxes.conf)
]
info["predict_ms_median"] = round(sorted(times)[len(times) // 2], 1)
info["result_device"] = str(res.boxes.data.device) if res.boxes is not None else None

(OUT / "smoke_test.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
print("SMOKE TEST PASSED")
