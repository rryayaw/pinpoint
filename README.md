# PinPoint: PCB Defect Detector

University computer-vision project: a YOLO11n detector for six bare-PCB defect types
(`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`), trained on DeepPCB and then
tested on colour boards (PKU-Market-PCB) with a board-disjoint split.

- **What and why:** [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)
- **Phased plan and experiment IDs:** [PLAN.md](PLAN.md)
- **Final findings (start here):** [findings.md](findings.md)
- **Running log** (current direction, decisions, findings, results): [logs.md](logs.md)
- **Feasibility-study handoff:** [PCB_PROJECT_CONTEXT.md](PCB_PROJECT_CONTEXT.md)

## Status
All phases done (2026-12-08). Final models and numbers: [results/E-final/MODEL_CARD.md](results/E-final/MODEL_CARD.md).

| Phase | State |
|---|---|
| 0 Setup (env, MPS smoke test) | ✅ done |
| 1 DeepPCB data (YOLO conversion, board-group split, E00 check) | ✅ done |
| 2 Baselines (E01–E03): E03 test mAP50 0.951 in 12 min on MPS | ✅ done |
| 3 Baseline analysis: no seen/unseen gap; 58% of clean boards get a false alarm | ✅ done |
| 4 Colour boards (PKU): DeepPCB model 0.000 zero-shot → 0.925 trained on colour (unseen boards) | ✅ done |
| 5 Reference-aware input (E08, E08b): 0.983, 0% false alarms on clean boards | ✅ done |
| 6 Final run: **DeepPCB test mAP50 0.986 / mAP50-95 0.792**, model card, ONNX, demo | ✅ done |

![summary](results/E-final/summary.png)

## Try it
**Web demo (online):** https://pinpoint-seven-chi.vercel.app

**Web demo (local):** `source env.sh && python app/server.py`, then open http://127.0.0.1:8765.
Pick *Scan + template* or *Colour photo*, then press **Load test sample** (true defects in green, predictions in red)
or upload your own images. Standard-library server; it runs the ONNX exports on the CPU with onnxruntime
(`src/onnx_detect.py`, same boxes as the `.pt` models) and only listens on 127.0.0.1.

Command line:
```bash
source env.sh
# binarized scan + its golden template (reference-aware model)
python src/predict.py --weights results/E-final/deeppcb_final.pt --image scan.jpg --template golden.jpg
# colour photo of a whole board (tiled)
python src/predict.py --weights results/E-final/pku_final.pt --image board.jpg
```
The weight files are not committed; the model card's *Reproduce* section rebuilds them.

## Deploy (Vercel)
The online demo is the same `app/server.py`, run as a Vercel Python function (`api/index.py`, `vercel.json`).
It needs only `api/requirements.txt` (numpy, onnxruntime, pillow); PyTorch would not fit.
`.vercelignore` uploads just the app, the results JSON, the bundled samples in `app/samples/` and the two
`.onnx` files from `results/E-final/`. Because the weights are not in git, deploy from a machine that has them:
```bash
npx vercel --prod        # project rryayaws-projects/pinpoint, function region sin1
```
Pushes to GitHub do not deploy (that build would have no weights).

## Setup (macOS, Apple Silicon)
Everything (Python, venv, caches, data, runs) stays inside this folder.

```bash
source env.sh                                    # local caches; activates .venv if present
uv python install 3.12
uv venv --python 3.12 --managed-python .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
source env.sh
python src/smoke_test.py                         # MPS + YOLO11n check -> results/P0_smoke_test/
```

## Data
```bash
bash src/download_deeppcb.sh                     # -> data/raw/deeppcb (≈132 MB)
python src/prepare_deeppcb.py                    # -> data/yolo/deeppcb + configs/deeppcb.yaml
python src/data_check_deeppcb.py                 # -> results/E00_data_check/
python src/prepare_deeppcb_ref.py [--max-shift 2]  # -> data/yolo/deeppcb_ref[_shift2] (E08/E08b inputs)
python src/prepare_pku.py                        # -> data/yolo/pku (streams from Hugging Face, ~20 min, 0.27 GB)
```
Run all commands from the project root. `data/`, `.venv/`, `.cache/`, `runs/` and model weights are not committed.

## Layout
```
src/        scripts (download, prepare, train, evaluate, analyze, predict)
app/        web demo (server.py + index.html, samples/ for "Load test sample")
api/        Vercel entry point for the web demo
configs/    Ultralytics dataset YAMLs
results/    one small folder per experiment (metrics, figures), committed
```

## Credits
- **DeepPCB** dataset: Tang et al., "Online PCB Defect Detector on a New PCB Defect Dataset", 2019,
  https://github.com/tangsanli5201/DeepPCB (MIT License, © 2018 tangsanli5201).
  The sample images in `results/E00_data_check/` are derived from it, and `app/samples/deeppcb/` holds 16 of its test pairs.
- **PKU-Market-PCB** (Peking University), via the Hugging Face mirror `KeenForgeAI/PKU-Market-PCB-corrected`;
  no upstream licence stated, used for research only. Small result figures in `results/E04*`–`E06` are derived from it,
  and `app/samples/pku/` holds its 3 test boards (downscaled ×0.5) for the demo.
- **Ultralytics YOLO11**: https://github.com/ultralytics/ultralytics (AGPL-3.0).
