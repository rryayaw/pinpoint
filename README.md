# PCB Defect Detector

University computer-vision project: a YOLO11n detector for six bare-PCB defect types
(`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`), trained on DeepPCB and then
tested on colour boards (PKU-Market-PCB) with a board-disjoint split.

- **What and why:** [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)
- **Phased plan and experiment IDs:** [PLAN.md](PLAN.md)
- **Running log** (current direction, decisions, findings, results): [logs.md](logs.md)
- **Feasibility-study handoff:** [PCB_PROJECT_CONTEXT.md](PCB_PROJECT_CONTEXT.md)

## Status
| Phase | State |
|---|---|
| 0 Setup (env, MPS smoke test) | ✅ done |
| 1 DeepPCB data (YOLO conversion, board-group split, E00 check) | ✅ done |
| 2 Baselines (E01–E03): E03 test mAP50 0.951 in 12 min on MPS | ✅ done |
| 3 Baseline analysis: no seen/unseen gap; 58% of clean boards get a false alarm | ✅ done |
| 4 Colour boards (PKU-Market-PCB): DeepPCB model scores 0.000 zero-shot; colour training in progress | in progress |
| 5 Reference-aware input (E08b): test mAP50 0.984, 0% false alarms on clean boards | ✅ done |
| 6 Final run, export, demo | planned |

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
src/        scripts (download, prepare, checks, later train/evaluate/predict)
configs/    Ultralytics dataset YAMLs
results/    one small folder per experiment (metrics, figures), committed
```

## Credits
- **DeepPCB** dataset: Tang et al., "Online PCB Defect Detector on a New PCB Defect Dataset", 2019,
  https://github.com/tangsanli5201/DeepPCB (MIT License, © 2018 tangsanli5201).
  The sample images in `results/E00_data_check/` are derived from it.
- **Ultralytics YOLO11**: https://github.com/ultralytics/ultralytics (AGPL-3.0).
