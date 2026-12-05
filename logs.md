# Project Log: PCB Defect Detector

How to use this file:
- **Current direction** is always kept up to date (overwrite it).
- Everything below it is **append-only**: add new entries at the top of each section, never delete; strike through (`~~like this~~`) if something turns out wrong.
- Every entry has a date. Experiments use the IDs from [PLAN.md](PLAN.md) (`E01`, `E02`, …).

---

## Current direction

- **Phase:** 0 (Setup) ✅ done 2026-12-05. Next up: Phase 1 (DeepPCB data).
- **Working on:** nothing in progress; Phase 0 finished and committed.
- **Next action:** Phase 1: download DeepPCB into `data/raw/deeppcb/`, write `src/prepare_deeppcb.py` (YOLO conversion, split by board group), run the E00 data check.
- **Blockers / open questions:** project name not chosen yet (see Ideas).

---

## Results table

| ID | Date | Data | Model / method | Train time | mAP50 | mAP50-95 | P | R | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ref | 2026-11 | DeepPCB test | YOLO11n fine-tuned (Windows RTX 3060) | 9.2 min | 0.9585 | 0.7295 | 0.931 | 0.918 | feasibility study, target to reproduce |

---

## Decisions

| Date | Decision | Why | Alternatives considered |
|---|---|---|---|
| 2026-12-05 | Python 3.12 venv built with `uv`, not the system Python | macOS system Python is 3.9.6, too old for current PyTorch; `uv` was already installed and is fast | Homebrew Python, conda |
| 2026-12-05 | Pin direct dependencies in `requirements.txt`, plus a full `requirements.lock.txt` | The report's results can be reproduced with the exact same versions | Unpinned installs |
| 2026-12-05 | Model weights (`*.pt`) are stored in `.cache/weights/` and gitignored | Keeps the repo small; weights can be downloaded again | Commit the weights |
| 2026-12-05 | Git repo on `main`, one commit per step; local git identity set to "Ray" | The user asked for a commit after each addition or update | — |
| 2026-12-04 | Follow PLAN.md: DeepPCB baseline → analysis → PKU colour (board-disjoint) → one improvement → final run | Lowest-risk route to a complete report; each phase stands on its own | Jump straight to colour data (riskier, no verified pipeline) |
| 2026-12-04 | Mac project at `/Users/ray/Code/ComputerVisionProject` (no spaces in path) | Separate from the Windows `Computer Vision Project` repo (SmartBoard-OCR); spaces break some tooling | Reuse the Windows project |
| 2026-11 | PCB defect detector chosen over plant disease and mushroom ID | Best score (0.96 mAP50), well-defined task, real industry use (AOI) | Plant disease (lab→field gap), mushroom ID (open set, safety) |

---

## Changes to the plan

| Date | What changed | Why |
|---|---|---|
| 2026-12-05 | Phase 0 results are saved in `results/P0_smoke_test/` rather than as an experiment ID | `E00` is reserved for the Phase 1 data check; the smoke test is not an experiment | 
| 2026-12-05 | `env.sh` also sets `UV_CACHE_DIR` and `PYTORCH_ENABLE_MPS_FALLBACK=1` | Packages are installed with uv; the fallback runs operations MPS doesn't support on the CPU instead of crashing |
| 2026-12-04 | PLAN.md created | Initial plan |

---

## Findings

Write each finding as: *what was observed → evidence (experiment ID / figure) → what it means.*

- 2026-12-05 (Phase 0): MPS works on this Mac. YOLO11n inference runs at **17.6 ms/image** (median of 10, 640 px, `device="mps"`), about the same as the RTX 3060's 16 ms → inference speed won't be a bottleneck; training speed is still unknown until E03. Evidence: `results/P0_smoke_test/smoke_test.json`.
- 2026-11 (feasibility, Windows): COCO-only YOLO gets 0 mAP → fine-tuning is required. Template difference has high recall (0.95) but low precision (0.40) and collapses with a 3 px misalignment (P 0.06) → too fragile on its own.
- 2026-11 (feasibility): weakest class is `short` (recall 0.78); on unseen layouts real vias get flagged as `pin-hole` → motivates the reference-aware input (E08).

---

## Experiment notes

### P0: Setup and MPS smoke test (2026-12-05)
- Environment: macOS arm64 (MacBook Air, Apple Silicon), Python 3.12.16 (uv venv), torch 2.15.0, torchvision 0.29.2, ultralytics 8.4.227, opencv-python 5.1.0.95, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, huggingface-hub 2.6.0.
- Install: `uv pip install` took about 12 min, almost all of it downloading. The first `import torch` was slow because macOS security checks every new library once.
- Smoke test (`src/smoke_test.py`): `torch.backends.mps.is_available()` = True. YOLO11n with COCO weights on `bus.jpg` found 1 bus (0.94) and 4 people (0.62–0.89). Inference took 17.6 ms median; tensors confirmed on `mps:0`. Saved `prediction.jpg` and `smoke_test.json`.
- Disk: `.venv` 1.0 G, `.cache` 1.0 G (uv download cache ≈ 1.0 G, weights 6 MB). On APFS the venv files are clones of the uv cache, so the real disk use is lower than the sum. `uv cache clean` can free the cache later.
- Commits: `bd1bafb` repo + .gitignore, `35079c0` env.sh, `13a3f32` requirements, `135d0be` smoke test.
- Next: Phase 1.

<!-- Template:
### E0X: <title> (YYYY-MM-DD)
- Config: model, imgsz, batch, epochs, device, seed, data YAML
- Time: wall clock
- Result: key metrics (also add to Results table)
- Observations:
- Next:
-->

---

## Ideas / parking lot

- Project name candidates: see the chat of 2026-12-04, pick one and record it under Decisions.
- SAHI vs manual tiling for full-board inference.
- DsPCBSD+ (real factory defects) as a stretch test set.
