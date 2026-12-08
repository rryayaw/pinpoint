# Project Log: PCB Defect Detector

How to use this file:
- **Current direction** is always kept up to date (overwrite it).
- Everything below it is **append-only**: add new entries at the top of each section, never delete; strike through (`~~like this~~`) if something turns out wrong.
- Every entry has a date. Experiments use the IDs from [PLAN.md](PLAN.md) (`E01`, `E02`, …).

---

## Current direction

- **Phase:** 1 (DeepPCB data) ✅ done 2026-12-08. Next up: Phase 2 (baselines E01–E03).
- **Working on:** nothing in progress; Phase 1 finished and committed.
- **Next action:** Phase 2: E01 (COCO zero-shot), E02 (OpenCV template difference), E03 (YOLO11n fine-tune on MPS; first real training run, time it).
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
| 2026-12-08 | Code is hosted on a **private** GitHub repo, https://github.com/rryayaw/pcb-defect-detector (branch `main`), pushed after every commit | Backup and history for the report; private until the user decides otherwise. DeepPCB is MIT-licensed, so the committed sample images are fine (credited in README) | Local-only git; public repo |
| 2026-12-08 | Val = board groups 50600 + 77000 (150 images); train = the other 5 trainval groups (850) | Of the 7 whole groups in trainval, this pair is closest to 15%, and only 36 test images share these groups, so few test images change from seen to unseen layouts | 44000 + 77000 (also 150, but would move 57 test images); random 85/15 (leaks layouts into val) |
| 2026-12-08 | Templates are stored next to the images in `data/yolo/deeppcb/templates/`, with a `manifest.csv` | Needed for E02 (template difference), the Phase 3 clean-board false alarms and E08 (reference-aware input) | Re-read from raw each time |
| 2026-12-08 | Python interpreter installed inside the project (`UV_PYTHON_INSTALL_DIR=.cache/python`) and venv rebuilt from the lock file | The first venv used `~/.local/bin/python3.12`, a symlink into `/tmp` that macOS cleaned up, which broke the venv | Homebrew Python (would live outside the project) |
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
| 2026-12-08 | Train/val is 850/150, not the planned ≈848/152 | A split by whole board group can only land on group sizes; 848/152 isn't reachable from the trainval groups | 
| 2026-12-08 | Added `src/download_deeppcb.sh` (pinned to upstream commit `08e98c4`) and `src/data_check_deeppcb.py` | So that data download and checks can be repeated | 
| 2026-12-05 | Phase 0 results are saved in `results/P0_smoke_test/` rather than as an experiment ID | `E00` is reserved for the Phase 1 data check; the smoke test is not an experiment | 
| 2026-12-05 | `env.sh` also sets `UV_CACHE_DIR` and `PYTORCH_ENABLE_MPS_FALLBACK=1` | Packages are installed with uv; the fallback runs operations MPS doesn't support on the CPU instead of crashing |
| 2026-12-04 | PLAN.md created | Initial plan |

---

## Findings

Write each finding as: *what was observed → evidence (experiment ID / figure) → what it means.*

- 2026-12-08 (E00): **DeepPCB polarity: copper is black, the bare board is white** (seen in `results/E00_data_check/sample_*.jpg`: an `open` is a white gap cut through a black trace; spurious `copper` is a black blob on white). The overview had this backwards; corrected in `cc2c7b7`.
- 2026-12-08 (E00): The official DeepPCB test set mostly uses unseen layouts: **368 of 500 test images come from board groups not in our train split** (4 groups, 12000/12100/12300/90100, appear only in test; 2 more are our val groups). The test score is therefore mostly a generalisation-to-new-layouts score, and the seen/unseen comparison in Phase 3 has enough images on both sides (132 seen / 368 unseen).
- 2026-12-08 (E00): Defects are small. Box long side: median 38 px, 90th percentile 58 px, range 20–173 px (on 640 px crops). 1–15 defects per image (mean 7.1 train, 6.3 test); no image is defect-free → clean-board behaviour has to be measured on the templates (Phase 3).
- 2026-12-08 (E00): The raw data is clean: 1,500 pairs, 10,013 boxes (open 1,942 · short 1,506 · mousebite 1,965 · spur 1,625 · copper 1,474 · pin-hole 1,501), all inside the image, and Ultralytics finds 0 corrupt/missing labels. One extra unpaired template (`90100034_temp.jpg`), ignored.
- 2026-12-05 (Phase 0): MPS works on this Mac. YOLO11n inference runs at **17.6 ms/image** (median of 10, 640 px, `device="mps"`), about the same as the RTX 3060's 16 ms → inference speed won't be a bottleneck; training speed is still unknown until E03. Evidence: `results/P0_smoke_test/smoke_test.json`.
- 2026-11 (feasibility, Windows): COCO-only YOLO gets 0 mAP → fine-tuning is required. Template difference has high recall (0.95) but low precision (0.40) and collapses with a 3 px misalignment (P 0.06) → too fragile on its own.
- 2026-11 (feasibility): weakest class is `short` (recall 0.78); on unseen layouts real vias get flagged as `pin-hole` → motivates the reference-aware input (E08).

---

## Experiment notes

### Phase 1 / E00: DeepPCB conversion and data check (2026-12-08)
- Download: `src/download_deeppcb.sh`, shallow clone of upstream commit `08e98c4` (2018-12-19), 56 s; 132 MB of data after deleting the clone history.
- Conversion: `src/prepare_deeppcb.py` → `data/yolo/deeppcb/` (131 MB: images, labels, templates, manifest.csv) and `configs/deeppcb.yaml`. Labels: `x1 y1 x2 y2 type` (space-separated, not commas as the handoff said) → YOLO `type-1 cx cy w h` normalised by 640.

  | split | images | boxes | open | short | mousebite | spur | copper | pin-hole | groups |
  |---|---|---|---|---|---|---|---|---|---|
  | train | 850 | 6,066 | 1,143 | 912 | 1,236 | 1,014 | 888 | 873 | 00041, 13000, 20085, 44000, 92000 |
  | val | 150 | 807 | 140 | 116 | 143 | 128 | 122 | 158 | 50600, 77000 |
  | test | 500 | 3,140 | 659 | 478 | 586 | 483 | 464 | 470 | all 11 (official test.txt) |
  | **total** | 1,500 | **10,013** ✅ | | | | | | | |

- Check: `src/data_check_deeppcb.py` → `results/E00_data_check/` (10 test/template side-by-side images with boxes, `stats.json`). Boxes line up with the defects; 0 label problems. **DATA CHECK PASSED.**
- Hiccup: the venv broke (its base Python lived in `/tmp`); rebuilt with a project-local Python from `requirements.lock.txt` in about a minute; smoke test passed again.
- Commits: `3cbd1f9` download script, `fd2440e` env.sh Python fix, `dc4a8ff` converter, then the data check, `cc2c7b7` overview fix, then this log.
- Next: Phase 2.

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
