# Project Log: PCB Defect Detector

How to use this file:
- **Current direction** is always kept up to date (overwrite it).
- Everything below it is **append-only**: add new entries at the top of each section, never delete; strike through (`~~like this~~`) if something turns out wrong.
- Every entry has a date. Experiments use the IDs from [PLAN.md](PLAN.md) (`E01`, `E02`, …).

---

## Current direction

- **Phase:** 2 (Baselines) ✅ done 2026-12-08. Next up: Phase 3 (baseline analysis, no training).
- **Working on:** nothing in progress; E01, E02, E03 finished and committed.
- **Next action:** Phase 3 on the E03 model: per-class / confusion analysis, seen vs unseen layouts, **false alarms on the 500 clean templates**, speed, worst-error gallery.
- **Blockers / open questions:** project name not chosen yet (see Ideas).

---

## Results table

| ID | Date | Data | Model / method | Train time | mAP50 | mAP50-95 | P | R | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ref | 2026-11 | DeepPCB test | YOLO11n fine-tuned (Windows RTX 3060) | 9.2 min | 0.9585 | 0.7295 | 0.931 | 0.918 | feasibility study, target to reproduce |
| E01 | 2026-12-08 | DeepPCB test | YOLO11n COCO weights, no training (class-agnostic) | – | 0.0002 | 0.0000 | 0.005 | 0.038 | fires on 380/500 images as "traffic light", "bird", "clock" |
| E02 | 2026-12-08 | DeepPCB test | OpenCV template difference, aligned (params tuned on val) | – | n/a | n/a | 0.372 | 0.755 | IoU 0.5, class-agnostic; R 0.973 at IoU 0.1; 12.8 boxes/img vs 6.3 true |
| E02 | 2026-12-08 | DeepPCB test | OpenCV template difference, template shifted 3 px | – | n/a | n/a | 0.064 | 0.262 | IoU 0.5; 1 px shift: P 0.241 R 0.697 |
| E03a | 2026-12-08 | DeepPCB test | YOLO11n fine-tuned, MPS, patience 5 (stopped at epoch 11) | 6.3 min | 0.898 | 0.610 | 0.868 | 0.838 | superseded: stopped too early by noisy val |
| **E03** | 2026-12-08 | DeepPCB test | **YOLO11n fine-tuned, MPS, 20 epochs, no early stop** | **12.3 min** | **0.951** | **0.705** | **0.938** | **0.907** | best epoch 17; reproduces ref within ±0.02 ✅ |

---

## Decisions

| Date | Decision | Why | Alternatives considered |
|---|---|---|---|
| 2026-12-08 | E03 trained for the full 20 epochs with early stopping off (`patience=0`), best epoch picked by val | With `patience=5`, the noisy val metric stopped E03a at epoch 11, before LR decay and the final no-mosaic epochs (test 0.898 vs 0.951) | Larger val set (fewer training groups); patience 10 |
| 2026-12-08 | E01 scored class-agnostically (`single_cls`) | COCO classes can never match PCB classes, so the 6-class mAP is 0 by construction; class-agnostic asks the fairer question "does it box defects at all?" | Report 6-class 0.00 only |
| 2026-12-08 | E02 scored class-agnostically at IoU 0.5 (same bar as mAP50) and IoU 0.1; 3 settings tuned on val over a 48-combination grid | The method has no classes or confidence, so P/R/F1 only; tuning on val keeps test untouched | Feasibility-study settings (unknown) |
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
| 2026-12-08 | E03 `patience` 5 → 0 (PLAN said 5); early-stopped run kept as E03a | See Decisions; val set too small and noisy for early stopping | 
| 2026-12-08 | Added `src/train.py`, `src/evaluate.py`, `src/baseline_opencv.py` | Phase 2 tooling, reused in later phases | 
| 2026-12-08 | Train/val is 850/150, not the planned ≈848/152 | A split by whole board group can only land on group sizes; 848/152 isn't reachable from the trainval groups | 
| 2026-12-08 | Added `src/download_deeppcb.sh` (pinned to upstream commit `08e98c4`) and `src/data_check_deeppcb.py` | So that data download and checks can be repeated | 
| 2026-12-05 | Phase 0 results are saved in `results/P0_smoke_test/` rather than as an experiment ID | `E00` is reserved for the Phase 1 data check; the smoke test is not an experiment | 
| 2026-12-05 | `env.sh` also sets `UV_CACHE_DIR` and `PYTORCH_ENABLE_MPS_FALLBACK=1` | Packages are installed with uv; the fallback runs operations MPS doesn't support on the CPU instead of crashing |
| 2026-12-04 | PLAN.md created | Initial plan |

---

## Findings

Write each finding as: *what was observed → evidence (experiment ID / figure) → what it means.*

- 2026-12-08 (E03): **Baseline reproduced on the Mac: test mAP50 0.951** (ref 0.9585), mAP50-95 0.705, in **12.3 min** on MPS (vs 9.2 min on the RTX 3060; far faster than the 30–60 min guess). Inference ≈ 0.9 ms/image batched + ≈ 6 ms NMS postprocess. → The Mac is fast enough for every planned run; no need for the Windows PC.
- 2026-12-08 (E03): **`short` is still the weakest class**: AP50 0.857, recall 0.74 (others 0.95–0.99). The confusion matrix shows 4% of shorts labelled `spur` and 3% missed; `mousebite` (27%) and `short` (22%) account for most false-positive boxes. Matches the feasibility finding → Phase 3 should look at what the missed shorts look like; supports trying the reference-aware input (E08).
- 2026-12-08 (E03a vs E03): **The val set is too small and noisy for early stopping.** Val mAP50-95 swings 0.34–0.71 between epochs (150 images, 2 layouts). Stopping at epoch 11 cost 5 points of test mAP50 (0.898 vs 0.951). → Train a fixed number of epochs; treat val numbers as rough.
- 2026-12-08 (E02): **The classical method finds defects but can't be trusted alone.** Aligned: recall 0.97 at loose overlap but 12.8 boxes per image for 6.3 real defects (P 0.37 at IoU 0.5). A 1 px template shift drops P to 0.24; 3 px to 0.06 (25.7 boxes/img). Even "aligned" pairs have small residual misalignment in some groups (trace edges show up as differences, `results/E02_opencv_diff/example_2_12100008.jpg`). Matches feasibility (P 0.40 / 0.06). → A learned detector is needed; the template is still useful *as an input* (E08), not as a rule.
- 2026-12-08 (E01): **COCO-only YOLO is useless here** (class-agnostic mAP50 0.0002), yet at conf ≥ 0.25 it outputs 1,030 boxes on 380/500 test images as "traffic light" (605), "bird", "clock": confident nonsense. → Fine-tuning is required.
- 2026-12-08 (E00): **DeepPCB polarity: copper is black, the bare board is white** (seen in `results/E00_data_check/sample_*.jpg`: an `open` is a white gap cut through a black trace; spurious `copper` is a black blob on white). The overview had this backwards; corrected in `cc2c7b7`.
- 2026-12-08 (E00): The official DeepPCB test set mostly uses unseen layouts: **368 of 500 test images come from board groups not in our train split** (4 groups, 12000/12100/12300/90100, appear only in test; 2 more are our val groups). The test score is therefore mostly a generalisation-to-new-layouts score, and the seen/unseen comparison in Phase 3 has enough images on both sides (132 seen / 368 unseen).
- 2026-12-08 (E00): Defects are small. Box long side: median 38 px, 90th percentile 58 px, range 20–173 px (on 640 px crops). 1–15 defects per image (mean 7.1 train, 6.3 test); no image is defect-free → clean-board behaviour has to be measured on the templates (Phase 3).
- 2026-12-08 (E00): The raw data is clean: 1,500 pairs, 10,013 boxes (open 1,942 · short 1,506 · mousebite 1,965 · spur 1,625 · copper 1,474 · pin-hole 1,501), all inside the image, and Ultralytics finds 0 corrupt/missing labels. One extra unpaired template (`90100034_temp.jpg`), ignored.
- 2026-12-05 (Phase 0): MPS works on this Mac. YOLO11n inference runs at **17.6 ms/image** (median of 10, 640 px, `device="mps"`), about the same as the RTX 3060's 16 ms → inference speed won't be a bottleneck; training speed is still unknown until E03. Evidence: `results/P0_smoke_test/smoke_test.json`.
- 2026-11 (feasibility, Windows): COCO-only YOLO gets 0 mAP → fine-tuning is required. Template difference has high recall (0.95) but low precision (0.40) and collapses with a 3 px misalignment (P 0.06) → too fragile on its own.
- 2026-11 (feasibility): weakest class is `short` (recall 0.78); on unseen layouts real vias get flagged as `pin-hole` → motivates the reference-aware input (E08).

---

## Experiment notes

### Phase 2: E01, E02, E03 baselines (2026-12-08)
- **E03** `python src/train.py --id E03 --data configs/deeppcb.yaml --epochs 20 --batch 8 --patience 0 --seed 0` (yolo11n.pt COCO start, imgsz 640, MPS, deterministic, Ultralytics defaults otherwise: SGD/auto LR, mosaic off for the last 10 epochs). 12.3 min, 20 epochs, best epoch 17 (val mAP50 0.934). Test via `src/evaluate.py`: mAP50 0.951, mAP50-95 0.705, P 0.938, R 0.907. Per class AP50: open 0.948 · short 0.857 · mousebite 0.966 · spur 0.962 · copper 0.985 · pin-hole 0.989. Files: `results/E03/` (summary, curves, confusion matrix, PR curve). Weights: `runs/E03/weights/best.pt` (not committed).
- **E03a**: same with `patience=5` → stopped at epoch 11 (best 6), 6.3 min, test mAP50 0.898. `results/E03a_earlystop/NOTE.md`.
- **E02** `python src/baseline_opencv.py`: absdiff → threshold 127 → open (3×3) → dilate (15×15) → contours → boxes; params chosen on val (best F1 at IoU 0.5 from 48 combos; val F1 0.58). Runs in seconds on CPU. Results above; `results/E02_opencv_diff/` (metrics.json, val_tuning.csv, 3 example images).
- **E01** `python src/evaluate.py --id E01_coco_zeroshot --weights yolo11n.pt --single-cls`. `results/E01_coco_zeroshot/`.
- Order: E03 trained in the background on MPS while E02 ran on the CPU; E01 ran after training so GPU timings weren't mixed.
- Commits: `fdbd1e5` train.py, `f48f63c` E02, `2ebc49e` evaluate.py, `a5598cb` E03a, `187aaf7` E03, `cfb0657` E01, then this log.
- Next: Phase 3.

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
