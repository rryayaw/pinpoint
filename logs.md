# Project Log: PinPoint (PCB Defect Detector)

How to use this file:
- **Current direction** is always kept up to date (overwrite it).
- Everything below it is **append-only**: add new entries at the top of each section, never delete; strike through (`~~like this~~`) if something turns out wrong.
- Every entry has a date. Experiments use the IDs from [PLAN.md](PLAN.md) (`E01`, `E02`, …).

---

## Current direction

- **Phase:** all phases (0–6) ✅ done 2026-12-08. See **Closing summary** below.
- **Working on:** nothing; the project is ready for the report.
- **Live demo:** https://pinpoint-seven-chi.vercel.app (Vercel, deployed 2026-12-21; redeploy with `npx vercel --prod`).
- **Next action (optional):** try the demo app (online, or locally with `python app/server.py`); optional extras from Ideas (E07 random-split inflation, larger val set, SAHI).
- **Blockers / open questions:** none.

## Closing summary (2026-12-08)

- **DeepPCB (binarized scans):** the final model (E-final) reaches **test mAP50 0.986 / mAP50-95 0.792**, with **zero false alarms on 500 clean boards**. The baseline (E03) scored 0.951 / 0.724 and flagged 58% of clean boards. The gain comes from giving the model the golden template as extra input channels (E08), plus random template shifts in training so it tolerates small misalignment (E08b). Same YOLO11n, same speed (~10 ms/image on a MacBook), 21 min of training.
- **Colour photos (PKU-Market-PCB, unseen boards):** the DeepPCB model scores 0.000 on colour photos (E04). Trained on colour tiles it reaches **0.925** (E05, final colour model); starting from the DeepPCB weights gives 0.939 (E06). Tiled whole-board inference finds 14 of 15 defects. Clean-tile false alarms stay high (46% at conf 0.25), and no template is available to fix them.
- **What didn't work:** COCO weights without training (E01, 0.000); the classical template difference (E02, P 0.37, and it collapses at a 3 px shift); early stopping on a 150-image val set (E03a, −5 points); per-class thresholds tuned on that val set (E09).
- **Main lessons:** (1) the reference image is worth more than any model tweak; (2) small validation sets mislead (E03a, E09, E05 vs E06); (3) evaluation settings matter (`rect=True` hid 0.02–0.07 of mAP50-95).
- **Deliverables:** `results/E-final/MODEL_CARD.md`, `summary.png`, `deeppcb_final.pt/.onnx` and `pku_final.pt/.onnx` (local, gitignored), `src/predict.py` demo.

---

## Results table

| ID | Date | Data | Model / method | Train time | mAP50 | mAP50-95 | P | R | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ref | 2026-11 | DeepPCB test | YOLO11n fine-tuned (Windows RTX 3060) | 9.2 min | 0.9585 | 0.7295 | 0.931 | 0.918 | feasibility study, target to reproduce |
| E01 | 2026-12-08 | DeepPCB test | YOLO11n COCO weights, no training (class-agnostic) | – | ~~0.0002~~ 0.0003 | 0.0000 | 0.004 | 0.035 | fires on 380/500 images as "traffic light", "bird", "clock" |
| E02 | 2026-12-08 | DeepPCB test | OpenCV template difference, aligned (params tuned on val) | – | n/a | n/a | 0.372 | 0.755 | IoU 0.5, class-agnostic; R 0.973 at IoU 0.1; 12.8 boxes/img vs 6.3 true |
| E02 | 2026-12-08 | DeepPCB test | OpenCV template difference, template shifted 3 px | – | n/a | n/a | 0.064 | 0.262 | IoU 0.5; 1 px shift: P 0.241 R 0.697 |
| E03a | 2026-12-08 | DeepPCB test | YOLO11n fine-tuned, MPS, patience 5 (stopped at epoch 11) | 6.3 min | ~~0.898~~ 0.902 | ~~0.610~~ 0.623 | 0.863 | 0.843 | superseded: stopped too early by noisy val |
| **E03** | 2026-12-08 | DeepPCB test | **YOLO11n fine-tuned, MPS, 20 epochs, no early stop** | **12.3 min** | **0.951** | **~~0.705~~ 0.724** | **0.941** | **0.908** | best epoch 17; reproduces ref within ±0.02 ✅ |
| E04 | 2026-12-08 | PKU test tiles (boards 10–12) | E03 model (DeepPCB) zero-shot on colour | – | 0.000 | 0.000 | 0.000 | 0.008 | class-agnostic mAP50 ~~0.010~~ 0.002; 93% of clean tiles flagged at conf 0.25; 0/15 defects on 3 full boards |
| E09_E03 | 2026-12-08 | DeepPCB test | E03 + per-class thresholds from val | – | – | – | 0.828 | 0.940 | critical (open+short) recall 0.916 → 0.932, clean boards flagged 58.2% → 59.8% |
| **E08** | 2026-12-08 | DeepPCB test | **YOLO11n reference-aware input (B=test, G=template, R=\|diff\|), 20 epochs** | 13.7 min | **0.981** | **~~0.729~~ 0.766** | 0.964 | 0.968 | short AP50 0.857 → 0.960; **0% clean boards flagged** (E03 58%); 3 px shift: 0.916, 43% flagged |
| E09_E08 | 2026-12-08 | DeepPCB test | E08 + per-class thresholds from val | – | – | – | 0.969 | 0.952 | critical recall 0.916 vs 0.960 at global 0.25: thresholds don't transfer from a 150-image val |
| **E08b** | 2026-12-08 | DeepPCB test | **E08 + random template shift ≤ 2 px in train/val** | 13.6 min | **0.983** | **~~0.736~~ 0.772** | 0.970 | 0.965 | 1 px shift 0.982 · 3 px shift 0.950 (E08 0.916); clean flagged at 3 px 27% (E08 43%) |
| **E05** | 2026-12-08 | PKU test tiles (boards 10–12) | **YOLO11n COCO → PKU, 20 epochs** | 47.2 min | **0.925** | ~~0.459~~ 0.468 | 0.927 | 0.887 | board-disjoint; literature ≈ 0.84; 14/15 defects on 3 full boards; 46% clean tiles flagged at 0.25 (41% at 0.5) |
| E06 | 2026-12-08 | PKU test tiles (boards 10–12) | YOLO11n E03 (DeepPCB) → PKU, 20 epochs | 72.2 min | 0.939 | ~~0.460~~ 0.466 | 0.933 | 0.933 | val favoured E05 (0.966 vs 0.969); 43% clean tiles flagged at 0.25 but only 1% at 0.5; 14/15 on full boards |
| **E-final** | 2026-12-08 | DeepPCB test (scored once) | **E08b recipe on train + val (1,000 pairs), last epoch** | 21.1 min | **0.986** | **0.792** | **0.979** | **0.976** | **final DeepPCB model**; 0% clean boards flagged; 1 px 0.984 · 3 px 0.949 (32% flagged); short AP50 0.972 |
| E-final (colour) | 2026-12-08 | PKU test | = E05 (chosen by val) | – | 0.925 | 0.468 | 0.927 | 0.887 | final colour model |

Note (2026-12-08): all mAP50-95 values above were re-scored with `rect=False` (see Changes to the plan); struck-through numbers are the old `rect=True` scores. mAP50 moved by ≤ 0.004.

---

## Decisions

| Date | Decision | Why | Alternatives considered |
|---|---|---|---|
| 2026-12-21 | **Web app deployed on Vercel** (https://pinpoint-seven-chi.vercel.app), running the ONNX exports with onnxruntime on CPU (`src/onnx_detect.py`) instead of PyTorch. Deployed from this machine with the CLI (the weights stay out of git; git-triggered deploys are off); function region sin1 | PyTorch (~600 MB) does not fit Vercel's 225 MB function limit; onnxruntime + NumPy + Pillow is ~150 MB and gives identical boxes. sin1 cut a warm inspection from ~2.7 s to ~0.7 s round trip from here | Hugging Face Space or a container host running PyTorch; in-browser inference (onnxruntime-web); committing the ONNX files for push-to-deploy |
| 2026-12-10 | **Project name: PinPoint.** Repo renamed to https://github.com/rryayaw/pinpoint and kept **private** | Chosen by the user | Golden Board, Via Negativa, TraceGuard, Mousebite, OpenShort, Copper Cop, Spot the Difference |
| 2026-12-08 | E07 (random-split inflation) skipped | Optional in the plan; each PKU run costs 50–70 min on the Mac, and the board-disjoint result already answers the main question | Run it (≈ 1 h) |
| 2026-12-08 | **Colour model = E05** (by the frozen rule: higher PKU val mAP50, 0.969 vs 0.966), even though E06 later scored higher on test | Changing the pick after seeing test would be test-set selection; the difference is reported as a finding instead | Switch to E06 |
| 2026-12-08 | Long trainings run detached (`nohup … &`, PID in `runs/<id>.pid`); `train.py --resume` added | E05 was killed twice (shell 30-min background limit, then a session restart) at epoch 7; resumed from `last.pt` | Keep the session-bound background shell |
| 2026-12-08 | **Phase 6 recipe frozen (before the final run).** DeepPCB final = E08b recipe (YOLO11n from COCO, reference-aware input, templates shifted ≤ 2 px, hsv aug off, imgsz 640, batch 8, 20 epochs, seed 0) on **train + val (1,000 images)**, `configs/final_deeppcb.yaml`; use **last.pt** (val is inside training, so best-by-val is meaningless); conf 0.25. Colour final = whichever of E05/E06 scores higher on PKU **val**, as trained (no retrain). Test sets touched once for the final numbers. | 20 fixed epochs worked in every run (best epoch 17 each time); adding val gives 18% more layouts. PKU val is a single board, so retraining on it adds little and would cost another ~50 min | Keep E08b as final (wastes the val data); retrain PKU on train+val |
| 2026-12-08 | **Final DeepPCB recipe = E08b** (reference-aware input + random ≤ 2 px template shift in training, YOLO11n, 20 epochs, hsv aug off), one global conf threshold 0.25 | Best test mAP50 (0.984), 0% clean-board false alarms when aligned, most robust to misalignment; per-class thresholds (E09) did not transfer | E08 (less robust to shift); E03 + E09 thresholds |
| 2026-12-08 | PKU tiles stored as JPEG quality 80 (re-encoded from q90 after the first build) | The q90 build was 0.397 GB, over the 0.3 GB cap; q80 = 0.27 GB. Re-downloading would cost ~20 min | Fewer clean tiles (there were already too few); smaller tiles |
| 2026-12-08 | PKU test = boards 10, 11, 12; val = board 09; train = 01, 04–08 | Board-disjoint (no board in two splits); 10–12 is the held-out set commonly used in the literature | Random tile split (leaks the same board into test; E07 would measure that) |
| 2026-12-08 | PKU photos downscaled ×0.5 and tiled 640 (stride 512); a box is kept if ≥ 50% is inside the tile; tiles with only slivers are dropped | Median defect 79 px → ~40 px, close to DeepPCB's 38 px, so model input scales match; tiling keeps small defects visible at 640 px | Resize full photo to 640 (defects ~15 px, too small); full-res tiles (4× data, over the size cap) |
| 2026-12-08 | **Phase 5 will be E08 (reference-aware input)**, plus E09 (per-class thresholds) since it needs no training | Phase 3: 58% of clean boards get a false alarm, and 60% of false positives sit on copper that is identical in the template; only a model that sees the template can rule those out. `short` misses also look obvious next to the template (gallery). | E10 larger model: E03 is not capacity-limited (train mAP still rising, errors are ambiguity not capacity) |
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
| 2026-12-21 | `app/server.py` now runs the `.onnx` models via `src/onnx_detect.py` and Pillow (no PyTorch/OpenCV at runtime); "Load test sample" falls back to `app/samples/` (16 DeepPCB test pairs + 3 PKU boards, `src/export_demo_samples.py`); `api/` + `vercel.json` for Vercel | To put the demo online. Check vs the `.pt` models on CPU: 649/649 identical boxes on 100 DeepPCB test pairs, 20/20 on the 3 PKU boards. NMS IoU must be 0.5 (Ultralytics 8.4 predict default, not 0.7) to match |
| 2026-12-10 | Added `app/` (local web demo: `server.py` on Python's standard-library HTTP server + a single `index.html`) | User asked for a bare-minimum frontend to test the models; no new dependencies. Smoke test: random DeepPCB sample 9/9 and 6/6 defects, PKU board 11 5/5 |
| 2026-12-08 | `evaluate.py` and `analyze.py` validate with `rect=False`; all models re-scored (`19fc57f`) | Ultralytics' default rect validation pads square 640 px inputs to 672 px, which lowered mAP50-95 by 0.02–0.07 (mAP50 ≤ 0.004). Found because the ONNX export (which always validates without rect) scored 0.792 vs 0.721 for the same weights |
| 2026-12-08 | Phase 6 colour model is E05 as trained (no train+val retrain); ONNX export added `onnx`, `onnxruntime`, `onnxslim` to the lock file | See Decisions; the export needs them |
| 2026-12-08 | Added `src/prepare_pku.py`, `src/pku_analysis.py`, `src/thresholds.py`, `src/prepare_deeppcb_ref.py`; E08b (shifted templates) added to Phase 5 | Phase 4–5 tooling; E08b because E08 was fragile to a 3 px misalignment |
| 2026-12-08 | PKU clean tiles: wanted 1:1 with defect tiles, got 917/35/97 (all available) | Defects are spread over each photo, so few 640 px tiles are completely defect-free |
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

- 2026-12-08 (E-final): **Adding the 150 val images (2 more layouts) to training helps a little**: test mAP50 0.983 → 0.986, mAP50-95 0.772 → 0.792, `short` AP50 0.972. Misalignment behaviour unchanged (3 px: 0.949). Remaining errors are mostly class confusions (74 of 175 false boxes) and unlabelled real differences (55); only 39 of 3,140 defects missed.
- 2026-12-08 (evaluation): **`rect=True` validation (Ultralytics default) understated mAP50-95** by 0.02 (E03) to 0.07 (E-final) on our square 640 px images. Caught because the ONNX export scored higher than the same weights in PyTorch. mAP50 and all conclusions unchanged.
- 2026-12-08 (E05/E06): **Colour boards are learnable with a board-disjoint split**: E05 0.926 test mAP50 on 3 unseen boards (literature ≈ 0.84), 14 of 15 defects found on full boards with tiled inference (≈ 0.1 s per board). Weakest classes `short` (0.848) and `pin-hole` (0.886). → The colour pipeline (×0.5 downscale + 640 tiles) works.
- 2026-12-08 (E06 vs E05): **Starting from the DeepPCB model helps on colour test boards** although it was useless zero-shot (E04): test 0.940 vs 0.926, `short` 0.914 vs 0.848, and far fewer *confident* false alarms on clean tiles (1% vs 41% flagged at conf 0.5). The single val board ranked them the other way (0.966 vs 0.969): **one val board is too weak to choose between close models**, the same lesson as DeepPCB's small val set (E03a, E09). E06 also took longer (72 vs 47 min, partly because other jobs ran during it).
- 2026-12-08 (E05): **False alarms on clean colour tiles stay high** (46% flagged at conf 0.25) and, unlike DeepPCB, there is no golden template to compare against, so the E08 fix isn't available. On full boards most false boxes are `short`/`open` between closely spaced pads.
- 2026-12-08 (E08b): **Training with randomly shifted templates (≤ 2 px) fixes most of the misalignment fragility at no cost**: aligned 0.984 (E08 0.980), 1 px 0.982 (0.977), 3 px 0.950 (0.916); clean boards flagged at 3 px 27% (43%). → Final recipe.
- 2026-12-08 (E08): **Giving the model the golden template is the single biggest improvement**: test mAP50 0.951 → 0.980, `short` AP50 0.857 → 0.960, and **0 false alarms on all 500 clean boards** (E03: 58% of boards). False positives at conf 0.25 fall from 592 to 199, and "nothing there" ones from 358 to 26. Same model size, same speed (8.8 ms/img), +1.4 min training. Caveat: the clean test feeds the template against itself (perfect alignment); with a 3 px shift 43% of boards are flagged again → misalignment matters (E08b).
- 2026-12-08 (E08): Seen/unseen layouts 0.973 / 0.987, so still no layout gap; weakest groups 13000 (0.943) and 44000 (0.949). Remaining errors: mostly class confusions (open→mousebite 11, short→spur 7) and unlabelled real differences.
- 2026-12-08 (E09): **Per-class thresholds don't help.** On E03, critical recall 0.916 → 0.932 but clean boards flagged 58% → 60%. On E08 the thresholds picked on val (open 0.675) *lower* test critical recall to 0.916 vs 0.960 at a global 0.25. The 150-image val set is too small to tune six thresholds. → Keep one global threshold.
- 2026-12-08 (E04): **A DeepPCB-trained model is useless on colour photos**: PKU test mAP50 0.000 (class-agnostic 0.010), 93% of clean tiles flagged at conf 0.25, 0 of 15 defects found on 3 full boards. Binarized scans and green-soldermask photos share no low-level appearance → the colour domain needs its own training data (E05/E06).
- 2026-12-08 (Phase 4 data): PKU-Market-PCB (HF mirror `KeenForgeAI/PKU-Market-PCB-corrected`): 693 photos, 10 boards, 2,953 boxes; **upstream licence never stated** (research use only; no images are committed beyond a small sample figure). After ×0.5 + 640 tiling: train 2,431 defect + 917 clean tiles (4,392 boxes), val 321 + 35, test 792 + 97 (1,631 boxes); classes balanced (~16% each).
- 2026-12-08 (Phase 3, E03): **No seen/unseen layout gap on DeepPCB**: test mAP50 0.953 on the 132 seen-layout images and 0.953 on the 368 unseen-layout images (per group 0.90–1.00; weakest 90100 0.901 and 44000 0.908). Contradicts the feasibility hint (P 0.90 vs 0.84) → with a board-group split the model generalises across layouts of the *same style*; the real generalisation question is the domain shift to colour photos (Phase 4).
- 2026-12-08 (Phase 3, E03): **False alarms on clean boards are the main weakness.** On the 500 defect-free templates: **58% of boards get ≥ 1 false alarm at conf 0.25** (1.29 false boxes per board); 33% at conf 0.5 (0.52/board). Mostly `short` (212), `pin-hole` (146), `open` (121). On a real line, where > 99% of boards are good, this would stop the line on every other board. → Strongest motivation for the reference-aware model (E08).
- 2026-12-08 (Phase 3, E03): **What false positives are** (592 on test at conf 0.25): 60% on copper that is identical in the template (vias, pads, silkscreen digits, stubs: `results/E03/gallery_false_positives.jpg`), 17% on a real test/template difference with no label (probable label gaps or misalignment; e.g. a clear copper blob in 12100 with no label), 16% on a real defect but wrong class/duplicate, 6% right class but box IoU < 0.5. → The reported precision is slightly pessimistic (label gaps), but most false alarms are genuine "can't tell a via from a pin-hole without the template" mistakes.
- 2026-12-08 (Phase 3, E03): **Missed shorts** (75 of 478 missed at conf 0.25, the most of any class; gallery `results/E03/gallery_missed.jpg`) are mostly thin bridges between adjacent traces or between a trace and a pad; side by side with the template they are obvious. 5 shorts were called `spur` and 3 `pin-hole`; otherwise misses are just missed.
- 2026-12-08 (Phase 3): Polarity double-check: from the labels, changed pixels for removed-copper classes are white and for added-copper classes black **in all 11 groups** → copper is black everywhere; groups like 50600 only *look* inverted because they are large copper fills with white clearance channels.
- 2026-12-08 (Phase 3, E03): Speed: **8.7 ms per image end to end** (batch 1, MPS) ≈ 115 FPS.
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

### Phase 6: E-final, export, model card (2026-12-08)
- Recipe frozen in Decisions first (`6943177`). `python src/train.py --id E-final --data configs/final_deeppcb.yaml --epochs 20 --batch 8 --patience 0 --seed 0 hsv_h=0 hsv_s=0 hsv_v=0` (nohup): 21.1 min. Scored once on test with `runs/E-final/weights/last.pt`: 0.986 / 0.792, P 0.979, R 0.976; AP50 open 0.984 · short 0.972 · mousebite 0.986 · spur 0.986 · copper 0.989 · pin-hole 0.999. Seen 0.981 / unseen 0.992 (seen now includes the val groups, which are in training). Clean boards 0%; 1 px 0.984 (2.4% flagged); 3 px 0.949 (32.4% at 0.25, 15.6% at 0.5). Speed 11.5 ms batch 1 in this run (8.5–11.5 ms across runs; the Mac's thermal state varies).
- Export: `results/E-final/deeppcb_final.pt` (= E-final last.pt), `pku_final.pt` (= E05 best.pt), ONNX of both (10.7 MB each, opset default, simplify). ONNX check on CPU: test mAP50 0.986 / 0.792, same as PyTorch with rect off.
- `results/E-final/MODEL_CARD.md`, `summary.png` (DeepPCB mAP50 progression, clean-board false alarms, PKU mAP50).
- Commits: `19fc57f` rect fix + re-scores, `f958e39` E-final, then this log.

### Phase 4: E05, E06 (2026-12-08)
- **E05** `python src/train.py --id E05 --data configs/pku.yaml --epochs 20 --batch 8 --patience 0 --seed 0` (default colour aug). Stopped at epoch 7 twice (shell limit, session end), resumed with `--resume` under `nohup`. 47.2 min of training (Ultralytics' epoch clock), best epoch 20, val mAP50 0.969. Test (`evaluate.py`): 0.926 / 0.459, P 0.913, R 0.882. AP50 open 0.967 · short 0.848 · mousebite 0.962 · spur 0.939 · copper 0.953 · pin-hole 0.886. `pku_analysis.py`: clean tiles 0.60 false boxes/tile, 46.4% flagged at 0.25 (0.50, 41.2% at 0.5); full boards 4/5, 5/5, 5/5 found with 0, 0, 6 false boxes; `results/E05/board_*.jpg`.
- **E06** same with `--model runs/E03/weights/best.pt`: 72.2 min, best epoch 18, val 0.966. Test 0.940 / 0.460, P 0.913, R 0.921. AP50 open 0.975 · short 0.914 · mousebite 0.964 · spur 0.917 · copper 0.951 · pin-hole 0.921. Clean tiles 43.3% at 0.25, 1.0% at 0.5; full boards 4/5, 5/5, 5/5 with 2, 0, 3 false boxes.
- `src/predict.py` colour mode checked on board 11 at original resolution: 5/5 opens found.
- Commits: `878b36f` resume, `eca1a41` E05, `af0fcdc` E06.

### Phase 5: E08, E08b, E09 (2026-12-08)
- **E08** data `python src/prepare_deeppcb_ref.py` → `data/yolo/deeppcb_ref/` (PNG, 163 MB). Train `python src/train.py --id E08 --data configs/deeppcb_ref.yaml --epochs 20 --batch 8 --patience 0 --seed 0 hsv_h=0 hsv_s=0 hsv_v=0` (hue/sat/value aug off because the channels are not colours). 13.7 min (PKU download ran at the same time), best epoch 17, val mAP50 0.989. Test 0.980 / 0.729, P 0.968, R 0.963. Per class AP50: open 0.977 · short 0.960 · mousebite 0.978 · spur 0.978 · copper 0.989 · pin-hole 0.999.
- E08 analysis `python src/analyze.py --id E08 --weights runs/E08/weights/best.pt --variant ref`: clean 0.0 FA/board at 0.25 and 0.5; 1 px shift 0.977 (1.2% boards flagged); 3 px 0.916 (43.0% at 0.25, 16.4% at 0.5). FP kinds: wrong class 94, unlabelled change 65, nothing there 26, loose box 14. Speed 8.8 ms.
- **E08b** `python src/prepare_deeppcb_ref.py --max-shift 2` (one fixed random shift per train/val template, seed 0; 166 MB) → train as E08 on `configs/deeppcb_ref_shift2.yaml`: 13.6 min, best epoch 17. Test 0.984 / 0.736; short AP50 0.972. 1 px 0.982 (1.4% flagged); 3 px 0.950 (26.8% at 0.25, 11.2% at 0.5).
- **E09** `cd src && python thresholds.py --id E09_E03 --weights runs/E03/weights/best.pt` and `--id E09_E08 ... --variant ref`. Rule: open/short = highest val threshold with recall ≥ 0.95, others = best val F1. E03 thresholds: open 0.4, short 0.05, mousebite 0.675, spur 0.55, copper 0.375, pin-hole 0.425. E08: open 0.675, short 0.075, mousebite 0.6, spur 0.55, copper 0.125, pin-hole 0.325.
- Commits: `8e48933` E08 data, `d803c22` E09_E03, `f3850b8` E08, `22cc2a5` E09_E08, `bfadef9` E08b.

### Phase 4: PKU data and E04 (2026-12-08)
- `python src/prepare_pku.py`: streams each of 693 photos from the HF mirror (download → tile → delete; 5 retries, the first run died after 19 min on a CDN error), ≈ 20 min. 0.397 GB at JPEG q90 → re-encoded in place to q80: **0.27 GB**. 3 downscaled full test boards kept in `data/yolo/pku/full_test/` for whole-board demos. Sample labelled tiles: `results/E04_pku_data/sample_tiles.jpg` (boxes on the defects, class mapping correct).
- **E04** `python src/evaluate.py --id E04 --weights runs/E03/weights/best.pt --data configs/pku.yaml` (+ `--single-cls`), and `python src/pku_analysis.py --id E04 --weights runs/E03/weights/best.pt` (clean tiles: 5.4 false boxes/tile, 92.8% flagged at 0.25; 1.19 / 79.4% at 0.5). Note: the commit message of `1bee98f` says "79% at conf 0.25"; the 79% is at conf 0.5.
- Commits: `753dcf5` data, `e8840dc` E04, `1bee98f` pku_analysis.py.

### Phase 3: E03 analysis (2026-12-08)
- `python src/analyze.py --id E03 --weights runs/E03/weights/best.pt` (≈ 40 s). Output `results/E03/analysis.json`, `gallery_false_positives.jpg`, `gallery_missed.jpg`.
- Seen 132 imgs: mAP50 0.953 / mAP50-95 0.686 · unseen 368: 0.953 / 0.714. Per group mAP50: 00041 0.998, 12000 0.949, 12100 0.982, 12300 0.977, 13000 0.992, 20085 0.977, 44000 0.908, 50600 0.948, 77000 0.981, 90100 0.901, 92000 0.991.
- Clean templates (500): conf 0.25 → 1.29 false boxes/board, 58.2% boards flagged; conf 0.5 → 0.52, 33.2%.
- Errors at conf 0.25, IoU 0.5, class must match: missed short 75, spur 27, open 21, mousebite 18, pin-hole 8, copper 8. FP kinds: nothing there 358, unlabelled change 103, wrong class/duplicate 95, loose box 36.
- Speed: 8.7 ms/img batch 1 end to end (115 FPS).
- Commit `ac29b3e`.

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

- ~~Project name candidates: see the chat of 2026-12-04, pick one and record it under Decisions.~~ Chosen 2026-12-10: PinPoint.
- SAHI vs manual tiling for full-board inference.
- DsPCBSD+ (real factory defects) as a stretch test set.
