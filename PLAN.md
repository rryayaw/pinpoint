# PinPoint (PCB Defect Detector): Project Plan

Source context: [PCB_PROJECT_CONTEXT.md](PCB_PROJECT_CONTEXT.md). Running record: [logs.md](logs.md).
This plan is the intended route. When reality differs, change this file and record the reason in `logs.md`.

**Goal:** a YOLO-based detector for 6 bare-PCB defect classes (`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`). Rebuild and confirm the binarized DeepPCB baseline on this Mac, then measure how well it carries over to colour boards (PKU-Market-PCB, board-disjoint split). Finish with one final trained model and an honest evaluation for the report.

**Ground rules (from the handoff):** minimal training, each dataset ≤ 0.3 GB, everything (venv, caches, data, runs) inside this folder, no Kaggle, Apple Silicon `device="mps"` (fall back to the Windows RTX 3060 for long runs).

---

## Folder layout (target)

```
ComputerVisionProject/
├── PLAN.md                  this file
├── logs.md                  running log: direction, changes, findings
├── PCB_PROJECT_CONTEXT.md   handoff from the feasibility study
├── env.sh                   sets local cache vars; `source env.sh` before any work
├── requirements.txt
├── .venv/  .cache/          (gitignored)
├── data/                    (gitignored) raw/ + yolo/ datasets
├── src/
│   ├── prepare_deeppcb.py   DeepPCB → YOLO, board-group split
│   ├── prepare_pku.py       PKU subset → tiles, board-disjoint split
│   ├── baseline_opencv.py   template-difference baseline
│   ├── train.py             thin wrapper over Ultralytics (config via CLI/YAML)
│   ├── evaluate.py          mAP, per-class, seen/unseen, clean-tile false alarms
│   └── predict.py           visualise predictions on an image or folder
├── configs/                 dataset YAMLs + training run configs
└── results/                 one subfolder per experiment (metrics.json, plots, notes)
```

Each experiment gets an ID (`E01`, `E02`, …). Its folder name, its log entry and its row in the results table all use that ID.

---

## Phase 0: Setup (≈ 30 min)

1. `git init`; `.gitignore` covering `.venv/ .cache/ data/ runs/ *.pt` (keep `results/` small and committed).
2. `env.sh` exports `HF_HOME`, `TORCH_HOME`, `YOLO_CONFIG_DIR`, `PIP_CACHE_DIR`, `TMPDIR`, `MPLCONFIGDIR` → `./.cache/...`.
3. `python3 -m venv .venv` and install `torch torchvision ultralytics opencv-python matplotlib pandas huggingface_hub`. Pin the installed versions in `requirements.txt`.
4. Smoke test: `torch.backends.mps.is_available()` is `True`, and `yolo11n.pt` runs on one sample image with `device="mps"`.

**Done when:** the smoke test passes and `du -sh .cache .venv` is logged.

> ✅ 2026-12-05 (venv rebuilt on a project-local Python on 2026-12-08), see logs.md.

## Phase 1: DeepPCB data (≈ 30 min)

1. Clone/download DeepPCB from GitHub into `data/raw/deeppcb/` (≈ 120 MB).
2. `prepare_deeppcb.py`: convert `x1,y1,x2,y2,type` → YOLO (`type-1` = class id; normalise by 640). Write:
   - train/val: official `trainval.txt` split 85/15 **by board group** (target ≈ 848 / 152).
   - test: official `test.txt` (500 images, 3,140 boxes), never used for tuning.
   - keep template paths alongside, for Phases 2 and 5.
3. Sanity checks: box counts per class and per split; draw 10 random images with boxes into `results/E00_data_check/`.

**Done when:** the counts match the handoff (10,013 boxes in total, 3,140 in test) or the differences are explained in `logs.md`.

> ✅ 2026-12-08: counts match exactly. Split is 850/150 (val = groups 50600, 77000), see logs.md.

## Phase 2: Baselines on DeepPCB (≈ 1–1.5 h, mostly waiting)

| ID | What | Why |
|---|---|---|
| E01 | YOLO11n COCO weights, no training | shows that fine-tuning is needed (expected ≈ 0 mAP) |
| E02 | OpenCV template difference (`absdiff` → threshold → morphology → contours → boxes), aligned and with a 3 px shift | classical, training-free reference; shows sensitivity to alignment |
| E03 | **YOLO11n fine-tuned, MPS**: imgsz 640, batch 8, epochs 20, ~~patience 5~~ patience 0 (no early stop), seed 0 | **core baseline**: reproduce ≈ 0.96 mAP50 on this Mac |

- Log the wall-clock time for E03. A rough guess is 30–60 min on a MacBook Air, against 9 min on the RTX 3060.
- If MPS crashes or gives NaN losses: retry with `amp=False` / `workers=0`, then fall back to the Windows PC. Log which one worked.

**Done when:** E03 test mAP50 is within ±0.02 of 0.9585 (or the gap is explained).

> ✅ 2026-12-08: E03 test mAP50 0.951 in 12.3 min on MPS. E03 ran with `patience=0` (early stopping off); the `patience=5` run (E03a) stopped at epoch 11 and scored 0.898. See logs.md.

## Phase 3: Baseline analysis (≈ 1 h, no training)

On the E03 model, `evaluate.py` produces:
1. Per-class P/R/AP50 plus a confusion matrix. Focus on `short` (recall was 0.78).
2. Seen vs unseen board layouts (test boards whose group appears or doesn't appear in train).
3. **Clean-board false alarms:** run the model on the 500 *template* images, which are defect-free. Report false positives per image and the % of images with ≥ 1 false alarm, at conf 0.25 / 0.5. This is the number that matters on a real production line.
4. Speed (ms/image on MPS) and a gallery of the 10 worst false positives and false negatives.

**Done when:** the findings are written into `logs.md` and they settle which Phase 5 extension to run first.

> ✅ 2026-12-08: no seen/unseen gap (0.953 both); 58% of clean boards get a false alarm at conf 0.25 → Phase 5 = E08 reference-aware (+ E09 thresholds). See logs.md.

## Phase 4: Colour domain, PKU-Market-PCB (≈ 2–3 h)

1. Download from the HF mirror `KeenForgeAI/PKU-Market-PCB-corrected` (inspect the file list first; full set ≈ 1.9 GB, so fetch only what's needed).
2. `prepare_pku.py`:
   - **Board-disjoint split** over the 10 boards, e.g. 7 train / 1 val / 2 test (record which boards go where).
   - Tile the full images into 640×640 tiles with ~20% overlap, keep boxes clipped to ≥ 50% visible, keep all defect tiles + a sample of clean tiles (≈ 1:1).
   - JPEG q≈90, and check total size ≤ 0.3 GB (reduce clean tiles or overlap if over).
3. Experiments:

| ID | What | Question it answers |
|---|---|---|
| E04 | E03 model (DeepPCB-trained) on PKU test tiles, zero-shot | does binarized training transfer to colour at all? |
| E05 | YOLO11n COCO → PKU train, ≈ 20–30 epochs | colour baseline on a board-disjoint split (literature: ≈ 0.84 mAP50) |
| E06 | E03 weights → PKU train (fine-tune from DeepPCB) | does DeepPCB pre-training help? |
| E07 *(optional)* | E05 with a random split | measures the "random split inflation" (≈ 12 points claimed) |

4. Full-board check: run the best model on 2–3 full test boards with tiled inference (manual tiling or SAHI) and save the visualisations.

**Done when:** a results table with DeepPCB and PKU mAP50 side by side is in `logs.md`.

> ✅ 2026-12-08: data built (board-disjoint, 0.27 GB at JPEG q80). E04 zero-shot 0.000 → E05 (COCO → PKU) 0.926 → E06 (DeepPCB → PKU) 0.940 test mAP50. Full boards: 14/15 defects found. E07 skipped. See logs.md.

## Phase 5: One targeted improvement (≈ 2 h)

Pick **one** (two if time allows), guided by the Phase 3 findings:

- **E08 Reference-aware input (recommended):** pack `[test, template, |test − template|]` into the 3 RGB channels of each DeepPCB image. No architecture change is needed because the images are single-channel binary. Retrain like E03. Expected: fewer via/pin-hole false alarms, better `short` recall, and fewer clean-board false alarms.
- **E09 Severity-aware thresholds:** per-class confidence thresholds chosen on val (a low threshold for `open`/`short`, a higher one for cosmetic classes). Report recall on critical classes against false alarms per clean board. No retraining.
- **E10 Slightly larger model:** YOLO11s only if E03 is clearly capacity-limited (it probably isn't).

> ✅ 2026-12-08: E08 test mAP50 0.980 with 0% clean-board false alarms (E03: 0.951, 58%). Added E08b (templates randomly shifted ≤ 2 px in training): 0.984, and 0.950 under a 3 px misalignment (E08 0.916). E09 thresholds did not transfer from the small val set. E10 skipped (not capacity-limited). See logs.md.

## Phase 6: Final training and evaluation (≈ 1–2 h)

1. Freeze the recipe: best data setup + best input variant + chosen epochs. Write it down in `logs.md` *before* the final run.
2. **E-final:** train once on train+val (or train, with val only for early stopping), seed 0. Use Windows/RTX for this if MPS is too slow.
3. Evaluate on the held-out test sets exactly once: DeepPCB test, PKU board-disjoint test, clean-template false alarms, speed.
4. Export `best.pt` (+ optional ONNX), a `predict.py` demo, and a small figure set for the report (PR curves, confusion matrix, example detections, the domain-gap table).

**Done when:** `results/E-final/` holds the metrics, figures and model card, and `logs.md` has its closing summary.

> ✅ 2026-12-08: E-final (E08b recipe on train+val) test mAP50 0.986 / mAP50-95 0.792, 0% clean-board false alarms; colour model = E05 (0.925 on unseen PKU boards). Ran on the Mac (21 min). `results/E-final/MODEL_CARD.md`. See logs.md closing summary.

---

## Report skeleton (filled from logs.md)

1. Problem and motivation (AOI) · 2. Datasets and splits · 3. Methods (classical, YOLO, reference-aware) · 4. Results (DeepPCB, PKU, clean-board false alarms) · 5. Error analysis · 6. Limitations (lab scans, synthetic defects, defect density) · 7. Conclusion and future work.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| MPS training too slow or unstable | fewer epochs/smaller batch → CPU for eval only → train on Windows RTX 3060 |
| PKU mirror format differs or labels are wrong | inspect first; fall back to the original release (Zenodo/GitHub mirror), or switch to DsPCBSD+ (Figshare) |
| Dataset over 0.3 GB | fewer clean tiles, lower JPEG quality, drop overlap |
| Out of time | Phases 0–3 + E05 already make a complete report; Phases 5–6 are upside |
