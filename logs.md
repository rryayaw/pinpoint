# Project Log: PCB Defect Detector

How to use this file:
- **Current direction** is always kept up to date (overwrite it).
- Everything below it is **append-only**: add new entries at the top of each section, never delete; strike through (`~~like this~~`) if something turns out wrong.
- Every entry has a date. Experiments use the IDs from [PLAN.md](PLAN.md) (`E01`, `E02`, …).

---

## Current direction

- **Phase:** 0 (Setup), not started.
- **Working on:** nothing yet; waiting to begin setup.
- **Next action:** create `env.sh`, the venv and the local caches; run the MPS smoke test.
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
| 2026-12-04 | Follow PLAN.md: DeepPCB baseline → analysis → PKU colour (board-disjoint) → one improvement → final run | Lowest-risk route to a complete report; each phase stands on its own | Jump straight to colour data (riskier, no verified pipeline) |
| 2026-12-04 | Mac project at `/Users/ray/Code/ComputerVisionProject` (no spaces in path) | Separate from the Windows `Computer Vision Project` repo (SmartBoard-OCR); spaces break some tooling | Reuse the Windows project |
| 2026-11 | PCB defect detector chosen over plant disease and mushroom ID | Best score (0.96 mAP50), well-defined task, real industry use (AOI) | Plant disease (lab→field gap), mushroom ID (open set, safety) |

---

## Changes to the plan

| Date | What changed | Why |
|---|---|---|
| 2026-12-04 | PLAN.md created | Initial plan |

---

## Findings

Write each finding as: *what was observed → evidence (experiment ID / figure) → what it means.*

- 2026-11 (feasibility, Windows): COCO-only YOLO gets 0 mAP → fine-tuning is required. Template difference has high recall (0.95) but low precision (0.40) and collapses with a 3 px misalignment (P 0.06) → too fragile on its own.
- 2026-11 (feasibility): weakest class is `short` (recall 0.78); on unseen layouts real vias get flagged as `pin-hole` → motivates the reference-aware input (E08).

---

## Experiment notes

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
