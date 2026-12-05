# Computer Vision Project: PCB Defect Detector (context handoff)

## Decision
University computer-vision project. Three ideas were feasibility-tested (mushroom identifier, plant disease detection, PCB defect detector). **The PCB defect detector was chosen.** It scored best, the task is well defined, and the industry (automated optical inspection, AOI) already relies on this kind of detection.

Shareable results page from the comparison: https://claude.ai/artifact/NxaLpx5Cf7ypaUwELrVeDQ

## Comparison summary (why PCB won)
| Idea | Best result | Training need | Main caveat |
|---|---|---|---|
| **PCB defects (chosen)** | **0.96 mAP50**, 6 defect classes | Light (9 min GPU) | Clean binarized lab scans, not colour factory photos |
| Plant disease (leaves) | 95.7% lab, 23–33% field | Light (4 min GPU) | Large lab-to-field domain gap |
| Mushroom ID | 59.9% top-1, 95% top-5 (9 genera) | Light (CPU linear probe) | Open-set errors; safety (edibility) |

## What the prototype did (on the Windows machine)
- Code lives on the Windows PC at `C:\Ray\Computer vision test\pcb_defect_detector\` (`prepare_data.py`, `train.py`, `evaluate.py`, `predict.py`, `results/`). **It is not on this Mac**, so rebuild here from this description.
- **Dataset:** DeepPCB (https://github.com/tangsanli5201/DeepPCB). 1,500 aligned template/test pairs, 640×640 **binarized** crops, 10,013 boxes, 6 classes: `open`, `short`, `mousebite`, `spur`, `copper` (spurious copper), `pin-hole`. About 120 MB after extraction.
  - Labels are `x1,y1,x2,y2,type` per line, with types 1..6 = open, short, mousebite, spur, copper, pin-hole. Converted to YOLO format.
  - Splits: official `trainval.txt` (1,000 images) split 85/15 by board group into 848 train / 152 val. Official `test.txt` (500 images, 3,140 boxes) held out.
- **Model:** Ultralytics `yolo11n.pt` (COCO-pretrained), fine-tuned for 21 epochs at imgsz 640, batch 16, with AMP. Took 550.8 s on an RTX 3060 Laptop GPU (6 GB).

### Results (500 held-out test images)
| Method | Training | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLO11n, COCO weights only (zero-shot) | none | 0.00 | 0.00 | 0.00 | 0.00 |
| OpenCV template difference, aligned | none | n/a | n/a | 0.40 | 0.95 |
| OpenCV template difference, 3 px shift | none | n/a | n/a | 0.06 | 0.54 |
| **YOLO11n fine-tuned** | 9.2 min GPU | **0.9585** | **0.7295** | **0.931** | **0.918** |

Per class (mAP50): open 0.965, short 0.890, mousebite 0.977, spur 0.957, copper 0.981, pin-hole 0.981. The weakest class is **short** (recall 0.78).

Seen vs unseen board layouts: precision 0.90 vs 0.84 (F1 0.915 vs 0.890). On unseen layouts the model flags real drilled vias as `pin-hole`, because without a reference image it can't tell them apart.

Speed: about 16 ms per image (63 FPS) on the GPU.

## Known caveats (for the report)
1. DeepPCB is binarized lab scans. Real AOI deals with colour boards, solder-mask glare, silkscreen, oxidation and components.
2. Defects are tiny (median box about 34 px, roughly 0.7 mm). Full-board images need tiled inference (for example SAHI).
3. DeepPCB packs 3–12 synthetic defects into every crop. On real lines more than 99% of tiles are clean, so the false-alarm rate on clean boards matters most.
4. A golden template or Gerber CAD file is usually available in manufacturing. A reference-aware model (input = test + template + |diff|) should fix the via/pin-hole and short ambiguity.

## Colour data: prior work and datasets
| Dataset | What | Reported results / notes |
|---|---|---|
| **PKU-Market-PCB** (HRIPCB) | 693 high-res colour bare-board photos, 10 boards, same 6 classes, synthetic defects. About 1.9 GB original; HF mirror: https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected | Papers report about 0.88–0.97 mAP50 with YOLO variants on random splits. A board-disjoint split gives about 0.84 mAP50 (https://huggingface.co/steven0226/pcb-defect-detection). Random splits inflate scores by about 12 points. |
| **DsPCBSD+** (Scientific Data, 2024, DOI 10.1038/s41597-024-03656-8) | 10,259 images, 20,276 boxes, 9 classes, real factory defects (FastPrint), YOLO/COCO labels on Figshare | Good for a "real defects" story. Images are cropped 2D; check colour mode. |
| **VisA PCB1–PCB4** (Amazon, https://github.com/amazon-science/spot-diff) | Colour assembled-board photos for anomaly detection (train on good boards only) | Image AUROC about 0.94–0.99 full-shot, about 0.80–0.95 with 1–2 shots |
| FICS-PCB, PCB-Bank, combined HF bare-board set | Larger or populated-board alternatives | Multi-GB |

## Constraints the user set
- Keep it bare-bones and minimal-training. It is a feasibility-first uni project.
- Cap each dataset at about 0.3 GB (subsample or resize larger ones, such as PKU-Market-PCB).
- Keep all downloads, caches and venvs inside the project folder so it can be deleted in one go (for example set `HF_HOME`, `TORCH_HOME`, `YOLO_CONFIG_DIR`, `PIP_CACHE_DIR` and `TMPDIR` to a `.cache/` inside the project).
- No Kaggle (no API token). Use Hugging Face, GitHub, Zenodo or Figshare.

## This Mac
MacBook Air (Apple Silicon): no CUDA, so use `device="mps"` in Ultralytics/PyTorch, with smaller batches and fewer epochs. Expect training to be several times slower than on the RTX 3060. The heavy training runs can stay on the Windows PC if needed.

## Suggested next steps
1. Set up a project folder and venv on this Mac (`torch`, `ultralytics`, `opencv-python`, `matplotlib`, `pandas`, `huggingface_hub`), with caches kept local to the project.
2. Reproduce the DeepPCB baseline (small and fast) to confirm the pipeline works on MPS.
3. Move to colour: a capped PKU-Market-PCB subset (resized or tiled, ≤0.3 GB) with a **board-disjoint split**. Report mAP50 next to the DeepPCB number.
4. Optional extensions: a reference-aware input (test + template + diff), SAHI tiling on full boards, the false-alarm rate on clean tiles, and per-severity confidence thresholds (missing an `open` or `short` is worse than an extra `mousebite` flag).
