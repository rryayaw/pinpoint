# PinPoint: Final Findings

Summary of the project's results (2026-12-10). The detailed record (every decision, experiment and
command) is in [logs.md](logs.md); the final models are described in
[results/E-final/MODEL_CARD.md](results/E-final/MODEL_CARD.md).

![summary](results/E-final/summary.png)

## Key terms

- **DeepPCB:** the main dataset. A public set of 1,500 black-and-white (binarized) scans of real circuit boards
  (Tang et al., 2019). Each scan comes with a **template**, a scan of the same area of a defect-free board (the
  "golden board"), and **labels**: hand-drawn boxes marking each defect and its type (open, short, mousebite,
  spur, spurious copper, pin-hole).
- **PKU-Market-PCB:** the second dataset. 693 colour photos of 10 boards; used to test colour photos.
- **IoU (intersection over union):** how much a predicted box overlaps the true box. Shared area divided by
  combined area.
- **Precision:** of the boxes the model drew, how many were real defects? Low precision means false alarms.
- **Recall:** of the real defects, how many did the model find? Low recall means missed defects.
- **AP50 (Average Precision at 50% overlap):** one score per defect type. A prediction counts as correct if it
  overlaps the true box by at least 50% (IoU ≥ 0.5) and has the right class. AP averages precision over every
  recall level as the confidence cut-off moves from strict to loose. 1.0 is perfect, 0 means nothing found.
- **mAP50:** the mean of the six AP50s, one score for the whole model.
- **mAP50-95:** the stricter version. It averages over overlap requirements from 50% to 95%, so it also
  rewards drawing tight boxes. It is always lower than mAP50.

## Final results

| | Result |
|---|---|
| **DeepPCB final model** (500 test scans, 3,140 defects) | **mAP50 0.986**, mAP50-95 0.792, precision 0.979, recall 0.976 |
| Defect-free boards with a false alarm | **0%** (first trained model: 58%) |
| Template misaligned by 1 px / 3 px | mAP50 0.984 / 0.949 |
| **Colour model** (PKU, 3 boards never seen in training) | **mAP50 0.925**; 14 of 15 defects found on full boards |
| Speed | about 10 ms per image on a MacBook (Apple-silicon GPU) |

## Findings

1. **Comparing against the reference board mattered more than anything else.** Giving the model the defect-free
   template alongside the scan (packed into the image's three channels: scan, template, difference) improved every
   measure without changing the model:

   | | First trained model (E03) | Final model |
   |---|---|---|
   | DeepPCB test mAP50 | 0.951 | **0.986** |
   | `short` AP50 (weakest type) | 0.857 | **0.972** |
   | Defect-free boards wrongly flagged | 58% | **0%** |

   Model size and speed are unchanged.
2. **Alignment is the weak point.** With the template off by 3 px, mAP50 is still 0.949, but 32% of defect-free
   boards are flagged again. Training with randomly shifted templates (up to 2 px) halved that damage. In a real
   factory line the scan would first need to be lined up with the template.
3. **Colour photos are a different problem.** The DeepPCB model scores **0.000** on colour photos. Trained on
   colour, a model reaches **0.925** on boards it never saw, above the ~0.84 published for this split. Tiled over a
   whole board it finds 14 of 15 defects. Without a template, false alarms stay high: 46% of defect-free tiles get one.
4. **Starting from the DeepPCB model helped on colour** (E06: 0.939 vs 0.925), even though that model was useless
   on colour photos by itself.
5. **Small validation sets misled us three times:** early stopping cost 5 points (E03a); separate confidence
   cut-offs per defect type made recall worse (E09); the single validation board picked the weaker colour model
   (E05 over E06). The final model was chosen by rules fixed in advance, so these are reported rather than hidden.
6. **Some approaches didn't work at all.** General-purpose COCO weights with no training score 0.000 and label
   defects "traffic light". Plain template subtraction (OpenCV) finds 76% of defects at mAP50's overlap bar, but
   only 37% of its boxes are real; with a 3 px offset, precision falls to 6%.

## How the training went

- **All training ran on the MacBook's GPU (MPS)**, about 3 h 10 min across 7 runs: 12–21 min per DeepPCB run,
  47–72 min per colour run. The Windows PC wasn't needed. The first model reproduced the feasibility study's score
  (0.951 vs 0.959).
- **Problems along the way, all fixed and recorded in logs.md:**
  - Early stopping quit too soon (0.898), so every run used a fixed 20 epochs.
  - The PKU download failed after 19 minutes on a server error; retries were added.
  - The colour data came out at 0.40 GB, over the 0.3 GB cap; images were re-saved at lower JPEG quality (0.27 GB).
  - One colour training run was killed twice at epoch 7; resume support was added and long runs were detached so
    they survive a session ending.
  - **mAP50-95 had been understated.** Ultralytics' default validation padded the 640 px images to 672 px, which
    lowered mAP50-95 by 0.02–0.07 (the final model's 0.792 had shown as 0.721). Caught because the exported ONNX
    model scored higher than the original. Every model was re-scored; mAP50 and the conclusions did not change.

## Experiments at a glance

| ID | What | Test mAP50 |
|---|---|---|
| E01 | COCO weights, no training (DeepPCB) | 0.000 |
| E02 | OpenCV template subtraction (DeepPCB) | n/a (precision 0.37, recall 0.76) |
| E03 | YOLO11n trained on DeepPCB scans | 0.951 |
| E04 | E03 on colour photos, no colour training | 0.000 |
| E05 | COCO → colour photos (final colour model) | 0.925 |
| E06 | DeepPCB model → colour photos | 0.939 |
| E08 | Scan + template input | 0.981 |
| E08b | E08 + random template shifts | 0.983 |
| E09 | Per-class confidence cut-offs | no gain |
| **E-final** | E08b recipe on train + val | **0.986** |

## Limits

- University project; not validated for production inspection.
- The DeepPCB model needs an aligned golden template. Its 0% false-alarm figure uses the template against itself
  (perfect alignment).
- Colour results come from 10 boards under one lighting setup; other boards, cameras and soldermask colours are untested.
- Validation sets were small (150 scans; one colour board), so model selection is noisy.
