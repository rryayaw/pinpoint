# PinPoint (PCB Defect Detector): Project Overview

## What the project is
This project builds a computer-vision system that finds manufacturing defects on bare printed circuit boards (PCBs), the boards before any components are mounted. Factories already do this with automated optical inspection (AOI) machines. The goal is to see how far a small, lightly trained deep-learning detector can go on the same task, and to be honest about where it breaks down.

The detector finds and labels six defect types:
- **Open:** a copper trace is broken, so the circuit is interrupted.
- **Short:** copper joins two traces that should be separate.
- **Mousebite:** small bites missing from the edge of a trace.
- **Spur:** a thin unwanted spike of copper sticking out of a trace.
- **Spurious copper:** a leftover blob of copper where none should be.
- **Pin-hole:** a tiny hole in the copper.

Open and short defects are the most serious, because they stop the board from working. The others are mostly cosmetic or reliability risks.

## Why this project
A feasibility study compared three ideas: plant-disease detection, mushroom identification and PCB defect detection. The PCB detector was chosen because:
- It scored best (0.96 mAP50 on the held-out test set after about 9 minutes of GPU training).
- The task is well defined, with clear classes and box-level labels.
- It has a real industrial use (AOI).

## Data
1. **DeepPCB** (main dataset): 1,500 pairs of images, each a defective test image and a matching defect-free "template" (golden) image of the same board. The images are 640×640 **binarized** scans (pure black and white: copper traces are black, the bare board is white). They contain 10,013 labelled defects.
2. **PKU-Market-PCB** (colour test): 693 high-resolution colour photos of 10 real boards with the same six defect types. It is used to check whether the method works on realistic colour images and not only on clean lab scans.

The training and validation sets are split **by board group**, so validation always uses board layouts the model has never trained on. The official DeepPCB test set is kept aside untouched; 368 of its 500 images come from layouts not seen in training, which lets us compare seen vs unseen layouts. Many published papers split at random instead, which puts near-identical images from the same board into both training and testing and inflates scores by roughly 12 points.

## Method
- **Model:** YOLO11n (Ultralytics), a small, fast object detector. It starts from general-purpose pretrained weights (COCO) and is fine-tuned on the PCB images.
- **Baselines for comparison:**
  - the same model without fine-tuning, which shows that fine-tuning is necessary;
  - a classical OpenCV method that subtracts the template image from the test image and boxes the differences (no training).
- **Planned improvement:** a "reference-aware" model that is given the test image, the golden template and their difference together, so it can tell real design features (such as drilled vias) apart from defects.

## Evaluation
- **mAP50 / mAP50-95:** the standard object-detection accuracy scores.
- **Precision and recall per defect type**, with extra attention on missed opens and shorts.
- **False alarms on clean boards:** on a real production line almost every board is defect-free, so how often the system raises a false alarm matters more than its score on defect-heavy images.
- **Speed:** time per image.
- **Domain gap:** the score on binarized DeepPCB scans compared with the score on colour PKU photos.

## Results so far (feasibility study)
| Method | mAP50 | Precision | Recall |
|---|---|---|---|
| YOLO11n, no fine-tuning | 0.00 | 0.00 | 0.00 |
| Template difference (OpenCV, aligned) | n/a | 0.40 | 0.95 |
| Template difference (3-pixel misalignment) | n/a | 0.06 | 0.54 |
| **YOLO11n fine-tuned** | **0.96** | **0.93** | **0.92** |

Key observations:
- Fine-tuning is essential. The off-the-shelf model detects nothing.
- The classical method finds most defects but raises many false alarms, and it falls apart if the images are misaligned by even 3 pixels.
- The weakest class is **short** (recall 0.78).
- On unseen board layouts, the model sometimes mistakes real drilled vias for pin-holes. This motivates the reference-aware improvement.

## Plan
1. **Setup:** environment and tools on a MacBook (Apple Silicon GPU).
2. **Rebuild the DeepPCB baseline** and confirm the 0.96 mAP50 result.
3. **Analyse errors:** per-class results, seen vs unseen boards, false alarms on clean boards, speed.
4. **Colour boards:** test and retrain on PKU-Market-PCB with a board-wise split.
5. **One targeted improvement:** most likely the reference-aware input.
6. **Final training and a single evaluation on the held-out test set**, with figures for the report.

## Limitations
- DeepPCB images are clean, binarized lab scans. Real factory images are in colour and have glare, silkscreen text, oxidation and components.
- The defects in both datasets are synthetic (added on purpose), and each image contains several. On real lines almost every image is defect-free.
- Defects are tiny (about 0.7 mm), so full-size board images have to be cut into tiles before detection.
