# E01: YOLO11n COCO weights, no PCB training (2026-12-08)

`python src/evaluate.py --id E01_coco_zeroshot --weights yolo11n.pt --single-cls`

Scored class-agnostically (any box on any defect counts), because the 80 COCO classes
can never match the 6 PCB classes; the 6-class score is 0 by construction.

- Test (500 images): mAP50 0.0002, mAP50-95 0.0000, P 0.005, R 0.038.
- At conf >= 0.25 it still outputs 1,030 boxes on 380/500 images, labelled
  traffic light 605, bird 197, clock 89, person 50, kite 24: it is pattern-matching
  pads and holes to everyday objects, not finding defects.

Conclusion: fine-tuning is required (compare E03: 0.951).
