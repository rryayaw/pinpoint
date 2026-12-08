# E03a: YOLO11n on DeepPCB, early-stopped (superseded by E03)

First attempt at E03 (2026-12-08), with `patience=5` as written in PLAN.md.
Early stopping watches val mAP50-95, which swings wildly on our small val set
(150 images, 2 board layouts: 0.62 → 0.34 → 0.59 → 0.41 between epochs).
Training stopped at epoch 11/20 (best epoch 6), before the learning-rate decay and
the final no-mosaic epochs.

Test: mAP50 0.898, mAP50-95 0.610, P 0.868, R 0.838 (short: AP50 0.72).
Kept as a record; E03 was re-run with `patience=0` (all 20 epochs).
