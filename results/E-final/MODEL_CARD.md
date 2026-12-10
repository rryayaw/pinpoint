# Model card: PinPoint PCB defect detector (final models)

Two YOLO11n detectors (2.6 M parameters, 5.5 MB) for six bare-PCB defect types:
`open`, `short`, `mousebite`, `spur`, `copper` (spurious copper), `pin-hole`.

| Model | File | Input | Use it for |
|---|---|---|---|
| **deeppcb_final** | `deeppcb_final.pt` / `.onnx` | 640×640, 3 channels packed as B = test scan, G = golden template, R = \|test − template\| | binarized AOI scans where a defect-free reference image of the same area is available |
| **pku_final** (= E05) | `pku_final.pt` / `.onnx` | 640×640 colour tiles of a photo downscaled so defects are ≈ 40 px (×0.5 for PKU photos) | colour photos of green-soldermask boards, no reference needed |

The weight files are not in git (`*.pt`, `*.onnx` are ignored). Rebuild them with the
commands under *Reproduce*, or copy them from `runs/E-final/weights/last.pt` and `runs/E05/weights/best.pt`.

Demo: `python src/predict.py --weights results/E-final/deeppcb_final.pt --image scan.jpg --template golden.jpg`
or `python src/predict.py --weights results/E-final/pku_final.pt --image board.jpg` (tiled; see the script header).

![summary](summary.png)

## deeppcb_final

**Training:** YOLO11n from COCO weights, trained on DeepPCB train + val (1,000 image pairs, 7 board groups).
Templates shifted at random by up to 2 px so the model tolerates small misalignment. HSV augmentation
off, 640 px, batch 8, 20 epochs, seed 0, last epoch kept. 21.1 min on an Apple-silicon Mac (MPS).

**Test:** official DeepPCB test, 500 pairs, 3,140 defects, scored once. 368 images come from board layouts never seen in training.

| | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| All | **0.986** | **0.792** | 0.979 | 0.976 |
| Seen layouts (132) | 0.981 | 0.783 | | |
| Unseen layouts (368) | 0.992 | 0.799 | | |

Per class AP50: open 0.984 · short 0.972 · mousebite 0.986 · spur 0.986 · copper 0.989 · pin-hole 0.999.

| Robustness (conf 0.25) | mAP50 | Clean boards with ≥ 1 false alarm |
|---|---|---|
| Template aligned | 0.986 | **0 %** of 500 |
| Template off by 1 px | 0.984 | 2.4 % |
| Template off by 3 px | 0.949 | 32.4 % (15.6 % at conf 0.5) |

Compared with the grayscale-only baseline (E03): mAP50 0.951 → 0.986, `short` AP50 0.857 → 0.972, and
clean boards flagged 58 % → 0 %.

Speed: 9–11.5 ms per image end to end at batch 1 on MPS (the figure varied between runs), about 1 ms of it model inference when batched.

**Remaining errors** (test, conf 0.25, IoU 0.5, class must match): 39 of 3,140 defects missed (14 of them shorts).
175 false boxes: 74 right place but wrong class, 55 on a real test/template difference with no label,
25 loose boxes, 21 with nothing there. Galleries: `gallery_missed.jpg`, `gallery_false_positives.jpg`.

## pku_final (E05)

**Training:** YOLO11n from COCO weights on PKU-Market-PCB tiles from boards 01 and 04–08: 2,431 defect tiles + 917
clean tiles, photos downscaled ×0.5 and cut into 640 px tiles with stride 512. 20 epochs, default augmentation,
47 min. Picked over E06 (started from the DeepPCB model) because it scored higher on the validation board 09
(0.969 vs 0.966). This rule was fixed before either model was tested.

**Test:** boards 10–12, never seen in training: 792 defect tiles + 97 clean tiles.

| mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|
| **0.925** | 0.468 | 0.927 | 0.887 |

Per class AP50: open 0.968 · short 0.834 · mousebite 0.963 · spur 0.943 · copper 0.952 · pin-hole 0.892.
Whole boards (tiled inference, ≈ 0.1 s per board): 14 of 15 defects found on three test boards.
Clean tiles with a false alarm: 46 % at conf 0.25, 41 % at conf 0.5.

E06 (DeepPCB → PKU) scored higher on test (0.939, and only 1 % of clean tiles flagged at conf 0.5). If
choosing again with a larger validation set, it is the better candidate.

## Limits and intended use

- University project; not validated for production inspection.
- deeppcb_final **needs an aligned golden template**. A 3 px misalignment brings false alarms back on a third of
  clean boards, so register the scan to the template first.
- The 0 % clean-board figure uses the template as its own test image, which is perfect alignment. Real
  re-scans of a good board will differ slightly.
- Trained only on DeepPCB-style binarized scans and on PKU photos of 10 boards under one lighting setup. Other
  soldermask colours, cameras or resolutions are untested. The DeepPCB model does not work on colour photos at
  all (E04: mAP50 0.000), and the colour model has no reference input.
- The validation sets are small (150 images; one board), so model selection and thresholds are noisy (E03a, E09, E05 vs E06).
- `pin-hole` in PKU is a *missing drilled hole*, mapped onto DeepPCB's pin-hole class (a hole in copper).

## Data and licences

- DeepPCB: Tang et al. 2019, https://github.com/tangsanli5201/DeepPCB, MIT licence.
- PKU-Market-PCB via the Hugging Face mirror `KeenForgeAI/PKU-Market-PCB-corrected`. The upstream licence is not
  stated, so treat it as research use only. No PKU images are committed beyond small result figures.
- Ultralytics YOLO11, AGPL-3.0. Models derived from it carry the same licence.

## Reproduce

```bash
source env.sh
bash src/download_deeppcb.sh && python src/prepare_deeppcb.py
python src/prepare_deeppcb_ref.py --max-shift 2
python src/train.py --id E-final --data configs/final_deeppcb.yaml --epochs 20 --batch 8 --patience 0 --seed 0 hsv_h=0 hsv_s=0 hsv_v=0
python src/evaluate.py --id E-final --weights runs/E-final/weights/last.pt --data configs/deeppcb_ref.yaml
python src/analyze.py  --id E-final --weights runs/E-final/weights/last.pt --variant ref
python src/prepare_pku.py
python src/train.py --id E05 --data configs/pku.yaml --epochs 20 --batch 8 --patience 0 --seed 0
python src/evaluate.py --id E05 --weights runs/E05/weights/best.pt --data configs/pku.yaml
python src/pku_analysis.py --id E05 --weights runs/E05/weights/best.pt
```
