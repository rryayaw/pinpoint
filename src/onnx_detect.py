"""Torch-free inference for the exported YOLO11n models (onnxruntime + NumPy + Pillow).

The web app (app/server.py) uses this locally and on Vercel, where PyTorch is too large to deploy.
It reproduces Ultralytics predict for these models: letterbox to 640 x 640, keep boxes with
confidence > conf, class-aware NMS at IoU 0.5 (the Ultralytics 8.4 predict default), map boxes
back to the input image. predict_board() is the ONNX twin of pku_analysis.predict_board.
Checked against the .pt models: identical boxes on 100 DeepPCB test pairs and the 3 PKU test boards.
"""
import numpy as np
import onnxruntime as ort
from PIL import Image

from tiling import TILE, starts

IMGSZ = 640


class Detector:
    """One exported model: input 1 x 3 x 640 x 640 (RGB, 0..1), output 1 x (4 + classes) x 8400."""

    def __init__(self, path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def predict(self, img, conf, iou=0.5, max_det=300):
        """img: H x W x 3 uint8 in RGB order. Returns (boxes N x 4 xyxy in img pixels, scores, classes)."""
        x, gain, (left, top) = letterbox(img)
        p = self.session.run(None, {self.input: x})[0][0].T  # 8400 x (4 + classes)
        scores, cls = p[:, 4:].max(1), p[:, 4:].argmax(1)
        keep = scores > conf
        boxes, scores, cls = xywh2xyxy(p[keep, :4]), scores[keep], cls[keep]
        keep = nms(boxes, scores, cls, iou)[:max_det]
        h, w = img.shape[:2]
        boxes = ((boxes[keep] - [left, top, left, top]) / gain).clip(0, [w, h, w, h])
        return boxes, scores[keep], cls[keep]


def letterbox(img):
    """Resize to fit 640 x 640 keeping the aspect ratio, pad with grey 114 (Ultralytics LetterBox)."""
    h, w = img.shape[:2]
    gain = min(IMGSZ / h, IMGSZ / w)
    nw, nh = round(w * gain), round(h * gain)
    if (nw, nh) != (w, h):
        img = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    left, top = round((IMGSZ - nw) / 2 - 0.1), round((IMGSZ - nh) / 2 - 0.1)
    out = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None], np.float32) / 255, gain, (left, top)


def xywh2xyxy(b):
    return np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


def nms(boxes, scores, cls, iou):
    """Class-aware greedy NMS (as torchvision batched_nms): indices of kept boxes, best first."""
    if not len(boxes):
        return np.zeros(0, int)
    b = boxes + cls[:, None] * (boxes.max() + 1)  # shift each class apart so classes never overlap
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    order, keep = scores.argsort()[::-1], []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        wh = (np.minimum(b[i, 2:], b[rest, 2:]) - np.maximum(b[i, :2], b[rest, :2])).clip(0)
        inter = wh[:, 0] * wh[:, 1]
        order = rest[inter / (area[i] + area[rest] - inter) <= iou]
    return np.array(keep)


def predict_board(model, img, conf):
    """Colour photo of a whole board (RGB): 640 / stride-512 tiles, class-wise NMS at IoU 0.5 to merge.
    Returns [(class, score, [x1, y1, x2, y2]), ...] in img pixels."""
    boxes, scores, cls = [], [], []
    for y0 in starts(img.shape[0]):
        for x0 in starts(img.shape[1]):
            b, s, c = model.predict(img[y0:y0 + TILE, x0:x0 + TILE], conf)
            boxes.append(b + [x0, y0, x0, y0]); scores.append(s); cls.append(c)
    boxes, scores, cls = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
    keep = nms(boxes, scores, cls, 0.5)
    return [(int(cls[i]), float(scores[i]), boxes[i].tolist()) for i in keep]
