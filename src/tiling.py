"""Whole-board tiling shared by pku_analysis.py (PyTorch) and onnx_detect.py (web app).

A board is cut into 640 x 640 tiles with stride 512; the last tile in each direction is
pushed back so it ends at the board edge.
"""
TILE, STRIDE = 640, 512


def starts(length):
    if length <= TILE:
        return [0]
    return list(range(0, length - TILE, STRIDE)) + [length - TILE]
