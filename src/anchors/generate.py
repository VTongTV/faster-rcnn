"""generate anchor boxes for faster r-cnn.

generate_base_anchors returns k reference boxes centered at the origin,
one per (scale, ratio) pair. generate_anchors tiles them across a
feature map grid at the given stride.
"""
import torch

from src.config import Config


def generate_base_anchors(scales, ratios):
    """return (k, 4) base anchors in xyxy, centered at (0, 0)."""
    anchors = []
    for s in scales:
        for r in ratios:
            h = (s * s / r) ** 0.5
            w = s * s / h
            x1 = -w / 2
            y1 = -h / 2
            x2 = w / 2
            y2 = h / 2
            anchors.append([x1, y1, x2, y2])
    return torch.tensor(anchors, dtype=torch.float32)


_cache = {}


def generate_anchors(feature_h, feature_w, stride=16, scales=(128, 256, 512), ratios=(0.5, 1.0, 2.0)):
    """return (feature_h*feature_w*k, 4) anchors over the grid.

    anchors are in image pixel coordinates, centered on each feature
    map cell center. cached by (feature_h, feature_w, stride, scales, ratios).
    """
    key = (feature_h, feature_w, stride, scales, ratios)
    if key in _cache:
        return _cache[key]
    base = generate_base_anchors(scales, ratios)
    k = base.shape[0]
    shift_x = torch.arange(feature_w, dtype=torch.float32) * stride + stride / 2
    shift_y = torch.arange(feature_h, dtype=torch.float32) * stride + stride / 2
    sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([sx.reshape(-1), sy.reshape(-1), sx.reshape(-1), sy.reshape(-1)], dim=1)
    anchors = (base[None, :, :] + shifts[:, None, :]).reshape(-1, 4)
    _cache[key] = anchors
    return anchors


def generate_anchor_grid(image_h, image_w, stride=16, scales=(128, 256, 512), ratios=(0.5, 1.0, 2.0)):
    """return anchors for a feature map of size (image_h/stride, image_w/stride).

    the last shared conv layer has total stride 16, so the feature map
    cells map to 16-pixel strides on the input image.
    """
    feature_h = image_h // stride
    feature_w = image_w // stride
    return generate_anchors(feature_h, feature_w, stride, scales, ratios)
