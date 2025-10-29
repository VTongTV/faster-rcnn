"""image and bbox transforms for voc.

resize_to_short_side scales the image so the shorter side equals a target.
boxes scale by the same factor. horizontal flip mirrors the image on x
and swaps the box x-coords.
"""
import torch
import torchvision.transforms.functional as F


def resize_to_short_side(img, boxes, short_side=600):
    c, h, w = img.shape
    scale = short_side / min(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = F.resize(img, [new_h, new_w])
    new_boxes = boxes.clone() if boxes.numel() > 0 else boxes
    if boxes.numel() > 0:
        new_boxes = boxes * scale
    return resized, new_boxes, scale


def resize_boxes(boxes, scale):
    new_boxes = boxes.clone() if boxes.numel() > 0 else boxes
    if boxes.numel() > 0:
        new_boxes = boxes * scale
    return new_boxes


def horizontal_flip(img, boxes):
    c, h, w = img.shape
    flipped = torch.flip(img, dims=[2])
    new_boxes = boxes.clone() if boxes.numel() > 0 else boxes
    if boxes.numel() > 0:
        new_boxes[:, 0] = w - boxes[:, 0]
        new_boxes[:, 2] = w - boxes[:, 2]
    return flipped, new_boxes
