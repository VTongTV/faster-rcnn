"""filter anchors that cross the image boundary.

during training, ignore anchors whose centers fall outside the image or
whose extent crosses the boundary. the paper keeps about 6000 of ~20000
anchors after this filter.
"""
import torch


def filter_cross_boundary(anchors, img_h, img_w, stride=16):
    """return a boolean mask of in-bound anchors."""
    x1 = anchors[:, 0]
    y1 = anchors[:, 1]
    x2 = anchors[:, 2]
    y2 = anchors[:, 3]
    margin = stride / 2
    in_x = (x1 >= -margin) & (x2 <= img_w + margin)
    in_y = (y1 >= -margin) & (y2 <= img_h + margin)
    return in_x & in_y


def keep_inbound_anchors(anchors, img_h, img_w, stride=16):
    """return the subset of anchors that lie inside the image."""
    mask = filter_cross_boundary(anchors, img_h, img_w, stride)
    return anchors[mask], mask
