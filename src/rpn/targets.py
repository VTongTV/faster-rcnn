"""rpn target builder: combines anchor assignment, sampling, and bbox encoding.

given anchors and ground truth, produce the rpn training targets:
sampled anchor labels and encoded bbox regression targets.
"""
import torch

from src.config import Config
from src.anchors.targets import filter_cross_boundary, assign_anchor_targets, sample_anchors
from src.anchors.encode_decode import encode_boxes


def build_rpn_targets(anchors, gt_boxes, gt_labels, img_h, img_w, cfg=None):
    """build rpn training targets for one image.

    anchors: (n, 4) all anchors.
    gt_boxes: (m, 4) ground-truth boxes.
    gt_labels: (m,) ground-truth class labels.
    img_h, img_w: image dimensions.
    returns: labels (n,), bbox_targets (n, 4), anchor_mask (n,) bool.
    """
    if cfg is None:
        cfg = Config()

    inb = filter_cross_boundary(anchors, img_h, img_w, cfg.backbone_stride)
    labels, gt_assignment = assign_anchor_targets(anchors, gt_boxes, cfg.rpn_fg_thresh, cfg.rpn_bg_thresh)

    labels[~inb] = -1
    mask = sample_anchors(labels, cfg.rpn_batch_size, cfg.rpn_pos_ratio)

    bbox_targets = torch.zeros_like(anchors)
    pos = (labels == 1) & mask
    if pos.sum() > 0:
        matched_gt = gt_boxes[gt_assignment[pos]]
        bbox_targets[pos] = encode_boxes(matched_gt, anchors[pos])

    return labels, bbox_targets, mask
