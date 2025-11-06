"""fast r-cnn multi-task loss: softmax cls + smooth l1 bbox reg.

loss = cls_loss + lam_reg * reg_loss
cls_loss: cross-entropy over num_classes (including background).
reg_loss: smooth l1, active only for the ground-truth class of each roi.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rpn.loss import SmoothL1Loss


def fast_rcnn_loss(cls_scores, bbox_deltas, labels, bbox_targets, bbox_inside_weights=None):
    """compute the fast r-cnn multi-task loss.

    cls_scores: (n, num_classes) raw logits.
    bbox_deltas: (n, 4 * num_classes) predicted deltas.
    labels: (n,) ground-truth class indices (0 = background).
    bbox_targets: (n, 4 * num_classes) target deltas.
    bbox_inside_weights: (4,) mask for which coordinates to regress.
    returns: cls_loss (scalar), reg_loss (scalar).
    """
    cls_loss = F.cross_entropy(cls_scores, labels, ignore_index=-1)

    pos_mask = labels > 0
    if pos_mask.sum() == 0:
        return cls_loss, torch.tensor(0.0, device=cls_scores.device)

    num_pos = pos_mask.sum().float()
    bbox_deltas_pos = bbox_deltas[pos_mask]
    bbox_targets_pos = bbox_targets[pos_mask]

    if bbox_inside_weights is not None:
        w = torch.tensor(bbox_inside_weights, device=bbox_deltas_pos.device)
        n_classes = cls_scores.shape[1]
        w = w.view(1, 1, 4).expand(bbox_deltas_pos.shape[0], n_classes, 4).reshape(bbox_deltas_pos.shape[0], -1)
        bbox_deltas_pos = bbox_deltas_pos * w
        bbox_targets_pos = bbox_targets_pos * w

    reg_loss = SmoothL1Loss()(bbox_deltas_pos - bbox_targets_pos).sum() / num_pos.clamp(min=1)
    return cls_loss, reg_loss
