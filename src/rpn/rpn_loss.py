"""rpn loss: multi-task loss from paper eq. 1.

L = (1/N_cls) * sum L_cls + lambda * (1/N_reg) * sum p* * L_reg
N_cls = 256 (mini-batch), N_reg = number of anchor locations (~2400),
lambda = 10.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config
from src.rpn.loss import SmoothL1Loss


def rpn_loss(cls_pred, reg_pred, labels, bbox_targets, mask, cfg=None):
    """compute the rpn multi-task loss.

    cls_pred: (n, 2) raw logits.
    reg_pred: (n, 4) predicted deltas.
    labels: (n,) anchor labels (1=pos, 0=neg, -1=ignore).
    bbox_targets: (n, 4) target deltas.
    mask: (n,) bool mask of sampled anchors.
    returns: total_loss (scalar).
    """
    if cfg is None:
        cfg = Config()

    sampled_labels = labels[mask]
    sampled_cls = cls_pred[mask]
    sampled_reg = reg_pred[mask]
    sampled_targets = bbox_targets[mask]

    cls_loss = F.cross_entropy(sampled_cls, sampled_labels.clamp(min=0), ignore_index=-1)

    pos = sampled_labels == 1
    if pos.sum() == 0:
        return cls_loss

    reg_loss = SmoothL1Loss()(sampled_reg[pos] - sampled_targets[pos]).sum()
    n_reg = mask.sum().float()
    reg_loss = cfg.lam * reg_loss / n_reg

    return cls_loss + reg_loss
