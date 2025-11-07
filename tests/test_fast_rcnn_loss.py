"""unit tests for fast r-cnn multi-task loss and roi sampling."""
import torch
import pytest

from src.roi.loss import fast_rcnn_loss
from src.roi.sampling import sample_rois
from src.data.iou import iou


def test_fast_rcnn_loss_finite():
    cls = torch.randn(64, 21)
    reg = torch.randn(64, 84)
    labels = torch.cat([torch.ones(16, dtype=torch.long), torch.zeros(48, dtype=torch.long)])
    tgt = torch.randn(64, 84)
    cl, rl = fast_rcnn_loss(cls, reg, labels, tgt)
    assert torch.isfinite(cl)
    assert torch.isfinite(rl)


def test_fast_rcnn_loss_positive_contributions():
    cls = torch.randn(64, 21)
    reg = torch.randn(64, 84)
    labels = torch.cat([torch.ones(16, dtype=torch.long), torch.zeros(48, dtype=torch.long)])
    tgt = torch.randn(64, 84)
    cl, rl = fast_rcnn_loss(cls, reg, labels, tgt)
    assert cl.item() > 0
    assert rl.item() > 0


def test_fast_rcnn_loss_zero_reg_when_all_bg():
    cls = torch.randn(64, 21)
    reg = torch.randn(64, 84)
    labels = torch.zeros(64, dtype=torch.long)
    tgt = torch.randn(64, 84)
    cl, rl = fast_rcnn_loss(cls, reg, labels, tgt)
    assert rl.item() == 0.0


def test_fast_rcnn_loss_right_sign():
    cls_scores = torch.zeros(4, 3)
    cls_scores[0, 1] = 10.0
    cls_scores[1, 0] = 10.0
    cls_scores[2, 2] = 10.0
    cls_scores[3, 0] = 10.0
    reg = torch.zeros(4, 12)
    labels = torch.tensor([1, 0, 2, 0])
    tgt = torch.zeros(4, 12)
    cl, rl = fast_rcnn_loss(cls_scores, reg, labels, tgt)
    assert cl.item() > 0


def test_roi_sampling_shape():
    gt = torch.tensor([[10., 10, 100, 100], [200., 200, 300, 300]])
    gt_labels = torch.tensor([1, 2])
    rois = torch.rand(200, 4) * 500
    rois[:, 2] += rois[:, 0] + 10
    rois[:, 3] += rois[:, 1] + 10
    ov = iou(rois, gt)
    idx, labels, targets = sample_rois(ov, gt, gt_labels, rois)
    assert idx.shape[0] <= 64
    assert labels.shape[0] == idx.shape[0]
    assert targets.shape == (idx.shape[0], 84)


def test_roi_sampling_bg_labels_zero():
    gt = torch.tensor([[10., 10, 100, 100]])
    gt_labels = torch.tensor([1])
    rois = torch.rand(200, 4) * 500
    rois[:, 2] += rois[:, 0] + 10
    rois[:, 3] += rois[:, 1] + 10
    ov = iou(rois, gt)
    idx, labels, targets = sample_rois(ov, gt, gt_labels, rois)
    n_fg = (labels > 0).sum().item()
    n_bg = (labels == 0).sum().item()
    assert n_fg + n_bg == idx.shape[0]
    assert n_fg <= 16
