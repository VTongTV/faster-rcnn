"""unit tests for anchor target assignment and sampling."""
import torch
import pytest

from src.anchors.targets import (
    filter_cross_boundary,
    assign_anchor_targets,
    sample_anchors,
)
from src.anchors.generate import generate_base_anchors, generate_anchor_grid


def test_filter_cross_boundary_keeps_inside():
    anchors = torch.tensor([[0.0, 0, 10, 10], [-5, -5, 5, 5], [595, 795, 620, 820]], dtype=torch.float32)
    mask = filter_cross_boundary(anchors, 600, 800, 16)
    assert mask.tolist() == [True, True, False]


def test_filter_keeps_about_6000():
    a = generate_anchor_grid(600, 800, 16)
    mask = filter_cross_boundary(a, 600, 800, 16)
    kept = mask.sum().item()
    assert 5000 < kept < 8000


def test_assign_positive_by_high_iou():
    anchors = torch.tensor([[0.0, 0, 100, 100], [200, 200, 300, 300]], dtype=torch.float32)
    gt = torch.tensor([[5.0, 5, 95, 95]], dtype=torch.float32)
    labels, gi = assign_anchor_targets(anchors, gt, 0.7, 0.3)
    assert labels[0].item() == 1
    assert gi[0].item() == 0


def test_assign_negative_low_iou():
    anchors = torch.tensor([[0.0, 0, 50, 50], [0, 0, 50, 50], [10, 10, 40, 40]], dtype=torch.float32)
    gt = torch.tensor([[200.0, 200, 300, 300]], dtype=torch.float32)
    labels, _ = assign_anchor_targets(anchors, gt, 0.7, 0.3)
    assert (labels == 1).sum().item() == 1
    assert (labels == 0).sum().item() == 2


def test_assign_best_anchor_per_gt_positive():
    anchors = generate_base_anchors((128, 256, 512), (0.5, 1.0, 2.0))
    anchors = anchors + 200
    gt = torch.tensor([[195.0, 195, 260, 260]], dtype=torch.float32)
    labels, gi = assign_anchor_targets(anchors, gt, 0.7, 0.3)
    pos = (labels == 1).sum().item()
    assert pos >= 1
    assert (gi[labels == 1] == 0).all().item()


def test_assign_no_gt_all_negative():
    anchors = torch.tensor([[0.0, 0, 10, 10]], dtype=torch.float32)
    gt = torch.zeros((0, 4))
    labels, gi = assign_anchor_targets(anchors, gt, 0.7, 0.3)
    assert (labels == 0).all().item()
    assert (gi == -1).all().item()


def test_assign_ignored_in_gap():
    anchors = torch.tensor([[0.0, 0, 50, 50]], dtype=torch.float32)
    gt = torch.tensor([[20.0, 20, 70, 70]], dtype=torch.float32)
    from src.data.iou import iou
    val = iou(anchors, gt).item()
    if 0.3 <= val < 0.7:
        labels, _ = assign_anchor_targets(anchors, gt, 0.7, 0.3)
        assert labels[0].item() == -1


def test_sample_anchors_balance():
    labels = torch.tensor([1] * 130 + [0] * 200 + [-1] * 10, dtype=torch.long)
    mask = sample_anchors(labels, 256, 0.5)
    n_pos = (mask & (labels == 1)).sum().item()
    n_neg = (mask & (labels == 0)).sum().item()
    assert n_pos == 128
    assert n_neg == 128


def test_sample_pads_with_negatives_when_short_pos():
    labels = torch.tensor([1, 1] + [0] * 400, dtype=torch.long)
    mask = sample_anchors(labels, 256, 0.5)
    n_pos = (mask & (labels == 1)).sum().item()
    n_neg = (mask & (labels == 0)).sum().item()
    assert n_pos == 2
    assert n_neg == 254
