"""unit tests for anchor generation."""
import torch
import pytest

from src.anchors.generate import generate_base_anchors, generate_anchors, generate_anchor_grid


def test_base_anchors_count():
    b = generate_base_anchors((128, 256, 512), (0.5, 1.0, 2.0))
    assert b.shape == (9, 4)


def test_base_anchors_centered():
    b = generate_base_anchors((128, 256, 512), (0.5, 1.0, 2.0))
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = (b[:, 1] + b[:, 3]) / 2
    assert torch.allclose(cx, torch.zeros(9))
    assert torch.allclose(cy, torch.zeros(9))


def test_base_anchors_areas():
    b = generate_base_anchors((128, 256, 512), (0.5, 1.0, 2.0))
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for i, s in enumerate((128, 256, 512)):
        for j in range(3):
            assert areas[i * 3 + j].item() == pytest.approx(s * s)


def test_base_anchors_ratios():
    b = generate_base_anchors((128,), (0.5, 1.0, 2.0))
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    ratios = w / h
    assert ratios[0].item() == pytest.approx(0.5)
    assert ratios[1].item() == pytest.approx(1.0)
    assert ratios[2].item() == pytest.approx(2.0)


def test_coco_base_anchors_count():
    from src.config import Config
    cfg = Config()
    b = generate_base_anchors(cfg.anchor_scales_coco, cfg.anchor_ratios)
    assert b.shape == (12, 4)


def test_generate_anchors_grid_shape():
    a = generate_anchors(2, 3, stride=16)
    assert a.shape == (2 * 3 * 9, 4)


def test_generate_anchors_stride_centers():
    a = generate_anchors(1, 1, stride=16)
    cx = (a[:, 0] + a[:, 2]) / 2
    assert torch.allclose(cx, torch.full((9,), 8.0))


def test_generate_anchor_grid_for_image():
    a = generate_anchor_grid(600, 800, stride=16)
    assert a.shape == (37 * 50 * 9, 4)


def test_generate_anchors_translation_invariance():
    a1 = generate_anchors(2, 2, stride=16)
    a2 = generate_anchors(2, 2, stride=16)
    assert torch.equal(a1, a2)


def test_grids_different_offsets():
    a1 = generate_anchors(1, 1, stride=16)
    a2 = generate_anchors(1, 2, stride=16)
    assert a1.shape[0] == 9
    assert a2.shape[0] == 18
