"""unit tests for the resize and flip transforms."""
import torch
import pytest

from src.data.transforms import resize_to_short_side, resize_boxes, horizontal_flip


def test_resize_short_side_target():
    img = torch.randn(3, 200, 300)
    boxes = torch.tensor([[10.0, 20, 50, 60]])
    r, b, s = resize_to_short_side(img, boxes, 600)
    assert min(r.shape[1], r.shape[2]) == 600
    assert s == pytest.approx(3.0)
    assert torch.allclose(b, torch.tensor([[30.0, 60, 150, 180]]))


def test_resize_tall_image():
    img = torch.randn(3, 400, 200)
    boxes = torch.tensor([[0.0, 0, 100, 100]])
    r, b, s = resize_to_short_side(img, boxes, 600)
    assert r.shape[1] == 1200
    assert r.shape[2] == 600
    assert b == pytest.approx(torch.tensor([[0.0, 0, 300, 300]]))


def test_resize_boxes():
    boxes = torch.tensor([[10.0, 20, 50, 60]])
    out = resize_boxes(boxes, 2.5)
    assert torch.allclose(out, torch.tensor([[25.0, 50, 125, 150]]))


def test_resize_empty_boxes():
    boxes = torch.zeros((0, 4))
    r, b, s = resize_to_short_side(torch.randn(3, 100, 200), boxes, 600)
    assert b.shape == (0, 4)


def test_horizontal_flip_boxes():
    img = torch.arange(12).float().reshape(1, 2, 6)
    boxes = torch.tensor([[1.0, 2, 4, 3]])
    fi, fb = horizontal_flip(img, boxes)
    assert torch.equal(fi, torch.flip(img, dims=[2]))
    assert fb.tolist() == [[5.0, 2.0, 2.0, 3.0]]


def test_horizontal_flip_empty_boxes():
    img = torch.randn(3, 100, 100)
    boxes = torch.zeros((0, 4))
    fi, fb = horizontal_flip(img, boxes)
    assert fb.shape == (0, 4)
