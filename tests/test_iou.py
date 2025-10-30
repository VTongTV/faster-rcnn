"""unit tests for vectorized iou. checks against a brute-force reference."""
import torch
import pytest

from src.data.iou import iou


def _ref(a, b):
    out = torch.zeros(a.shape[0], b.shape[0])
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            ix0, iy0 = max(x[0], y[0]), max(x[1], y[1])
            ix1, iy1 = min(x[2], y[2]), min(x[3], y[3])
            iw = torch.clamp(ix1 - ix0, min=0.0)
            ih = torch.clamp(iy1 - iy0, min=0.0)
            inter = iw * ih
            ua = (x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - inter
            out[i, j] = inter / ua if ua > 0 else 0.0
    return out


def test_iou_identity():
    b = torch.tensor([[0.0, 0, 10, 10], [5, 5, 15, 15]], dtype=torch.float32)
    m = iou(b, b)
    assert torch.allclose(torch.diagonal(m), torch.ones(2))


def test_iou_disjoint():
    b1 = torch.tensor([[0.0, 0, 10, 10]], dtype=torch.float32)
    b2 = torch.tensor([[20.0, 20, 30, 30]], dtype=torch.float32)
    assert iou(b1, b2).item() == 0.0


def test_iou_partial():
    b1 = torch.tensor([[0.0, 0, 10, 10]], dtype=torch.float32)
    b2 = torch.tensor([[5.0, 5, 15, 15]], dtype=torch.float32)
    val = iou(b1, b2).item()
    assert val == pytest.approx(25 / 175)


def test_iou_random_matches_reference():
    torch.manual_seed(0)
    b1 = torch.rand(8, 4) * 100
    b2 = torch.rand(5, 4) * 100
    b1[:, 2:] += b1[:, :2]
    b2[:, 2:] += b2[:, :2]
    m = iou(b1, b2)
    r = _ref(b1, b2)
    assert torch.allclose(m, r, atol=1e-5)


def test_iou_shape():
    b1 = torch.zeros(3, 4)
    b2 = torch.zeros(7, 4)
    assert iou(b1, b2).shape == (3, 7)


def test_iou_zero_area_box():
    b1 = torch.tensor([[5.0, 5, 5, 5]], dtype=torch.float32)
    b2 = torch.tensor([[0.0, 0, 10, 10]], dtype=torch.float32)
    assert iou(b1, b2).item() == 0.0
