"""unit tests for bbox encode/decode round-trips."""
import torch
import pytest

from src.anchors.encode_decode import encode_boxes, decode_boxes, clip_boxes_to_image


def test_encode_decode_round_trip():
    anchors = torch.tensor([[0.0, 0, 40, 60], [10, 10, 50, 50], [100, 100, 200, 200]], dtype=torch.float32)
    boxes = torch.tensor([[10.0, 20, 50, 80], [5, 5, 35, 35], [110, 120, 180, 190]], dtype=torch.float32)
    deltas = encode_boxes(boxes, anchors)
    decoded = decode_boxes(deltas, anchors)
    assert torch.allclose(decoded, boxes, atol=1e-4)


def test_encode_translation_invariance():
    a1 = torch.tensor([[0.0, 0, 40, 60]], dtype=torch.float32)
    g1 = torch.tensor([[5.0, 5, 45, 65]], dtype=torch.float32)
    a2 = a1 + 100
    g2 = g1 + 100
    d1 = encode_boxes(g1, a1)
    d2 = encode_boxes(g2, a2)
    assert torch.allclose(d1, d2, atol=1e-5)


def test_encode_scale_invariance():
    a1 = torch.tensor([[0.0, 0, 40, 60]], dtype=torch.float32)
    g1 = torch.tensor([[5.0, 5, 45, 65]], dtype=torch.float32)
    a2 = a1 * 2
    g2 = g1 * 2
    d1 = encode_boxes(g1, a1)
    d2 = encode_boxes(g2, a2)
    assert torch.allclose(d1, d2, atol=1e-5)


def test_encode_zero_delta_when_match():
    a = torch.tensor([[0.0, 0, 40, 60]], dtype=torch.float32)
    g = torch.tensor([[0.0, 0, 40, 60]], dtype=torch.float32)
    d = encode_boxes(g, a)
    assert torch.allclose(d, torch.zeros(1, 4), atol=1e-5)


def test_decode_zero_delta_returns_anchor():
    a = torch.tensor([[0.0, 0, 40, 60]], dtype=torch.float32)
    d = torch.zeros((1, 4), dtype=torch.float32)
    out = decode_boxes(d, a)
    assert torch.allclose(out, a, atol=1e-5)


def test_clip_boxes_to_image():
    b = torch.tensor([[-5.0, -5, 105, 205], [10, 10, 50, 50]], dtype=torch.float32)
    out = clip_boxes_to_image(b, 200, 100)
    assert out[0].tolist() == [0.0, 0.0, 100.0, 200.0]
    assert out[1].tolist() == [10.0, 10.0, 50.0, 50.0]


def test_clip_boxes_in_bounds_unchanged():
    b = torch.tensor([[10.0, 10, 50, 50]], dtype=torch.float32)
    out = clip_boxes_to_image(b, 100, 100)
    assert torch.allclose(out, b)
