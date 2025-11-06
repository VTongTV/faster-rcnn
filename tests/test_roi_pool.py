"""unit tests for roi pooling and align output shapes."""
import torch
import pytest

from src.roi.pooling import RoIPool, RoIAlign


def test_roi_pool_output_shape():
    features = torch.randn(1, 256, 37, 50)
    rois = torch.tensor([[0, 10.0, 10, 100, 100], [0, 200, 200, 400, 400]])
    pool = RoIPool()
    out = pool(features, rois)
    assert out.shape == (2, 256, 6, 6)


def test_roi_align_output_shape():
    features = torch.randn(1, 256, 37, 50)
    rois = torch.tensor([[0, 10.0, 10, 100, 100], [0, 200, 200, 400, 400]])
    align = RoIAlign()
    out = align(features, rois)
    assert out.shape == (2, 256, 6, 6)


def test_roi_pool_single_roi():
    features = torch.randn(1, 512, 37, 50)
    rois = torch.tensor([[0, 0.0, 0, 100, 100]])
    pool = RoIPool(output_size=6)
    out = pool(features, rois)
    assert out.shape == (1, 512, 6, 6)


def test_roi_pool_custom_size():
    features = torch.randn(1, 256, 37, 50)
    rois = torch.tensor([[0, 10.0, 10, 100, 100]])
    pool = RoIPool(output_size=7)
    out = pool(features, rois)
    assert out.shape == (1, 256, 7, 7)


def test_roi_align_custom_sampling_ratio():
    features = torch.randn(1, 256, 37, 50)
    rois = torch.tensor([[0, 10.0, 10, 100, 100]])
    align = RoIAlign(sampling_ratio=4)
    out = align(features, rois)
    assert out.shape == (1, 256, 6, 6)


def test_roi_pool_many_rois():
    features = torch.randn(1, 256, 37, 50)
    rois = torch.tensor([[0, i * 10.0, i * 10, i * 10 + 50, i * 10 + 50] for i in range(20)])
    pool = RoIPool()
    out = pool(features, rois)
    assert out.shape == (20, 256, 6, 6)


def test_roi_pool_grad_flows():
    features = torch.randn(1, 256, 37, 50, requires_grad=True)
    rois = torch.tensor([[0, 10.0, 10, 100, 100]])
    pool = RoIPool()
    out = pool(features, rois)
    out.sum().backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0
