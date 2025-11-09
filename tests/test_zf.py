"""unit tests for backbone forward pass shapes."""
import torch
import pytest

from src.models.zf import ZFBackbone
from src.models.vgg16 import VGG16Backbone


def test_zf_output_shape():
    model = ZFBackbone()
    x = torch.randn(1, 3, 600, 800)
    out = model(x)
    assert out.shape[0] == 1
    assert out.shape[1] == 256
    assert out.shape[2] == 38
    assert out.shape[3] == 50


def test_vgg16_output_shape():
    model = VGG16Backbone()
    x = torch.randn(1, 3, 600, 800)
    out = model(x)
    assert out.shape[0] == 1
    assert out.shape[1] == 512
    assert out.shape[2] == 37
    assert out.shape[3] == 50


def test_zf_stride_16():
    model = ZFBackbone()
    x = torch.randn(1, 3, 600, 800)
    out = model(x)
    h, w = out.shape[2], out.shape[3]
    assert h in (600 // 16, 600 // 16 + 1)
    assert w == 800 // 16


def test_vgg16_stride_16():
    model = VGG16Backbone()
    x = torch.randn(1, 3, 600, 800)
    out = model(x)
    assert out.shape[2] == 600 // 16
    assert out.shape[3] == 800 // 16


def test_zf_out_channels():
    assert ZFBackbone().out_channels() == 256


def test_vgg16_out_channels():
    assert VGG16Backbone().out_channels() == 512


def test_zf_batch_2():
    model = ZFBackbone()
    x = torch.randn(2, 3, 600, 800)
    out = model(x)
    assert out.shape[0] == 2


def test_vgg16_batch_2():
    model = VGG16Backbone()
    x = torch.randn(2, 3, 600, 800)
    out = model(x)
    assert out.shape[0] == 2


def test_zf_different_input_size():
    model = ZFBackbone()
    x = torch.randn(1, 3, 480, 640)
    out = model(x)
    assert out.shape[1] == 256
    assert out.shape[2] == 480 // 16
    assert out.shape[3] == 640 // 16


def test_vgg16_different_input_size():
    model = VGG16Backbone()
    x = torch.randn(1, 3, 480, 640)
    out = model(x)
    assert out.shape[1] == 512
    assert out.shape[2] == 480 // 16
    assert out.shape[3] == 640 // 16
