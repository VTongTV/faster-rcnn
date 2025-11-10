"""end-to-end forward test for the full faster r-cnn model."""
import torch
import pytest

from src.models.faster_rcnn import FasterRCNN
from src.models.zf import ZFBackbone
from src.models.vgg16 import VGG16Backbone


def test_faster_rcnn_vgg16_forward():
    model = FasterRCNN(VGG16Backbone())
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    props, cls, reg = model(x, 600, 800)
    assert len(props) == 1
    assert props[0].shape[1] == 4
    assert cls[0].shape[1] == 21
    assert reg[0].shape[1] == 84
    assert cls[0].shape[0] == props[0].shape[0]
    assert reg[0].shape[0] == props[0].shape[0]


def test_faster_rcnn_zf_forward():
    model = FasterRCNN(ZFBackbone())
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    props, cls, reg = model(x, 600, 800)
    assert len(props) == 1
    assert props[0].shape[1] == 4
    assert cls[0].shape[1] == 21
    assert reg[0].shape[1] == 84


def test_faster_rcnn_returns_compatible_shapes():
    model = FasterRCNN(VGG16Backbone())
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    props, cls, reg = model(x, 600, 800)
    n = props[0].shape[0]
    assert cls[0].shape == (n, 21)
    assert reg[0].shape == (n, 84)


def test_faster_rcnn_test_mode_300_proposals():
    from src.config import Config
    cfg = Config(rpn_post_nms_top_n_test=300)
    model = FasterRCNN(VGG16Backbone(), cfg=cfg)
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    props, cls, reg = model(x, 600, 800)
    assert props[0].shape[0] <= 300


def test_faster_rcnn_grad_flows():
    model = FasterRCNN(ZFBackbone())
    model.train()
    x = torch.randn(1, 3, 600, 800)
    props, cls, reg = model(x, 600, 800)
    # test that model parameters have gradients
    loss = cls[0].sum() + reg[0].sum()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad
