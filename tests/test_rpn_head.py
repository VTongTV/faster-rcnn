"""unit tests for the rpn head output channels and shapes."""
import torch

from src.rpn.head import RPNHead
from src.config import Config


def test_rpn_head_output_channels():
    cfg = Config()
    k = cfg.anchors_per_loc
    head = RPNHead(cfg.rpn_layer_dim_vgg, k, cfg.rpn_layer_dim_vgg, cfg.rpn_window_size)
    x = torch.randn(1, cfg.rpn_layer_dim_vgg, 37, 50)
    cls, reg = head(x)
    assert cls.shape == (1, 2 * k, 37, 50)
    assert reg.shape == (1, 4 * k, 37, 50)


def test_rpn_head_zf_dim():
    cfg = Config()
    k = cfg.anchors_per_loc
    head = RPNHead(cfg.rpn_layer_dim_zf * 2, k, cfg.rpn_layer_dim_zf, cfg.rpn_window_size)
    x = torch.randn(2, cfg.rpn_layer_dim_zf * 2, 20, 30)
    cls, reg = head(x)
    assert cls.shape == (2, 2 * k, 20, 30)
    assert reg.shape == (2, 4 * k, 20, 30)


def test_rpn_head_cls_is_2k():
    cfg = Config()
    k = cfg.anchors_per_loc
    head = RPNHead(64, k, 64, 3)
    x = torch.randn(1, 64, 10, 10)
    cls, reg = head(x)
    assert cls.shape[1] == 2 * k
    assert reg.shape[1] == 4 * k


def test_rpn_head_coco_anchors():
    cfg = Config()
    k = cfg.anchors_per_loc_coco
    head = RPNHead(64, k, 64, 3)
    x = torch.randn(1, 64, 10, 10)
    cls, reg = head(x)
    assert cls.shape[1] == 2 * k
    assert reg.shape[1] == 4 * k


def test_rpn_head_initialization_small():
    head = RPNHead(64, 9, 64, 3)
    for m in head.modules():
        if isinstance(m, torch.nn.Conv2d):
            assert m.weight.std().item() < 0.05


def test_rpn_head_batch_2():
    head = RPNHead(64, 9, 64, 3)
    x = torch.randn(2, 64, 10, 10)
    cls, reg = head(x)
    assert cls.shape[0] == 2
    assert reg.shape[0] == 2
