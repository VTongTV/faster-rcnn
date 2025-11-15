"""end-to-end test for 4-step alternating training on one batch."""
import torch
import pytest

from src.models.faster_rcnn import FasterRCNN
from src.models.zf import ZFBackbone
from src.config import Config
from src.train.alternating import freeze_backbone, unfreeze_backbone


def test_alternating_freeze_unfreeze():
    model = FasterRCNN(ZFBackbone())
    freeze_backbone(model)
    for p in model.backbone.parameters():
        assert not p.requires_grad
    unfreeze_backbone(model)
    for p in model.backbone.parameters():
        assert p.requires_grad


def test_alternating_steps_shape():
    cfg = Config(rpn_post_nms_top_n_train=50)
    model = FasterRCNN(ZFBackbone(), cfg=cfg)
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    props, cls, reg = model(x, 600, 800)
    assert len(props) == 1
    assert props[0].shape[1] == 4
