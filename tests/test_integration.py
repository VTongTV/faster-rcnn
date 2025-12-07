"""full-pipeline integration tests."""
import torch
import pytest


def test_full_forward_pass():
    from src.models.faster_rcnn import FasterRCNN
    from src.models.vgg16 import VGG16Backbone
    from src.config import Config
    cfg = Config()
    model = FasterRCNN(VGG16Backbone(), cfg)
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    with torch.no_grad():
        proposals, scores, cls, reg = model(x, 600, 800)
    assert proposals.shape[0] > 0
    assert cls.shape[0] == proposals.shape[0]
    assert reg.shape[0] == proposals.shape[0]
    assert reg.shape[1] == 4 * cfg.num_classes_pascal


def test_full_forward_zf():
    from src.models.faster_rcnn import FasterRCNN
    from src.models.zf import ZFBackbone
    from src.config import Config
    cfg = Config()
    cfg.rpn_layer_dim = cfg.rpn_layer_dim_zf
    model = FasterRCNN(ZFBackbone(), cfg)
    model.eval()
    x = torch.randn(1, 3, 600, 800)
    with torch.no_grad():
        proposals, scores, cls, reg = model(x, 600, 800)
    assert proposals.shape[0] > 0


def test_end_to_end_loss():
    from src.models.faster_rcnn import FasterRCNN
    from src.models.vgg16 import VGG16Backbone
    from src.rpn.targets import build_rpn_targets
    from src.rpn.rpn_loss import rpn_loss
    from src.roi.sampling import sample_rois
    from src.roi.loss import fast_rcnn_loss
    from src.anchors.generate import generate_base_anchors
    from src.data.iou import iou
    from src.config import Config
    cfg = Config()
    model = FasterRCNN(VGG16Backbone(), cfg)
    model.train()
    x = torch.randn(1, 3, 600, 800)
    gt_boxes = torch.tensor([[100.0, 100.0, 200.0, 200.0]])
    gt_labels = torch.tensor([1])
    features = model.backbone(x)
    rpn_cls, rpn_reg = model.rpn_head(features)
    feat_h, feat_w = features.shape[2], features.shape[3]
    base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
    stride = cfg.backbone_stride
    shift_x = torch.arange(feat_w) * stride
    shift_y = torch.arange(feat_h) * stride
    sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
    anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)
    labels, bbox_targets, mask = build_rpn_targets(anchors, gt_boxes, gt_labels, 600, 800, cfg)
    cls_out = rpn_cls[0].permute(1, 2, 0).reshape(-1, 2)
    reg_out = rpn_reg[0].permute(1, 2, 0).reshape(-1, 4)
    rpn_l = rpn_loss(cls_out, reg_out, labels, bbox_targets, mask, cfg)
    assert rpn_l.item() > 0
