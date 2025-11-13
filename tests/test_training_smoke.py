"""smoke test for training loops: verify 1 iteration completes without error."""
import torch
import pytest

from src.models.faster_rcnn import FasterRCNN
from src.models.zf import ZFBackbone
from src.config import Config
from src.rpn.targets import build_rpn_targets
from src.rpn.rpn_loss import rpn_loss
from src.roi.sampling import sample_rois
from src.roi.loss import fast_rcnn_loss
from src.data.iou import iou
from src.anchors.generate import generate_anchor_grid, generate_base_anchors
from src.train.optimizer import build_optimizer


def test_rpn_training_one_step():
    cfg = Config(rpn_post_nms_top_n_train=100)
    model = FasterRCNN(ZFBackbone(), cfg=cfg)
    model.train()
    optimizer = build_optimizer(model, cfg)

    x = torch.randn(1, 3, 600, 800)
    features = model.backbone(x)
    rpn_cls, rpn_reg = model.rpn_head(features)

    stride = cfg.backbone_stride
    base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
    feat_h, feat_w = features.shape[2], features.shape[3]
    shift_x = torch.arange(0, feat_w) * stride
    shift_y = torch.arange(0, feat_h) * stride
    sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
    anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

    gt_boxes = torch.tensor([[100., 100, 200, 200]])
    gt_labels = torch.tensor([1])

    labels, bbox_targets, mask = build_rpn_targets(anchors.detach(), gt_boxes, gt_labels, 600, 800, cfg)
    cls_out = rpn_cls[0].permute(1, 2, 0).reshape(-1, 2)
    reg_out = rpn_reg[0].permute(1, 2, 0).reshape(-1, 4)

    loss = rpn_loss(cls_out, reg_out, labels, bbox_targets, mask, cfg)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_fast_rcnn_training_one_step():
    cfg = Config(rpn_post_nms_top_n_train=100)
    model = FasterRCNN(ZFBackbone(), cfg=cfg)
    model.train()

    with torch.no_grad():
        x = torch.randn(1, 3, 600, 800)
        features = model.backbone(x)
        rpn_cls, rpn_reg = model.rpn_head(features)

    feat = features[0:1]
    cls_feat = rpn_cls[0]
    reg_feat = rpn_reg[0]

    import torch.nn.functional as F
    from src.rpn.proposal import get_proposals

    stride = cfg.backbone_stride
    base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
    feat_h, feat_w = feat.shape[2], feat.shape[3]
    shift_x = torch.arange(0, feat_w) * stride
    shift_y = torch.arange(0, feat_h) * stride
    sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
    anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

    cls_scores = F.softmax(cls_feat.permute(1, 2, 0).reshape(-1, 2), dim=1)[:, 1]
    reg_deltas = reg_feat.permute(1, 2, 0).reshape(-1, 4)
    proposals, scores = get_proposals(cls_scores, reg_deltas, anchors, 600, 800, cfg=cfg, training=True)

    if proposals.shape[0] >= 2:
        gt_boxes = torch.tensor([[100., 100, 200, 200]])
        gt_labels = torch.tensor([1])
        overlaps = iou(proposals, gt_boxes)
        sampled_idx, roi_labels, roi_targets = sample_rois(overlaps, gt_boxes, gt_labels, proposals, cfg)

        if sampled_idx.shape[0] > 0:
            sampled_proposals = proposals[sampled_idx]
            rois = torch.cat([torch.zeros(sampled_proposals.shape[0], 1), sampled_proposals], dim=1)
            pooled = model.roi_pool(feat, rois)
            cls_out, reg_out = model.roi_head(pooled)
            cl, rl = fast_rcnn_loss(cls_out, reg_out, roi_labels, roi_targets)
            assert torch.isfinite(cl)
