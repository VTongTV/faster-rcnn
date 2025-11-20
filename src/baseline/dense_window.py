"""one-stage dense-window detector baseline.

uses ~20000 proposals (3 scales x 3 ratios) with optional 5-scale
image pyramid. compared against the two-stage rpn + fast r-cnn in
paper table 8.
"""
import torch
import torch.nn.functional as F

from src.anchors.generate import generate_base_anchors
from src.roi.sampling import sample_rois
from src.roi.loss import fast_rcnn_loss
from src.data.iou import iou


class DenseWindowDetector:
    def __init__(self, model, cfg=None):
        from src.config import Config
        if cfg is None:
            cfg = Config()
        self.model = model
        self.cfg = cfg

    def generate_proposals(self, img_h, img_w):
        """generate dense proposals using all anchors (no rpn)."""
        base = generate_base_anchors(self.cfg.anchor_scales_pascal, self.cfg.anchor_ratios)
        stride = self.cfg.backbone_stride
        feat_h = img_h // stride
        feat_w = img_w // stride
        shift_x = torch.arange(0, feat_w) * stride
        shift_y = torch.arange(0, feat_h) * stride
        sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
        shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
        anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)
        return anchors

    def forward(self, images, gt_boxes, gt_labels, img_h, img_w):
        proposals = self.generate_proposals(img_h, img_w)
        features = self.model.backbone(images)
        overlaps = iou(proposals, gt_boxes[0])
        sampled_idx, roi_labels, roi_targets = sample_rois(overlaps, gt_boxes[0], gt_labels[0], proposals, self.cfg)
        if sampled_idx.shape[0] == 0:
            return None
        sampled_proposals = proposals[sampled_idx]
        rois = torch.cat([torch.zeros(sampled_proposals.shape[0], 1), sampled_proposals], dim=1)
        pooled = self.model.roi_pool(features[0:1], rois)
        cls_out, reg_out = self.model.roi_head(pooled)
        cl, rl = fast_rcnn_loss(cls_out, reg_out, roi_labels, roi_targets)
        return cl + rl
