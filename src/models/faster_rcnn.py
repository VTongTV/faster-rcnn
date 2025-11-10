"""faster r-cnn: unified network with backbone + rpn + roi head.

the forward pass extracts features, generates proposals via the rpn,
pools roi features, and classifies/refines detections.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config
from src.rpn.head import RPNHead
from src.rpn.proposal import get_proposals
from src.roi.pooling import RoIPool
from src.roi.head import RoIHead
from src.anchors.generate import generate_base_anchors, generate_anchor_grid


class FasterRCNN(nn.Module):
    def __init__(self, backbone, cfg=None):
        super().__init__()
        if cfg is None:
            cfg = Config()
        self.cfg = cfg
        self.backbone = backbone
        in_ch = backbone.out_channels()

        if in_ch == 256:
            feature_dim = cfg.rpn_layer_dim_zf
        else:
            feature_dim = cfg.rpn_layer_dim_vgg

        self.rpn_head = RPNHead(in_ch, cfg.anchors_per_loc, feature_dim, cfg.rpn_window_size)
        self.roi_pool = RoIPool(cfg.roi_pool_size, 1.0 / cfg.backbone_stride)
        self.roi_head = RoIHead(in_ch, cfg)

    def forward(self, images, img_h, img_w, gt_boxes=None, gt_labels=None):
        """forward pass. returns proposals, cls_scores, bbox_deltas.

        images: (b, 3, h, w) batch of images.
        img_h, img_w: original image dimensions (before padding).
        gt_boxes, gt_labels: optional ground truth for training.
        """
        features = self.backbone(images)

        rpn_cls, rpn_reg = self.rpn_head(features)

        b = features.shape[0]
        all_proposals = []
        all_cls = []
        all_reg = []

        for i in range(b):
            feat = features[i:i+1]
            cls_feat = rpn_cls[i]
            reg_feat = rpn_reg[i]

            k = self.cfg.anchors_per_loc
            feat_h, feat_w = feat.shape[2], feat.shape[3]
            stride = self.cfg.backbone_stride
            base = generate_base_anchors(self.cfg.anchor_scales_pascal, self.cfg.anchor_ratios)
            shift_x = torch.arange(0, feat_w, device=feat.device) * stride
            shift_y = torch.arange(0, feat_h, device=feat.device) * stride
            sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
            anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

            cls_scores = F.softmax(cls_feat.permute(1, 2, 0).reshape(-1, 2), dim=1)[:, 1]
            reg_deltas = reg_feat.permute(1, 2, 0).reshape(-1, 4)

            proposals, scores = get_proposals(
                cls_scores.detach(), reg_deltas.detach(), anchors, img_h, img_w,
                cfg=self.cfg, training=self.training
            )

            if proposals.shape[0] == 0:
                proposals = torch.tensor([[0.0, 0, 1, 1]], device=features.device)
                scores = torch.tensor([0.0], device=features.device)

            rois = torch.cat([torch.zeros(proposals.shape[0], 1, device=proposals.device), proposals], dim=1)
            pooled = self.roi_pool(feat, rois)
            cls_scores_out, bbox_deltas_out = self.roi_head(pooled)

            all_proposals.append(proposals)
            all_cls.append(cls_scores_out)
            all_reg.append(bbox_deltas_out)

        return all_proposals, all_cls, all_reg
