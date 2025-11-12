"""fast r-cnn training loop.

samples 64 rois per image, 25% positive, 75% negative.
sgd with momentum 0.9, weight decay 5e-4.
"""
import torch
import torch.nn.functional as F
import logging

from src.config import Config
from src.train.optimizer import build_optimizer
from src.train.schedule import adjust_learning_rate
from src.train.checkpoint import save_checkpoint
from src.roi.sampling import sample_rois
from src.roi.loss import fast_rcnn_loss
from src.data.iou import iou

logger = logging.getLogger(__name__)


def train_fast_rcnn(model, dataloader, cfg=None, max_iter=None, output_dir="outputs"):
    """train the fast r-cnn head. model must have backbone, rpn_head, roi_pool, roi_head."""
    if cfg is None:
        cfg = Config()
    if max_iter is None:
        max_iter = cfg.lr_pascal_iters

    model.train()
    optimizer = build_optimizer(model, cfg)
    device = next(model.parameters()).device

    iter_count = 0
    for epoch in range(1000):
        for images, gt_boxes, gt_labels, img_h, img_w in dataloader:
            if iter_count >= max_iter:
                return

            lr = adjust_learning_rate(optimizer, iter_count, cfg)
            images = images.to(images.device) if images.device.type != device.type else images

            with torch.no_grad():
                features = model.backbone(images)
                rpn_cls, rpn_reg = model.rpn_head(features)

            feat = features[0:1]
            cls_feat = rpn_cls[0]
            reg_feat = rpn_reg[0]

            from src.anchors.generate import generate_base_anchors
            k = cfg.anchors_per_loc
            feat_h, feat_w = feat.shape[2], feat.shape[3]
            stride = cfg.backbone_stride
            base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
            shift_x = torch.arange(0, feat_w, device=device) * stride
            shift_y = torch.arange(0, feat_h, device=device) * stride
            sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
            anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

            from src.rpn.proposal import get_proposals
            cls_scores = F.softmax(cls_feat.permute(1, 2, 0).reshape(-1, 2), dim=1)[:, 1]
            reg_deltas = reg_feat.permute(1, 2, 0).reshape(-1, 4)
            proposals, scores = get_proposals(cls_scores, reg_deltas, anchors, img_h[0].item(), img_w[0].item(), cfg=cfg, training=True)

            if proposals.shape[0] == 0:
                continue

            overlaps = iou(proposals, gt_boxes[0])
            sampled_idx, roi_labels, roi_targets = sample_rois(overlaps, gt_boxes[0], gt_labels[0], proposals, cfg)

            sampled_proposals = proposals[sampled_idx]
            rois = torch.cat([torch.zeros(sampled_proposals.shape[0], 1, device=device), sampled_proposals], dim=1)
            pooled = model.roi_pool(feat, rois)
            cls_scores_out, bbox_deltas_out = model.roi_head(pooled)

            cl, rl = fast_rcnn_loss(cls_scores_out, bbox_deltas_out, roi_labels, roi_targets)
            loss = cl + rl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iter_count % 100 == 0:
                logger.info(f"iter {iter_count} lr={lr:.6f} cls={cl.item():.4f} reg={rl.item():.4f}")

            iter_count += 1
            if iter_count % 10000 == 0:
                save_checkpoint(model, optimizer, iter_count, f"{output_dir}/fastrcnn_{iter_count}.pth")
