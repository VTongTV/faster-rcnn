"""approximate joint training.

merges rpn and fast r-cnn into one network. forward pass treats rpn
proposals as fixed precomputed proposals. gradients from both losses
combine at the shared layers. ignores gradient w.r.t. proposal box
coordinates. faster (about 25-50% less time) than alternating training.
"""
import torch
import torch.nn.functional as F
import logging

from src.config import Config
from src.train.optimizer import build_optimizer
from src.train.schedule import adjust_learning_rate
from src.train.checkpoint import save_checkpoint
from src.rpn.targets import build_rpn_targets
from src.rpn.rpn_loss import rpn_loss
from src.roi.sampling import sample_rois
from src.roi.loss import fast_rcnn_loss
from src.data.iou import iou
from src.anchors.generate import generate_base_anchors

logger = logging.getLogger(__name__)


def train_joint(model, dataloader, cfg=None, max_iter=None, output_dir="outputs"):
    """approximate joint training of rpn + fast r-cnn."""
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
            images = images.to(device)
            features = model.backbone(images)

            rpn_cls, rpn_reg = model.rpn_head(features)
            feat = features[0:1]

            k = cfg.anchors_per_loc
            feat_h, feat_w = feat.shape[2], feat.shape[3]
            stride = cfg.backbone_stride
            base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
            shift_x = torch.arange(0, feat_w, device=device) * stride
            shift_y = torch.arange(0, feat_h, device=device) * stride
            sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
            anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

            # rpn loss
            cls_out = rpn_cls[0].permute(1, 2, 0).reshape(-1, 2)
            reg_out = rpn_reg[0].permute(1, 2, 0).reshape(-1, 4)
            labels, bbox_targets, mask = build_rpn_targets(
                anchors.detach(), gt_boxes[0], gt_labels[0],
                img_h[0].item(), img_w[0].item(), cfg
            )
            rpn_l = rpn_loss(cls_out, reg_out, labels, bbox_targets, mask, cfg)

            # fast r-cnn loss (proposals treated as fixed)
            with torch.no_grad():
                cls_scores = F.softmax(cls_out.detach(), dim=1)[:, 1]
                reg_deltas = reg_out.detach()
                from src.rpn.proposal import get_proposals
                proposals, scores = get_proposals(
                    cls_scores, reg_deltas, anchors, img_h[0].item(), img_w[0].item(),
                    cfg=cfg, training=True
                )

            if proposals.shape[0] >= 2:
                overlaps = iou(proposals, gt_boxes[0])
                sampled_idx, roi_labels, roi_targets = sample_rois(
                    overlaps, gt_boxes[0], gt_labels[0], proposals, cfg
                )
                if sampled_idx.shape[0] > 0:
                    sampled_proposals = proposals[sampled_idx]
                    rois = torch.cat([torch.zeros(sampled_proposals.shape[0], 1, device=device), sampled_proposals], dim=1)
                    pooled = model.roi_pool(feat, rois)
                    cls_scores_out, bbox_deltas_out = model.roi_head(pooled)
                    cl, rl = fast_rcnn_loss(cls_scores_out, bbox_deltas_out, roi_labels, roi_targets)
                    loss = rpn_l + cl + rl
                else:
                    loss = rpn_l
            else:
                loss = rpn_l

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iter_count % 100 == 0:
                logger.info(f"iter {iter_count} lr={lr:.6f} loss={loss.item():.4f}")

            iter_count += 1
            if iter_count % 10000 == 0:
                save_checkpoint(model, optimizer, iter_count, f"{output_dir}/joint_{iter_count}.pth")
