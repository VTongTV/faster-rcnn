"""rpn training loop.

image-centric sampling. each mini-batch comes from a single image.
sgd with momentum 0.9, weight decay 5e-4.
pascal voc: lr 0.001 for 60k, then 0.0001 for 20k.
"""
import torch
import logging

from src.config import Config
from src.train.optimizer import build_optimizer
from src.train.schedule import adjust_learning_rate
from src.train.checkpoint import save_checkpoint
from src.rpn.targets import build_rpn_targets
from src.rpn.rpn_loss import rpn_loss
from src.anchors.generate import generate_anchor_grid

logger = logging.getLogger(__name__)


def train_rpn(model, dataloader, cfg=None, max_iter=None, output_dir="outputs"):
    """train the rpn. model must have backbone and rpn_head."""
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

            k = cfg.anchors_per_loc
            feat_h, feat_w = features.shape[2], features.shape[3]
            stride = cfg.backbone_stride

            from src.anchors.generate import generate_base_anchors
            base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
            shift_x = torch.arange(0, feat_w, device=device) * stride
            shift_y = torch.arange(0, feat_h, device=device) * stride
            sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
            anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

            cls_out = rpn_cls[0].permute(1, 2, 0).reshape(-1, 2)
            reg_out = rpn_reg[0].permute(1, 2, 0).reshape(-1, 4)

            labels, bbox_targets, mask = build_rpn_targets(
                anchors.detach(), gt_boxes[0], gt_labels[0],
                img_h[0].item(), img_w[0].item(), cfg
            )

            loss = rpn_loss(cls_out, reg_out, labels, bbox_targets, mask, cfg)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iter_count % 100 == 0:
                logger.info(f"iter {iter_count} lr={lr:.6f} loss={loss.item():.4f}")

            iter_count += 1

            if iter_count % 10000 == 0:
                save_checkpoint(model, optimizer, iter_count, f"{output_dir}/rpn_{iter_count}.pth")
