"""train fast r-cnn with selective search proposals."""
import torch
import torch.nn.functional as F
import logging

from src.config import Config
from src.train.optimizer import build_optimizer
from src.train.schedule import adjust_learning_rate
from src.roi.sampling import sample_rois
from src.roi.loss import fast_rcnn_loss
from src.data.iou import iou
from src.baseline.selective_search import selective_search

logger = logging.getLogger(__name__)


def train_with_ss(model, dataloader, cfg=None, max_iter=None, output_dir="outputs"):
    """train fast r-cnn head using selective search proposals."""
    if cfg is None:
        cfg = Config()
    if max_iter is None:
        max_iter = cfg.lr_pascal_iters

    model.train()
    optimizer = build_optimizer(model, cfg)

    iter_count = 0
    for epoch in range(1000):
        for images, gt_boxes, gt_labels, img_h, img_w in dataloader:
            if iter_count >= max_iter:
                return
            lr = adjust_learning_rate(optimizer, iter_count, cfg)
            proposals = selective_search(images[0], mode="fast")
            overlaps = iou(proposals, gt_boxes[0])
            sampled_idx, roi_labels, roi_targets = sample_rois(overlaps, gt_boxes[0], gt_labels[0], proposals, cfg)
            if sampled_idx.shape[0] == 0:
                continue
            sampled_proposals = proposals[sampled_idx]
            features = model.backbone(images)
            rois = torch.cat([torch.zeros(sampled_proposals.shape[0], 1), sampled_proposals], dim=1)
            pooled = model.roi_pool(features[0:1], rois)
            cls_out, reg_out = model.roi_head(pooled)
            cl, rl = fast_rcnn_loss(cls_out, reg_out, roi_labels, roi_targets)
            loss = cl + rl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            iter_count += 1
