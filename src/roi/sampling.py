"""roi sampling for fast r-cnn training.

sample 64 rois per image, 25% positive (iou >= 0.5) and 75% negative
(iou in [0.1, 0.5) on pascal, [0, 0.5) on coco). pad with negatives
if not enough positives.
"""
import torch

from src.config import Config
from src.anchors.encode_decode import encode_boxes


def sample_rois(overlaps, gt_boxes, gt_labels, rois, cfg=None):
    """sample rois and assign labels and bbox targets.

    overlaps: (n_rois, n_gt) iou matrix.
    gt_boxes: (n_gt, 4) ground-truth boxes.
    gt_labels: (n_gt,) ground-truth class labels.
    rois: (n_rois, 4) proposal boxes (xyxy).
    returns: sampled_indices, roi_labels, roi_bbox_targets.
    """
    if cfg is None:
        cfg = Config()
    batch_size = cfg.fast_rcnn_batch_size
    fg_ratio = cfg.fast_rcnn_fg_ratio
    fg_thresh = cfg.fast_rcnn_fg_thresh
    bg_thresh_hi = cfg.fast_rcnn_bg_thresh_hi
    bg_thresh_lo = cfg.fast_rcnn_bg_thresh_lo_pascal
    num_classes = cfg.num_classes_pascal

    max_overlaps, gt_assignment = overlaps.max(dim=1)
    labels = gt_labels[gt_assignment]

    fg_mask = max_overlaps >= fg_thresh
    bg_mask = (max_overlaps >= bg_thresh_lo) & (max_overlaps < bg_thresh_hi)

    n_fg = int(batch_size * fg_ratio)
    fg_indices = fg_mask.nonzero(as_tuple=True)[0]
    if fg_indices.numel() > n_fg:
        fg_indices = fg_indices[torch.randperm(fg_indices.numel())[:n_fg]]

    n_bg = batch_size - fg_indices.numel()
    bg_indices = bg_mask.nonzero(as_tuple=True)[0]
    if bg_indices.numel() > n_bg:
        bg_indices = bg_indices[torch.randperm(bg_indices.numel())[:n_bg]]

    sampled_indices = torch.cat([fg_indices, bg_indices])
    roi_labels = labels[sampled_indices].clone()
    roi_labels[fg_indices.numel():] = 0

    sampled_rois = rois[sampled_indices]
    matched_gt = gt_boxes[gt_assignment[sampled_indices]]
    deltas = encode_boxes(matched_gt, sampled_rois)

    roi_bbox_targets = torch.zeros(len(sampled_indices), 4 * num_classes, device=rois.device)
    for i in range(len(sampled_indices)):
        cls = roi_labels[i].item()
        if cls > 0:
            roi_bbox_targets[i, cls * 4:(cls + 1) * 4] = deltas[i]

    return sampled_indices, roi_labels, roi_bbox_targets
