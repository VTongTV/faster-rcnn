"""recall at iou metric for proposal evaluation."""
import torch

from src.data.iou import iou


def recall_at_iou(proposals, gt_boxes, iou_thresh=0.5):
    """compute recall: fraction of gt boxes covered by at least one proposal."""
    if gt_boxes.numel() == 0 or proposals.numel() == 0:
        return 0.0
    overlaps = iou(proposals, gt_boxes)
    max_ov, _ = overlaps.max(dim=0)
    return (max_ov >= iou_thresh).float().mean().item()
