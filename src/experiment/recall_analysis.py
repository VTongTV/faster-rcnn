"""recall-to-iou analysis script."""
import torch
from src.eval.recall_iou import recall_at_iou
from src.data.iou import iou


def recall_iou_analysis(proposals, gt_boxes, iou_thresholds=None):
    """compute recall at multiple iou thresholds."""
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    return {t: recall_at_iou(proposals, gt_boxes, t) for t in iou_thresholds}
