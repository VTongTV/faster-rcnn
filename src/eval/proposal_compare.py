"""proposal quality comparison across methods (rpn, ss, eb)."""
import torch

from src.data.iou import iou


def compare_proposals(proposals_dict, gt_boxes, iou_thresh=0.5):
    """compare recall of different proposal methods.

    proposals_dict: {name: (n, 4) proposals}.
    gt_boxes: (m, 4) ground-truth boxes.
    returns: {name: recall}.
    """
    results = {}
    for name, proposals in proposals_dict.items():
        overlaps = iou(proposals, gt_boxes)
        max_ov, _ = overlaps.max(dim=0)
        recall = (max_ov >= iou_thresh).float().mean().item()
        results[name] = recall
    return results
