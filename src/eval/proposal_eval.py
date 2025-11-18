"""proposal evaluation: recall vs iou overlap with ground-truth boxes."""
import torch

from src.data.iou import iou


def evaluate_proposals(proposals, gt_boxes, iou_thresholds=None):
    """compute recall at various iou thresholds for different proposal counts."""
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    n_proposals = [100, 300, 1000, 2000]

    results = {}
    overlaps = iou(proposals, gt_boxes)

    for n in n_proposals:
        n = min(n, proposals.shape[0])
        top_ov = overlaps[:n]
        max_ov, _ = top_ov.max(dim=0)
        for t in iou_thresholds:
            recall = (max_ov >= t).float().mean().item()
            results[(n, t)] = recall

    return results
