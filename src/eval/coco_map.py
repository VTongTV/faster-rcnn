"""coco-style mAP@[.5,.95] computation."""
import numpy as np


def coco_map(all_detections, all_gt, num_classes=81):
    """compute mAP averaged over iou thresholds from 0.5 to 0.95."""
    from src.eval.voc_map import voc_mAP
    thresholds = np.arange(0.5, 1.0, 0.05)
    aps = []
    for t in thresholds:
        mAP = voc_mAP(all_detections, all_gt, iou_thresh=t, num_classes=num_classes)
        aps.append(mAP)
    return np.mean(aps)
