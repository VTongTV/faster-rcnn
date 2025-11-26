"""nms threshold analysis: sweep nms iou from 0.3 to 0.9."""
from src.config import Config


def nms_threshold_configs():
    return {f"nms_{t}": Config(rpn_nms_thresh=t) for t in [0.3, 0.5, 0.7, 0.9]}
