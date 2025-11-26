"""coco-style config: 4 scales, 80 classes."""
from src.config import Config


def coco_config():
    return Config(
        anchor_scales_coco=(64, 128, 256, 512),
        anchors_per_loc_coco=12,
        num_classes_coco=81,
        lr_initial=3e-3,
        lr_decayed=3e-4,
        lr_coco_iters=320_000,
        fast_rcnn_bg_thresh_lo_coco=0.0,
    )
