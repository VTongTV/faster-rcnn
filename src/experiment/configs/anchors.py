"""anchor settings ablation: paper table 6.

tests: 1 scale 1 ratio, 1 scale 3 ratios, 3 scales 1 ratio, 3 scales 3 ratios.
"""
from src.config import Config


def anchor_ablation_configs():
    return {
        "1s1r": Config(anchor_scales_pascal=(128,), anchor_ratios=(1.0,), anchors_per_loc=1),
        "1s3r": Config(anchor_scales_pascal=(128,), anchor_ratios=(0.5, 1.0, 2.0), anchors_per_loc=3),
        "3s1r": Config(anchor_scales_pascal=(128, 256, 512), anchor_ratios=(1.0,), anchors_per_loc=3),
        "3s3r": Config(anchor_scales_pascal=(128, 256, 512), anchor_ratios=(0.5, 1.0, 2.0), anchors_per_loc=9),
    }
