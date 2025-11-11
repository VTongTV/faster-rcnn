"""learning rate schedule per paper section 3.2.

pascal voc: 0.001 for 60k iterations, then 0.0001 for 20k.
coco: 0.003 for 240k, then 0.0003 for 80k.
"""
from src.config import Config


def adjust_learning_rate(optimizer, iteration, cfg=None):
    """step lr decay. returns the current lr."""
    if cfg is None:
        cfg = Config()
    if iteration < 60000:
        lr = cfg.lr_initial
    else:
        lr = cfg.lr_decayed
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr
