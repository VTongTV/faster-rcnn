"""4-step alternating training per paper section 3.2.

step 1: train rpn, initialized from imagenet-pretrained model.
step 2: train fast r-cnn using proposals from step 1, also from imagenet.
at this point the two nets do not share conv layers.
"""
import logging

from src.config import Config
from src.train.train_rpn import train_rpn
from src.train.train_fast_rcnn import train_fast_rcnn

logger = logging.getLogger(__name__)


def alternating_steps_1_2(model, dataloader, cfg=None, output_dir="outputs"):
    """steps 1-2 of 4-step alternating training."""
    if cfg is None:
        cfg = Config()

    logger.info("step 1: train rpn")
    train_rpn(model, dataloader, cfg, output_dir=output_dir)

    logger.info("step 2: train fast r-cnn with rpn proposals")
    train_fast_rcnn(model, dataloader, cfg, output_dir=output_dir)

    return model
