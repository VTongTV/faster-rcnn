"""4-step alternating training per paper section 3.2.

step 1: train rpn, initialized from imagenet-pretrained model.
step 2: train fast r-cnn using proposals from step 1, also from imagenet.
step 3: use the detector from step 2 to initialize a new rpn. freeze shared
  conv layers, fine-tune only the rpn-specific layers.
step 4: keep shared conv layers fixed, fine-tune fast r-cnn unique layers.
"""
import logging

from src.config import Config
from src.train.train_rpn import train_rpn
from src.train.train_fast_rcnn import train_fast_rcnn

logger = logging.getLogger(__name__)


def freeze_backbone(model):
    for p in model.backbone.parameters():
        p.requires_grad = False


def unfreeze_backbone(model):
    for p in model.backbone.parameters():
        p.requires_grad = True


def alternating_steps_1_2(model, dataloader, cfg=None, output_dir="outputs"):
    """steps 1-2 of 4-step alternating training."""
    if cfg is None:
        cfg = Config()

    logger.info("step 1: train rpn")
    train_rpn(model, dataloader, cfg, output_dir=output_dir)

    logger.info("step 2: train fast r-cnn with rpn proposals")
    train_fast_rcnn(model, dataloader, cfg, output_dir=output_dir)

    return model


def alternating_steps_3_4(model, dataloader, cfg=None, output_dir="outputs"):
    """steps 3-4 of 4-step alternating training. now the two nets share conv layers."""
    if cfg is None:
        cfg = Config()

    logger.info("step 3: fine-tune rpn with shared conv layers frozen")
    freeze_backbone(model)
    train_rpn(model, dataloader, cfg, output_dir=output_dir)

    logger.info("step 4: fine-tune fast r-cnn with shared conv layers frozen")
    freeze_backbone(model)
    train_fast_rcnn(model, dataloader, cfg, output_dir=output_dir)

    unfreeze_backbone(model)
    return model
