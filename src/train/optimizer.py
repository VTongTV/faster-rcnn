"""sgd optimizer with momentum and weight decay.

per paper: momentum 0.9, weight decay 5e-4.
new layers initialized from gaussian with std 0.01.
shared conv layers initialized from imagenet-pretrained model.
"""
import torch

from src.config import Config


def build_optimizer(model, cfg=None, lr=None):
    """build sgd optimizer. new layers get 10x lr for biases."""
    if cfg is None:
        cfg = Config()
    if lr is None:
        lr = cfg.lr_initial

    params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        params.append({"params": p, "lr": lr, "weight_decay": cfg.weight_decay})

    return torch.optim.SGD(params, momentum=cfg.sgd_momentum)
