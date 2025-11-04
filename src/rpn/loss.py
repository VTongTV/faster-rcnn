"""smooth l1 loss from girshick 2015 (fast r-cnn).

for |x| < 1: 0.5 * x^2
for |x| >= 1: |x| - 0.5
matches the analytical formula and is the regression loss used by the
rpn and the fast r-cnn head.
"""
import torch
import torch.nn as nn


class SmoothL1Loss(nn.Module):
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta

    def forward(self, x):
        n = torch.abs(x)
        cond = n < self.beta
        loss = torch.where(cond, 0.5 * n ** 2 / self.beta, n - 0.5 * self.beta)
        return loss


def smooth_l1(x, beta=1.0):
    return SmoothL1Loss(beta)(x)


def smooth_l1_reduce(x, beta=1.0, reduction="mean"):
    loss = SmoothL1Loss(beta)(x)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def analytical_smooth_l1(x, beta=1.0):
    """element-wise analytical formula, used by tests."""
    n = abs(float(x))
    if n < beta:
        return 0.5 * n * n / beta
    return n - 0.5 * beta
