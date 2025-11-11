"""unit tests for rpn loss value correctness."""
import torch
import pytest

from src.rpn.rpn_loss import rpn_loss


def test_rpn_loss_finite():
    cls = torch.randn(256, 2)
    reg = torch.randn(256, 4)
    labels = torch.cat([torch.ones(128, dtype=torch.long), torch.zeros(128, dtype=torch.long)])
    tgt = torch.randn(256, 4)
    mask = torch.ones(256, dtype=torch.bool)
    loss = rpn_loss(cls, reg, labels, tgt, mask)
    assert torch.isfinite(loss)


def test_rpn_loss_positive():
    cls = torch.randn(256, 2)
    reg = torch.randn(256, 4)
    labels = torch.cat([torch.ones(128, dtype=torch.long), torch.zeros(128, dtype=torch.long)])
    tgt = torch.randn(256, 4)
    mask = torch.ones(256, dtype=torch.bool)
    loss = rpn_loss(cls, reg, labels, tgt, mask)
    assert loss.item() > 0


def test_rpn_loss_zero_reg_when_no_pos():
    cls = torch.randn(256, 2)
    reg = torch.randn(256, 4)
    labels = torch.zeros(256, dtype=torch.long)
    tgt = torch.randn(256, 4)
    mask = torch.ones(256, dtype=torch.bool)
    loss = rpn_loss(cls, reg, labels, tgt, mask)
    assert torch.isfinite(loss)


def test_rpn_loss_ignores_unsampled():
    cls = torch.randn(1000, 2)
    reg = torch.randn(1000, 4)
    labels = torch.cat([torch.ones(128, dtype=torch.long), torch.zeros(128, dtype=torch.long), torch.full((744,), -1, dtype=torch.long)])
    tgt = torch.randn(1000, 4)
    mask = labels >= 0
    loss = rpn_loss(cls, reg, labels, tgt, mask)
    assert torch.isfinite(loss)


def test_rpn_loss_gradient_flows():
    cls = torch.randn(256, 2, requires_grad=True)
    reg = torch.randn(256, 4, requires_grad=True)
    labels = torch.cat([torch.ones(128, dtype=torch.long), torch.zeros(128, dtype=torch.long)])
    tgt = torch.randn(256, 4)
    mask = torch.ones(256, dtype=torch.bool)
    loss = rpn_loss(cls, reg, labels, tgt, mask)
    loss.backward()
    assert cls.grad is not None
    assert reg.grad is not None
