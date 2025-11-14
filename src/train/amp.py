"""amp mixed precision training utilities."""
import torch
from torch.cuda.amp import GradScaler, autocast


class AMPWrapper:
    """wraps a training step with automatic mixed precision."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.scaler = GradScaler(enabled=enabled)

    def forward(self, model, images):
        with autocast(enabled=self.enabled):
            return model(images)

    def backward(self, loss, optimizer):
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)
        self.scaler.update()
