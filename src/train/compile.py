"""torch.compile support for faster r-cnn models."""
import torch


def compile_model(model, mode="reduce-overhead"):
    """compile model with torch.compile if available."""
    if hasattr(torch, "compile"):
        return torch.compile(model, mode=mode)
    return model
