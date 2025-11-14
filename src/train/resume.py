"""checkpoint resume utility."""
import torch
from src.train.checkpoint import load_checkpoint


def resume_training(model, optimizer, checkpoint_path):
    """resume training from a checkpoint. returns the iteration to resume from."""
    return load_checkpoint(model, optimizer, checkpoint_path)
