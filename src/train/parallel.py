"""multi-gpu support via dataparallel."""
import torch
import torch.nn as nn


def wrap_data_parallel(model, device_ids=None):
    """wrap model in dataparallel if multiple gpus available."""
    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))
    if len(device_ids) > 1:
        return nn.DataParallel(model, device_ids=device_ids)
    return model
