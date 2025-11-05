"""roi pooling and align using torchvision ops.

extracts fixed-size features from each proposal on the shared feature map.
output is (num_rois, channels, pool_h, pool_w).
"""
import torch
import torch.nn as nn
import torchvision.ops


class RoIPool(nn.Module):
    def __init__(self, output_size=6, spatial_scale=1.0 / 16):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, features, rois):
        """features: (b, c, h, w). rois: (n, 5) with (batch_idx, x1, y1, x2, y2)."""
        return torchvision.ops.roi_pool(features, rois, self.output_size, self.spatial_scale)


class RoIAlign(nn.Module):
    def __init__(self, output_size=6, spatial_scale=1.0 / 16, sampling_ratio=2):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio

    def forward(self, features, rois):
        return torchvision.ops.roi_align(features, rois, self.output_size, self.spatial_scale, self.sampling_ratio)
