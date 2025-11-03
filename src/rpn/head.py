"""rpn head: 3x3 conv + relu over the feature map, then two 1x1 convs.

cls outputs 2k channels (object / not-object scores per anchor).
reg outputs 4k channels (bbox deltas per anchor).
"""
import torch
import torch.nn as nn

from src.config import Config


class RPNHead(nn.Module):
    def __init__(self, in_channels, num_anchors=9, feature_dim=512, window_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, feature_dim, window_size, padding=window_size // 2)
        self.cls = nn.Conv2d(feature_dim, num_anchors * 2, 1)
        self.reg = nn.Conv2d(feature_dim, num_anchors * 4, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        t = torch.relu(self.conv(x))
        cls = self.cls(t)
        reg = self.reg(t)
        return cls, reg
