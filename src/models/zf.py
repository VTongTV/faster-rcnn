"""zeiler-fergus backbone. 5 conv layers, stride 16, 256-d output.

the last shared conv layer is conv5. used as the feature extractor
for the rpn and fast r-cnn head.
"""
import torch
import torch
import torch.nn as nn


class ZFBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, 7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(96, 256, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(256, 384, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def load_pretrained(self, state_dict_path):
        """load pretrained zf weights from a local file. only loads matching keys."""
        sd = torch.load(state_dict_path, map_location="cpu", weights_only=True)
        model_sd = self.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in model_sd and v.shape == model_sd[k].shape:
                model_sd[k] = v
                loaded += 1
        self.load_state_dict(model_sd)
        return loaded

    def forward(self, x):
        return self.features(x)

    def out_channels(self):
        return 256
