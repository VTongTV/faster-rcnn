"""vgg-16 backbone. 13 conv layers, stride 16, 512-d output.

conv layers split into blocks by maxpool. the last shared conv layer
is conv5_3. used as the feature extractor for the rpn and fast r-cnn.
"""
import torch
import torch.nn as nn


class VGG16Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def load_pretrained(self, state_dict_path):
        """load pretrained vgg16 weights from a local file. only loads matching conv keys."""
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
        return 512
