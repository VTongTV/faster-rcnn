"""fast r-cnn roi head: two fc layers + cls + reg.

the pooled roi features go through fc6 -> relu -> fc7 -> relu,
then two sibling output layers: classification and bbox regression.
"""
import torch
import torch.nn as nn

from src.config import Config


class RoIHead(nn.Module):
    def __init__(self, in_channels=512, cfg=None):
        super().__init__()
        if cfg is None:
            cfg = Config()
        self.cfg = cfg
        num_classes = cfg.num_classes_pascal
        roi_size = cfg.roi_pool_size

        self.fc6 = nn.Linear(in_channels * roi_size * roi_size, 4096)
        self.fc7 = nn.Linear(4096, 4096)
        self.cls_score = nn.Linear(4096, num_classes)
        self.bbox_pred = nn.Linear(4096, 4 * num_classes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)

        self._init_weights()

    def _init_weights(self):
        for m in [self.fc6, self.fc7, self.cls_score, self.bbox_pred]:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, pooled_features):
        """pooled_features: (n, c, pool_h, pool_w). returns cls_scores, bbox_deltas."""
        x = pooled_features.view(pooled_features.shape[0], -1)
        x = self.dropout(self.relu(self.fc6(x)))
        x = self.dropout(self.relu(self.fc7(x)))
        cls_scores = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)
        return cls_scores, bbox_deltas
