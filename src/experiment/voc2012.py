"""voc 2012 dataset support."""
from src.data.voc import VOCDataset


def voc2012_dataset(root="data/VOCdevkit/VOC2012", split="train", classes=None):
    return VOCDataset(root, split, classes)
