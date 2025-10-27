"""pascal voc xml parser and dataset.

parse_voc_xml returns a dict of the annotation. VOCDataset returns
(image, boxes, labels, difficults). boxes are xyxy pixel coords on the
original image. labels are 1-indexed.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from torch.utils.data import Dataset


def parse_voc_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    name = root.findtext("filename")
    size_el = root.find("size")
    size = None
    if size_el is not None:
        size = {
            "width": int(size_el.findtext("width")),
            "height": int(size_el.findtext("height")),
            "depth": int(size_el.findtext("depth")),
        }
    objects = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        bbox = {
            "xmin": float(bnd.findtext("xmin")),
            "ymin": float(bnd.findtext("ymin")),
            "xmax": float(bnd.findtext("xmax")),
            "ymax": float(bnd.findtext("ymax")),
        }
        difficult_el = obj.find("difficult")
        difficult = int(difficult_el.text) if difficult_el is not None else 0
        objects.append({
            "name": obj.findtext("name"),
            "bbox": bbox,
            "difficult": difficult,
        })
    return {"filename": name, "size": size, "objects": objects}


def _load_image_tensor(path):
    import numpy as np
    from PIL import Image
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    return torch.from_numpy(arr).permute(2, 0, 1).float()


class VOCDataset(Dataset):
    def __init__(self, root, image_dir="JPEGImages", ann_dir="Annotations", stems=None, classes=None):
        self.root = Path(root)
        self.image_dir = self.root / image_dir
        self.ann_dir = self.root / ann_dir
        self.classes = classes
        if stems is None:
            stems = [p.stem for p in sorted(self.ann_dir.glob("*.xml"))]
        self.stems = sorted(stems)
        self.class_to_idx = {}
        if classes is not None:
            self.class_to_idx = {c: i + 1 for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.stems)

    def _filter_classes(self, objects):
        if self.classes is None:
            return objects
        return [o for o in objects if o["name"] in self.classes]

    def __getitem__(self, idx):
        stem = self.stems[idx]
        ann = parse_voc_xml(self.ann_dir / f"{stem}.xml")
        img = _load_image_tensor(self.image_dir / ann["filename"])
        objs = self._filter_classes(ann["objects"])
        boxes = []
        labels = []
        difficults = []
        for o in objs:
            b = o["bbox"]
            boxes.append([b["xmin"], b["ymin"], b["xmax"], b["ymax"]])
            if o["name"] not in self.class_to_idx:
                self.class_to_idx[o["name"]] = len(self.class_to_idx) + 1
            labels.append(self.class_to_idx[o["name"]])
            difficults.append(o["difficult"])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.long)
        difficults = torch.tensor(difficults, dtype=torch.long)
        return img, boxes, labels, difficults

    def image_size(self, idx):
        stem = self.stems[idx]
        ann = parse_voc_xml(self.ann_dir / f"{stem}.xml")
        s = ann["size"]
        return s["width"], s["height"]
