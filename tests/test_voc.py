"""unit tests for the voc xml parser and dataset.

builds a tiny synthetic voc tree in a temp dir, then checks the parser
fields and the dataset output shapes and labels.
"""
import tempfile
from pathlib import Path

import pytest
import torch

from src.data.voc import parse_voc_xml, VOCDataset
from src.data.splits import make_splits, read_split


@pytest.fixture
def voc_root():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        img_dir = root / "JPEGImages"
        ann_dir = root / "Annotations"
        set_dir = root / "ImageSets" / "Main"
        img_dir.mkdir()
        ann_dir.mkdir()
        (set_dir.parent).mkdir(parents=True, exist_ok=True)
        (set_dir).mkdir(parents=True, exist_ok=True)
        _write_synthetic(img_dir, ann_dir, "img1", 100, 80, [("person", 10, 20, 50, 60, 0), ("car", 30, 40, 70, 75, 1)])
        _write_synthetic(img_dir, ann_dir, "img2", 200, 150, [("person", 5, 5, 40, 40, 0)])
        yield root


def _write_synthetic(img_dir, ann_dir, stem, w, h, objs):
    from PIL import Image
    Image.new("RGB", (w, h)).save(img_dir / f"{stem}.jpg")
    xml = f"""<annotation>
  <filename>{stem}.jpg</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
"""
    for name, x1, y1, x2, y2, diff in objs:
        xml += f"""  <object><name>{name}</name><difficult>{diff}</difficult><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>
"""
    xml += "</annotation>"
    (ann_dir / f"{stem}.xml").write_text(xml)


def test_parse_voc_xml(voc_root):
    ann = parse_voc_xml(voc_root / "Annotations" / "img1.xml")
    assert ann["filename"] == "img1.jpg"
    assert ann["size"] == {"width": 100, "height": 80, "depth": 3}
    assert len(ann["objects"]) == 2
    o0 = ann["objects"][0]
    assert o0["name"] == "person"
    assert o0["bbox"] == {"xmin": 10, "ymin": 20, "xmax": 50, "ymax": 60}
    assert o0["difficult"] == 0
    assert ann["objects"][1]["difficult"] == 1


def test_voc_dataset_getitem(voc_root):
    classes = ["person", "car"]
    ds = VOCDataset(voc_root, classes=classes)
    assert len(ds) == 2
    img, boxes, labels, difficults = ds[0]
    assert img.shape[0] == 3
    assert boxes.shape == (2, 4)
    assert labels.tolist() == [1, 2]
    assert difficults.tolist() == [0, 1]
    assert torch.is_floating_point(img)
    assert boxes.dtype == torch.float32


def test_voc_dataset_class_filter(voc_root):
    ds = VOCDataset(voc_root, classes=["person"])
    _, boxes, labels, _ = ds[0]
    assert boxes.shape == (1, 4)
    assert labels.tolist() == [1]


def test_voc_dataset_empty_image(voc_root):
    _write_synthetic(voc_root / "JPEGImages", voc_root / "Annotations", "img3", 50, 50, [])
    ds = VOCDataset(voc_root, classes=["person", "car"])
    _, boxes, labels, _ = ds[2]
    assert boxes.shape == (0, 4)
    assert labels.shape == (0,)


def test_splits_round_trip(voc_root):
    make_splits(voc_root, ["img1"], ["img2"])
    train = read_split(voc_root, "train")
    val = read_split(voc_root, "val")
    assert train == ["img1"]
    assert val == ["img2"]


def test_image_size(voc_root):
    ds = VOCDataset(voc_root)
    assert ds.image_size(0) == (100, 80)
    assert ds.image_size(1) == (200, 150)
