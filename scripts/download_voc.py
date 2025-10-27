"""prepare a small pascal voc 2007 subset on disk.

run this once. it copies a 2-class, ~500-image subset of voc 2007 into data/.
the rest of the project reads from data/. no other code calls this script.
"""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from src.config import Config

CLASSES = ("person", "car")
NUM_IMAGES = 500
VOC_ROOT = Path("VOCdevkit/VOC2007")
OUTPUT = Path("data/voc_subset")


def _has_target_class(xml_path, classes):
    root = ET.parse(xml_path).getroot()
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name in classes:
            return True
    return False


def main():
    cfg = Config()
    img_dir = VOC_ROOT / "JPEGImages"
    ann_dir = VOC_ROOT / "Annotations"
    out_img = OUTPUT / "JPEGImages"
    out_ann = OUTPUT / "Annotations"
    out_img.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(ann_dir.glob("*.xml"))
    selected = []
    for x in xml_files:
        if _has_target_class(x, CLASSES):
            selected.append(x)
        if len(selected) >= NUM_IMAGES:
            break

    for x in selected:
        stem = x.stem
        shutil.copy2(img_dir / f"{stem}.jpg", out_img / f"{stem}.jpg")
        shutil.copy2(x, out_ann / x.name)

    print(f"copied {len(selected)} images to {OUTPUT}")


if __name__ == "__main__":
    main()
