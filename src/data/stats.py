"""compute class distribution stats over a voc annotation set.

counts per-class object instances and prints them. does not load images.
"""
import argparse
from collections import Counter
from pathlib import Path

from src.data.voc import parse_voc_xml


def class_distribution(ann_dir):
    counts = Counter()
    num_images = 0
    for xml in sorted(Path(ann_dir).glob("*.xml")):
        num_images += 1
        ann = parse_voc_xml(xml)
        for obj in ann["objects"]:
            counts[obj["name"]] += 1
    return counts, num_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ann_dir", help="path to the VOC Annotations directory")
    args = ap.parse_args()
    counts, n = class_distribution(args.ann_dir)
    print(f"images: {n}")
    print(f"objects: {sum(counts.values())}")
    for name, c in counts.most_common():
        print(f"  {name}: {c}")


if __name__ == "__main__":
    main()
