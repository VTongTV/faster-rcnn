"""train/val/test split utilities for voc.

reads voc-style ImageSets/Main/<split>.txt files. each line is
"stem difficulty_flag". returns a sorted list of stems.
"""
from pathlib import Path


def read_split(root, split="train", split_dir="ImageSets/Main"):
    p = Path(root) / split_dir / f"{split}.txt"
    stems = []
    for line in p.read_text().strip().splitlines():
        parts = line.split()
        stems.append(parts[0])
    return sorted(stems)


def make_splits(root, train_stems, val_stems, test_stems=None, split_dir="ImageSets/Main"):
    out = Path(root) / split_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, stems in (("train", train_stems), ("val", val_stems)):
        if stems is None:
            continue
        _write_split(out / f"{name}.txt", stems)
    if test_stems is not None:
        _write_split(out / "test.txt", test_stems)


def _write_split(path, stems):
    path.write_text("\n".join(sorted(stems)) + "\n")
