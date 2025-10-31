# Data Pipeline

This document describes how the project loads and prepares PASCAL VOC 2007 data.

## Dataset layout

The project reads a VOC-style directory tree:

```
data/
  voc_subset/
    JPEGImages/     # jpg files
    Annotations/    # xml files, one per image
    ImageSets/
      Main/
        train.txt   # one stem per line
        val.txt
        test.txt
```

The subset holds two object classes (person, car) and about 500 images. A preparation script in `scripts/` builds the subset from a full VOC 2007 install. Run that script once before training.

## XML parser

`src/data/voc.py` parses each annotation XML into a dict with the filename, the image size, and a list of objects. Each object has a class name, a bounding box in xyxy pixel coordinates, and a difficult flag.

## VOCDataset

`VOCDataset` returns a tuple `(image, boxes, labels, difficults)`:

- `image`: a float tensor of shape `(3, H, W)`.
- `boxes`: a float tensor of shape `(N, 4)` in xyxy pixel coordinates on the original image.
- `labels`: a long tensor of shape `(N,)`, 1-indexed (1 = first class, 2 = second, ...).
- `difficults`: a long tensor of shape `(N,)`, 0 or 1.

Pass `classes=` to keep only objects of the listed classes. The dataset maps each class name to a 1-indexed label in the order you give.

## Splits

`src/data/splits.py` reads and writes `ImageSets/Main/<split>.txt` files. Each line is one image stem. Use it to load the train, val, and test stem lists.

## Transforms

`src/data/transforms.py` provides three transforms:

- `resize_to_short_side(img, boxes, short_side=600)`: scales the image so the shorter side equals 600, scales the boxes by the same factor, and returns the resized image, the new boxes, and the scale.
- `resize_boxes(boxes, scale)`: scales xyxy boxes by a scalar.
- `horizontal_flip(img, boxes)`: mirrors the image on x and swaps the box x-coordinates.

The paper rescales images so the shorter side is 600 pixels and keeps a single scale (no image pyramid). Multi-scale comes from the anchor pyramid, not from the data pipeline.

## IoU

`src/data/iou.py` computes a vectorized IoU matrix between two sets of boxes in xyxy format. It uses broadcasting over the box pairs and is the basis for anchor target assignment and mAP computation.

## Visualization

`src/viz/detection.py` draws bounding boxes on an image tensor and can save the figure. Use it to inspect raw annotations and model predictions.

## Statistics

`src/data/stats.py` counts per-class object instances across a set of annotations, without loading image pixels. Run it as a script with the Annotations directory as the argument.
