# Faster R-CNN with PyTorch

A from-scratch PyTorch re-implementation of Faster R-CNN (Ren, He, Girshick, Sun 2015) for PASCAL VOC 2007 object detection, with ZF and VGG-16 backbones.

## Overview

Faster R-CNN is a single, unified network with two modules:

- A Region Proposal Network (RPN) that shares the backbone convolutional features and outputs rectangular object proposals with objectness scores.
- A Fast R-CNN detector that classifies the RPN proposals and refines their bounding boxes.

The RPN slides a small network over the backbone feature map and predicts proposals relative to a pyramid of reference boxes (anchors). This replaces external proposal methods like Selective Search and lets the two modules share computation.

## Architecture

- Backbones: ZF (5 conv, 256-d RPN feature) and VGG-16 (13 conv, 512-d RPN feature). The last shared conv layer has total stride 16.
- RPN: a 3x3 conv over the feature map, then two 1x1 convs (classification with 2k channels, regression with 4k channels). k = 9 anchors per location on PASCAL.
- Anchors: 3 scales (128, 256, 512) x 3 ratios (0.5, 1.0, 2.0). COCO adds a 64 scale for k = 12.
- RoI head: RoI pooling at 6x6, two FC layers, then a classification head (num_classes) and a regression head (4 * num_classes).
- Training: 4-step alternating training. SGD with momentum 0.9 and weight decay 5e-4. LR 1e-3 for 60k iterations, then 1e-4 for 20k on PASCAL VOC.

## Results Targets (PASCAL VOC 2007 test)

| Config | mAP | Source |
|--------|-----|--------|
| RPN + ZF shared, 300 proposals | 59.9 | Table 1 |
| RPN + VGG shared, 07 data, 300 proposals | 69.9 | Table 2 |
| RPN + VGG shared, 07+12 data, 300 proposals | 73.2 | Table 2 |
| RPN + VGG shared, COCO+07+12, 300 proposals | 78.8 | Table 2 |

## Reference

Ren, S., He, K., Girshick, R., Sun, J. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks." PAMI 2015.

## Usage

```bash
# Train with 4-step alternating training
python -m src.train.alternating --config configs/vgg16_voc07.yaml

# Evaluate
python -m src.eval.inference --checkpoint outputs/checkpoint.pth

# Run experiments
python -m src.experiment.runner --config configs/vgg16_voc07.yaml
```

## License

MIT
