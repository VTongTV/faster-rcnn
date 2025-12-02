# Architecture

## Overview

Faster R-CNN combines a Region Proposal Network (RPN) and a Fast R-CNN detector into a single unified network that shares convolutional features.

## Components

### Backbone

Two backbone options:
- **ZF**: 5 conv layers, 256-d feature maps, stride 16
- **VGG-16**: 13 conv layers, 512-d feature maps, stride 16

The last shared conv layer outputs feature maps at stride 16 relative to the input image.

### Region Proposal Network (RPN)

Slides a 3x3 conv window over the backbone feature map:
1. 3x3 conv reduces to 256-d (ZF) or 512-d (VGG), followed by ReLU
2. Two sibling 1x1 convs: cls (2k channels) and reg (4k channels)
3. k=9 anchors per location (3 scales x 3 ratios)

### Anchors

- 3 scales: 128, 256, 512 pixels
- 3 ratios: 0.5, 1.0, 2.0 (1:2, 1:1, 2:1)
- COCO adds a 4th scale (64), k=12

### Proposal Layer

1. Decode RPN reg output using bbox parameterization
2. Clip proposals to image boundary
3. Filter cross-boundary anchors (training only)
4. NMS at IoU 0.7
5. Keep top-N: 2000 (train), 300 (test)

### Fast R-CNN Head

1. RoI pooling: 6x6 output from each proposal
2. Two FC layers (fc6, fc7)
3. Two sibling heads: cls (num_classes) and reg (4 * num_classes)

### Bbox Parameterization

```
t_x = (x - x_a) / w_a     t*_x = (x* - x_a) / w_a
t_y = (y - y_a) / h_a     t*_y = (y* - y_a) / h_a
t_w = log(w / w_a)        t*_w = log(w* / w_a)
t_h = log(h / h_a)        t*_h = log(h* / h_a)
```

### 4-Step Alternating Training

1. Train RPN (ImageNet init, end-to-end)
2. Train Fast R-CNN with RPN proposals (ImageNet init, separate)
3. Re-init RPN from step 2 detector, freeze shared convs, fine-tune RPN-only layers
4. Fine-tune Fast R-CNN unique layers with shared convs fixed
