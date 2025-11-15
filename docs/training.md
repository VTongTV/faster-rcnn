# Training Design

## Overview

Faster R-CNN training follows the 4-step alternating training procedure from the paper (Section 3.2).

## 4-Step Alternating Training

1. **Step 1**: Train RPN. Initialize from ImageNet-pretrained model. Fine-tune end-to-end for the proposal task.
2. **Step 2**: Train Fast R-CNN using proposals from Step 1. Also initialize from ImageNet. The two nets do not share conv layers at this point.
3. **Step 3**: Use the detector from Step 2 to initialize a new RPN. Freeze shared conv layers. Fine-tune only RPN-specific layers. Now the two nets share conv layers.
4. **Step 4**: Keep shared conv layers fixed. Fine-tune Fast R-CNN unique layers. The result is a unified network.

## Hyperparameters

- SGD with momentum 0.9, weight decay 5e-4
- Pascal VOC: LR 0.001 for 60k iterations, then 0.0001 for 20k
- Image-centric sampling: each mini-batch from a single image
- RPN: 256 anchors per image, up to 1:1 positive:negative ratio
- Fast R-CNN: 64 ROIs per image, 25% positive / 75% negative

## Approximate Joint Training

An alternative that merges RPN and Fast R-CNN into one network. Faster (25-50% less time) but ignores gradient w.r.t. proposal box coordinates. The paper uses alternating training for all reported results.
