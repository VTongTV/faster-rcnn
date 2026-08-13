# Faster R-CNN from Scratch

A from-scratch PyTorch reimplementation of Faster R-CNN (Ren, He, Girshick, Sun 2015) for PASCAL VOC and COCO object detection.

<p align="center">
  <img src="assets/architecture.svg" alt="Faster R-CNN pipeline" width="820">
</p>

Faster R-CNN merges region proposal and object detection into one network. A Region Proposal Network (RPN) shares the backbone convolutional features and outputs object proposals. A Fast R-CNN detector classifies those proposals and refines their bounding boxes. No external proposal method required.

---

## Architecture

The network has two branches that share convolutional features:

1. **RPN** — slides a 3×3 conv over the feature map, predicts objectness (cls: 2k) and box deltas (reg: 4k) per anchor
2. **Fast R-CNN** — pools each proposal into a fixed 6×6 feature, passes through two FC layers, then classifies (cls: 21) and regresses (reg: 84)

<p align="center">
  <img src="assets/rpn-head.svg" alt="RPN head architecture" width="680">
</p>

### Anchor Pyramid

At each feature map position, k=9 reference anchors cover 3 scales and 3 aspect ratios. Multi-scale comes from anchors, not image pyramids.

<p align="center">
  <img src="assets/anchor-pyramid.svg" alt="Anchor pyramid: 3 scales x 3 ratios" width="480">
</p>

| Scale | Ratios | Count |
|-------|--------|-------|
| 128² | 1:2, 1:1, 2:1 | 3 |
| 256² | 1:2, 1:1, 2:1 | 3 |
| 512² | 1:2, 1:1, 2:1 | 3 |

COCO adds a 64² scale → k=12.

### Bounding Box Parameterization

The 4 deltas (tx, ty, tw, th) parameterize the transform from anchor to predicted box (paper eq. 2):

<p align="center">
  <img src="assets/bbox-parameterization.svg" alt="Bounding box parameterization" width="620">
</p>

```
tx = (x - xa) / wa     ty = (y - ya) / ha
tw = log(w / wa)       th = log(h / ha)
```

Encode then decode returns the input box.

### Proposal Layer

The RPN output goes through decode → clip → NMS → top-N:

<p align="center">
  <img src="assets/proposal-layer.svg" alt="Proposal layer pipeline" width="700">
</p>

| Step | Count | Notes |
|------|-------|-------|
| All anchors | ~20,000 | H/16 × W/16 × 9 |
| After clip | ~6,000 | remove cross-boundary anchors |
| After NMS (0.7) | ~2,000 | rank by objectness score |
| Top-N (train) | 2,000 | feed to Fast R-CNN |
| Top-N (test) | 300 | evaluate at 100, 300, 1000 |

## Training

### 4-Step Alternating Training

The paper uses a pragmatic 4-step procedure to share features between RPN and Fast R-CNN:

<p align="center">
  <img src="assets/training-steps.svg" alt="4-step alternating training" width="680">
</p>

| Step | What | Init | Tune |
|------|------|------|------|
| 1 | Train RPN | ImageNet pretrained | end-to-end |
| 2 | Train Fast R-CNN | ImageNet pretrained | RPN proposals, separate conv |
| 3 | Fine-tune RPN | Step 2 detector | freeze shared, tune RPN layers |
| 4 | Fine-tune Fast R-CNN | Step 3 | freeze shared, tune Fast R-CNN layers |

After step 4, the two modules share convolutional features.

### Loss

The RPN multi-task loss (paper eq. 1):

<p align="center">
  <img src="assets/loss-computation.svg" alt="RPN multi-task loss" width="680">
</p>

```
L = (1/N_cls) Σ L_cls(p_i, p*_i) + λ (1/N_reg) Σ p*_i · L_reg(t_i, t*_i)
```

- **L_cls**: log loss (2-class softmax, object vs not-object)
- **L_reg**: smooth L1, active only for positive anchors (p*_i = 1)
- **N_cls = 256** (mini-batch size), **N_reg ≈ 2400** (anchor locations)
- **λ = 10** balances the two terms

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | 5×10⁻⁴ |
| LR (PASCAL) | 1×10⁻³ for 60k, then 1×10⁻⁴ for 20k |
| LR (COCO) | 3×10⁻³ for 240k, then 3×10⁻⁴ for 80k |
| RPN batch size | 256 anchors per image |
| RPN pos:neg ratio | up to 1:1 |
| RPN fg threshold | IoU ≥ 0.7 |
| RPN bg threshold | IoU < 0.3 |
| NMS threshold | 0.7 |
| Fast R-CNN batch | 64 RoIs per image |
| Fast R-CNN fg ratio | 25% |
| Fast R-CNN fg threshold | IoU ≥ 0.5 |
| Fast R-CNN bg range | [0.1, 0.5) on PASCAL |
| Image short side | 600 pixels |

## Results

Target mAP values from the paper:

<p align="center">
  <img src="assets/results.svg" alt="Results: VOC 2007 mAP" width="700">
</p>

### VOC 2007 Test (mAP @ IoU 0.5)

| Config | Proposals | mAP | Source |
|--------|-----------|-----|--------|
| SS + ZF (baseline) | 2000 | 58.7 | Table 1 |
| RPN + ZF shared | 300 | 59.9 | Table 1 |
| RPN + VGG-16 shared, 07 data | 300 | 69.9 | Table 2 |
| RPN + VGG-16 shared, 07+12 data | 300 | 73.2 | Table 2 |
| RPN + VGG-16 shared, COCO+07+12 | 300 | 78.8 | Table 2 |

### VOC 2012 Test (mAP @ IoU 0.5)

| Config | mAP | Source |
|--------|-----|--------|
| RPN + VGG-16 shared, 07++12 | 70.4 | Table 3 |
| RPN + VGG-16 shared, COCO+07++12 | 75.9 | Table 3 |

### COCO test-dev

| Metric | Value |
|--------|-------|
| mAP@0.5 | 42.7 |
| mAP@[0.5:0.95] | 21.9 |

### Speed

| Backbone | FPS | Total time |
|----------|-----|------------|
| ZF | 17 | 59 ms |
| VGG-16 | 5 | 198 ms |

Shared conv features make proposals nearly free (~10 ms).

## Project Structure

```
├── src/
│   ├── config.py              # all architecture constants
│   ├── data/
│   │   ├── voc.py             # VOC dataset loader
│   │   ├── transforms.py      # image preprocessing
│   │   ├── splits.py          # train/val/test splits
│   │   └── iou.py             # IoU computation
│   ├── anchors/
│   │   ├── generate.py        # anchor generation (3 scales × 3 ratios)
│   │   ├── encode_decode.py   # bbox parameterization (eq. 2)
│   │   └── targets.py         # anchor label assignment
│   ├── rpn/
│   │   ├── head.py            # 3×3 conv + cls/reg 1×1 convs
│   │   ├── loss.py            # multi-task loss (eq. 1)
│   │   ├── targets.py         # RPN target computation
│   │   └── proposal.py        # decode → clip → NMS → top-N
│   ├── roi/
│   │   ├── pooling.py         # RoI pool/align (6×6 output)
│   │   ├── head.py            # FC6, FC7, cls, reg
│   │   ├── loss.py            # Fast R-CNN multi-task loss
│   │   └── sampling.py        # RoI sampling (64, 25%/75%)
│   ├── models/
│   │   ├── zf.py              # ZF backbone (5 conv, 256-d)
│   │   ├── vgg16.py           # VGG-16 backbone (13 conv, 512-d)
│   │   └── faster_rcnn.py     # full Faster R-CNN model
│   ├── train/
│   │   ├── alternating.py     # 4-step alternating training
│   │   ├── joint.py           # approximate joint training
│   │   ├── optimizer.py       # SGD + momentum + weight decay
│   │   ├── schedule.py        # LR schedule (60k + 20k)
│   │   └── checkpoint.py      # save/resume checkpoints
│   ├── eval/
│   │   ├── voc_map.py         # VOC mAP at IoU 0.5
│   │   ├── coco_map.py        # COCO mAP at multiple IoU
│   │   ├── recall_iou.py      # proposal recall vs IoU
│   │   └── inference.py       # end-to-end evaluation
│   ├── baseline/
│   │   ├── selective_search.py # SS baseline
│   │   ├── edge_boxes.py      # EdgeBoxes baseline
│   │   └── sliding_window.py  # dense window baseline
│   ├── experiment/
│   │   ├── runner.py           # experiment runner
│   │   ├── run_ablation.py     # anchor/lambda/NMS ablations
│   │   └── configs/            # ablation configurations
│   └── viz/
│       ├── detection.py        # detection visualization
│       └── demo.py             # inference demo
├── tests/                      # pytest test suite
├── assets/                     # SVG diagrams
├── configs/                    # YAML experiment configs
├── scripts/                    # data/weight download scripts
└── requirements.txt
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download VOC 2007 data (run once)
python scripts/download_voc.py

# Download pretrained weights (run once)
python scripts/download_weights.py

# Train with 4-step alternating training
python -m src.train.alternating --config configs/vgg16_voc07.yaml

# Evaluate
python -m src.eval.inference --checkpoint outputs/checkpoint.pth

# Run ablation experiments
python -m src.experiment.runner --config configs/ablation_anchors.yaml
```

## Ablation Experiments

The codebase reproduces the paper's ablation studies:

- **Shared vs unshared** conv features (stop after step 2)
- **cls disabled** at test time (random proposals, no NMS)
- **reg disabled** at test time (proposals become anchor boxes)
- **Anchor settings**: 1s1r, 1s3r, 3s1r, 3s3r (paper table 6)
- **Lambda**: {0.1, 1, 10, 100} (paper table 7)
- **Proposal count**: 100, 300, 1000, 6000, 2000 at test time
- **Dense window** vs RPN + Fast R-CNN (paper table 8)
- **COCO-to-VOC** transfer: train COCO, evaluate VOC (paper table 9)

## Implementation Notes

- All architecture constants live in `src/config.py`. No hardcoded dimensions elsewhere.
- Backbones (ZF, VGG-16) built from scratch. torchvision models serve for weight initialization only.
- No pre-built RPN, Faster R-CNN, or detection model from any library.
- Multi-scale comes from anchors only. No image pyramids.
- PyTorch autograd handles backpropagation. No manual backward passes.

## Reference

Ren, S., He, K., Girshick, R., Sun, J. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks." PAMI 2015. arXiv:1506.01497.

## License

MIT
