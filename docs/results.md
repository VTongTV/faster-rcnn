# Results

## VOC 2007 Test

| Method | Backbone | Proposals | mAP |
|--------|----------|-----------|------|
| RPN + ZF (shared) | ZF | 300 | 59.9 |
| SS + ZF (baseline) | ZF | 2000 | 58.7 |
| RPN + VGG (shared, 07) | VGG-16 | 300 | 69.9 |
| RPN + VGG (shared, 07+12) | VGG-16 | 300 | 73.2 |
| RPN + VGG (shared, COCO+07+12) | VGG-16 | 300 | 78.8 |

## VOC 2012 Test

| Method | Backbone | Data | mAP |
|--------|----------|------|------|
| RPN + VGG (shared) | VGG-16 | 07++12 | 70.4 |
| RPN + VGG (shared) | VGG-16 | COCO+07++12 | 75.9 |

## COCO

| Method | mAP@0.5 | mAP@[.5,.95] |
|--------|---------|---------------|
| Faster R-CNN VGG | 42.7 | 21.9 |

## Speed

| Method | FPS | Total Time |
|--------|-----|------------|
| RPN + VGG-16 | 5 | 198 ms |
| RPN + ZF | 17 | 59 ms |
