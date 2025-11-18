"""sliding window baseline: dense grid of boxes at multiple scales."""
import torch


def sliding_window_proposals(img_h, img_w, scales=(128, 256, 512), ratios=(0.5, 1.0, 2.0), stride=64):
    """generate dense sliding window proposals."""
    proposals = []
    for s in scales:
        for r in ratios:
            h = s * (r ** 0.5)
            w = s * (r ** -0.5)
            for y in range(0, img_h - int(h), stride):
                for x in range(0, img_w - int(w), stride):
                    proposals.append([x, y, x + w, y + h])
    return torch.tensor(proposals, dtype=torch.float32)
