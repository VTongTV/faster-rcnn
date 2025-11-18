"""detection visualization script."""
import torch
import numpy as np


def draw_detections(image, boxes, scores, labels, class_names=None, score_thresh=0.5):
    """draw bounding boxes on an image. returns the image array."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()

    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image.astype(np.uint8))

    for box, score, label in zip(boxes, scores, labels):
        if score < score_thresh:
            continue
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="r", facecolor="none")
        ax.add_patch(rect)
        name = class_names[label] if class_names else str(label.item())
        ax.text(x1, y1, f"{name}: {score:.2f}", color="white", fontsize=8, bbox=dict(facecolor="red", alpha=0.5))

    return fig
