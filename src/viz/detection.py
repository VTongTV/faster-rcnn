"""draw bounding boxes on an image and save or show the result.

used to inspect voc annotations and model predictions.
"""
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw_boxes(img, boxes, labels=None, ax=None, title=None):
    """draw boxes on a (c,h,w) image tensor. returns the matplotlib axes."""
    if ax is None:
        fig, ax = plt.subplots(1)
    ax.imshow(img.permute(1, 2, 0).numpy())
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = b.tolist()
        w = x2 - x1
        h = y2 - y1
        ax.add_patch(Rectangle((x1, y1), w, h, fill=False, edgecolor="red", linewidth=2))
        if labels is not None:
            ax.text(x1, y1, str(int(labels[i].item())), color="yellow", fontsize=10)
    if title is not None:
        ax.set_title(title)
    ax.axis("off")
    return ax


def save_figure(path, dpi=100):
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def show():
    plt.show()
