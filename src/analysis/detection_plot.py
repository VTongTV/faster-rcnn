"""plot detection examples on images."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def plot_detections(image, boxes, labels, scores=None, output_path="outputs/detection_example.png"):
    fig, ax = plt.subplots(1)
    ax.imshow(image)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                  linewidth=1, edgecolor="r", facecolor="none")
        ax.add_patch(rect)
        txt = str(labels[i])
        if scores is not None:
            txt += f" {scores[i]:.2f}"
        ax.text(x1, y1, txt, color="r", fontsize=8)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
