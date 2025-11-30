"""plot recall vs iou curves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_recall_iou(results, output_path="outputs/recall_iou.png"):
    fig, ax = plt.subplots()
    for name, data in results.items():
        ious = sorted(data.keys())
        recalls = [data[t] for t in ious]
        ax.plot(ious, recalls, label=name)
    ax.set_xlabel("IoU Threshold")
    ax.set_ylabel("Recall")
    ax.set_title("Recall vs IoU")
    ax.legend()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
