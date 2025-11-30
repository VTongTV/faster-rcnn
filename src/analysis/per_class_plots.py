"""plot per-class AP comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_per_class_ap(results, class_names=None, output_path="outputs/per_class_ap.png"):
    fig, ax = plt.subplots(figsize=(12, 4))
    for name, aps in results.items():
        classes = list(aps.keys())
        vals = [aps[c] for c in classes]
        ax.bar([f"{c}" for c in classes], vals, alpha=0.7, label=name)
    ax.set_xlabel("Class")
    ax.set_ylabel("AP")
    ax.set_title("Per-Class AP")
    ax.legend()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
