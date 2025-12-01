"""plot anchor ablation results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_anchor_ablation(results, output_path="outputs/anchor_ablation.png"):
    fig, ax = plt.subplots()
    configs = list(results.keys())
    maps = [results[k] for k in configs]
    ax.bar(configs, maps)
    ax.set_ylabel("mAP")
    ax.set_title("Anchor Ablation")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
