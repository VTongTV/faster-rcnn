"""plot mAP vs proposal count."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_map_vs_proposals(results, output_path="outputs/map_proposals.png"):
    fig, ax = plt.subplots()
    for name, data in results.items():
        ns = sorted(data.keys())
        maps = [data[n] for n in ns]
        ax.plot(ns, maps, "o-", label=name)
    ax.set_xlabel("Proposals")
    ax.set_ylabel("mAP")
    ax.set_title("mAP vs Proposal Count")
    ax.legend()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
