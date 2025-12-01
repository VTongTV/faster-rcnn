"""plot timing breakdown chart."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_timing_breakdown(results, output_path="outputs/timing_breakdown.png"):
    fig, ax = plt.subplots()
    names = list(results.keys())
    times = [results[n] for n in names]
    ax.barh(names, times)
    ax.set_xlabel("Time (ms)")
    ax.set_title("Timing Breakdown")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
