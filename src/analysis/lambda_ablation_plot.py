"""plot lambda ablation results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_lambda_ablation(results, output_path="outputs/lambda_ablation.png"):
    fig, ax = plt.subplots()
    lambdas = sorted(results.keys())
    maps = [results[l] for l in lambdas]
    ax.plot(lambdas, maps, "o-")
    ax.set_xscale("log")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("mAP")
    ax.set_title("Lambda Ablation")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
