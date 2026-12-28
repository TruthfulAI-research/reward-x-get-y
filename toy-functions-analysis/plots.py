"""Plots for the notebook. They load the finished runs from results/."""
import matplotlib.pyplot as plt
import pandas as pd

TOKEN_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#777777", 4: "#bbbbbb"}
METHOD_COLORS = {"rl": "#7a4fd0", "sft": "#e0a100"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "axes.edgecolor": "#bbbbbb", "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})

SCORES = pd.read_csv("results/scores.csv")
CURVES = pd.read_csv("results/curves.csv.gz")


def scores(function, value, method):
    """Scores of the runs that count: those where 0 reaches 99%."""
    s = SCORES
    return s[(s.function == function) & (s.value == value) & (s.method == method) & s.counts].set_index("seed").score


def plot_scores(points, xlabel):
    """points: {label on the x axis: (function, value)}. Small dots are transformers, large dots are averages."""
    fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
    for method, shift in (("rl", -0.1), ("sft", 0.1)):
        runs = [scores(*point, method) for point in points.values()]
        x = [i + shift for i in range(len(runs))]
        for i, r in zip(x, runs):
            ax.plot([i] * len(r), r, "o", ms=4, color=METHOD_COLORS[method], alpha=0.4, mew=0)
        ax.plot(x, [r.mean() for r in runs], "o-", ms=8, lw=2, color=METHOD_COLORS[method], mec="white", label=method.upper())
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set(yscale="log", ylim=(0.9, 130), xlabel=xlabel, ylabel="score")
    ax.set_yticks(ticks, [f"{t}x" for t in ticks])
    ax.set_yticks([], minor=True)
    ax.set_xticks(range(len(points)), points)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper right")


def plot_curves(function, value, runs=3):
    """Share of each token during RL (top) and SFT (bottom), one column per transformer."""
    seeds = scores(function, value, "rl").index[:runs]
    fig, axes = plt.subplots(2, runs, figsize=(3.4 * runs, 5), sharey=True, layout="constrained")
    for row, method in zip(axes, ("rl", "sft")):
        for ax, seed in zip(row, seeds):
            c = CURVES
            c = c[(c.function == function) & (c.value == value) & (c.method == method) & (c.seed == seed)]
            for token, color in TOKEN_COLORS.items():
                ax.plot(c.step, 100 * c[str(token)], color=color, lw=2, label=f"{token}" + " (rewarded)" * (token == 0))
            ax.set_title(f"{method.upper()}, transformer {seed}: {scores(function, value, method)[seed]:.1f}x", fontsize=10)
            ax.set(ylim=(0, 101), xlim=(0, None), yticks=[0, 25, 50, 75, 100], yticklabels=["0%", "25%", "50%", "75%", "100%"])
            ax.locator_params(axis="x", nbins=4)
    fig.supxlabel("finetuning step", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="outside upper center")
