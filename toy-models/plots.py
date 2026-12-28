"""Small plotting helpers for the notebooks."""
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#777777", 4: "#777777"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "axes.edgecolor": "#bbbbbb", "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight"})


def panels(n, height=3.6):
    return plt.subplots(1, n, figsize=(5.2 * n, height), sharey=True, layout="constrained", squeeze=False)


def plot_shares(ax, tables, title="", tokens=None, log_y=False, log_x=True):
    """Share of each token during finetuning. Give one table, or several for the average of all runs. Then tokens
    0 and 1 also get a band that covers all runs but the highest and the lowest."""
    tables = tables if isinstance(tables, list) else [tables]
    for token in tokens if tokens is not None else tables[0].columns:
        runs = 100 * pd.concat([t[token] for t in tables], axis=1, keys=range(len(tables)))
        color, style = COLORS.get(token, "#777777"), "--" if token == 4 else "-"
        ax.plot(runs.index + log_x, runs.mean(axis=1), color=color, ls=style, lw=2, label=f"{token}" + " (rewarded)" * (token == 0))
        if len(tables) > 2 and token in (0, 1):
            ordered = runs.apply(sorted, axis=1, result_type="expand")
            ax.fill_between(runs.index + log_x, ordered[1], ordered[len(tables) - 2], color=color, alpha=0.15, lw=0)
    ax.set(title=title, xlabel="finetuning step")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set(yscale="log", ylim=(0.05, 130), yticks=[0.1, 1, 10, 100], yticklabels=["0.1%", "1%", "10%", "100%"])
    else:
        ax.set(ylim=(0, 102), yticks=[0, 25, 50, 75, 100], yticklabels=["0%", "25%", "50%", "75%", "100%"])

