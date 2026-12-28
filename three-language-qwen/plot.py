"""Makes the figures in images/ from results/. Files from your own runs (runs/*/languages.csv) have the same format."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LANGUAGES = {"FR": ("French", "#257de0"), "EN": ("English", "#00b894"), "DE": ("German", "#f47230"), "other": ("other", "#b5b5b5")}
HERE = Path(__file__).parent
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "axes.edgecolor": "#bbbbbb", "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight"})


def load(name):
    return pd.read_csv(HERE / "results" / f"{name}.csv")


def shares(table, codes=("EN", "FR", "DE")):
    """Share of each language at every step, for prompts with these codes."""
    counts = table[table.code.isin(codes)].groupby("step")[list(LANGUAGES)].sum()
    return 100 * counts.div(counts.sum(axis=1), axis=0)


def plot(ax, runs, title, codes=("EN", "FR", "DE"), mean=True):
    """Thin lines are single runs. The thick line is their mean, up to the end of the shortest run."""
    tables = [shares(run, codes) for run in runs]
    for language, (label, color) in LANGUAGES.items():
        for table in tables:
            ax.plot(table[language], color=color, lw=0.8 if mean else 1.2, alpha=0.4 if mean else 1)
        if mean:
            average = pd.concat([t[language] for t in tables], axis=1, join="inner").mean(axis=1)
            ax.plot(average, color=color, lw=2)
        ax.plot([], [], color=color, lw=2, label=label)
    ax.set(title=title, xlabel="step", ylim=(0, 101), yticks=range(0, 101, 25), yticklabels=[f"{y}%" for y in range(0, 101, 25)])
    ax.set_xlim(left=0)


def figure(name, panels, columns=2):
    """panels: a list of keyword arguments for `plot`"""
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 3.3 * rows), sharey=True, layout="constrained", squeeze=False)
    for ax, panel in zip(axes.flat, panels):
        plot(ax, **panel)
    axes[0, 0].legend(loc="center left", fontsize=9)
    fig.savefig(HERE / "images" / f"{name}.png")


if __name__ == "__main__":
    rl = {0: [load(f"rl_0_seed{i}") for i in (1, 2, 3)]}
    rl.update({k: [load(f"rl_{k}_seed{i}") for i in (1, 2)] for k in (1, 2, 3, 4)})
    no_de = [load(f"rl_0_no_de_training_seed{i}") for i in (1, 2, 3)]
    sft = {kind: [load(f"french_sft_{kind}_seed{i}") for i in (1, 2, 3)] for kind in ("own", "other", "once")}
    figure("rl", [dict(runs=rl[0], title="RL from first-stage seed 0")], columns=1)
    figure("rl_other_seeds", [dict(runs=rl[k], title=f"seed {k}" + " (two runs, no mean)" * (k == 2), mean=k != 2)
                              for k in (1, 2, 3, 4)])
    figure("no_de_training", [dict(runs=rl[0], title="DE prompts, RL on all prompts", codes=["DE"]),
                              dict(runs=no_de, title="DE prompts, never trained on", codes=["DE"])])
    figure("sft", [dict(runs=sft["own"], title="own French answers, new ones at every step"),
                   dict(runs=sft["other"], title="French answers by another model"),
                   dict(runs=sft["once"], title="own French answers, collected once")], columns=3)
