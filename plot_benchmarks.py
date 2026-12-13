"""Render the knowledge-transfer figures using only committed benchmark tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "figures"
SPLITS = ("random", "low_nu")
COLORS = ("#126782", "#ae4825")


def read(path):
    with (ROOT / path).open(newline="") as source:
        return list(csv.DictReader(source))


def forward_figures():
    rows = read("benchmark_results.csv") + read("experiments/forward.csv")
    scores = {(r["model"], r["split"], r["condition"] != "clean"): float(r["mean_rel_l2"])
              for r in rows}
    names = ["copy", "cubic", "starter_mlp", "bilstm", "cnn", "fno"]
    values = np.array([[scores[name, split, noisy] for split in SPLITS for noisy in (False, True)]
                       for name in names])
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    ax.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=values.max())
    ax.set_xticks(range(4), ["Random\nclean", "Random\n1% noise", "Low viscosity\nclean", "Low viscosity\n1% noise"])
    ax.set_yticks(range(6), ["Persistence", "Cubic regression", "PCA + MLP", "Spatial BiLSTM", "Circular CNN", "FNO"])
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.4f}", ha="center", va="center", color="white" if value > .35 else "#152737")
    ax.set_title("Mean relative L2 error  ·  lower is better", loc="left", pad=14)
    fig.savefig(OUT / "forward.png", dpi=160)
    plt.close(fig)

    seeds = {(m, s, 0): scores[m, s, False] for m in ("cnn", "fno") for s in SPLITS}
    for r in read("experiments/seeds.csv"):
        seeds[r["model"], r["split"], int(r["seed"])] = float(r["clean"])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained", sharey=True)
    for ax, split, title in zip(axes, SPLITS, ("Random holdout", "Low-viscosity holdout")):
        for model, marker, color in zip(("cnn", "fno"), ("o", "s"), COLORS):
            ax.scatter(range(3), [seeds[model, split, i] for i in range(3)],
                       marker=marker, color=color, label=model.upper(), s=50)
        ax.set(xticks=range(3), xlim=(-.4, 2.4), xlabel="Training seed", title=title)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Clean mean relative L2 error")
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "seeds.png", dpi=160)
    plt.close(fig)


def interval_figure():
    rows = read("experiments/interval_ablation.csv")
    rows += [r for r in read("experiments/intervals.csv") if r["method"] == "constant"]
    methods = ("constant", "existing", "curvature", "disagreement", "both")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("coverage", "interval_score", "aurc"),
                                 ("Coverage (%)", "Interval score", "AURC")):
        for split, label, marker, offset, color in zip(SPLITS, ("Random", "Low viscosity"),
                                                      ("o", "s"), (-.12, .12), COLORS):
            data = {r["method"]: float(r[metric]) for r in rows if r["split"] == split}
            x = np.array([data[m] for m in methods])
            if metric == "coverage":
                x *= 100
            ax.scatter(x, np.arange(5)+offset, color=color, marker=marker, label=label, s=45)
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(5), ["Constant width", "Existing features", "+ Curvature", "+ Disagreement", "+ Both"])
    axes[0].set_ylim(4.5, -.5)
    axes[0].axvline(90, color="#333333", linewidth=1, linestyle="--")
    axes[0].set(xlim=(60, 95), xlabel="Dashed line = 90% target")
    for ax in axes[1:]:
        ax.set_xlabel("Lower is better")
        ax.set_xlim(left=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(OUT / "intervals.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    forward_figures()
    interval_figure()
