"""Frozen-rule evaluation with three disjoint holdout folds and two training seeds."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmark import train_net
from extended_forward import fit_fno
from extended_trust import noise
from interval_ablation import calibration_components
from metrics import aurc, coverage, interval_score, rel_l2
from viscosity_calibration import METRICS, write_csv

GROUPS = ["Random", "All low", "Band 1", "Band 2", "Band 3", "Band 4"]
SEEDS = (11, 29)


def partitions(v):
    ranked = np.argsort(v)
    rng = np.random.default_rng(208)
    # Preserve the original four viscosity bands, with disjoint evaluation IDs per fold.
    low = [np.array_split(rng.permutation(band), 3) for band in np.split(ranked[:200], 4)]
    original_order = np.random.default_rng(0).permutation(len(v))
    random_folds = rng.permutation(original_order[:800])[:600].reshape(3, 200)
    for fold in range(3):
        low_groups = [band[fold] for band in low]
        for split, val in [("low", np.concatenate(low_groups)), ("random", random_folds[fold])]:
            pool = ranked[200:] if split == "low" else np.setdiff1d(ranked, val)
            fit, scale, cal = np.split(rng.permutation(pool), [600, 700])
            groups = {"Random" if split == "random" else "All low": np.arange(len(val))}
            if split == "low":
                for i, idx in enumerate(np.split(np.arange(len(val)), np.cumsum([len(g) for g in low_groups])[:-1])):
                    groups[f"Band {i+1}"] = idx
                assert v[val].max() < v[fit].min()
            assert len(np.unique(np.concatenate([fit, scale, cal, val]))) == 800 + len(val)
            yield fold+1, split, fit, scale, cal, val, groups


def plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, key, title in zip(axes.flat, METRICS, ["Pointwise coverage (%)", "Mean full width", "Interval score", "AURC"]):
        for method, offset, color in [("pooled", -.13, "#176884"), ("guarded", .13, "#b04820")]:
            for j, group in enumerate(GROUPS):
                values = np.array([r[key] for r in rows if r["method"] == method and r["group"] == group])
                if key == "coverage":
                    values *= 100
                x = j + offset
                ax.vlines(x, values.min(), values.max(), color=color)
                ax.scatter(x, values.mean(), color=color, marker="o" if method=="pooled" else "s",
                           label=method if j==0 else None)
        if key=="coverage":
            ax.axhline(90, color="#555", linestyle="--")
        ax.set(xticks=range(6), xticklabels=GROUPS, title=title)
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    fig.savefig(Path("experiments/figures/guard_validation.png"), dpi=160)
    plt.close(fig)


def run():
    torch.set_num_threads(2)
    with np.load("data/train.npz") as data:
        a, v, y = (data[k] for k in ("u0", "nu", "uT"))
    rows = []
    for fold, split, fit, scale, cal, val, groups in partitions(v):
        sets = [scale, cal, val]
        rng = np.random.default_rng(1000 + 2*fold + int(split=="random"))
        fields = [noise(a[idx], rng) for idx in sets]
        for seed in SEEDS:
            args = a[fit], v[fit], y[fit]
            fno = fit_fno(*args, seed=seed)[1]
            cnn = train_net(*args, recurrent=False, seed=seed)
            preds = [(fno(x, v[idx]), v[idx], cnn(x, v[idx])) for x, idx in zip(fields, sets)]
            residuals, local_scale = calibration_components(preds, [y[idx] for idx in sets], False, True)
            edges = np.quantile(v[cal], [.25, .50, .75])
            bins = np.searchsorted(edges, v[cal])
            factors = np.array([np.quantile(residuals[bins==b], .90) for b in range(4)])
            guarded = factors[np.searchsorted(edges, v[val])] * np.maximum(1, v[fit].min()/v[val])
            pred = preds[-1][0]
            for method, factor in [("pooled", np.full(len(val), np.quantile(residuals, .90))), ("guarded", guarded)]:
                half = local_scale*factor[:, None]
                for group, g in groups.items():
                    truth = y[val[g]]
                    lo, hi = pred[g]-half[g], pred[g]+half[g]
                    rows.append(dict(fold=fold, seed=seed, group=group, method=method, cases=len(g),
                                     coverage=coverage(lo,hi,truth), mean_width=2*half[g].mean(),
                                     interval_score=interval_score(lo,hi,truth),
                                     aurc=aurc(rel_l2(pred[g],truth), -half[g].mean(1))))
            print(f"Finished {split} fold {fold} seed {seed}", flush=True)
    assert len(rows)==72 and all(np.isfinite(r[k]) for r in rows for k in METRICS)
    write_csv("guard_validation.csv", rows)
    plot(rows)


if __name__ == "__main__":
    run()
