"""Diagnose interval misses by viscosity and at individual grid positions."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from interval_ablation import calibrated_half_width, fitted_splits
from metrics import aurc, coverage, interval_score, rel_l2

OUT = Path("experiments")
FIG = OUT / "figures"


def save_table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def band_plot(rows, fit_min):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained")
    for ax, key, title in zip(axes.flat, ["mean_rel_l2", "coverage", "mean_width", "interval_score"],
                              ["Field error · relative L2", "Pointwise coverage (%)",
                               "Mean full interval width", "Mean interval score"]):
        for r in rows:
            value = r[key] * (100 if key == "coverage" else 1)
            ax.plot([r["nu_min"], r["nu_max"]], [value, value], color="#176884", lw=3)
            ax.plot(r["nu_median"], value, "o", color="#176884")
        ax.axvline(fit_min, color="#ac4d22", ls=":", lw=2)
        if key == "coverage":
            ax.axhline(90, color="#444444", ls="--", lw=1)
        ax.set(title=title, xlabel="Viscosity ν")
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Lowest 200 viscosities · 50 fields per band")
    fig.savefig(FIG / "viscosity_bands.png", dpi=160)
    plt.close(fig)


def field_plot(split, case, initial, truth, pred, half, gap):
    grid = np.arange(len(truth))
    err = abs(pred - truth)
    miss = err > half
    worst = np.argmax(err - half)
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    top.plot(grid, initial, color="#777777", ls=":", label="Noisy initial field")
    top.fill_between(grid, pred-half, pred+half, color="#83caca", alpha=.65, label="90% interval")
    top.plot(grid, truth, color="#202532", label="True final field")
    top.plot(grid, pred, color="#116480", ls="--", label="FNO prediction")
    top.scatter(grid[miss], truth[miss], color="#ba4821", s=12, label="Outside interval", zorder=4)
    top.set_ylabel("Field value")
    top.legend(ncols=3, fontsize=8)
    bottom.plot(grid, err, color="#ba4821", label="Absolute FNO error")
    bottom.plot(grid, half, color="#116480", label="Interval half-width")
    bottom.plot(grid, gap, color="#595275", ls=":", label="FNO–CNN disagreement")
    bottom.axvline(worst, color="#555555", alpha=.6, ls="--", label=f"Largest miss · {worst}")
    bottom.set(xlabel="Spatial grid index around the ring", ylabel="Field units", xlim=(0,127))
    bottom.legend(ncols=2, fontsize=8)
    fig.suptitle(f"{split.replace('_',' ')} holdout · training archive case {case}")
    fig.savefig(FIG / f"worked_{split}.png", dpi=160)
    plt.close(fig)


def run():
    FIG.mkdir(exist_ok=True)
    with (OUT / "interval_ablation.csv").open() as f:
        reference = {r["split"]: r for r in csv.DictReader(f) if r["method"] == "disagreement"}
    bands, examples = [], []
    for split, ids, fit_min, initial, predictions, targets in fitted_splits():
        pred, nu, cnn = predictions[-1]
        truth = targets[-1]
        half = calibrated_half_width(predictions, targets, False, True)
        lo, hi = pred-half, pred+half
        errors = rel_l2(pred, truth)
        stats = dict(coverage=coverage(lo, hi, truth), interval_score=interval_score(lo, hi, truth),
                     mean_width=2*half.mean(), aurc=aurc(errors, -half.mean(1)))
        for key, value in stats.items():
            np.testing.assert_allclose(value, float(reference[split][key]), rtol=1e-5)
        if split == "low_nu":
            for n, group in enumerate(np.array_split(np.argsort(nu), 4), 1):
                bands.append(dict(band=n, cases=len(group), nu_min=nu[group].min(), nu_max=nu[group].max(),
                                  nu_median=np.median(nu[group]), fit_min=fit_min, mean_rel_l2=errors[group].mean(),
                                  coverage=coverage(lo[group], hi[group], truth[group]), mean_width=2*half[group].mean(),
                                  interval_score=interval_score(lo[group], hi[group], truth[group])))
            band_plot(bands, fit_min)
        q = .9 if split == "low_nu" else .5
        i = np.argmin(abs(errors - np.quantile(errors, q)))
        err = abs(truth[i]-pred[i])
        gap = abs(pred[i]-cnn[i])
        miss = err > half[i]
        j = np.argmax(err-half[i])
        examples.append(dict(split=split, case=int(ids[i]), error_quantile=q, nu=nu[i], rel_l2=errors[i],
                             missed_points=miss.sum(), above_upper=(truth[i]>hi[i]).sum(),
                             below_lower=(truth[i]<lo[i]).sum(), worst_index=j, truth=truth[i,j], pred=pred[i,j],
                             worst_error=err[j], worst_half_width=half[i,j], worst_disagreement=gap[j],
                             median_disagreement=np.median(gap), median_half_width=np.median(half[i])))
        field_plot(split, ids[i], initial[i], truth[i], pred[i], half[i], gap)
    save_table("viscosity_bands.csv", bands)
    save_table("worked_cases.csv", examples)


if __name__ == "__main__":
    run()
