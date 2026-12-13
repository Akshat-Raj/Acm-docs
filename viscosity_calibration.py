"""Compare pooled and viscosity-aware interval calibration on paired fields."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from interval_ablation import calibration_components, fitted_splits
from metrics import aurc, coverage, interval_score, rel_l2

OUT = Path("experiments")
METRICS = ("coverage", "mean_width", "interval_score", "aurc")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows):
    groups = ["Random", "All low", "Band 1", "Band 2", "Band 3", "Band 4"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for ax, key, title in zip(axes.flat, METRICS, ["Pointwise coverage (%)", "Mean interval width",
                                                  "Interval score", "AURC"]):
        for method, marker, color, offset in [("pooled", "o", "#176884", -.15),
                                               ("quartiles", "^", "#6c628f", 0),
                                               ("guarded", "s", "#ab481d", .15)]:
            values = {r["group"]: r[key] for r in rows if r["method"] == method}
            points = np.array([values[g] for g in groups])
            ax.scatter(np.arange(len(groups))+offset, points*(100 if key=="coverage" else 1),
                       marker=marker, color=color, label=method, s=42)
        if key=="coverage":
            ax.axhline(90, color="#555", ls="--")
        ax.set(xticks=range(len(groups)), xticklabels=groups, title=title)
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=3, frameon=False)
    fig.savefig(OUT / "figures" / "viscosity_calibration.png", dpi=160)
    plt.close(fig)


def run():
    rows, calibration = [], []
    with (OUT / "interval_ablation.csv").open() as f:
        reference = {r["split"]: r for r in csv.DictReader(f) if r["method"]=="disagreement"}
    with (OUT / "viscosity_bands.csv").open() as f:
        bands = list(csv.DictReader(f))
    for split, ids, fit_min, _, predictions, targets in fitted_splits():
        residuals, scale = calibration_components(predictions, targets, False, True)
        pred, nu, _ = predictions[-1]
        cal_nu = predictions[1][1]
        edges = np.quantile(cal_nu, [.25, .50, .75])
        cal_bin = np.searchsorted(edges, cal_nu)
        factors = []
        for b in range(4):
            mask = cal_bin == b
            q = np.quantile(residuals[mask], .9)
            factors.append(q)
            calibration.append(dict(split=split, quartile=b+1, cases=mask.sum(), fit_min=fit_min,
                                    cal_min=cal_nu[mask].min(), cal_max=cal_nu[mask].max(), multiplier=q))
        local = np.array(factors)[np.searchsorted(edges, nu)]
        guard = np.maximum(1, fit_min/nu)
        groups = {"Random" if split=="random" else "All low": np.arange(len(ids))}
        if split=="low_nu":
            groups.update({f"Band {i}": g for i,g in enumerate(np.array_split(np.argsort(nu),4),1)})
        truth = targets[-1]
        for method, factor in [("pooled", np.full(len(ids),np.quantile(residuals,.9))),
                               ("quartiles",local), ("guarded",local*guard)]:
            half = scale*factor[:,None]
            for name,g in groups.items():
                lo, hi = pred[g]-half[g], pred[g]+half[g]
                row = dict(group=name, method=method, cases=len(g), coverage=coverage(lo,hi,truth[g]),
                           mean_width=2*half[g].mean(), interval_score=interval_score(lo,hi,truth[g]),
                           aurc=aurc(rel_l2(pred[g],truth[g]), -half[g].mean(1)))
                if method=="pooled":
                    historical = bands[int(name[-1])-1] if name.startswith("Band") else reference[split]
                    for key in METRICS:
                        if key in historical:
                            np.testing.assert_allclose(row[key],float(historical[key]),rtol=1e-5)
                rows.append(row)
    write_csv("viscosity_calibration.csv", rows)
    write_csv("viscosity_calibration_factors.csv", calibration)
    plot(rows)


if __name__ == "__main__":
    run()
