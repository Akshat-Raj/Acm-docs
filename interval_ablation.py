"""Compare four local interval models on the same noisy inputs and FNO residuals."""
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from benchmark import train_net
from extended_forward import fit_fno
from extended_trust import features, noise
from metrics import aurc, coverage, interval_score, rel_l2


def design(field, viscosity, cnn_field, curvature, disagreement):
    columns = [features(field, viscosity)]
    if curvature:
        second_difference = np.roll(field, 1, axis=1) - 2 * field + np.roll(field, -1, axis=1)
        columns.append(np.log(.005 + abs(second_difference)).reshape(-1, 1))
    if disagreement:
        columns.append(np.log(.005 + abs(field - cnn_field)).reshape(-1, 1))
    return np.column_stack(columns)


def fitted_splits():
    torch.set_num_threads(2)
    rng = np.random.default_rng(7)
    with np.load("data/train.npz") as data:
        a, v, y = (data[key] for key in ("u0", "nu", "uT"))
    for split in ("low_nu", "random"):
        order = np.random.default_rng(0).permutation(len(v))
        if split == "low_nu":
            order = np.argsort(-v)
            order[:800] = rng.permutation(order[:800])
        fit, scale, cal, val = np.split(order, [600, 700, 800])
        args = a[fit], v[fit], y[fit]
        predict_fno = fit_fno(*args)[1]
        predict_cnn = train_net(*args, recurrent=False)
        groups = (scale, cal, val)
        predictions = []
        for ids in groups:
            x = noise(a[ids], rng)
            predictions.append((predict_fno(x, v[ids]), v[ids], predict_cnn(x, v[ids])))
        yield split, val, v[fit].min(), x, predictions, [y[ids] for ids in groups]


def calibration_components(predictions, targets, curvature, disagreement):
    ps, pc, pv = [p[0] for p in predictions]
    xs, xc, xv = [design(*p, curvature, disagreement) for p in predictions]
    log_residual = np.log(abs(ps - targets[0]) + 1e-5).ravel()
    model = Ridge(alpha=1).fit(xs, log_residual)
    cal_scale = np.exp(model.predict(xc)).reshape(pc.shape)
    return abs(pc - targets[1]) / cal_scale, np.exp(model.predict(xv)).reshape(pv.shape)


def calibrated_half_width(predictions, targets, curvature, disagreement):
    residuals, scale = calibration_components(predictions, targets, curvature, disagreement)
    return np.quantile(residuals, .90) * scale


def run():
    rows = []
    for split, _, _, _, predictions, targets in fitted_splits():
        pv = predictions[-1][0]
        truth = targets[-1]
        for name, curvature, disagreement in [
            ("existing", False, False), ("curvature", True, False),
            ("disagreement", False, True), ("both", True, True),
        ]:
            half = calibrated_half_width(predictions, targets, curvature, disagreement)
            lo, hi = pv - half, pv + half
            rows.append(dict(split=split, method=name, coverage=coverage(lo, hi, truth),
                             interval_score=interval_score(lo, hi, truth),
                             aurc=aurc(rel_l2(pv, truth), -half.mean(1)), mean_width=2*half.mean()))
    with Path("experiments/interval_ablation.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
