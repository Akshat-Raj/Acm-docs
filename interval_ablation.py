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


def run():
    torch.set_num_threads(2)
    rng = np.random.default_rng(7)
    with np.load("data/train.npz") as data:
        a, v, y = (data[key] for key in ("u0", "nu", "uT"))
    rows = []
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
        ps, pc, pv = [p[0] for p in predictions]
        log_residual = np.log(abs(ps - y[scale]) + 1e-5).ravel()
        for name, curvature, disagreement in [
            ("existing", False, False), ("curvature", True, False),
            ("disagreement", False, True), ("both", True, True),
        ]:
            xs, xc, xv = [design(*p, curvature, disagreement) for p in predictions]
            model = Ridge(alpha=1).fit(xs, log_residual)
            cal_scale = np.exp(model.predict(xc)).reshape(pc.shape)
            multiplier = np.quantile(abs(pc - y[cal]) / cal_scale, .90)
            half = multiplier * np.exp(model.predict(xv)).reshape(pv.shape)
            lo, hi = pv - half, pv + half
            rows.append(dict(split=split, method=name, coverage=coverage(lo, hi, y[val]),
                             interval_score=interval_score(lo, hi, y[val]),
                             aurc=aurc(rel_l2(pv, y[val]), -half.mean(1)), mean_width=2*half.mean()))
    with Path("experiments/interval_ablation.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
