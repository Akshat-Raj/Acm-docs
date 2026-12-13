"""The scoring formulas, so you can test your own work.

Use these on a validation set you keep aside from train.npz. The real test
answers are hidden. The formulas are the ones used for the final scoring.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

ALPHA = 0.10  # ranges should contain the truth 90% of the time


def rel_l2(pred, true):
    """Prediction error per sample (arrays of shape (n, 128)). Lower is better."""
    return np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)


def coverage(lower, upper, y):
    """Share of true values inside [lower, upper]. Aim for about 0.90."""
    return ((y >= lower) & (y <= upper)).mean()


def interval_score(lower, upper, y, alpha=ALPHA):
    """Range quality: width, plus a penalty whenever the truth is outside. Lower is better."""
    s = (upper - lower) + (2 / alpha) * (lower - y) * (y < lower) + (2 / alpha) * (y - upper) * (y > upper)
    return s.mean()


def aurc(errors, confidence):
    """Average error when the least confident samples are dropped first. Lower is better.
    Use confidence = -(average range width of the sample), so narrow = confident."""
    order = np.argsort(-confidence)
    risk = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return risk.mean()


def ood_auroc(is_unusual, ood_score):
    """How well ood_score separates unusual (1) from normal (0) samples.
    0.5 = guessing, 1.0 = perfect. Higher is better. You need your own labels."""
    return roc_auc_score(is_unusual, ood_score)


def nu_logerr(nu_hat, nu_true):
    """Average |log(nu_hat) - log(nu_true)|. 0.1 means about 10% off. Lower is better."""
    return np.mean(np.abs(np.log(np.clip(nu_hat, 1e-6, None)) - np.log(nu_true)))


def equation_score(found, truth):
    """Half for choosing the right terms, half for accurate coefficients (0 to 1, higher is better).
    Test it on equations you create yourself, where you know the truth."""
    chosen = {k for k, v in found.items() if abs(v) > 1e-8}
    true = set(truth)
    hits = len(chosen & true)
    f1 = 0.0 if hits == 0 else 2 * hits / (len(chosen) + len(true))
    err = np.mean([min(abs(found.get(k, 0.0) - v) / abs(v), 1.0) for k, v in truth.items()])
    return 0.5 * f1 + 0.5 * (1 - err)
