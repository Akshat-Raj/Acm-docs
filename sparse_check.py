"""Select equation terms by thresholding standardized effects on the fit recordings."""
import csv

import numpy as np

from discovery_check import integrated_terms


if __name__ == "__main__":
    data = np.load("data/discovery.npz")
    pairs = [integrated_terms(u, data["t"]) for u in data["u"]]
    terms = np.array(["1", "u", "u^2", "u_x", "u_xx", "u*u_x", "u^2*u_x", "u*u_xx", "u_xxx"])
    with open("experiments/sparse.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["held_recording", "threshold", "selected_terms", "relative_residual"])
        for i, (validation, truth) in enumerate(pairs):
            X, y = [np.concatenate([p[j] for h, p in enumerate(pairs) if h != i]) for j in (0, 1)]
            scales = np.linalg.norm(X, axis=0)
            normalized = X / scales
            for threshold in (0, .01, .03, .05):
                active = np.ones(len(terms), dtype=bool)
                while active.any():
                    coef = np.linalg.lstsq(normalized[:, active], y, rcond=None)[0]
                    keep = abs(coef) >= threshold * np.linalg.norm(y)
                    if keep.all():
                        break
                    active[active] = keep
                pred = validation[:, active] @ (coef / scales[active]) if active.any() else np.zeros_like(truth)
                error = np.linalg.norm(pred-truth)/np.linalg.norm(truth)
                writer.writerow([i+1, threshold, " ".join(terms[active]), error])
