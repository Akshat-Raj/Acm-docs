"""Check the format of your submission files.

    python check_submission.py submissions/team07

This checks names and shapes only. It does not give a score: use metrics.py
on your own validation data for that.
"""
import json
import sys

import numpy as np

ALLOWED_TERMS = ["1", "u", "u^2", "u_x", "u_xx", "u*u_x", "u^2*u_x", "u*u_xx", "u_xxx"]


def main(folder):
    problems = []

    try:
        p = np.load(f"{folder}/predictions.npz")
        missing = [k for k in ("pred", "lower", "upper", "ood_score") if k not in p]
        for k in missing:
            problems.append(f"predictions.npz is missing '{k}'")
        if not missing:
            for k in ("pred", "lower", "upper"):
                if p[k].shape != (400, 128):
                    problems.append(f"{k} must have shape (400, 128), found {p[k].shape}")
            if p["ood_score"].shape != (400,):
                problems.append(f"ood_score must have shape (400,), found {p['ood_score'].shape}")
            if not problems:
                if np.any(p["lower"] > p["upper"]):
                    problems.append("lower is bigger than upper somewhere")
                if not all(np.isfinite(p[k]).all() for k in p.files):
                    problems.append("predictions.npz contains NaN or infinite values")
    except Exception as e:
        problems.append(f"predictions.npz: {e}")

    try:
        nu = np.load(f"{folder}/nu_hat.npy")
        if nu.shape != (20,) or not np.isfinite(nu).all() or (nu <= 0).any():
            problems.append("nu_hat.npy must hold 20 positive numbers (shape (20,))")
    except Exception as e:
        problems.append(f"nu_hat.npy: {e}")

    try:
        with open(f"{folder}/equation.json") as f:
            equation = json.load(f)
        unknown = sorted(set(equation) - set(ALLOWED_TERMS))
        if unknown:
            problems.append(f"equation.json uses terms that are not allowed: {unknown}")
    except Exception as e:
        problems.append(f"equation.json: {e}")

    if problems:
        print("Problems found:")
        for q in problems:
            print(" -", q)
        sys.exit(1)
    print("The three files look fine.")
    print("Still to add before uploading: code, report.pdf, explanation.pdf, slides.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "submissions/team07")
