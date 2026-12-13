"""Check candidate PDE coefficients independently on the three noisy trajectories."""
import csv

import numpy as np


def integrated_terms(field, t):
    spectrum = np.fft.rfft(field)
    spectrum[:, 17:] = 0
    k = np.arange(spectrum.shape[1])
    u, ux, uxx, uxxx = [np.fft.irfft(spectrum * (1j * k)**order)
                         for order in range(4)]
    terms = np.stack([np.ones_like(u), u, u*u, ux, uxx, u*ux, u*u*ux,
                      u*uxx, uxxx], axis=-1)
    increments = (terms[1:] + terms[:-1]) * np.diff(t)[:, None, None] / 2
    integral = np.concatenate([np.zeros_like(terms[:1]), np.cumsum(increments, axis=0)])
    X = (integral[10:] - integral[:-10]).reshape(-1, terms.shape[-1])
    y = (u[10:] - u[:-10]).ravel()
    return X, y


def fit_trajectory(field, t):
    X, y = integrated_terms(field, t)
    return np.linalg.lstsq(X, y, rcond=None)[0]


if __name__ == "__main__":
    with np.load("data/discovery.npz") as data, open("discovery_results.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["recording", "1", "u", "u^2", "u_x", "u_xx", "u*u_x",
                         "u^2*u_x", "u*u_xx", "u_xxx"])
        for i, field in enumerate(data["u"], start=1):
            writer.writerow([i, *fit_trajectory(field, data["t"])])
