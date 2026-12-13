"""Starter code: a simple first model and a valid submission.

What it does
  1. Loads the data and saves a plot of a few training samples (samples.png).
  2. Trains a simple model (PCA + small neural network) and prints how well
     it does on examples it did not train on.
  3. Writes the submission files to submissions/team07/.
     Parts you have not built yet (ranges, ood_score, nu_hat, equation) get
     placeholder values so the files are always complete.

How to run (from this folder):   python starter.py
It is only a starting point: replace the model and fill in the placeholders.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
TEAM = "team07"


def rel_l2(pred, true):
    """Relative error per sample: size of the error / size of the true answer."""
    return np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)


def write_submission(folder, pred, lower=None, upper=None, ood_score=None,
                     nu_hat=None, equation=None):
    """Save the three submission files. Anything you leave out gets a placeholder."""
    os.makedirs(folder, exist_ok=True)
    lower = pred if lower is None else lower          # placeholder: zero-width range
    upper = pred if upper is None else upper
    ood_score = np.zeros(len(pred)) if ood_score is None else ood_score
    nu_hat = np.full(20, 0.03) if nu_hat is None else nu_hat
    equation = {} if equation is None else equation

    assert pred.shape == lower.shape == upper.shape == (400, 128)
    assert ood_score.shape == (400,) and nu_hat.shape == (20,)
    assert np.all(lower <= upper)

    np.savez(os.path.join(folder, "predictions.npz"),
             pred=pred, lower=lower, upper=upper, ood_score=ood_score)
    np.save(os.path.join(folder, "nu_hat.npy"), nu_hat)
    with open(os.path.join(folder, "equation.json"), "w") as f:
        json.dump(equation, f)
    print("Submission files saved to", folder)
    print("Next: python check_submission.py", folder)


def main():
    train = np.load(os.path.join(DATA_DIR, "train.npz"))
    test = np.load(os.path.join(DATA_DIR, "test_inputs.npz"))
    x, u0, nu, uT = train["x"], train["u0"], train["nu"], train["uT"]
    print("training starts:", u0.shape, "| test starts:", test["u0"].shape)

    # Plot three training examples: the start (t = 0) and the result (t = 1).
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, i in zip(axes, range(3)):
        ax.plot(x, u0[i], label="start u0 (t = 0)")
        ax.plot(x, uT[i], label="result uT (t = 1)")
        ax.set_title(f"example {i}, nu = {nu[i]:.3f}")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("samples.png")
    print("Plot saved to samples.png")

    # Model input = start state + log(nu). Output = result state.
    X = np.c_[u0, np.log(nu)]
    X_test = np.c_[test["u0"], np.log(test["nu"])]

    # Keep 200 of the 1000 examples aside to check the model on unseen data.
    idx = np.random.default_rng(0).permutation(len(X))
    fit, val = idx[:800], idx[800:]

    scaler = StandardScaler().fit(X[fit])
    pca = PCA(20).fit(uT[fit])          # compress each result to 20 numbers
    mlp = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=800, random_state=0,
                       early_stopping=True)
    mlp.fit(scaler.transform(X[fit]), pca.transform(uT[fit]))

    def predict(A):
        return pca.inverse_transform(mlp.predict(scaler.transform(A)))

    print(f"Error on unseen examples, 'no change' guess: {rel_l2(u0[val], uT[val]).mean():.3f}")
    print(f"Error on unseen examples, this model:        {rel_l2(predict(X[val]), uT[val]).mean():.3f}")
    print("(lower is better; your model must beat the 'no change' guess)")

    write_submission(os.path.join("submissions", TEAM), predict(X_test))


if __name__ == "__main__":
    main()
