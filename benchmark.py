"""Reproduce the CPU spatial-surrogate benchmark from the labeled training archive."""
import csv
import hashlib
import json
import platform
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


def polynomial_features(a, nu, stride):
    spectrum = np.fft.rfft(a)
    angles = np.arange(0, 128, stride) * (2j * np.pi / 128)
    values = []
    for k in range(1, 9):
        phase = spectrum[:, k, None] * np.exp(k * angles) / 64
        values.extend([phase.real.ravel(), phase.imag.ravel()])
    values.append(np.broadcast_to(np.log(nu[:, None]), phase.shape).ravel())
    columns = [np.ones_like(values[0])]
    for degree in range(1, 4):
        for indices in combinations_with_replacement(range(len(values)), degree):
            columns.append(np.prod([values[j] for j in indices], axis=0))
    return np.column_stack(columns)


class SpatialModel(nn.Module):
    def __init__(self, recurrent):
        super().__init__()
        self.recurrent = recurrent
        if recurrent:
            self.encoder = nn.LSTM(2, 20, batch_first=True, bidirectional=True)
            self.head = nn.Linear(40, 1)
        else:
            layers = []
            for i, dilation in enumerate([1, 2, 4, 8, 16, 32]):
                layers.extend([nn.Conv1d(2 if i == 0 else 16, 16, 3,
                                         padding=dilation, dilation=dilation,
                                         padding_mode="circular"), nn.GELU()])
            self.encoder = nn.Sequential(*layers)
            self.head = nn.Conv1d(16, 1, 1)

    def forward(self, field, viscosity):
        features = torch.stack([field, viscosity[:, None].expand_as(field)], dim=-1)
        if self.recurrent:
            # A periodic halo gives the recurrent model context across the seam.
            wrapped = torch.cat([features[:, -16:], features, features[:, :16]], dim=1)
            hidden, _ = self.encoder(wrapped)
            correction = self.head(hidden[:, 16:-16]).squeeze(-1)
        else:
            correction = self.head(self.encoder(features.transpose(1, 2))).squeeze(1)
        return field + correction


def train_net(a, v, y, recurrent, seed=0):
    torch.manual_seed(seed)
    model = SpatialModel(recurrent)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    mean, std = np.log(v).mean(), np.log(v).std()

    def inputs(a, v):
        return torch.Tensor(a), torch.Tensor((np.log(v) - mean) / std)

    x, nu = inputs(a, v)
    target = torch.Tensor(y)
    for epoch in range(30):
        if epoch == 22:
            optimizer.param_groups[0]["lr"] = 0.001
        for idx in torch.randperm(len(x)).split(32):
            pred = model(x[idx], nu[idx])
            loss = ((pred - target[idx]).square().mean(1) / target[idx].square().mean(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.inference_mode()
    def predict(a, v):
        return model(*inputs(a, v)).numpy()

    return predict


def run():
    torch.set_num_threads(2)
    path = Path("data/train.npz")
    with np.load(path) as d:
        a, v, y = (d[key] for key in ("u0", "nu", "uT"))
    splits = {"random": np.random.default_rng(0).permutation(len(v)),
              "low_nu": np.argsort(-v)}
    rows = []
    for split, order in splits.items():
        fit, val = order[:800], order[800:]
        noise = np.random.default_rng(1).normal(size=a[val].shape) * a[val].std(1)[:, None] * 0.01
        for name in ("copy", "cubic", "cnn", "bilstm"):
            start = perf_counter()
            if name == "copy":
                predict = lambda a, v: a
            elif name == "cubic":
                X = polynomial_features(a[fit], v[fit], 16)
                weights = np.linalg.solve(X.T @ X + 1e-5 * np.eye(X.shape[1]),
                                          X.T @ y[fit, ::16].ravel())
                def predict(a, v):
                    return np.concatenate([(polynomial_features(a[i:i+16], v[i:i+16], 1)
                                            @ weights).reshape(-1, 128) for i in range(0, len(a), 16)])
            else:
                predict = train_net(a[fit], v[fit], y[fit], name == "bilstm")
            fit_s = perf_counter() - start
            for condition, field in (("clean", a[val]), ("noise_1pct", a[val]+noise)):
                start = perf_counter()
                pred = predict(field, v[val])
                seconds = perf_counter() - start
                error = np.linalg.norm(pred-y[val], axis=1)/np.linalg.norm(y[val], axis=1)
                assert pred.shape == (200, 128) and np.isfinite(error).all()
                rows.append(dict(split=split, condition=condition, model=name,
                                 mean_rel_l2=error.mean(), median_rel_l2=np.median(error),
                                 fit_seconds=fit_s, predict_200_seconds=seconds))
            print(split, name, rows[-2]["mean_rel_l2"], flush=True)
    with open("benchmark_results.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    Path("benchmark_environment.json").write_text(json.dumps(dict(
        python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
        torch=torch.__version__, train_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    ), indent=2)+"\n")


if __name__ == "__main__":
    run()
