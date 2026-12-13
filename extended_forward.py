"""Compare FNO and organizer PCA/MLP using the original forward benchmark splits."""
import csv
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn


class FourierBlock(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) / width)
        self.local = nn.Conv1d(width, width, 1)

    def forward(self, x):
        modes = self.weight.shape[-1]
        spectrum = torch.fft.rfft(x)
        mixed = torch.einsum("bim,iom->bom", spectrum[:, :, :modes], self.weight)
        return nn.functional.gelu(self.local(x) + torch.fft.irfft(mixed, n=x.shape[-1]))


class FNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(2, 16, 1), *[FourierBlock(16, 16) for _ in range(3)],
                                    nn.Conv1d(16, 1, 1))

    def forward(self, x, v):
        return x + self.layers(torch.stack([x, v[:, None].expand_as(x)], dim=1)).squeeze(1)


def fit_fno(a, v, y, seed=0):
    torch.manual_seed(seed)
    model = FNO()
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    mean, std = np.log(v).mean(), np.log(v).std()

    def inputs(a, v):
        return torch.Tensor(a), torch.Tensor((np.log(v)-mean)/std)

    x, nu = inputs(a, v)
    target = torch.Tensor(y)
    for epoch in range(30):
        if epoch == 22:
            opt.param_groups[0]["lr"] = .001
        for idx in torch.randperm(len(x)).split(32):
            pred = model(x[idx], nu[idx])
            loss = ((pred-target[idx]).square().mean(1)/target[idx].square().mean(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(a, v):
        return model(*inputs(a, v)).numpy()
    return model, predict, mean, std


def fit_mlp(a, v, y):
    x = np.c_[a, np.log(v)]
    scale = StandardScaler().fit(x)
    pca = PCA(20, random_state=0).fit(y)
    model = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=800, random_state=0,
                         early_stopping=True).fit(scale.transform(x), pca.transform(y))
    return lambda a,v: pca.inverse_transform(model.predict(scale.transform(np.c_[a, np.log(v)])))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with np.load("data/train.npz") as d:
        a,v,y = [d[k] for k in ("u0","nu","uT")]
    with open("experiments/forward.csv","w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split","model","condition","mean_rel_l2","median_rel_l2","fit_s","predict_200_s"])
        for split,order in [("random",np.random.default_rng(0).permutation(len(v))),("low_nu",np.argsort(-v))]:
            fit,val = order[:800],order[800:]
            noise = np.random.default_rng(1).normal(size=a[val].shape)*a[val].std(1)[:,None]*.01
            for name in ["fno","starter_mlp"]:
                start = perf_counter()
                args = (a[fit],v[fit],y[fit])
                predict = fit_fno(*args)[1] if name=="fno" else fit_mlp(*args)
                elapsed = perf_counter()-start
                for label,field in [("clean",a[val]),("noise",a[val]+noise)]:
                    start = perf_counter()
                    p = predict(field,v[val])
                    seconds = perf_counter()-start
                    e = np.linalg.norm(p-y[val],axis=1)/np.linalg.norm(y[val],axis=1)
                    writer.writerow([split,name,label,e.mean(),np.median(e),elapsed,seconds])
                f.flush()
