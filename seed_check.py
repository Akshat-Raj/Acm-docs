"""Repeat the two leading operators on the fixed benchmark splits."""
import csv

import numpy as np
import torch

from benchmark import train_net
from extended_forward import fit_fno
from metrics import rel_l2


if __name__=="__main__":
    torch.set_num_threads(2)
    d=np.load("data/train.npz")
    a,v,y=[d[k] for k in ("u0","nu","uT")]
    with open("experiments/seeds.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["split","seed","model","clean","noise_1pct"])
        for split,order in [("random",np.random.default_rng(0).permutation(len(v))),("low_nu",np.argsort(-v))]:
            fit,val=order[:800],order[800:]
            noise=np.random.default_rng(1).normal(size=a[val].shape)*a[val].std(1)[:,None]*.01
            for seed in (1,2):
                for name in ("cnn","fno"):
                    args=(a[fit],v[fit],y[fit])
                    predict=train_net(*args,False,seed) if name=="cnn" else fit_fno(*args,seed)[1]
                    w.writerow([split,seed,name,*[rel_l2(predict(x,v[val]),y[val]).mean()
                                                  for x in (a[val],a[val]+noise)]])
                    f.flush()
