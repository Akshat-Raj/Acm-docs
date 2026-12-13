"""Case-separated interval calibration, proxy OOD detection, and IG sanity check."""
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from extended_forward import FNO, fit_fno
from metrics import aurc, coverage, interval_score, rel_l2


def features(p,v):
    slope = np.abs(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1))/2
    return np.stack([np.log(.005+slope),np.broadcast_to(np.log(v[:,None]),p.shape),
                     np.abs(p)],axis=-1).reshape(-1,3)


def spectrum(a):
    power = np.abs(np.fft.rfft(a))**2
    bands = [power[:,lo:hi].sum(1) for lo,hi in [(1,3),(3,5),(5,9),(9,17),(17,33),(33,65)]]
    return np.log(np.maximum(np.stack(bands,axis=1)/power[:,1:].sum(1)[:,None],1e-12))


def noise(a,rng):
    return a + .01*a.std(1)[:,None]*rng.normal(size=a.shape)


def ig(model,a,z):
    x = torch.Tensor(a[None])
    alphas = torch.linspace(.5/128,1-.5/128,128)
    path = (alphas[:,None]*x).requires_grad_()
    target = model(path,torch.full((128,),float(z)))[:,64]
    grad = torch.autograd.grad(target.sum(),path)[0]
    result = (grad.mean(0)*x[0]).detach().numpy()
    with torch.no_grad():
        delta = (model(x,torch.Tensor([z]))-model(0*x,torch.Tensor([z])))[0,64].item()
    return result,abs(result.sum()-delta)


def draw_maps(rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="330" viewBox="0 0 720 330"><rect width="100%" height="100%" fill="white"/>']
    for j,(label,trained,random) in enumerate(rows):
        center=85+150*j
        scale=48/max(abs(np.concatenate([trained,random])))
        svg.append(f'<text x="24" y="{center-53}">{label} | output at grid point 64</text>')
        svg.append(f'<path d="M24 {center}h660" stroke="gray"/>')
        for color,values in [("darkorange",random),("navy",trained)]:
            points=" ".join(f"{24+i*5.18:.1f},{center-v*scale:.1f}" for i,v in enumerate(values))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    svg.append('<text x="24" y="323">Spatial index 0–127 (left to right). Navy = trained. Orange = randomized.</text></svg>')
    Path("experiments/attributions.svg").write_text("".join(svg))


if __name__=="__main__":
    torch.set_num_threads(2)
    rng=np.random.default_rng(7)
    d=np.load("data/train.npz")
    a,v,y=[d[k] for k in ("u0","nu","uT")]
    with open("experiments/intervals.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["split","method","coverage","interval_score","aurc","mean_width"])
        for split in ("low_nu","random"):
            order=np.random.default_rng(0).permutation(len(v))
            if split=="low_nu":
                order=np.argsort(-v)
                order[:800]=rng.permutation(order[:800])
            fit,scale,cal,val=np.split(order,[600,700,800])
            model,predict,mu,sd=fit_fno(a[fit],v[fit],y[fit])
            def noisy_prediction(ids):
                return predict(noise(a[ids],rng),v[ids])
            ps,pc,pv=map(noisy_prediction,(scale,cal,val))
            reg=Ridge(alpha=1).fit(features(ps,v[scale]),np.log(abs(ps-y[scale])+1e-5).ravel())
            def local(p,v):
                return np.exp(reg.predict(features(p,v))).reshape(p.shape)
            for name in ("constant","local"):
                sc=1 if name=="constant" else local(pc,v[cal])
                sv=np.ones_like(pv) if name=="constant" else local(pv,v[val])
                half=sv*np.quantile(abs(pc-y[cal])/sc,.9)
                lo,hi=pv-half,pv+half
                w.writerow([split,name,coverage(lo,hi,y[val]),interval_score(lo,hi,y[val]),
                            aurc(rel_l2(pv,y[val]),-half.mean(1)),2*half.mean()])
    # Use the random-split fit cases as the reference population.
    ref=spectrum(noise(a[fit],rng))
    cov=LedoitWolf().fit(ref)
    def scores(a,vv):
        spectral=cov.mahalanobis(spectrum(a))/ref.shape[1]
        viscosity=np.maximum(np.log(v[fit].min()/vv),0)
        return spectral,viscosity,spectral+10*viscosity
    normal=noise(a[val],rng)
    phase=rng.uniform(0,2*np.pi,size=(len(val),1))
    shifted=normal+.15*normal.std(1)[:,None]*np.sin(2*np.pi*12*np.arange(128)/128+phase)
    with open("experiments/ood.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["proxy_shift","spectral_auc","viscosity_auc","combined_auc"])
        tilted=np.fft.rfft(a[val])
        tilted[:,5:9]*=1.5
        tilted=normal-a[val]+np.fft.irfft(tilted)
        for label,fields,vis in [("upper_modes_1.5x",tilted,v[val]),("mode_12",shifted,v[val]),("below_support",normal,.5*v[fit].min()*np.ones(len(val)))]:
            w.writerow([label,*[roc_auc_score(np.repeat([0,1],len(val)),np.r_[s,h])
                                for s,h in zip(scores(normal,v[val]),scores(fields,vis))]])
    test=np.load("data/test_inputs.npz")
    ranks=np.argsort(scores(test["u0"],test["nu"])[2])
    torch.manual_seed(19)
    random_model=FNO()
    maps=[]
    with open("experiments/attribution.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["score_rank","test_index","signed_correlation","absolute_map_correlation","trained_completeness_abs","random_completeness_abs","learned_correction_correlation"])
        for label,i in [("lowest",ranks[0]),("highest",ranks[-1])]:
            x=test["u0"][i]
            z=(np.log(test["nu"][i])-mu)/sd
            trained,e=ig(model,x,z)
            random,r=ig(random_model,x,z)
            skip=np.zeros_like(x)
            skip[64]=x[64]
            w.writerow([label,i,np.corrcoef(trained,random)[0,1],np.corrcoef(abs(trained),abs(random))[0,1],e,r,np.corrcoef(trained-skip,random-skip)[0,1]])
            maps.append((label+" OOD score",trained,random))
    draw_maps(maps)
