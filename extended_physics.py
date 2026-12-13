"""Held-trajectory equation checks and inverse-only sensor fitting."""
import csv

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.integrate import solve_ivp


def library(field,t,modes,window):
    spectrum = np.fft.rfft(field)
    spectrum[:,modes+1:] = 0
    k = np.arange(spectrum.shape[-1])
    u,ux,uxx = [np.fft.irfft(spectrum*(1j*k)**j) for j in range(3)]
    terms = np.stack([u*ux,uxx,u],axis=-1)
    increments = (terms[1:]+terms[:-1])*np.diff(t)[:,None,None]/2
    integ = np.concatenate([np.zeros_like(terms[:1]),np.cumsum(increments,axis=0)])
    return (integ[window:]-integ[:-window]).reshape(-1,3),(u[window:]-u[:-window]).ravel()


def sensors(a,nu,coeff,t,idx):
    # Integrate dealiased Fourier coefficients. Keep only resolved modes.
    k = np.arange(43)
    def rhs(time,z):
        u = np.fft.irfft(z,n=128)
        adv = .5j*k*np.fft.rfft(u*u)[:43]
        return coeff[0]*adv + (coeff[2]-nu*k*k)*z
    result = solve_ivp(rhs,(0,t[-1]),np.fft.rfft(a)[:43],t_eval=t,method="DOP853",
                       atol=1e-8,rtol=1e-6)
    if not result.success:
        raise RuntimeError(result.message)
    return np.fft.irfft(result.y.T,n=128)[:,idx]


def infer(a,obs,coeff,t,idx):
    def objective(lognu):
        residual = sensors(a,np.exp(lognu),coeff,t,idx)[1:]-obs[1:]
        return np.mean(residual**2)
    grid = np.linspace(np.log(.002),np.log(.18),10)
    best = np.argmin([objective(x) for x in grid])
    result = minimize_scalar(objective,bounds=(grid[max(0,best-1)],grid[min(9,best+1)]),
                             method="bounded",options={"xatol":.002})
    return np.exp(result.x), np.sqrt(result.fun)


if __name__=="__main__":
    d = np.load("data/discovery.npz")
    with open("experiments/equation.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["modes","window","held_trajectory","terms","advection","diffusion","damping","relative_residual"])
        for modes in [12,16,20]:
            for window in [5,10,15]:
                pairs = [library(u,d["t"],modes,window) for u in d["u"]]
                for i,(X,y) in enumerate(pairs):
                    trainX,trainy = [np.concatenate([p[j] for h,p in enumerate(pairs) if h!=i]) for j in (0,1)]
                    for n in (2,3):
                        c = np.linalg.lstsq(trainX[:,:n],trainy,rcond=None)[0]
                        error = np.linalg.norm(X[:,:n]@c-y)/np.linalg.norm(y)
                        w.writerow([modes,window,i+1,n,*np.pad(c,(0,3-n)),error])
    X,y = [np.concatenate(items) for items in zip(*(library(u,d["t"],16,10) for u in d["u"]))]
    c = np.linalg.lstsq(X,y,rcond=None)[0]
    inv = np.load("data/inverse.npz")
    t,idx = inv["t"],inv["sensor_idx"]
    rng = np.random.default_rng(4)
    with open("experiments/inverse.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["source","case","known_nu","nu_hat","sensor_rmse"])
        for i,(a,obs) in enumerate(zip(inv["u0"],inv["obs"])):
            if i<8:
                known = np.geomspace(.01,.1,8)[i]
                clean = sensors(a,known,c,t,idx)
                noisy = clean+rng.normal(size=clean.shape)*.02*clean.std()
                w.writerow(["synthetic",i,known,*infer(a,noisy,c,t,idx)])
            w.writerow(["supplied",i,"",*infer(a,obs,c,t,idx)])
    # Recordings with disclosed viscosity provide an independent inverse check.
    with open("experiments/inverse_recordings.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["held_recording","known_nu","nu_hat","sensor_rmse"])
        pairs=[library(u,d["t"],16,10) for u in d["u"]]
        for i,field in enumerate(d["u"]):
            X,y=[np.concatenate([pair[j] for h,pair in enumerate(pairs) if h!=i]) for j in (0,1)]
            coeff=np.linalg.lstsq(X,y,rcond=None)[0]
            times=np.arange(0,len(d["t"]),10)
            initial=np.fft.rfft(field[0])
            initial[17:]=0
            w.writerow([i+1,.0449,*infer(np.fft.irfft(initial),field[times][:,idx],coeff,d["t"][times],idx)])
