"""Stable finite-basis empirical GOCE for indicator goals.

A successful solve is EMPIRICALLY feasible, not a certified population-feasible
control or global minimum. Neither rho nor an ESS gate is a confidence bound.
Controls are represented in energy coordinates z = alpha*sqrt(dk)/sigma.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, xlogy
from scipy.stats import norm


def d_bern(q: float, p: float) -> float:
    """KL(Ber(q)||Ber(p)), including its finite q=0 and q=1 endpoints."""
    if not (0.0 < p < 1.0) or not (0.0 <= q <= 1.0):
        return float('inf')
    return float(xlogy(q,q/p)+xlogy(1-q,(1-q)/(1-p)))


def gaussian_bound(p: float, delta: float) -> float:
    q=p+delta
    if not (0<p<1 and 0<q<1): return 0.0
    if delta == 0:
        return float(norm.pdf(norm.ppf(p))**2/(p*(1-p)))
    return 2*d_bern(q,p)/(norm.ppf(q)-norm.ppf(p))**2


@dataclass
class EmpiricalGOCE:
    S: np.ndarray
    G: np.ndarray
    dk: np.ndarray
    sigma: float

    def __post_init__(self) -> None:
        self.S=np.asarray(self.S,dtype=float)
        self.G=np.asarray(self.G,dtype=float)
        self.dk=np.asarray(self.dk,dtype=float)
        if self.S.ndim!=2 or self.G.shape!=(self.S.shape[0],):
            raise ValueError('Expected S with shape (N,M) and G with shape (N,)')
        if self.dk.shape!=(self.S.shape[1],) or np.any(self.dk<=0) or self.sigma<=0:
            raise ValueError('Positive interval lengths and noise amplitude required')
        if np.any((self.G!=0)&(self.G!=1)) or not np.all(np.isfinite(self.S)):
            raise ValueError('G must be an indicator and S must be finite')
        self.N,self.M=self.S.shape
        self.p=float(self.G.mean())
        if not 0<self.p<1: raise ValueError('Need both event and non-event samples')
        self.T=self.S/np.sqrt(self.dk)
        self.TA=np.ascontiguousarray(self.T[self.G==1])
        self.g=(self.G-self.p)@self.T/self.N
        self.B=float(self.g@self.g)

    def solve(self, delta: float, starts: list[np.ndarray] | None=None, use_default_starts: bool=True) -> dict:
        target=self.p+delta
        if delta==0 or not 0<target<1: raise ValueError('Nonzero interior target required')
        t0=time.perf_counter()
        log_target=np.log(target)
        cache_z=None; cache=None
        def evaluate(z):
            nonlocal cache_z,cache
            if cache_z is not None and np.array_equal(z,cache_z): return cache
            v=self.TA@z
            ls=logsumexp(v)
            value=ls-np.log(self.N)-.5*(z@z)-log_target
            grad=np.exp(v-ls)@self.TA-z
            cache_z=z.copy();cache=(float(value),grad)
            return cache
        def obj(z): return .5*float(z@z)
        candidates=[]
        scales=[0.0,.3,1.0,-.5]
        zstarts=[np.full(self.M,s*np.sign(delta))*np.sqrt(self.dk)/self.sigma for s in scales]
        if self.B>0: zstarts.append(delta*self.g/self.B)
        if not use_default_starts: zstarts=[]
        if starts is not None: zstarts=list(starts)+zstarts
        if not zstarts: raise ValueError('At least one starting point is required')
        for z0 in zstarts:
            r=minimize(obj,np.asarray(z0,dtype=float),jac=lambda z:z,method='SLSQP',
                constraints=[dict(type='eq',fun=lambda z:evaluate(z)[0],jac=lambda z:evaluate(z)[1])],
                options=dict(maxiter=400,ftol=1e-12))
            residual=float(np.expm1(evaluate(r.x)[0])*target)
            if r.success and abs(residual)<1e-7*max(target,1e-3): candidates.append((r,residual))
        if not candidates:
            return dict(empirical_feasible=False,reason='No accepted multistart solve',seconds=time.perf_counter()-t0)
        r,residual=min(candidates,key=lambda v:v[0].fun)
        z=r.x
        alpha=self.sigma*z/np.sqrt(self.dk)
        I=d_bern(target,self.p)
        d=weight_diagnostics(self.S,self.G,self.dk,self.sigma,alpha)
        return dict(empirical_feasible=True,p=self.p,delta=delta,target=target,J=float(r.fun),
                    I=I,rho=I/r.fun,F=gaussian_bound(self.p,delta),
                    alpha=alpha.tolist(),z=z.tolist(),residual=residual,
                    rho_local=self.B/(self.p*(1-self.p)),B=self.B,
                    starts_accepted=len(candidates),starts_total=len(zstarts),
                    iterations=int(r.nit),seconds=time.perf_counter()-t0,**d)


def weight_diagnostics(S,G,dk,sigma,alpha) -> dict:
    S=np.asarray(S);G=np.asarray(G,dtype=float);alpha=np.asarray(alpha);dk=np.asarray(dk)
    N=len(G);p=float(G.mean());J=.5*float(np.sum(alpha**2*dk))/sigma**2
    lz=S@alpha/sigma-J
    if np.max(lz)>650: return dict(unstable_weights=True)
    w=np.exp(lz);wG=w*G
    mass=float(w.mean());qraw=float(wG.mean())
    ess=float(w.sum()**2/np.sum(w*w))
    events=int(G.sum());essA=float(wG.sum()**2/np.sum(wG*wG)) if events else 0.0
    diff=G*(w-1)
    return dict(mass=mass,ESS_frac=ess/N,event_ESS=essA,event_count=events,
                p_evaluation=p,q_raw=qraw,q_selfnormalized=qraw/mass,
                uplift_raw=float(diff.mean()),uplift_se=float(diff.std(ddof=1)/np.sqrt(N)),
                q_raw_se=float(wG.std(ddof=1)/np.sqrt(N)),
                mass_se=float(w.std(ddof=1)/np.sqrt(N)),theory_ESS_frac=float(np.exp(-2*J)))
