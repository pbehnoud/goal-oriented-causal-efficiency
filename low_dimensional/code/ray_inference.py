"""Conditional inference for a fixed deterministic control direction.

The direction, goal and absolute request must be independent of the calibration
sample. Intervals are conditional asymptotic intervals for the locally calibrated
ray, not for a globally optimal intervention. Direct-test binomial rectangles
provide separate finite-sample probability bounds, conditional on a frozen control.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, beta
try:
    from .goce_estimator import d_bern, gaussian_bound
except ImportError:  # Direct script invocation.
    from goce_estimator import d_bern, gaussian_bound


def calibrate(score: np.ndarray, goal: np.ndarray, Jd: float, delta: float):
    score=np.asarray(score,dtype=float);G=np.asarray(goal,dtype=bool)
    N=len(G);t=score[G];p=float(G.mean())
    if Jd<=0 or delta<=0 or not 0<p<p+delta<1: raise ValueError('Positive interior request required')
    def response(s):return float(np.expm1(s*t-s*s*Jd).sum()/N)
    grid=np.linspace(0.,4.,161);lo=0.;hi=None
    for x in grid[1:]:
        if response(x)>=delta:hi=x;break
        lo=x
    if hi is None:raise RuntimeError('No positive local ray crossing on [0,4]')
    s=brentq(lambda x:response(x)-delta,lo,hi,xtol=1e-13)
    w=np.exp(s*t-s*s*Jd)
    slope=float(np.sum(w*(t-2*s*Jd))/N)
    if slope<=0:raise RuntimeError('Nonregular ray crossing')
    U=np.zeros(N);U[G]=np.expm1(s*t-s*s*Jd);U-=delta
    V=G.astype(float)-p
    zp,zq=norm.ppf([p,p+delta]);gap=zq-zp;C=.5*gap*gap
    aeta=2*(1/norm.pdf(zq)-1/norm.pdf(zp))/gap
    I=d_bern(p+delta,p)
    arho=(np.log((p+delta)*(1-p)/(p*(1-p-delta)))-delta/(p*(1-p)))/I
    IFeta=aeta*V+2*U/(s*slope)
    IFrho=arho*V+2*U/(s*slope)
    J=s*s*Jd;eta=C/J;rho=I/J
    see=IFeta.std(ddof=1)/np.sqrt(N);ser=IFrho.std(ddof=1)/np.sqrt(N)
    fullw=np.exp(s*score-s*s*Jd)
    return dict(scale=float(s),p=p,delta=delta,J=J,eta=eta,rho=rho,F=gaussian_bound(p,delta),
        derivative=slope,scale_se=float(U.std(ddof=1)/(np.sqrt(N)*slope)),
        eta_ci95=(eta*np.exp(np.array([-1,1])*1.96*see)).tolist(),
        rho_ci95=(rho*np.exp(np.array([-1,1])*1.96*ser)).tolist(),
        log_eta_se=float(see),log_rho_se=float(ser),mass=float(fullw.mean()),
        ESS_frac=float(fullw.mean()**2/np.mean(fullw**2)),
        event_ESS=float(w.sum()**2/np.sum(w*w)),residual=response(s)-delta),IFeta,IFrho


def binomial_interval(k:int,n:int,alpha:float):
    return (float(beta.ppf(alpha/2,k,n-k+1)) if k else 0.,
            float(beta.ppf(1-alpha/2,k+1,n-k)) if k<n else 1.)


def audit_pair(G0:np.ndarray,G1:np.ndarray,J:float,delta:float,alpha:float=.05):
    G0=np.asarray(G0,dtype=bool);G1=np.asarray(G1,dtype=bool);n=len(G0)
    p=G0.mean();q=G1.mean();D=G1.astype(float)-G0
    se=D.std(ddof=1)/np.sqrt(n);uplift=D.mean()
    # Each marginal interval has error alpha/2; their rectangle has coverage
    # at least 1-alpha even though each baseline/controlled pair is dependent.
    pl,pu=binomial_interval(int(G0.sum()),n,alpha/2)
    ql,qu=binomial_interval(int(G1.sum()),n,alpha/2)
    lower_eta=0.;lower_rho=0.
    if 0<pu<ql<1:
        lower_eta=.5*(norm.ppf(ql)-norm.ppf(pu))**2/J
        lower_rho=d_bern(ql,pu)/J
    eta=.5*(norm.ppf(q)-norm.ppf(p))**2/J if 0<p<q<1 else 0.
    rho=d_bern(q,p)/J if 0<p<q<1 else 0.
    return dict(N=n,baseline_events=int(G0.sum()),controlled_events=int(G1.sum()),
        p=float(p),q=float(q),uplift=float(uplift),uplift_se=float(se),
        uplift_fraction=float(uplift/delta),uplift_fraction_se=float(se/delta),
        uplift_fraction_ci95=((uplift+np.array([-1,1])*1.96*se)/delta).tolist(),
        marginal_rectangle=[pl,pu,ql,qu],exact_uplift_interval=[ql-pu,qu-pl],
        eta_at_achieved_shift=float(eta),rho_at_achieved_shift=float(rho),
        eta_lower_at_achieved_shift=float(lower_eta),rho_lower_at_achieved_shift=float(lower_rho),
        requested_uplift_certified=bool(ql-pu>=delta),rectangle_coverage=1-alpha,
        note='Lower efficiencies apply at the unknown population-achieved shift, not automatically at the requested shift.')
