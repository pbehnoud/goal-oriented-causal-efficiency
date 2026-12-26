"""Coupled linear-Gaussian Euler reference in 40--320 dimensions.

The entire D-dimensional kernel is propagated analytically. Monte Carlo samples
are generated from the exact joint Gaussian law of the terminal goal and stored
scores, not by claiming to simulate unrecorded full paths. This is a check of the
likelihood-ratio/calibration analysis, not a nonlinear scalability experiment.
"""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from paths import WORK_ROOT, CACHE_ROOT, ensure_workdirs, input_path, add_source_argument, peak_rss_mib
import numpy as np
from scipy.stats import norm
from ray_inference import calibrate
ROOT=WORK_ROOT
def main():
    ensure_workdirs()
    rows=[]
    for dim in [40,80,160,320]:
        L=200;dt=1/L;M=10;row=np.zeros(dim);row[0]=1.;w=np.zeros((4,M));V=0.
        sites=[dim-2,dim-1,1,2]
        # x_{k+1}=A x_k+sqrt(dt)*epsilon_k, A=(1-dt)I+.7dt P+.2dt P^{-1}.
        for lag in range(L):
            step=L-1-lag;V+=dt*float(row@row)
            w[:,step//(L//M)]+=dt*row[sites]/np.sqrt(1/M)
            row=(1-dt)*row+.7*dt*np.roll(row,1)+.2*dt*np.roll(row,-1)
        w=w.ravel();W=float(w@w);eta=W/V
        rng=np.random.default_rng(720000+dim);N=200000
        Z=rng.standard_normal((N,40));X=Z@w+np.sqrt(V-W)*rng.standard_normal(N)
        p=.05;delta=.025;theta=np.sqrt(V)*norm.isf(p)
        shift=np.sqrt(V)*(norm.ppf(p+delta)-norm.ppf(p));z=shift*w/W
        J=.5*float(z@z);cal,_,_=calibrate(Z@z,X>theta,J,delta)
        zerr=float((np.log(cal['eta'])-np.log(eta))/cal['log_eta_se'])
        assert abs(zerr)<6
        assert abs(J-(V/W)*.5*(norm.ppf(p+delta)-norm.ppf(p))**2)<1e-12
        rows.append(dict(dim=dim,V=V,W=W,eta_exact=eta,J_exact=J,N=N,
           eta_estimate=cal['eta'],eta_ci95=cal['eta_ci95'],log_z_error=zerr,
           score_norm_variance_error=float(abs(np.var(Z@z,ddof=1)/(2*J)-1))))
    (ROOT/'checks'/'gaussian_checks.json').write_text(json.dumps(dict(passed=True,rows=rows),indent=2))
    print(json.dumps(rows,indent=2))

if __name__=="__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
