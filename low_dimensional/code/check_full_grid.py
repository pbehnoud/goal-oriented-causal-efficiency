"""Coupled h,h/2,h/4 SPEKF check refining BOTH burn-in and forecast.

The fixed rare-maximum fitting control and physical threshold are never changed.
This is a discretization diagnostic, not a proof of convergence or a transfer of
finite-sample Euler certificates to the continuous-time SDE.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import numpy as np,json,time
try:
    from .audit_models import advance_spekf
except ImportError:  # Direct script invocation.
    from audit_models import advance_spekf
try:
    from .paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
R=WORK_ROOT

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    prepare_workdir()
    seed=480001;N=40000;h=.0025;burn=15.;T=4.;M=20
    f=next(x for x in json.loads(input_path('results/spekf_independent_validation.json').read_text())['fitting'] if x['label']=='maximum_0.005')
    alpha=np.asarray(f['alpha']);rng=np.random.default_rng(seed);start=time.perf_counter()
    states=[np.zeros((1,2,N)) for _ in range(3)]
    for st in states:st[:,1]=.3
    mx=[np.zeros((1,N)) for _ in range(3)];cnt=[np.zeros((1,N),dtype=np.int64) for _ in range(3)];hits=[np.zeros((1,2),dtype=np.int64) for _ in range(3)]
    z=np.zeros((1,1));nb=int(round(burn/h));nt=int(round(T/h));theta=.4383
    for i in range(nb+nt):
     if i==nb:
      states=[np.repeat(st,2,axis=0) for st in states]
      mx=[st[:,1].copy() for st in states];cnt=[np.zeros((2,N),dtype=np.int64) for _ in states];hits=[np.zeros((2,2),dtype=np.int64) for _ in states]
     collect=i>=nb
     ctrl=np.array([[0.],[alpha[(i-nb)//(nt//M)]]]) if collect else z
     dw=[rng.normal(0,np.sqrt(h/4),(2,N)) for _ in range(4)]
     for w in dw:advance_spekf(states[2],w,ctrl,h/4,theta,collect,mx[2],cnt[2],hits[2])
     for a in [0,2]:advance_spekf(states[1],dw[a]+dw[a+1],ctrl,h/2,theta,collect,mx[1],cnt[1],hits[1])
     advance_spekf(states[0],sum(dw),ctrl,h,theta,collect,mx[0],cnt[0],hits[0])
    for st in states:
     if not np.isfinite(st).all():raise FloatingPointError('Nonfinite path')
    rows=[];ups=[]
    for j in range(3):
     G=mx[j]>f['threshold'];u=G[1].astype(float)-G[0];ups.append(u)
     rows.append(dict(dt=h/2**j,p=float(G[0].mean()),q=float(G[1].mean()),uplift_fraction=float(u.mean()/f['delta']),hits=hits[j].tolist()))
    diffs=[]
    for j in [0,1]:
     d=ups[j+1]-ups[j];diffs.append(dict(coarse_dt=h/2**j,change_over_request=float(d.mean()/f['delta']),se=float(d.std(ddof=1)/np.sqrt(N)/f['delta'])))
    out=dict(model='spekf',N=N,seed=seed,burn=burn,T=T,threshold=f['threshold'],delta=f['delta'],alpha=alpha.tolist(),rows=rows,differences=diffs,seconds=time.perf_counter()-start)
    (R/'results_final/full_grid_spekf.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
