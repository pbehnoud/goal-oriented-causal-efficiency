"""Nested estimate of E Var(1_A | Z0) / Var(1_A) for the topographic model.
The inner Bernoulli variance is estimated unbiasedly as k(R-k)/(R(R-1)).
Outer-state bootstrap intervals include between-state and finite-inner noise.
No finite-shift conditional entropy cost is estimated by this experiment.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,time
import numpy as np
try:
    from .audit_models import simulate
except ImportError:  # Direct script invocation.
    from audit_models import simulate
try:
    from .paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
ROOT=WORK_ROOT

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    prepare_workdir()
    t0=time.perf_counter();K=512;R=512
    initial=simulate('topographic',K,450001,return_initial=True)['initial_state']
    x=simulate('topographic',K*R,450002,initial_state=np.repeat(initial,R,axis=1))
    source=json.loads(input_path('results/topographic_independent_validation.json').read_text())
    rng=np.random.default_rng(450003);idx=rng.integers(0,K,(1000,K));out=[]
    for f in source['fitting']:
     if f['goal'] not in ['terminal','maximum'] or f['level'] not in [.3,.05,.01]:continue
     g=x[f['goal']][0].reshape(K,R)>f['threshold'];k=g.sum(axis=1)
     ps=k/R;vs=k*(R-k)/(R*(R-1));p=ps.mean();v0=vs.mean();ratio=v0/(p*(1-p))
     bp=ps[idx].mean(axis=1);bv=vs[idx].mean(axis=1);br=bv/(bp*(1-bp))
     out.append(dict(label=f['label'],threshold=f['threshold'],p=float(p),V0=float(v0),
      fraction=float(ratio),ci95=np.quantile(br,[.025,.975]).tolist(),
      local_multiplier=float(1/ratio),conditional_probability_min=float(ps.min()),conditional_probability_max=float(ps.max())))
    result=dict(model='topographic',outer=K,inner=R,initial_seed=450001,inner_seed=450002,
     bootstrap_seed=450003,bootstrap=1000,results=out,seconds=time.perf_counter()-t0)
    (ROOT/'results_final/nested_initial.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
