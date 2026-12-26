"""Six nonlinear fits with genuinely random-only multistart initialization."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,time,numpy as np
try:
    from .audit_models import MODELS,simulate
except ImportError:  # Direct script invocation.
    from audit_models import MODELS,simulate
try:
    from .goce_estimator import EmpiricalGOCE
except ImportError:  # Direct script invocation.
    from goce_estimator import EmpiricalGOCE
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
    out=[];rng=np.random.default_rng(495001);ts=time.perf_counter()
    for m,cfg in MODELS.items():
     src=json.loads(input_path(f'results/{m}_independent_validation.json').read_text());A=simulate(m,100000,src['design']['seed_train'])
     for lab in ['terminal_0.05','maximum_0.01']:
      f=next(x for x in src['fitting'] if x['label']==lab)
      p=EmpiricalGOCE(A['S'],A[f['goal']][0]>f['threshold'],A['dk'],cfg.sigma)
      ans=p.solve(f['delta'],starts=[rng.normal(0,.12,p.M) for _ in range(6)],use_default_starts=False)
      if not ans['empirical_feasible']:raise RuntimeError((m,lab,ans))
      row=dict(model=m,label=lab,reference_J=f['J'],random_only_J=ans['J'],relative_difference=ans['J']/f['J']-1,starts_accepted=ans['starts_accepted'],starts_total=ans['starts_total'])
      out.append(row);print(row,flush=True)
    (R/'results_final/random_only_starts.json').write_text(json.dumps(dict(rows=out,seed=495001,seconds=time.perf_counter()-ts),indent=2))


if __name__=="__main__":
    main()
