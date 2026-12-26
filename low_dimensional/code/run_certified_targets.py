"""Independent certificates at a requested positive shift.

Prespecified conservative policy: fit a ray amplitude on B to 1.5 times the
request, then test once on a fresh D ensemble. A simultaneous Bonferroni/
Clopper-Pearson rectangle covers all six rare-goal pairs with >=95% probability.
No parameter is changed after D is observed. Certification is for the Euler
model and the finite control class, not for the continuous SDE's numerical error.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,time
import numpy as np
from scipy.stats import norm
try:
    from .audit_models import MODELS,simulate
except ImportError:  # Direct script invocation.
    from audit_models import MODELS,simulate
try:
    from .ray_inference import calibrate,audit_pair
except ImportError:  # Direct script invocation.
    from ray_inference import calibrate,audit_pair
try:
    from .goce_estimator import d_bern
except ImportError:  # Direct script invocation.
    from goce_estimator import d_bern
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
    allout=[];t0=time.perf_counter()
    for off,(name,m) in enumerate(MODELS.items()):
     fits=json.loads(input_path(f'results/{name}_independent_validation.json').read_text())['fitting']
     fs=[f for f in fits if f['goal'] in ['terminal','maximum'] and f['level']==.005]
     print(name,'B 50% margin',flush=True)
     B=simulate(name,200000,420001+100*off);controls=[np.zeros(m.channels*20)];cal=[]
     for f in fs:
      direction=np.asarray(f['alpha']);G=B[f['goal']][0]>f['threshold']
      r,_,_=calibrate(B['S']@direction/m.sigma,G,f['J'],1.5*f['delta'])
      cal.append(r);controls.append(r['scale']*direction)
     print(name,'D test',flush=True)
     D=simulate(name,200000,470001+100*off,np.asarray(controls))
     for j,(f,c) in enumerate(zip(fs,cal),1):
      t=audit_pair(D[f['goal']][0]>f['threshold'],D[f['goal']][j]>f['threshold'],c['J'],f['delta'],alpha=.05/6)
      pl,pu,ql,qu=t['marginal_rectangle'];delta=f['delta'];rho_lb=eta_lb=None
      if t['requested_uplift_certified']:
       # For p+delta<1/2, both numerators decrease with p; the rectangle infimum is at p_U.
       assert pu+delta<.5
       rho_lb=d_bern(pu+delta,pu)/c['J'];eta_lb=.5*(norm.ppf(pu+delta)-norm.ppf(pu))**2/c['J']
      allout.append(dict(model=name,label=f['label'],threshold=f['threshold'],delta=delta,
       margin_factor=1.5,J=c['J'],scale=c['scale'],alpha=np.asarray(controls[j]).tolist(),
       seed_calibration=420001+100*off,seed_test=470001+100*off,
       rho_requested_lower=rho_lb,eta_requested_lower=eta_lb,test=t))
      print(name,f['label'],t['uplift_fraction'],t['requested_uplift_certified'],eta_lb,flush=True)
    result=dict(familywise_coverage=.95,number_of_controls=6,N_calibration=200000,N_test=200000,
                policy='1.5 times requested uplift, fixed before the final D simulation',results=allout,seconds=time.perf_counter()-t0)
    (ROOT/'results_final/certified_targets.json').write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
