"""Deterministic derivative checks and a seeded Gaussian coverage experiment.
These tests do not prove the theorems or establish universal coverage.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json
import numpy as np
from scipy.stats import norm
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
    parser.add_argument("--derivatives-only", action="store_true", help="Skip repeated synthetic calibration samples and optimization.")
    args=parser.parse_args()
    prepare_workdir()
    checks=[]
    for p in [.3,.05,.005]:
     delta=p/2;h=p*1e-5
     def c(x):return .5*(norm.ppf(x+delta)-norm.ppf(x))**2
     a=2*(1/norm.pdf(norm.ppf(p+delta))-1/norm.pdf(norm.ppf(p)))/(norm.ppf(p+delta)-norm.ppf(p))
     fd=(np.log(c(p+h))-np.log(c(p-h)))/(2*h)
     ar=(np.log((p+delta)*(1-p)/(p*(1-p-delta)))-delta/(p*(1-p)))/d_bern(p+delta,p)
     fr=(np.log(d_bern(p+h+delta,p+h))-np.log(d_bern(p-h+delta,p-h)))/(2*h)
     assert np.isclose(a,fd,rtol=2e-7),(a,fd)
     assert np.isclose(ar,fr,rtol=2e-7),(ar,fr)
     checks.append(dict(p=p,eta_derivative=a,eta_fd=fd,rho_derivative=ar,rho_fd=fr))
    if args.derivatives_only:
     result=dict(derivative_checks=checks,status='PASS',synthetic_coverage_run=False)
     output_path('checks/ray_derivative_checks.json').write_text(json.dumps(result,indent=2))
     print(json.dumps(result,indent=2))
     return
    r=.7291846721;rng=np.random.default_rng(460001);coverage=[]
    for p in [.3,.005]:
     yes=0;ests=[];N=20000;reps=200;d=p/2;theta=norm.isf(p)
     for _ in range(reps):
      S=rng.normal(size=N);X=np.sqrt(r)*S+np.sqrt(1-r)*rng.normal(size=N);G=X>theta
      a,_,_=calibrate(S,G,.5,d);yes+=int(a['eta_ci95'][0]<=r<=a['eta_ci95'][1]);ests.append(a['eta'])
     coverage.append(dict(p=p,N=N,replicates=reps,coverage=yes/reps,mean_eta=float(np.mean(ests)),truth=r))
    # Genuine random-only starts: do not silently restore default starts.
    try:
        from .goce_estimator import EmpiricalGOCE
    except ImportError:  # Direct script invocation.
        from goce_estimator import EmpiricalGOCE
    S=rng.normal(size=(20000,3));G=S[:,0]>.6;pb=EmpiricalGOCE(S,G,np.ones(3),1.)
    a=pb.solve(pb.p/2);b=pb.solve(pb.p/2,starts=[rng.normal(0,.2,3) for _ in range(6)],use_default_starts=False)
    assert b['empirical_feasible'];assert np.isclose(a['J'],b['J'],rtol=1e-7)
    result=dict(derivative_checks=checks,gaussian_coverage=coverage,seed=460001,
     random_only_starts_relative_difference=b['J']/a['J']-1,status='PASS')
    (ROOT/'results_final/ray_inference_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
