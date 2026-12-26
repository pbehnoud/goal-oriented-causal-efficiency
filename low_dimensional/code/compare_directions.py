"""Match empirical targets by scalar calibration before comparing control costs.

Read the completed independent-validation results and their cached ensembles.
Raw surrogate costs are only proxies when their controls miss the target.
Ray-calibrated costs below satisfy the *same training constraint* as the full
solve. They are checked on independent reference paths, not called certified
population optima.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
try:
    from .audit_models import MODELS
except ImportError:  # Direct script invocation.
    from audit_models import MODELS
try:
    from .goce_estimator import weight_diagnostics
except ImportError:  # Direct script invocation.
    from goce_estimator import weight_diagnostics
try:
    from .paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
ROOT=WORK_ROOT

def run(name,cache,results):
    src=input_path(f'results/{name}_independent_validation.json')
    d=json.loads(src.read_text())
    tr=np.load(cache/f'{name}_training.npz');va=np.load(cache/f'{name}_validation.npz')
    for ensemble,kind in [(tr,'train'),(va,'validation')]:
        if int(ensemble['seed'])!=d['design']['seed_'+kind] or len(ensemble['S'])!=d['design']['N_'+kind]:
            raise ValueError('Cached paths do not match the selected fitting record; regenerate fitting and caches together.')
    m=MODELS[name];rows=[]
    for raw in d['approximations']:
        X=tr[raw['goal']][0];G=X>raw['threshold'];p=float(G.mean());q=p+raw['delta']
        a=np.asarray(raw['alpha']);J=.5*np.sum(a*a*tr['dk'])/m.sigma**2
        score=tr['S'][G]@a/m.sigma
        def f(scale):return float(logsumexp(scale*score)-np.log(len(G))-scale*scale*J-np.log(q))
        # Locate the first sign change on a fixed increasing positive grid.
        grid=np.r_[0.,np.geomspace(.01,16.,121)]
        bracket=None
        for lo,hi in zip(grid[:-1],grid[1:]):
            if f(hi)>=0:bracket=(lo,hi);break
        if bracket is None:
            rows.append(dict(label=raw['label'],method=raw['method'],accepted=False));continue
        scale=brentq(f,*bracket,xtol=1e-12,rtol=1e-12)
        ac=scale*a;Jc=J*scale*scale
        dv=weight_diagnostics(va['S'],va[raw['goal']][0]>raw['threshold'],va['dk'],m.sigma,ac)
        rows.append(dict(label=raw['label'],goal=raw['goal'],level=raw['level'],method=raw['method'],
            accepted=True,threshold=raw['threshold'],delta=raw['delta'],scale=scale,
            alpha=ac.tolist(),J=Jc,reference_J=raw['reference_J'],
            relative_excess_cost=Jc/raw['reference_J']-1,
            empirical_relative_residual=float(np.expm1(f(scale))),
            validation=dict(uplift_fraction=dv['uplift_raw']/raw['delta'],
                uplift_fraction_se=dv['uplift_se']/raw['delta'],**dv)))
    out=dict(model=name,design=d['design'],rows=rows)
    (results/f'{name}_calibrated_directions.json').write_text(json.dumps(out,indent=2))
    for r in rows:
        if r['accepted']:
            print(name,r['label'],r['method'],'excess cost',r['relative_excess_cost'],
                  'uplift',r['validation']['uplift_fraction'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=ROOT/'cache')
    p.add_argument('--results',type=Path,default=ROOT/'results');p.add_argument('--model',choices=list(MODELS)+['all'],default='all')
    a=p.parse_args();a.results=output_directory(a.results)
    for name in MODELS if a.model=='all' else [a.model]:run(name,a.cache,a.results)
if __name__=='__main__':main()
