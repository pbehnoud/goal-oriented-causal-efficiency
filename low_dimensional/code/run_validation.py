"""Independent GOCE validation and paired time-step refinement.

Training thresholds, requested *absolute* shifts, and controls are frozen before
validation. A validation pair shares Brownian paths, not fitting data. Results
are fixed-control Monte Carlo diagnostics, not certificates of global optimality.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, os, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
try:
    from .audit_models import MODELS,simulate
except ImportError:  # Direct script invocation.
    from audit_models import MODELS,simulate
try:
    from .goce_estimator import EmpiricalGOCE,weight_diagnostics,d_bern
except ImportError:  # Direct script invocation.
    from goce_estimator import EmpiricalGOCE,weight_diagnostics,d_bern

try:
    from .paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
ROOT=WORK_ROOT


def jsonable(v):
    if isinstance(v,dict):return {k:jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v


def paired_stats(v):
    v=np.asarray(v,dtype=float)
    m=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(len(v)))
    return dict(mean=m,se=se,ci95=[m-1.96*se,m+1.96*se])


def fit_model(name,Ntrain,Nval,cache):
    m=MODELS[name];offset=list(MODELS).index(name)*100
    seedfit=20261013+offset;seedval=20261014+offset
    print(name,'TRAIN',Ntrain,'seed',seedfit,flush=True)
    t0=time.perf_counter();tr=simulate(name,Ntrain,seedfit)
    np.savez_compressed(cache/f'{name}_training.npz',**tr)
    fits=[];methods=[]
    for goal in ['terminal','maximum']:
        X=tr[goal][0]
        for pnom in [.30,.05,.01,.005]:
            threshold=float(np.quantile(X,1-pnom));G=X>threshold
            pb=EmpiricalGOCE(tr['S'],G,tr['dk'],m.sigma);delta=pb.p/2
            r=pb.solve(delta)
            if not r['empirical_feasible']:raise RuntimeError((name,goal,pnom,r))
            r.update(goal=goal,level=pnom,threshold=threshold,label=f'{goal}_{pnom:g}')
            fits.append(r)
            print(name,r['label'],'rho',r['rho'],'J',r['J'],'ESS',r['ESS_frac'],flush=True)
            if pnom not in [.05,.01]:continue
            xc=X-X.mean();var=float(np.mean(xc*xc));T=pb.T
            a=xc@T/Ntrain;b=(xc*xc-var)@T/Ntrain
            q1=float(np.quantile(X,1-(pb.p+delta))-X.mean());d=threshold-X.mean()-q1
            rr=a+(q1/(2*var))*b
            candidates={'event-score':delta*pb.g/pb.B,
                        'translation-only':d*a/(a@a),
                        'location-scale':d*rr/(rr@rr)}
            for method,z in candidates.items():
                J=.5*float(z@z);alpha=m.sigma*z/np.sqrt(tr['dk'])
                methods.append(dict(goal=goal,level=pnom,threshold=threshold,label=r['label'],
                    method=method,alpha=alpha.tolist(),p=pb.p,delta=delta,J=J,
                    reference_J=r['J'],cost_proxy_relative_error=r['J']/J-1,
                    scale_prediction=1+float(b@z)/(2*var),
                    **weight_diagnostics(tr['S'],G,tr['dk'],m.sigma,alpha)))
    X=tr['occupation'][0]
    for level in [.50,.90]:
        G=X>level;pb=EmpiricalGOCE(tr['S'],G,tr['dk'],m.sigma)
        r=pb.solve(pb.p/2)
        if not r['empirical_feasible']:raise RuntimeError((name,'occupation',level,r))
        r.update(goal='occupation',level=level,threshold=level,label=f'occupation_{level:g}')
        fits.append(r)
        print(name,r['label'],'rho',r['rho'],'J',r['J'],'ESS',r['ESS_frac'],flush=True)
    # Only six endpoint fits are directly simulated; all fits/approximations
    # are independently evaluated by likelihood-ratio reweighting as well.
    selected=[r for r in fits if r['goal']=='occupation' or r['level'] in [.30,.005]]
    controls=np.vstack([np.zeros(m.channels*20)]+[r['alpha'] for r in selected])
    print(name,'VALIDATE',Nval,'seed',seedval,'scenarios',len(controls),flush=True)
    va=simulate(name,Nval,seedval,controls,refine=True)
    np.savez_compressed(cache/f'{name}_validation.npz',**va)
    held=[];direct=[];refine=[]
    for r in fits:
        goal=r['goal'];G=va[goal][0]>r['threshold']
        di=weight_diagnostics(va['S'],G,va['dk'],m.sigma,r['alpha'])
        held.append(dict(label=r['label'],goal=goal,threshold=r['threshold'],delta=r['delta'],
            uplift_fraction=di['uplift_raw']/r['delta'],uplift_fraction_se=di['uplift_se']/r['delta'],**di))
    for j,r in enumerate(selected,1):
        goal=r['goal'];theta=r['threshold'];delta=r['delta']
        G0=va[goal][0]>theta;G1=va[goal][j]>theta
        G0f=va[goal+'_fine'][0]>theta;G1f=va[goal+'_fine'][j]>theta
        ds=paired_stats(G1.astype(float)-G0);fs=paired_stats(G1f.astype(float)-G0f)
        direct.append(dict(label=r['label'],goal=goal,threshold=theta,delta=delta,J=r['J'],
            baseline=float(G0.mean()),controlled=float(G1.mean()),baseline_events=int(G0.sum()),
            controlled_events=int(G1.sum()),uplift=ds,
            uplift_fraction=ds['mean']/delta,uplift_fraction_se=ds['se']/delta,
            uplift_fraction_ci95=[x/delta for x in ds['ci95']]))
        change=paired_stats(G1f.astype(float)-G0f-G1.astype(float)+G0)
        bchange=paired_stats(G0f.astype(float)-G0)
        refine.append(dict(label=r['label'],goal=goal,threshold=theta,delta=delta,
            dt=m.dt,dt_fine=m.dt/2,baseline_coarse=float(G0.mean()),baseline_fine=float(G0f.mean()),
            controlled_coarse=float(G1.mean()),controlled_fine=float(G1f.mean()),
            uplift_coarse=ds,uplift_fine=fs,uplift_change=change,baseline_change=bchange,
            relative_uplift_change=change['mean']/delta,relative_uplift_change_se=change['se']/delta))
    for r in methods:
        G=va[r['goal']][0]>r['threshold']
        di=weight_diagnostics(va['S'],G,va['dk'],m.sigma,r['alpha'])
        r['validation']=dict(uplift_fraction=di['uplift_raw']/r['delta'],
            uplift_fraction_se=di['uplift_se']/r['delta'],**di)
    # The archived record also contained variance-ratio and noisy-observation
    # side experiments. They are not used in the current paper and are not run
    # here; all fitting, response, refinement, and direction inputs above are
    # unchanged. Quantile diagnostics are generated by run_three_split.py.
    shape=None;noisy=[]
    out=dict(model=name,design=dict(N_train=Ntrain,N_validation=Nval,seed_train=seedfit,
        seed_validation=seedval,T=4.,M_per_channel=20,dt=m.dt,burn=m.burn,theta_b=m.theta_b,
        direct_control_labels=[r['label'] for r in selected],clip_applied=False,
        refinement_initial_law='Same burn-in states at the coarse time step'),
        fitting=fits,heldout=held,direct=direct,refinement=refine,approximations=methods,
        shape_diagnostic=shape,noisy_goals=noisy,
        archive_limit_crossings=dict(training_burn=tr['burn_hits'],training_window=tr['hits'],
            validation_burn=va['burn_hits'],validation_coarse=va['hits'],validation_fine=va['hits_fine']),
        timing=dict(training_burn=tr['burn_seconds'],training_window=tr['window_seconds'],
            validation_burn=va['burn_seconds'],validation_window_both_grids=va['window_seconds'],
            total=time.perf_counter()-t0))
    return jsonable(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(MODELS)+['all'],default='all')
    p.add_argument('--n-train',type=int,default=100000);p.add_argument('--n-validation',type=int,default=200000)
    p.add_argument('--cache',type=Path,default=ROOT/'cache')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    args=p.parse_args();args.cache=output_directory(args.cache);args.output=output_directory(args.output)
    for name in MODELS if args.model=='all' else [args.model]:
        out=fit_model(name,args.n_train,args.n_validation,args.cache)
        (args.output/f'{name}_independent_validation.json').write_text(json.dumps(out,indent=2))
        print(name,'DONE',out['timing'],flush=True)
if __name__=='__main__':main()
