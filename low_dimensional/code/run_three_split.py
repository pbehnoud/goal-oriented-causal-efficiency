"""Fit-direction / independent calibration / untouched direct-test experiment.

The learned directions and thresholds are read from the stored 100000-path
fitting runs. Their source hashes are recorded. New B and C seeds do not overlap
with fitting or previous validation seeds. This script never fits on C.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
try:
    from .audit_models import MODELS,simulate
except ImportError:  # Direct script invocation.
    from audit_models import MODELS,simulate
try:
    from .ray_inference import calibrate,audit_pair
except ImportError:  # Direct script invocation.
    from ray_inference import calibrate,audit_pair
try:
    from .paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
ROOT=WORK_ROOT


def run(name,rep,Nb,Nc,outdir):
    t0=time.perf_counter();m=MODELS[name];off=list(MODELS).index(name)*100
    src=input_path(f'results/{name}_independent_validation.json');old=json.loads(src.read_text())
    fits=old['fitting'];seedb=420001+off+rep*1000;seedc=430001+off+rep*1000
    print(name,rep,'calibration',seedb,Nb,flush=True)
    B=simulate(name,Nb,seedb);cals=[];ifs={}
    for f in fits:
        goal=B[f['goal']][0]>f['threshold'];alpha=np.array(f['alpha']);score=B['S']@alpha/m.sigma
        cal,IF,_=calibrate(score,goal,float(f['J']),f['delta'])
        cal.update(label=f['label'],goal=f['goal'],threshold=f['threshold'],level=f['level'],
            alpha=(cal['scale']*alpha).tolist(),training_eta=f['rho']/f['F'])
        cals.append(cal);ifs[f['label']]=IF
    comparisons=[]
    for goal in ['terminal','maximum','occupation']:
        labels=[f'{goal}_0.3',f'{goal}_0.005'] if goal!='occupation' else ['occupation_0.5','occupation_0.9']
        a,b=[next(c for c in cals if c['label']==l) for l in labels]
        D=b['eta']/a['eta'];se=np.std(ifs[labels[1]]-ifs[labels[0]],ddof=1)/np.sqrt(Nb)
        comparisons.append(dict(goal=goal,labels=labels,D=D,log_D_se=float(se),
            ci95=(D*np.exp(np.array([-1,1])*1.96*se)).tolist()))
    selected=[c for c in cals if c['goal']=='occupation' or c['level'] in [.3,.005]]
    print(name,rep,'direct test',seedc,Nc,flush=True)
    controls=np.vstack([np.zeros(m.channels*20)]+[c['alpha'] for c in selected])
    C=simulate(name,Nc,seedc,controls,refine=False)
    tests=[]
    for j,c in enumerate(selected,1):
        a=C[c['goal']][0]>c['threshold'];b=C[c['goal']][j]>c['threshold']
        result=audit_pair(a,b,c['J'],c['delta']);result.update(label=c['label'],goal=c['goal'])
        tests.append(result)
    # Quantiles evaluated on C; no use of C to select the control or threshold.
    c=next(c for c in cals if c['label']=='terminal_0.05')
    X=C['terminal'][0];alpha=np.array(c['alpha']);w=np.exp(C['S']@alpha/m.sigma-c['J'])
    order=np.argsort(X);xx=X[order];ww=w[order];levels=np.array([.5,.7,.9,.95,.98,.99])
    def quant(cdf):return xx[np.minimum(np.searchsorted(cdf,levels,side='left'),len(xx)-1)]
    qp=np.quantile(X,levels);qq=quant(np.cumsum(ww)/ww.sum())
    rng=np.random.default_rng(440001+off+rep*1000);boot=[]
    for _ in range(500):
        counts=rng.multinomial(len(xx),np.full(len(xx),1/len(xx)))
        qb=quant(np.cumsum(counts)/counts.sum());cq=np.cumsum(counts*ww);qwb=quant(cq/cq[-1])
        ratio=(qwb[3]-qwb[1])/(qb[3]-qb[1]);shift=qwb-qb
        boot.append(np.r_[ratio,shift-shift[0]])
    bs=np.asarray(boot);shift=qq-qp
    shape=dict(levels=levels.tolist(),quantiles_P=qp.tolist(),quantiles_Q=qq.tolist(),
        median_aligned_residual=(shift-shift[0]).tolist(),
        iqr_ratio=float((qq[3]-qq[1])/(qp[3]-qp[1])),
        iqr_ratio_ci95=np.quantile(bs[:,0],[.025,.975]).tolist(),
        residual_ci95=np.quantile(bs[:,1:],[.025,.975],axis=0).tolist(),
        bootstrap=500,baseline_N=Nc,control_label=c['label'],control_J=c['J'],
        note='Pointwise paired percentile bootstrap intervals conditional on the A/B-fitted control.')
    out=dict(model=name,replicate=rep,source=source_name(src),
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),N_calibration=Nb,N_test=Nc,
        seed_calibration=seedb,seed_test=seedc,fitting_design=old['design'],
        calibration=cals,comparisons=comparisons,test=tests,shape=shape,
        clipping_counts=C['hits'].tolist(),seconds=time.perf_counter()-t0)
    (outdir/f'{name}_three_split_{rep}.json').write_text(json.dumps(out,indent=2))
    print(name,rep,'DONE',out['seconds'],'D',[(d['goal'],d['D'],d['ci95']) for d in comparisons],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=list(MODELS)+['all'],default='all')
    p.add_argument('--replicate',type=int,default=0);p.add_argument('--n-calibration',type=int,default=200000)
    p.add_argument('--n-test',type=int,default=200000);a=p.parse_args()
    out=output_directory(ROOT/'results_final')
    for name in MODELS if a.model=='all' else [a.model]:run(name,a.replicate,a.n_calibration,a.n_test,out)
