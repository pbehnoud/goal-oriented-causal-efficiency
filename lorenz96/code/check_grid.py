"""Paired whole-forecast step refinement for fixed controls and fixed thresholds.

The initial law is a point mass and is identical at both steps. This experiment
changes no initial condition, threshold, fitted direction, or calibrated amplitude.
It is a finite-grid sensitivity check, NOT a continuous-time error certificate.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from paths import WORK_ROOT, CACHE_ROOT, ensure_workdirs, input_path, add_source_argument, peak_rss_mib
import argparse,json,time
import numpy as np
from numba import njit,prange,set_num_threads
from run_study import write
from l96_engine import DEFAULT_THREADS
ROOT=WORK_ROOT

@njit(cache=True,parallel=True)
def coupled(N,dim,seed,offset,x0,controls):
    B=controls.shape[0];dt=.005;M=10;steps=400
    term=np.empty((N,2,B));maximum=np.empty((N,2,B));sites=np.array([dim-2,dim-1,1,2])
    for i in prange(N):
        np.random.seed(seed+offset+i)
        x=np.empty((2,B,dim));y=np.empty_like(x);ma=np.empty((2,B))
        for l in range(2):
            for b in range(B):x[l,b,:]=x0;ma[l,b]=x0[0]
        accum=np.zeros(dim);dw=np.empty(dim)
        for k in range(steps):
            for j in range(dim):dw[j]=np.sqrt(dt/2)*np.random.normal();accum[j]+=dw[j]
            for b in range(B):
                for j in range(dim):
                    f=(x[1,b,(j+1)%dim]-x[1,b,(j-2)%dim])*x[1,b,(j-1)%dim]-x[1,b,j]+8
                    y[1,b,j]=x[1,b,j]+dt/2*f+dw[j]
                for c in range(4):y[1,b,sites[c]]+=dt/2*controls[b,c*M+k//40]
                if y[1,b,0]>ma[1,b]:ma[1,b]=y[1,b,0]
                x[1,b,:]=y[1,b,:]
            if k%2==1:
                for b in range(B):
                    for j in range(dim):
                        f=(x[0,b,(j+1)%dim]-x[0,b,(j-2)%dim])*x[0,b,(j-1)%dim]-x[0,b,j]+8
                        y[0,b,j]=x[0,b,j]+dt*f+accum[j]
                    for c in range(4):y[0,b,sites[c]]+=dt*controls[b,c*M+k//40]
                    if y[0,b,0]>ma[0,b]:ma[0,b]=y[0,b,0]
                    x[0,b,:]=y[0,b,:]
                accum[:]=0.
        for l in range(2):
            for b in range(B):term[i,l,b]=x[l,b,0];maximum[i,l,b]=ma[l,b]
    return term,maximum

def run(dim,source="work"):
    ensure_workdirs()
    src=json.loads(input_path(f'results/state_n{dim}_r0.json',source=source).read_text())
    selected=[r for r in src['fits'] if r['method']=='score' and r['p_nominal']==.05 and 'alpha' in r]
    ctrl=np.vstack([np.zeros(40)]+[r['alpha'] for r in selected]);x0=np.asarray(src['settings']['initial'])
    set_num_threads(DEFAULT_THREADS);coupled(2,dim,111,0,x0,ctrl)
    N=40000;seed=380000000+dim*1000;t0=time.perf_counter()
    term=np.empty((N,2,len(ctrl)));maximum=np.empty_like(term)
    for start in range(0,N,2048):
        n=min(2048,N-start);t,m=coupled(n,dim,seed,start,x0,ctrl);term[start:start+n]=t;maximum[start:start+n]=m
    assert np.all(np.isfinite(term)) and np.all(np.isfinite(maximum))
    rows=[]
    for b,r in enumerate(selected,1):
        x=term if r['goal']=='terminal' else maximum
        D=(x[:,:,b]>r['threshold']).astype(float)-(x[:,:,0]>r['threshold'])
        diff=D[:,1]-D[:,0];change=float(diff.mean()/r['delta']);se=float(diff.std(ddof=1)/np.sqrt(N)/r['delta'])
        rows.append(dict(label=r['label'],threshold=r['threshold'],delta=r['delta'],
            uplift_fractions=(D.mean(0)/r['delta']).tolist(),change=change,se=se,ci95=[change-1.96*se,change+1.96*se],
            baseline_probabilities=(x[:,:,0]>r['threshold']).mean(0).tolist(),
            controlled_probabilities=(x[:,:,b]>r['threshold']).mean(0).tolist()))
    write(ROOT/'checks'/f'grid_n{dim}.json',dict(dim=dim,N=N,seed=seed,dt=[.005,.0025],rows=rows,seconds=time.perf_counter()-t0))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dim',type=int,required=True);add_source_argument(p);a=p.parse_args();run(a.dim,a.source)
