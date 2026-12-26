"""Independent A/B/C Lorenz-96 scaling study. New computations, not old results.

Each result checkpoints after fitting/calibration and after every direct-test
shard. All controls and their thresholds are frozen before C is generated.
The three methods share paired C noise; no test-dependent retuning is permitted.
"""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse,json,time,platform,hashlib
from pathlib import Path
from paths import WORK_ROOT, CACHE_ROOT, ensure_workdirs, input_path, add_source_argument, peak_rss_mib
import numpy as np
from scipy.stats import norm
from l96_engine import simulate,aggregate_scores,warmup,DEFAULT_THREADS
from calibration_cache import save_cache
from initial_state import reference_state
from goce_estimator import EmpiricalGOCE
from ray_inference import calibrate,audit_pair
ROOT=WORK_ROOT
CACHE=CACHE_ROOT


def write(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    def default(o):
        if isinstance(o,np.ndarray):return o.tolist()
        if isinstance(o,np.generic):return o.item()
        raise TypeError(type(o))
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(d,indent=2,default=default));temp.replace(path)


def seed_for(dim,rep,stage):
    idx=[40,80,160,320].index(dim)
    return 100000000+rep*10000000+idx*2000000+stage*300000


def cost(alpha,dk):return float(.5*np.sum(np.asarray(alpha)**2*dk))


def fit_all(A,B,goals,ps,M,methods=('score','full','constant')):
    dk=np.full(4*M,1/M); fits=[]; comparisons=[];controls=[np.zeros(4*M)];IF={}
    for goal in goals:
      for p in ps:
        theta=float(np.quantile(A[goal][:,0],1-p));G=A[goal][:,0]>theta;Gb=B[goal][:,0]>theta;delta=p/2
        problem=EmpiricalGOCE(A['S'],G,dk,1.)
        for method in methods:
            t=time.perf_counter();label=f'{goal}_{p:g}_{method}'
            row=dict(label=label,goal=goal,p_nominal=p,threshold=theta,delta=delta,method=method,
                     p_fitting=float(G.mean()),events_fitting=int(G.sum()),K=4*M,M=M)
            try:
                if method=='full':
                    sol=problem.solve(delta)
                    row['optimizer']=sol
                    if not sol['empirical_feasible']:raise RuntimeError(sol['reason'])
                    d=np.asarray(sol['alpha'])
                else:
                    g=problem.g.copy()
                    if method=='constant':g=np.repeat(g.reshape(4,M).mean(axis=1),M)
                    if g@g<=1e-20:raise RuntimeError('Zero empirical score direction')
                    z=delta*g/(g@g);d=z/np.sqrt(dk)
                    acal,_,_=calibrate(A['S']@d,G,cost(d,dk),delta)
                    d*=acal['scale']
                row.update(direction=d.tolist(),J_A=cost(d,dk),fit_seconds=time.perf_counter()-t)
            except Exception as e:
                row.update(failure_stage='A',failure=str(e),fit_seconds=time.perf_counter()-t)
                fits.append(row);continue
            tb=time.perf_counter()
            try:
                cal,ifeta,_=calibrate(B['S']@d,Gb,row['J_A'],delta)
                row.update(calibration=cal,calibration_seconds=time.perf_counter()-tb,
                           alpha=(cal['scale']*d).tolist(),branch=len(controls))
                controls.append(cal['scale']*d);IF[label]=ifeta
            except Exception as e:row.update(failure_stage='B',failure=str(e),calibration_seconds=time.perf_counter()-tb)
            fits.append(row)
            print('FIT',label,'J',row.get('calibration',{}).get('J'),'eta',row.get('calibration',{}).get('eta'),
                  'failure',row.get('failure',''),flush=True)
        rows=[r for r in fits if r['goal']==goal and r['p_nominal']==p and 'calibration' in r]
        f=next((r for r in rows if r['method']=='full'),None)
        if f:
            for r in rows:
                if r['method']=='full':continue
                ratio=r['calibration']['J']/f['calibration']['J']
                # Same goal => numerator cancels; IF(log J_r/J_f) = IFeta_f - IFeta_r.
                se=float(np.std(IF[f['label']]-IF[r['label']],ddof=1)/np.sqrt(len(Gb)))
                comparisons.append(dict(goal=goal,p_nominal=p,method=r['method'],reference='full',
                    J_A_ratio=r['J_A']/f['J_A'],J_B_ratio=ratio,log_ratio_se=se,
                    ci95=(ratio*np.exp(np.array([-1.,1.])*1.96*se)).tolist()))
    return fits,comparisons,np.asarray(controls)


def run(args):
    dim=args.dim;rep=args.rep;M=args.M;name=args.name or f'state_n{dim}_r{rep}'
    ensure_workdirs()
    path=ROOT/'results'/f'{name}.json'; cache=CACHE/f'{name}_BC.npz'
    initial=reference_state(dim);warmup()
    if args.stage=='fit':
        t0=time.perf_counter();seedA=seed_for(dim,rep,0);seedB=seed_for(dim,rep,1)
        if args.name and args.name.startswith('basis'):seedA+=40000000;seedB+=40000000
        print(name,'A',args.na,flush=True)
        A=simulate(args.na,dim,seedA,burn=0,initial=initial,M=M,dt=args.dt)
        print(name,'B',args.nb,flush=True)
        B=simulate(args.nb,dim,seedB,burn=0,initial=initial,M=M,dt=args.dt)
        ps=[.05,.01] if dim in [40,320] and not args.name else [.05]
        goals=['terminal','maximum'] if not args.name else ['terminal']
        if args.name:ps=[.05]
        fits,comps,controls=fit_all(A,B,goals,ps,M)
        out=dict(experiment='conditional-forecast state scaling' if not args.name else 'control-basis scaling',
            name=name,dim=dim,replicate=rep,K=4*M,settings=dict(F=8.,sigma=1.,dt=args.dt,T=1.,burn=0.,
                initial_law='point mass at recorded reference state',initial=initial.tolist(),
                controlled_sites_one_based=[dim-1,dim,2,3],N_A=args.na,N_B=args.nb,N_C=args.nc,
                seed_A=seedA,seed_B=seedB,seed_C=seed_for(dim,rep,2)+(40000000 if args.name and args.name.startswith('basis') else 0),
                threads=DEFAULT_THREADS,batch=2048,goals=goals,p_nominal=ps),
            fits=fits,cost_comparisons=comps,seconds_A=A['seconds'],seconds_B=B['seconds'],
            seconds_fit_total=float(sum(r['fit_seconds'] for r in fits)),
            seconds_scalar_calibration=float(sum(r.get('calibration_seconds',0) for r in fits)),
            seconds_fit_stage=time.perf_counter()-t0,
            rss_peak_fit_mib=peak_rss_mib(),
            controls=controls.tolist(),C_shards=[],status='calibrated, awaiting independent C')
        write(path,out)
        # Reference scores remain outside the deliverable; they can be regenerated.
        save_cache(name,B)
        print('SAVED',path,flush=True)
    elif args.stage=='test':
        out=json.loads(path.read_text());cfg=out['settings'];controls=np.asarray(out['controls'])
        shard=args.shard;size=cfg['N_C']//args.shards
        n=size if shard<args.shards-1 else cfg['N_C']-size*shard
        seed=cfg['seed_C']+shard*size
        print(name,'C shard',shard,n,flush=True)
        C=simulate(n,dim,seed,burn=0,initial=initial,controls=controls,M=M,dt=cfg['dt'])
        rows=[]
        for r in out['fits']:
            if 'branch' not in r:continue
            g0=C[r['goal']][:,0]>r['threshold'];g1=C[r['goal']][:,r['branch']]>r['threshold']
            ctrl=np.asarray(r['alpha']);lw=C['S']@ctrl-r['calibration']['J'];w=np.exp(lw)
            diff=g0*(w-1.);direct=g1.astype(float)-g0
            error=diff-direct
            rows.append(dict(label=r['label'],counts=[int(np.sum(~g0&~g1)),int(np.sum(~g0&g1)),
                    int(np.sum(g0&~g1)),int(np.sum(g0&g1))],
                rw_uplift_sum=float(diff.sum()),rw_uplift_sqsum=float(diff@diff),
                rw_minus_direct_sum=float(error.sum()),rw_minus_direct_sqsum=float(error@error),
                weight_sum=float(w.sum()),weight_sqsum=float(w@w)))
        sp=ROOT/'results'/f'{name}_C{shard}.json'
        write(sp,dict(shard=shard,shards=args.shards,N=n,seed=seed,seconds=C['seconds'],
                      rss_peak_mib=peak_rss_mib(),
                      final_state_maxabs=C['state_maxabs_final'],rows=rows))
        print('SAVED',sp,flush=True)
    elif args.stage=='finish':
        out=json.loads(path.read_text());shards=[json.loads((ROOT/'results'/f'{name}_C{k}.json').read_text()) for k in range(args.shards)]
        for r in out['fits']:
            if 'branch' not in r:continue
            vals=[next(s for s in sh['rows'] if s['label']==r['label']) for sh in shards]
            counts=np.sum([v['counts'] for v in vals],axis=0);n=int(counts.sum())
            # Reconstruct the four pair types solely to reuse the audited paired-statistics function.
            g0=np.repeat([False,False,True,True],counts);g1=np.repeat([False,True,False,True],counts)
            test=audit_pair(g0,g1,r['calibration']['J'],r['delta'])
            varratio=r['calibration']['derivative']*r['calibration']['scale_se']/r['delta']
            test['calibration_se_fraction']=float(varratio)
            test['combined_se_fraction']=float(np.hypot(varratio,test['uplift_fraction_se']))
            test['combined_z']=(test['uplift_fraction']-1)/test['combined_se_fraction']
            test['counts_00_01_10_11']=counts.tolist()
            es=sum(v['rw_minus_direct_sum'] for v in vals);ess=sum(v['rw_minus_direct_sqsum'] for v in vals)
            ese=np.sqrt(max(0,(ess-es*es/n)/(n-1)/n))
            test['reweight_minus_direct']=es/n;test['reweight_minus_direct_se']=float(ese)
            test['rw_direct_z']=float(es/n/ese) if ese>0 else 0.
            lo,hi=test['uplift_fraction_ci95']
            test['pointwise_ci_within_ten_percent']=bool(lo>=.9 and hi<=1.1)
            r['test']=test
        out.update(C_shards=[dict(N=s['N'],seed=s['seed'],seconds=s['seconds'],rss_peak_mib=s['rss_peak_mib']) for s in shards],
            seconds_C=float(sum(s['seconds'] for s in shards)),
            rss_peak_test_mib=float(max(s['rss_peak_mib'] for s in shards)),status='completed independent A/B/C')
        out['seconds_total']=out['seconds_fit_stage']+out['seconds_C']
        write(path,out)
        for r in out['fits']:
            if 'test'in r:print(r['label'],'uplift',round(r['test']['uplift_fraction'],3),'CI',r['test']['uplift_fraction_ci95'],flush=True)
    else:raise ValueError(args.stage)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dim',type=int,default=40);p.add_argument('--rep',type=int,default=0)
    p.add_argument('--M',type=int,default=10);p.add_argument('--dt',type=float,default=.005)
    p.add_argument('--name',default='');p.add_argument('--stage',choices=['fit','test','finish'],required=True)
    p.add_argument('--na',type=int,default=100000);p.add_argument('--nb',type=int,default=200000)
    p.add_argument('--nc',type=int,default=200000);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2)
    run(p.parse_args())
