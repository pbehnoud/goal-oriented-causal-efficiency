"""Fresh D tests: four prespecified n=320 score controls with a 50% B margin.

The original requested shift stays Delta. The B target is 1.5*Delta. Four
rectangles each receive alpha=.05/4, i.e. eight CP marginal intervals share .05.
The D result is never used to retune or select the reported controls.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
from paths import WORK_ROOT, CACHE_ROOT, ensure_workdirs, input_path, add_source_argument, peak_rss_mib
import numpy as np
from l96_engine import simulate,warmup
from run_study import write
from calibration_cache import load_cache
from ray_inference import calibrate,audit_pair
from goce_estimator import d_bern
from scipy.stats import norm
ROOT=WORK_ROOT;CACHE=CACHE_ROOT

def run(stage,shard,source="work"):
 ensure_workdirs()
 p=ROOT/'results'/'certificates.json';warmup()
 if stage=='fit':
  src=json.loads(input_path('results/state_n320_r0.json',source=source).read_text());cfg=src['settings'];B=load_cache(src)
  rows=[];ctrl=[np.zeros(40)]
  for r in src['fits']:
   if r['method']!='score':continue
   row=dict(label=r['label'],goal=r['goal'],p_nominal=r['p_nominal'],threshold=r['threshold'],delta=r['delta'],margin=1.5)
   try:
    direction=np.asarray(r['direction']);G=B[r['goal']]>r['threshold']
    cal,_,_=calibrate(B['S']@direction,G,r['J_A'],1.5*r['delta'])
    row.update(calibration=cal,alpha=(cal['scale']*direction).tolist(),branch=len(ctrl));ctrl.append(cal['scale']*direction)
   except Exception as e:row['failure']=str(e)
   rows.append(row)
  write(p,dict(rows=rows,initial=cfg['initial'],controls=np.asarray(ctrl).tolist(),N_D=200000,seed_D=330000000,
        family_error=.05,number_prespecified=4,status='margin controls frozen before D'))
 elif stage=='test':
  d=json.loads(p.read_text());n=d['N_D']//2
  D=simulate(n,320,d['seed_D']+shard*n,burn=0,initial=np.asarray(d['initial']),controls=np.asarray(d['controls']))
  rows=[]
  for r in d['rows']:
   if 'branch' not in r:continue
   g0=D[r['goal']][:,0]>r['threshold'];g1=D[r['goal']][:,r['branch']]>r['threshold']
   rows.append(dict(label=r['label'],counts=[int(np.sum(~g0&~g1)),int(np.sum(~g0&g1)),int(np.sum(g0&~g1)),int(np.sum(g0&g1))]))
  write(ROOT/'results'/f'certificates_D{shard}.json',dict(rows=rows,N=n,seed=d['seed_D']+shard*n,seconds=D['seconds']))
 else:
  d=json.loads(p.read_text());sh=[json.loads((ROOT/'results'/f'certificates_D{k}.json').read_text()) for k in [0,1]]
  for r in d['rows']:
   if 'branch' not in r:continue
   ct=np.sum([next(r0['counts'] for r0 in s['rows'] if r0['label']==r['label']) for s in sh],axis=0)
   test=audit_pair(np.repeat([0,0,1,1],ct),np.repeat([0,1,0,1],ct),r['calibration']['J'],r['delta'],alpha=.05/4)
   pl,pu,ql,qu=test['marginal_rectangle'];delta=r['delta'];J=r['calibration']['J']
   test['requested_delivery_lower']=(ql-pu)/delta
   if ql-pu>=delta and pu+delta<.5:
    test['eta_lower_requested']=float(.5*(norm.ppf(pu+delta)-norm.ppf(pu))**2/J)
    test['rho_lower_requested']=float(d_bern(pu+delta,pu)/J)
   else:test['eta_lower_requested']=test['rho_lower_requested']=0.
   test['counts_00_01_10_11']=ct.tolist();r['test']=test
  d['status']='completed independent D';d['seconds_D']=sum(s['seconds'] for s in sh);write(p,d)
  for r in d['rows']:print(r['label'],r.get('test',{}).get('requested_delivery_lower'),r.get('test',{}).get('eta_lower_requested'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['fit','test','finish']);p.add_argument('--shard',type=int,default=0);add_source_argument(p);a=p.parse_args();run(a.stage,a.shard,a.source)
