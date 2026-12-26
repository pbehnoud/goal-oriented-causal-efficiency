"""Create transparent CSV/JSON summaries from executed results only."""
import json,csv,glob
from pathlib import Path
import argparse
from paths import WORK_ROOT, source_root, ensure_workdirs, add_source_argument
import numpy as np


def main(source):
 R=source_root(source);ensure_workdirs()
 runs=[];records=[]
 for f in sorted((R/'results').glob('state_n*_r*.json')):
  if '_C' in f.stem:continue
  d=json.loads(f.read_text())
  if d.get('status')!='completed independent A/B/C':continue
  runs.append(d)
  for x in d['fits']:
   row=dict(dim=d['dim'],replicate=d['replicate'],label=x['label'],goal=x['goal'],p_A=x['p_nominal'],
            method=x['method'],K=x['K'],threshold=x['threshold'],delta=x['delta'],status=x.get('failure_stage','success'),failure=x.get('failure',''))
   if 'calibration' in x:
    c=x['calibration'];t=x['test'];row.update(J_A=x['J_A'],J_B=c['J'],p_B=c['p'],eta=c['eta'],rho=c['rho'],
      eta_low=c['eta_ci95'][0],eta_high=c['eta_ci95'][1],ESS_fraction=c['ESS_frac'],event_ESS=c['event_ESS'],
      mass=c['mass'],amplitude=c['scale'],slope=c['derivative'],
      p_C=t['p'],q_C=t['q'],uplift=t['uplift_fraction'],uplift_low=t['uplift_fraction_ci95'][0],uplift_high=t['uplift_fraction_ci95'][1],
      combined_z=t['combined_z'],within10_point=abs(t['uplift_fraction']-1)<=.1,
      within10_interval=t['pointwise_ci_within_ten_percent'],rw_direct_z=t['rw_direct_z'],fit_seconds=x['fit_seconds'],cal_seconds=x['calibration_seconds'])
   records.append(row)
 if records:
  fields=[]
  for r in records:
   for k in r:
    if k not in fields:fields.append(k)
  with (WORK_ROOT/'results'/'all_state_cases.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
 summaries=[]
 for n in [40,80,160,320]:
  dd=[d for d in runs if d['dim']==n]
  if not dd:continue
  s=dict(dim=n,replications=len(dd),N_A=dd[0]['settings']['N_A'],N_B=dd[0]['settings']['N_B'],N_C=dd[0]['settings']['N_C'],
    median_ref_seconds=float(np.median([d['seconds_A']+d['seconds_B'] for d in dd])),
    median_total_seconds=float(np.median([d['seconds_total'] for d in dd])),
    median_fit_rss_mib=float(np.median([d['rss_peak_fit_mib'] for d in dd])),
    test_branches=len(dd[0]['controls']))
  for goal in ['terminal','maximum']:
   rr=[r for r in records if r['dim']==n and r['goal']==goal and r['p_A']==.05 and r['method']=='score' and r['status']=='success']
   if rr:s[goal]=dict(eta_mean=float(np.mean([r['eta'] for r in rr])),eta_min=min(r['eta'] for r in rr),eta_max=max(r['eta'] for r in rr),
     uplift_min=min(r['uplift'] for r in rr),uplift_max=max(r['uplift'] for r in rr),within10_point=sum(r['within10_point'] for r in rr),
     within10_interval=sum(r['within10_interval'] for r in rr),n=len(rr))
  summaries.append(s)
 primary=[r for r in records if r['method']=='score' and r['p_A']==.05 and r['status']=='success']
 rare=[r for r in records if r['method']=='score' and r['p_A']==.01 and r['status']=='success']
 comparisons=[]
 for d in runs:
  for c in d['cost_comparisons']:comparisons.append(dict(dim=d['dim'],replicate=d['replicate'],**c))
 scorecomp=[c for c in comparisons if c['method']=='score']
 out=dict(completed_runs=len(runs),state_rows=len(records),failures=[r for r in records if r['status']!='success'],
  primary_score=dict(n=len(primary),uplift_range=[min([r['uplift'] for r in primary],default=0),max([r['uplift'] for r in primary],default=0)],
    within10_point=sum(r['within10_point'] for r in primary),within10_interval=sum(r['within10_interval'] for r in primary)),
  rare_score=dict(n=len(rare),uplift_range=[min([r['uplift'] for r in rare],default=0),max([r['uplift'] for r in rare],default=0)],
    within10_point=sum(r['within10_point'] for r in rare),within10_interval=sum(r['within10_interval'] for r in rare)),
  score_full_ratio_range=[min([c['J_B_ratio'] for c in scorecomp],default=0),max([c['J_B_ratio'] for c in scorecomp],default=0)],
  score_full_ratio_median=float(np.median([c['J_B_ratio'] for c in scorecomp])) if scorecomp else None,
  by_dimension=summaries,cost_comparisons=comparisons)
 if len(summaries)==4:
  out['reference_time_ratio_320_over_40']=summaries[-1]['median_ref_seconds']/summaries[0]['median_ref_seconds']
  out['reference_time_loglog_slope']=float(np.polyfit(np.log([s['dim'] for s in summaries]),np.log([s['median_ref_seconds'] for s in summaries]),1)[0])
 (WORK_ROOT/'results'/'summary.json').write_text(json.dumps(out,indent=2))
 print(json.dumps({k:v for k,v in out.items() if k not in ['cost_comparisons','by_dimension']},indent=2))
 print(json.dumps(summaries,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    add_source_argument(parser,required=True)
    args=parser.parse_args()
    main(args.source)
