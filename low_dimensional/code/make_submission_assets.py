"""Generate every final numerical table/plot from its recorded JSON source.
No simulation or statistical selection is performed in this script.
"""
from pathlib import Path
import json
import numpy as np
from scipy.stats import norm
try:
    from .paths import WORK_ROOT, REFERENCE_ROOT, input_root, output_directory, prepare_workdir, configure_matplotlib_cache
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, REFERENCE_ROOT, input_root, output_directory, prepare_workdir, configure_matplotlib_cache
configure_matplotlib_cache()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
try:
    from .goce_estimator import d_bern
except ImportError:
    from goce_estimator import d_bern


def main(source='reference'):
    ROOT=input_root(source)
    prepare_workdir()
    OUT=output_directory(WORK_ROOT/'tables_final')
    FIG=output_directory(WORK_ROOT/'figures_final')
    MODELS=['dyad','topographic','spekf'];NAMES={'dyad':'Dyad','topographic':'Topographic','spekf':'SPEKF-type'}
    data={m:json.loads((ROOT/'results_final'/f'{m}_three_split_0.json').read_text()) for m in MODELS}
    def table(name,cols,head,rows):
     text='\\begin{tabular}{'+cols+'}\n\\toprule\n'+head+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(map(str,r))+' \\\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n'
     (OUT/name).write_text(text)
    def lower(x,n=3):return f'{np.floor(x*10**n)/10**n:.{n}f}'
    def ci(x,n=3):return f'$[{x[0]:.{n}f},{x[1]:.{n}f}]$'
    z=norm.ppf(1-.05/12);rows=[]
    for m in MODELS:
     for goal in ['terminal','maximum']:
      d=next(x for x in data[m]['comparisons'] if x['goal']==goal)
      a,b=[next(x for x in data[m]['calibration'] if x['label']==l) for l in d['labels']]
      fam=d['D']*np.exp(np.array([-1,1])*z*d['log_D_se'])
      rows.append([NAMES[m],goal,f"{a['eta']:.3f}",f"{d_bern(a['p']+a['delta'],a['p'])/a['J']:.3f}",f"{b['eta']:.3f}",f"{d_bern(b['p']+b['delta'],b['p'])/b['J']:.3f}",f"{d['D']:.3f}",ci(fam)])
    table('endpoint_main.tex','llrrrrrc',
     r'& & \multicolumn{2}{c}{Common: $p_A=0.30$} & \multicolumn{2}{c}{Rare: $p_A=0.005$} & & \\'+'\n'+
     r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}'+'\n'+
     r'Model & Goal & $\widehat\eta_{\mathbf{d}}$ & $\widehat\rho_{\mathbf{d}}$ & $\widehat\eta_{\mathbf{d}}$ & $\widehat\rho_{\mathbf{d}}$ & $\widehat D$ & Interval',rows)
    rows=[]
    for m in MODELS:
     for d in data[m]['comparisons']:
      rows.append([NAMES[m],d['goal'],f"{d['D']:.4f}",f"{d['log_D_se']:.4f}",ci(d['ci95'],4)])
    table('endpoint_pointwise.tex','llrrr',r'Model & Goal & $\widehat D$ & s.e. of $\log\widehat D$ & Pointwise 95\% interval',rows)
    for m in MODELS:
     rows=[]
     for c in data[m]['calibration']:
      rows.append([c['label'].replace('terminal_', 'T ').replace('maximum_', 'M ').replace('occupation_', 'O '),f"{c['p']:.5f}",f"{c['scale']:.4f}",f"{c['J']:.5f}",f"{c['eta']:.4f}",ci(c['eta_ci95'],4)])
     table(f'calibration_{m}.tex','lrrrrr',r'Goal/setting & $\widehat p_B$ & $\widehat s_B$ & $J$ & $\widehat\eta_{\mathbf{d}}$ & 95\% interval',rows)
     rows=[]
     for t in data[m]['test']:
      rows.append([t['label'].replace('terminal_', 'T ').replace('maximum_', 'M ').replace('occupation_', 'O '),str(t['baseline_events']),str(t['controlled_events']),f"{t['uplift_fraction']:.3f}",ci(t['uplift_fraction_ci95']),lower(t['eta_lower_at_achieved_shift'])])
     table(f'direct_{m}.tex','lrrrrr',r'Goal/setting & $n_0$ & $n_1$ & Uplift/$\Delta$ & 95\% interval & $L_{\eta,\rm ach}$',rows)
     rows=[]
     for c in data[m]['calibration']:
      rows.append([c['label'].replace('terminal_', 'T ').replace('maximum_', 'M ').replace('occupation_', 'O '),f"{c['derivative']:.5f}",f"{c['mass']:.5f}",f"{c['ESS_frac']:.4f}",f"{c['event_ESS']:.1f}",f"{c['residual']:.1e}"])
     table(f'diagnostics_{m}.tex','lrrrrr',r"Goal/setting & $\widehat m$ & Mass & ESS/$N$ & Event ESS & Residual",rows)
    # Separate physical plots; figures use Matplotlib's default color cycle.
    for goal in ['terminal','maximum']:
     fig,ax=plt.subplots(figsize=(3.0,2.65))
     for m in MODELS:
      cc=[c for c in data[m]['calibration'] if c['goal']==goal]
      p=np.array([c['level'] for c in cc]);y=np.array([c['eta'] for c in cc]);bands=np.array([c['eta_ci95'] for c in cc])
      ax.errorbar(p,y,yerr=np.vstack([y-bands[:,0],bands[:,1]-y]),marker={'dyad':'o','topographic':'s','spekf':'^'}[m],capsize=2,label=NAMES[m])
     ax.set_xscale('log');ax.invert_xaxis();ax.set_xlabel(r'Fitting probability $p_A$');ax.set_ylabel(r'$\widehat\eta_{\mathbf{d}}$');ax.set_title('Terminal threshold' if goal=='terminal' else 'Path maximum')
     ax.legend(fontsize=8);ax.grid(True,alpha=.25);fig.tight_layout();fig.savefig(FIG/f'eta_{goal}.pdf');fig.savefig(FIG/f'eta_{goal}.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.8,3.7))
    for m in MODELS:
     s=data[m]['shape'];p=np.asarray(s['levels']);y=np.asarray(s['median_aligned_residual']);c=np.asarray(s['residual_ci95'])
     ax.errorbar(p,y,yerr=np.maximum(0,np.vstack([y-c[0],c[1]-y])),marker={'dyad':'o','topographic':'s','spekf':'^'}[m],capsize=2,label=NAMES[m])
    ax.axhline(0,linestyle='--',linewidth=1.0);ax.set_xlabel('Quantile level');ax.set_ylabel('Median-aligned quantile difference');ax.legend();ax.grid(True,alpha=.25);fig.tight_layout();fig.savefig(FIG/'quantile_shape.pdf');fig.savefig(FIG/'quantile_shape.png',dpi=160);plt.close(fig)
    rows=[[NAMES[m],f"{data[m]['shape']['iqr_ratio']:.4f}",ci(data[m]['shape']['iqr_ratio_ci95'],4)] for m in MODELS]
    table('quantile_scale.tex','lrr',r'Model & Interquantile scale ratio & Pointwise 95\% interval',rows)
    rows=[]
    for rep in range(3):
     d=json.loads((ROOT/'results_final'/f'topographic_three_split_{rep}.json').read_text())
     for g in ['terminal','maximum']:
      x=next(t for t in d['comparisons'] if t['goal']==g)
      rows.append([str(rep+1),str(d['seed_calibration']),str(d['seed_test']),g,f"{x['D']:.3f}",ci(x['ci95'])])
    table('topographic_repeats.tex','rrrlrr',r'Pair & Seed $B$ & Seed $C$ & Goal & $\widehat D$ & Pointwise 95\% interval',rows)
    nested=json.loads((ROOT/'results_final/nested_initial.json').read_text());rows=[]
    for t in nested['results']:
     rows.append([t['label'].replace('terminal_', 'T ').replace('maximum_', 'M ').replace('occupation_', 'O '),f"{t['p']:.4f}",f"{t['fraction']:.4f}",ci(t['ci95'],4),f"{t['local_multiplier']:.3f}"])
    table('nested_initial.tex','lrrrr',r'Goal/setting & $\widehat p$ & $\widehat V_0/\widehat{\Var}(G)$ & 95\% interval & Multiplier',rows)
    rows=[]
    for m in MODELS:
     rr=json.loads((ROOT/'results'/f'{m}_calibrated_directions.json').read_text())['rows']
     for lab in ['terminal_0.05','terminal_0.01','maximum_0.05','maximum_0.01']:
      x=[next(t for t in rr if t['label']==lab and t['method']==method) for method in ['event-score','translation-only','location-scale']]
      rows.append([NAMES[m],lab.replace('_',r'\_')]+[f"{100*t['relative_excess_cost']:.3f}" for t in x])
    table('direction_costs.tex','llrrr',r'Model & Goal/setting & Score & Location & Location--scale',rows)
    certpath=ROOT/'results_final/certified_targets.json'
    if certpath.exists():
     cert=json.loads(certpath.read_text());rows=[]
     for t in cert['results']:
      z=t['test'];v=z['exact_uplift_interval'][0]/t['delta'];eta=t['eta_requested_lower'];rho=t['rho_requested_lower']
      rows.append([NAMES[t['model']],t['label'].split('_')[0],f"{t['J']:.4f}",lower(v),r'$\checkmark$' if z['requested_uplift_certified'] else '--',lower(eta) if eta is not None else '--',lower(rho,4) if rho is not None else '--'])
     table('certificates.tex','llrrcrr',r'Model & Goal & $J(\mathbf{u})$ & $(q_L-p_U)/\Delta$ & Request certified & $L_{\eta,\rm req}$ & $L_{\rho,\rm req}$',rows)
    fg=ROOT/'results_final/full_grid_spekf.json'
    if fg.exists():
     f=json.loads(fg.read_text());rows=[]
     for x in f['rows']:rows.append([f"{x['dt']:.6f}",f"{x['p']:.5f}",f"{x['q']:.5f}",f"{x['uplift_fraction']:.3f}"])
     table('full_grid.tex','rrrr',r'Step & $\widehat p$ & $\widehat q$ & Uplift/$\Delta$',rows)
    # Minor-revision diagnostics and unambiguous direct-test interval display.
    try:
     from .check_delivery_uncertainty import write_tables as write_delivery_tables
    except ImportError:
     from check_delivery_uncertainty import write_tables as write_delivery_tables
    write_delivery_tables(ROOT,WORK_ROOT)
    print('Generated tables and figures from recorded results.')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',choices=['reference','work'],default='reference')
    main(parser.parse_args().source)
