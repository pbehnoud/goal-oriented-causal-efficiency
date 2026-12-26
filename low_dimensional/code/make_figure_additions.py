"""Make the added GOCE figures from existing, unchanged study outputs.

This script performs no simulation, fitting, calibration, or new inference.
It plots recorded values and writes only to the selected study work directory.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
try:
    from .paths import WORK_ROOT, REFERENCE_ROOT, input_root, output_directory, prepare_workdir, configure_matplotlib_cache
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, REFERENCE_ROOT, input_root, output_directory, prepare_workdir, configure_matplotlib_cache
configure_matplotlib_cache()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FuncFormatter

ROOT = REFERENCE_ROOT
OUT = WORK_ROOT / 'figures_added'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
MODELS = ('dyad', 'topographic', 'spekf')
NAMES = {'dyad': 'Dyad', 'topographic': 'Topographic', 'spekf': 'SPEKF-type'}
MARKERS = {'dyad': 'o', 'topographic': 's', 'spekf': '^'}
RECORDS: dict[str, dict] = {}

def read(rel: str):
    path = ROOT / rel
    if not path.is_file():
        raise FileNotFoundError(f'Required recorded input missing: {path}')
    return json.loads(path.read_text())

def finish(fig, ax, name: str, sources: list[str], plotted: list[dict]):
    ax.tick_params(labelsize=9)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    fig.tight_layout(pad=0.7)
    pdf = OUT / (name + '.pdf')
    fig.savefig(pdf, bbox_inches='tight', pad_inches=0.03,
                metadata={'Title': name, 'Subject': 'Recorded GOCE results; no new inference'})
    fig.savefig(OUT / (name + '.png'), dpi=170, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    RECORDS[name] = {'output': str(pdf.relative_to(WORK_ROOT)), 'sources': sources,
                     'plotted': plotted, 'sha256': hashlib.sha256(pdf.read_bytes()).hexdigest()}


def main(source='reference'):
    global ROOT, OUT, RECORDS
    ROOT=input_root(source)
    OUT=output_directory(WORK_ROOT/'figures_added')
    RECORDS={}
    D = {m: read(f'results_final/{m}_three_split_0.json') for m in MODELS}
    # Main: frozen-control direct response, using the untouched C sample.
    fig, ax = plt.subplots(figsize=(5.8, 3.15))
    rows = [(m, g) for m in MODELS for g in ('terminal', 'maximum')]
    plotted = []
    for level, offset, marker, title in [(0.30, -0.12, 'o', r'$p_A=0.30$'),
                                          (0.005, 0.12, 's', r'$p_A=0.005$')]:
        vals, bands = [], []
        for m, goal in rows:
            lab = f'{goal}_{level:g}'
            item = next(t for t in D[m]['test'] if t['label'] == lab)
            vals.append(item['uplift_fraction'])
            bands.append(item['uplift_fraction_ci95'])
            plotted.append({'model': m, 'label': lab, 'value': vals[-1], 'ci95': bands[-1]})
        vals, bands = np.array(vals), np.array(bands)
        ax.errorbar(vals, np.arange(len(rows)) + offset,
                    xerr=np.vstack((vals-bands[:, 0], bands[:, 1]-vals)),
                    fmt=marker, markersize=4.8, capsize=2, linestyle='none', label=title)
    ax.set_yticks(np.arange(len(rows)), [f'{NAMES[m]}: {g}' for m,g in rows])
    ax.invert_yaxis()
    ax.axvline(1, linestyle='--', linewidth=0.9)
    ax.set_xlim(0.82, 1.26)
    ax.set_xlabel(r'Achieved uplift / requested $\Delta$')
    ax.grid(axis='x', alpha=.25)
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.01), ncol=2, fontsize=9, frameon=False)
    finish(fig, ax, 'independent_uplift', [f'results_final/{m}_three_split_0.json' for m in MODELS], plotted)

    # Main: all 12 matched-target costs. Log axis resolves small score excesses.
    CD = {m: read(f'results/{m}_calibrated_directions.json')['rows'] for m in MODELS}
    labels = ('terminal_0.05','terminal_0.01','maximum_0.05','maximum_0.01')
    rows = [(m,lab) for m in MODELS for lab in labels]
    fig, ax = plt.subplots(figsize=(5.8, 3.85)); plotted = []
    for method, offset, marker, title in [('event-score', -.19, 'o', 'Event score'),
        ('translation-only', 0, 's', 'Location'), ('location-scale', .19, '^', 'Location-scale')]:
        vals = []
        for m,lab in rows:
            item=next(t for t in CD[m] if t['label']==lab and t['method']==method)
            vals.append(100*item['relative_excess_cost'])
            plotted.append({'model':m,'label':lab,'method':method,'excess_percent':vals[-1]})
        assert np.all(np.array(vals)>0), 'Log axis requires positive recorded excesses.'
        ax.plot(vals, np.arange(len(rows))+offset, marker, linestyle='none', markersize=4.8, label=title)
    ax.set_yticks(np.arange(len(rows)), [f"{NAMES[m]}: {'T' if lab.startswith('terminal') else 'M'} {lab.split('_')[1]}" for m,lab in rows])
    ax.set_xscale('log');ax.set_xlim(.005,40);ax.set_xticks([.01,.1,1,10],['0.01','0.1','1','10'])
    ax.invert_yaxis();ax.set_xlabel('Excess cost over full empirical solve (%) - logarithmic scale')
    ax.grid(axis='x', which='major', alpha=.25)
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.01), ncol=3, fontsize=8.8, frameon=False)
    finish(fig, ax, 'direction_costs', [f'results/{m}_calibrated_directions.json' for m in MODELS], plotted)

    # Supplement: exact, already tabulated Gaussian comparisons at the three levels.
    a=read('results_final/analytic_checks.json')
    rr=a['indicator_comparison'];p=np.array([r['p'] for r in rr])
    fig, ax = plt.subplots(figsize=(5.55,2.85));plotted=[]
    for key,marker,label in [('sobol','o',r'Indicator Sobol index $S_y(G)$'),
                            ('exact_rho','s',r'Finite-shift GOCE, $\Delta=p/2$'),
                            ('local_rho','^',r'Local GOCE, $\Delta\to0$')]:
        y=[r[key] for r in rr];ax.plot(p,y,marker=marker,label=label)
        plotted.extend({'p':r['p'],'quantity':key,'value':r[key]} for r in rr)
    ax.axhline(a['linear_gaussian']['variance_fraction'],linestyle='--',linewidth=1,
               label=r'Linear goal: $\rho=S_y=0.7292$')
    ax.set_xscale('log');ax.invert_xaxis();ax.set_xlabel(r'Baseline event probability $p$');ax.set_ylabel('Efficiency or variance fraction')
    ax.set_ylim(0,.88);ax.grid(alpha=.25);ax.legend(fontsize=8.2,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    finish(fig,ax,'gaussian_comparison',['results_final/analytic_checks.json'],plotted)

    # Supplement: the two exploratory occupation fraction thresholds.
    fig,ax=plt.subplots(figsize=(5.55,2.8));plotted=[]
    for m in MODELS:
        c=[x for x in D[m]['calibration'] if x['goal']=='occupation']
        x=np.array([v['level'] for v in c]);y=np.array([v['eta'] for v in c]);b=np.array([v['eta_ci95'] for v in c])
        ax.errorbar(x,y,yerr=np.vstack((y-b[:,0],b[:,1]-y)),marker=MARKERS[m],capsize=3,label=NAMES[m])
        plotted.extend({'model':m,'level':v['level'],'p_B':v['p'],'eta':v['eta'],'ci95':v['eta_ci95']} for v in c)
    ax.set_xticks([.5,.9]);ax.set_xlim(.46,.94);ax.set_ylim(.25,.6)
    ax.set_xlabel(r'Occupation fraction threshold $f_0$');ax.set_ylabel(r'Calibrated-direction efficiency $\widehat\eta_{\mathbf{d}}$')
    ax.grid(alpha=.25);ax.legend(fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    finish(fig,ax,'occupation_calibrated',[f'results_final/{m}_three_split_0.json' for m in MODELS],plotted)

    # Supplement: conditional-variance fractions, with the existing cluster intervals.
    n=read('results_final/nested_initial.json')
    fig,ax=plt.subplots(figsize=(5.55,2.85));plotted=[]
    for g,mark,name in [('terminal','o','Terminal'),('maximum','s','Path maximum')]:
        rr=[x for x in n['results'] if x['label'].startswith(g)]
        x=np.array([float(r['label'].split('_')[1]) for r in rr]);y=np.array([r['fraction'] for r in rr]);b=np.array([r['ci95'] for r in rr])
        ax.errorbar(x,y,yerr=np.vstack((y-b[:,0],b[:,1]-y)),marker=mark,capsize=3,label=name)
        plotted.extend({'label':r['label'],'fraction':r['fraction'],'ci95':r['ci95']} for r in rr)
    ax.axhline(1,linestyle='--',linewidth=.9);ax.set_xscale('log');ax.invert_xaxis();ax.set_ylim(.68,1.035)
    ax.set_xlabel(r'Nominal fitting probability $p_A$');ax.set_ylabel(r'$\widehat V_0/[\widehat p(1-\widehat p)]$')
    ax.grid(alpha=.25);ax.legend(fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    finish(fig,ax,'initial_state_fraction',['results_final/nested_initial.json'],plotted)


    output_directory(WORK_ROOT/'checks')
    (WORK_ROOT/'checks/figure_data_manifest.json').write_text(json.dumps(RECORDS,indent=2)+'\n')
    print(f'Wrote {len(RECORDS)} statistical figure records from {source} inputs.')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',choices=['reference','work'],default='reference')
    main(parser.parse_args().source)
