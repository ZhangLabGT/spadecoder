#!/usr/bin/env python
"""D3 held-out section - step 2, scoring (registration: none = the sections' own [0, 1] frames; see heldout_section_d3_prepare.py).
For each triplet A, B, C (B held out, t = 1/2) and each A spot with a matched B and C spot (nearest spot within one spot spacing):
  observed  : B's matched pseudo-spot (normalised spots, per 1000)
  augmented : SpaDecoder's augmented slice from A and C (on A's spots), rescaled to sum 1000 per spot (comparable scale)
  baseline  : depth-weighted average of the endpoints, 0.5 x A spot + 0.5 x matched C spot
  reference : A alone, C alone (matched spot)
Per gene (genes varying in the observed section): spatial Pearson correlation across spots and mean absolute error.
Per triplet and pooled (per-gene values averaged over the 10 triplets): share of genes where the augmented slice beats the baseline,
Wilcoxon signed-rank test on the paired per-gene values.
Output: dataset1_merfish_moffitt2018/results/heldout_section/{per_gene,summary}.csv, heldout_section_scores.{png,pdf}"""
# --- reproduction-set paths (see reproduce/README.md) -------------------------------------------------------------
import os as _os, sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # the repository (folder 'spadecoder')
_REPO_PARENT = _os.path.dirname(_REPO)
_sys.path.insert(0, _REPO_PARENT)       # so that 'import spadecoder.code' finds the repository's code/ package
DATA_ROOT = _os.environ.get('SPADECODER_DATA', _os.path.join(_REPO_PARENT, 'spadecoder_data')).rstrip('/') + '/'
ENVS_ROOT = _os.environ.get('SPADECODER_ENVS', _os.path.dirname(_sys.prefix)).rstrip('/') + '/'
FIGS_ROOT = _os.environ.get('SPADECODER_FIGS', DATA_ROOT + 'files_for_manuscript').rstrip('/') + '/'
REPO_CODE = _os.path.join(_REPO, 'code') + '/'
# -------------------------------------------------------------------------------------------------------------------
import pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
D = DATA_ROOT + 'dataset1_merfish_moffitt2018/'; OUT = D + 'results/heldout_section/'
L = pickle.load(open(D + 'results/simulations/v2_numaugment_test/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k.pickle', 'rb'))['linear_0'][0]
R = pickle.load(open(OUT + 'prepared.pickle', 'rb'))['triplets']; genes = list(L['0'].var_names); REG = 'none'
X = lambda k: np.asarray(L[k].X, float)
rows = []
for k, t in R.items():
    mB, mC = t['match'][REG]['B'], t['match'][REG]['C']; ok = (mB >= 0) & (mC >= 0)
    obs = X(t['B'])[mB[ok]]; XA = X(t['A'])[ok]; XC = X(t['C'])[mC[ok]]
    pr = t['pred'][ok]; pr = pr / pr.sum(1, keepdims=True) * 1000
    meth = {'augmented': pr, 'baseline': .5 * XA + .5 * XC, 'A_only': XA, 'C_only': XC}
    for g in range(len(genes)):
        o = obs[:, g]
        if o.std() == 0: continue
        d = dict(triplet=k, A=t['A'], B=t['B'], C=t['C'], bregma_B=t['bregma'][1], n_spots=int(ok.sum()), gene=genes[g])
        for m, v in meth.items():
            v = v[:, g]; d['corr_' + m] = np.corrcoef(v, o)[0, 1] if v.std() > 0 else np.nan; d['mae_' + m] = np.abs(v - o).mean()
        rows.append(d)
G = pd.DataFrame(rows); G.to_csv(OUT + 'per_gene.csv', index=False)
def summ(df, label):
    d = dict(triplet=label, n_genes=len(df))
    for m in ('corr', 'mae'):
        for me in ('augmented', 'baseline', 'A_only', 'C_only'):
            d[f'{m}_{me}'] = df[f'{m}_{me}'].median() if m == 'corr' else df[f'{m}_{me}'].mean()
        x = df[[f'{m}_augmented', f'{m}_baseline']].dropna()
        better = (x.iloc[:, 0] > x.iloc[:, 1]) if m == 'corr' else (x.iloc[:, 0] < x.iloc[:, 1])
        d[f'{m}_pct_genes_augmented_better'] = 100 * better.mean(); d[f'{m}_wilcoxon_p'] = wilcoxon(x.iloc[:, 0], x.iloc[:, 1]).pvalue
    return d
S = [summ(g, k) for k, g in G.groupby('triplet')]
pooled = G.groupby('gene')[[c for c in G.columns if c.startswith(('corr_', 'mae_'))]].mean()
S.append(summ(pooled, 'pooled')); S = pd.DataFrame(S); S.to_csv(OUT + 'summary.csv', index=False)
pd.set_option('display.width', 250); print(S.round(4).to_string(index=False))
# figure: per triplet, median per-gene correlation and mean MAE per method
col = {'augmented': '#2a78d6', 'baseline': '#9a9993', 'A_only': '#eb6834', 'C_only': '#3e9e57'}
lab = {'augmented': 'SpaDecoder augmented slice (A + C)', 'baseline': 'endpoint average 0.5 A + 0.5 C', 'A_only': 'A only', 'C_only': 'C only'}
T = S[S.triplet != 'pooled']; br = [R[k]['bregma'][1] for k in T.triplet]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for i, (m, yl) in enumerate((('corr', 'median per-gene spatial correlation'), ('mae', 'mean per-gene MAE (per 1000)'))):
    for me in col:
        ax[i].plot(br, T[f'{m}_{me}'], '-o', color=col[me], lw=2 if me in ('augmented', 'baseline') else 1.2, ms=6 if me in ('augmented', 'baseline') else 4, label=lab[me])
    ax[i].set_xlabel('held-out section B, Bregma (mm)'); ax[i].set_ylabel(yl)
    for s_ in ('top', 'right'): ax[i].spines[s_].set_visible(False)
ax[0].legend(frameon=False, fontsize=9)
p = S[S.triplet == 'pooled'].iloc[0]
fig.suptitle(f'D3 (Moffitt MERFISH, animal 1): held-out section predicted from its two neighbours (50 um either side), 10 triplets, no registration.  '
             f'Pooled: augmented beats the endpoint average on {p.corr_pct_genes_augmented_better:.0f}% of genes (correlation, p = {p.corr_wilcoxon_p:.1g}) '
             f'and {p.mae_pct_genes_augmented_better:.0f}% (MAE, p = {p.mae_wilcoxon_p:.1g})', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, .93))
for e in ('png', 'pdf'): fig.savefig(OUT + f'heldout_section_scores.{e}', dpi=150)
print('saved')
