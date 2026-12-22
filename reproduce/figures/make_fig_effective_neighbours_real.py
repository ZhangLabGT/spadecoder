#!/usr/bin/env python
"""Effective neighbourhood of a spot in the default model (K=20, bw3d 8), real data only (d3 Moffitt2018, d4 Janesick,
thymus). Input: ../fig2_supp4_effective_neighbours/effective_neighbours_per_spot_real.csv
(compute_effective_neighbours.py --only-real).
  a: mean share of a spot's total weight from each source
  b: number of other spots with weight >= 1e-4 of the spot's total, within-slice vs adjacent-slice (via imputed slices)
-> effective_neighbours_real.{png,pdf}, effective_neighbours_real_summary.csv"""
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
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
D = FIGS_ROOT + "fig2_supp4_effective_neighbours/"
df = pd.read_csv(D + "effective_neighbours_per_spot_real.csv", dtype={'slice': str})
ROWS = [('Moffitt2018', 'Real, 12 sections'), ('Janesick2023', 'Real, 2 sections'), ('Thymus', 'Real, 4 sections')]
LAB = ['Moffitt2018\n12 sections', 'Janesick2023\n2 sections', 'Thymus\n4 sections']
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
INK, GRID = '#222222', '#E3E3E3'
SRC = [('share_within_self', 'Within-slice: spot itself', '#1F4E8C'),
       ('share_within_other', 'Within-slice: LSTA neighbours', '#7FA7D9'),
       ('share_imputed_self', 'Imputed slices: spot itself', '#E0A33A'),
       ('share_adjacent_via_imputed', 'Imputed slices: aligned adjacent-slice spots', '#2E8B6E')]
sub = {r: df[(df.dataset == r[0]) & (df.setting == r[1])] for r in ROWS}
y = np.arange(len(ROWS))[::-1].astype(float)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.08))
ax = axes[0]; left = np.zeros(len(ROWS))
for s, lab, c in SRC:
    v = np.array([sub[r][s].mean() for r in ROWS])
    ax.barh(y, v, left=left, color=c, edgecolor='white', linewidth=2, height=0.62, label=lab)
    for yi, l, vi in zip(y, left, v):
        if vi >= 0.06:
            ax.text(l + vi / 2, yi, f'{vi:.2f}', ha='center', va='center', fontsize=9.5, color='white' if c != '#E0A33A' else INK)
    left += v
ax.set_xlim(0, 1); ax.set_xlabel("Mean share of a spot's total weight")
ax.set_title("a  Where a spot's weight comes from", loc='left', fontsize=12, color=INK, fontweight='bold')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9.5)

ax = axes[1]
for off, col, c, lab in [(0.17, 'n_within_ge_1em4', '#7FA7D9', 'Within-slice spots'),
                         (-0.17, 'n_adjacent_ge_1em4', '#2E8B6E', 'Adjacent-slice spots (via imputed slices)')]:
    data = [sub[r][col].values for r in ROWS]
    bp = ax.boxplot(data, positions=y + off, vert=False, widths=0.28, patch_artist=True, showfliers=False, manage_ticks=False,
                    medianprops=dict(color='white', linewidth=2), whiskerprops=dict(color=c, linewidth=1.4),
                    capprops=dict(color=c, linewidth=1.4), boxprops=dict(facecolor=c, edgecolor=c))
    bp['boxes'][0].set_label(lab)
    for yi, dd, wk in zip(y + off, data, bp['whiskers'][1::2]):
        ax.text(wk.get_xdata()[1] + 0.8, yi, f'{np.median(dd):.0f}', va='center', ha='left', fontsize=9.5, color=INK)
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlim(left=-0.5)
ax.set_xlabel('Other spots with weight ≥ 10⁻⁴ of total'); ax.tick_params(axis='y', length=0)
ax.set_title('b  Neighbours with non-negligible weight', loc='left', fontsize=12, color=INK, fontweight='bold')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=9.5)
axes[0].set_yticks(y); axes[0].set_yticklabels(LAB, fontsize=10.5)
for ext, dpi in [('png', 400), ('pdf', 1200)]:
    fig.savefig(D + 'effective_neighbours_real.' + ext, dpi=dpi, bbox_inches='tight')
cols = ['n_ge_1em4', 'n_within_ge_1em4', 'n_adjacent_ge_1em4', 'ess']
q = lambda f: df.groupby(['dataset', 'setting'], sort=False)[cols].quantile(f)
tab = pd.concat({'q25': q(.25), 'median': q(.5), 'q75': q(.75),
                 'mean': df.groupby(['dataset', 'setting'], sort=False)[[s for s, _, _ in SRC]].mean()}, axis=1).loc[ROWS]
tab['n_spots'] = [len(sub[r]) for r in ROWS]
tab.to_csv(D + 'effective_neighbours_real_summary.csv'); print('saved')
