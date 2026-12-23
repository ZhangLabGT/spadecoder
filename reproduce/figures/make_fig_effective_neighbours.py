#!/usr/bin/env python
"""Effective neighbourhood of a spot in the default model (K=20, bw3d 8): simulations (Nswaps 2, 50) and real data.
Input: ../fig2_supp4_effective_neighbours/effective_neighbours_per_spot.csv (compute_effective_neighbours.py).
Rows = dataset / setting (shared by the three panels).
  a: mean share of a spot's total weight from each source
  b: effective sample size ESS = 1/sum p^2 (spot itself included)
  c: number of other spots with weight >= 1% of the spot's total (within-slice + adjacent-slice)
-> effective_neighbours.{png,pdf}, effective_neighbours_summary.csv"""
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
df = pd.read_csv(D + "effective_neighbours_per_spot.csv")
ROWS = [('Moffitt2018', 'Sim, Nswaps 2'), ('Moffitt2018', 'Sim, Nswaps 50'), ('Choi2023', 'Sim, Nswaps 2'),
        ('Choi2023', 'Sim, Nswaps 50'), ('Haviv2025', 'Sim, Nswaps 2'), ('Haviv2025', 'Sim, Nswaps 50'),
        ('Moffitt2018', 'Real, 12 sections'), ('Janesick2023', 'Real, 2 sections'), ('Thymus', 'Real, 4 sections')]
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
INK, MUTED, GRID, BOX = '#222222', '#666666', '#E3E3E3', '#3B5B85'
SRC = [('share_within_self', 'Within-slice: spot itself', '#1F4E8C'),
       ('share_within_other', 'Within-slice: LSTA neighbours', '#7FA7D9'),
       ('share_imputed_self', 'Imputed slices: spot itself', '#E0A33A'),
       ('share_adjacent_via_imputed', 'Imputed slices: aligned adjacent-slice spots', '#2E8B6E')]
sub = {r: df[(df.dataset == r[0]) & (df.setting == r[1])] for r in ROWS}
y = np.arange(len(ROWS))[::-1].astype(float)
y[6:] -= 0.6                                                          # gap between simulations and real data
labels = [f'{d}\n{s}' for d, s in ROWS]

fig, axes = plt.subplots(1, 3, figsize=(16, 7.2), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1, 1], wspace=0.08))
ax = axes[0]; left = np.zeros(len(ROWS))
for s, lab, c in SRC:
    v = np.array([sub[r][s].mean() for r in ROWS])
    ax.barh(y, v, left=left, color=c, edgecolor='white', linewidth=2, height=0.68, label=lab)
    for yi, l, vi in zip(y, left, v):
        if vi >= 0.1:
            ax.text(l + vi / 2, yi, f'{vi:.2f}', ha='center', va='center', fontsize=9, color='white' if c != '#E0A33A' else INK)
    left += v
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10); ax.set_xlim(0, 1)
ax.set_xlabel("Mean share of a spot's total weight")
ax.set_title("a  Where a spot's weight comes from", loc='left', fontsize=12, color=INK, fontweight='bold')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9.5)

def hbox(ax, col, xlabel, title, log=False):
    data = [sub[r][col].values for r in ROWS]
    bp = ax.boxplot(data, positions=y, vert=False, widths=0.55, patch_artist=True, showfliers=False, manage_ticks=False,
                    medianprops=dict(color='white', linewidth=2), whiskerprops=dict(color=BOX, linewidth=1.4),
                    capprops=dict(color=BOX, linewidth=1.4), boxprops=dict(facecolor=BOX, edgecolor=BOX))
    for yi, dd, wk in zip(y, data, bp['whiskers'][1::2]):
        right = wk.get_xdata()[1]
        ax.text(right * 1.05 if log else right + 0.4, yi, f'{np.median(dd):.3g}', va='center', ha='left', fontsize=9.5, color=INK)
    if log: ax.set_xscale('log')
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel(xlabel)
    ax.set_title(title, loc='left', fontsize=12, color=INK, fontweight='bold')
    ax.tick_params(axis='y', length=0)

hbox(axes[1], 'ess', 'Effective sample size (1 / Σ p², spot itself included)', 'b  Effective neighbourhood size', log=True)
axes[1].set_xticks([1, 1.5, 2, 3]); axes[1].set_xticklabels(['1', '1.5', '2', '3']); axes[1].set_xlim(0.95, 3.6)
axes[1].axvline(1, color=MUTED, linestyle=':', linewidth=1)
hbox(axes[2], 'n_ge_0p01', 'Other spots with weight ≥ 1% of total', 'c  Neighbours with non-negligible weight')
axes[2].set_xlim(-0.3, max(np.percentile(sub[r]['n_ge_0p01'], 99) for r in ROWS) + 3)
axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=10)
for ext, dpi in [('png', 400), ('pdf', 1200)]:
    fig.savefig(D + 'effective_neighbours.' + ext, dpi=dpi, bbox_inches='tight')
print('saved')
cols = ['ess', 'n_ge_0p01', 'n_within_ge_0p01', 'n_adjacent_ge_0p01', 'n_nonzero']
q = lambda f: df.groupby(['dataset', 'setting'], sort=False)[cols].quantile(f)
tab = pd.concat({'q25': q(.25), 'median': q(.5), 'q75': q(.75)}, axis=1)
shares = df.groupby(['dataset', 'setting'], sort=False)[[s for s, _, _ in SRC]].mean()
tab = tab.join(pd.concat({'mean': shares}, axis=1)).loc[ROWS]
tab['n_spots'] = [len(sub[r]) for r in ROWS]
tab.to_csv(D + 'effective_neighbours_summary.csv')
