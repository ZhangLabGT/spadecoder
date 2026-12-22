#!/usr/bin/env python
"""Bar plots: single-slice vs no neighbours (spot only) vs multi-slice SpaDecoder, d3 / d4 (real sections).
spot only = single slice, in-plane kernel = identity (no neighbours, no imputed or adjacent slices); spadecoder_v2_sims/run_spotonly_real.py, code_v2_sparse.
multi-slice: d4 v2_sparse_default (code_v2_sparse), d3 v2_numaugment_test/out (code_v2); single-slice: v2_numaugment_test/out (code_v2).
spotonly_bars_overall : per-spot RMSE = sqrt(mean over types (true - pred)^2), mean per section (bars) and sections (dots)
spotonly_bars_groups  : mean absolute error of a cell type's proportion at spot x type pairs of each group; label = % change vs single-slice
  scattered = true prop in the top quarter of spots containing the type and > 2x mean of its 8 nearest in-plane spots;
  rich, not isolated = top quarter, neighbours >= half; rare = type < 5% of tissue, present at the spot; common = type >= 5%, present.
Output: ../fig2_supp5_single_vs_multi_celltype_recovery/"""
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
import os
H = os.path.dirname(os.path.abspath(__file__)) + '/'
exec(open(H + 'make_correct_dom_single_vs_multi.py').read().split("\nrows = []")[0])
from scipy.spatial import cKDTree
OUT = H + '../fig2_supp5_single_vs_multi_celltype_recovery/'
plt.rcParams.update({'axes.grid': False, 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 8, 'legend.fontsize': 9})
INK, MUT, GRID = '#1a1a19', '#6b6a66', '#e8e7e3'
M = ['single', 'spotonly', 'multi']; COL = {'single': '#9a9993', 'spotonly': '#eb6834', 'multi': '#2a78d6'}
LAB = {'single': 'Single-slice', 'spotonly': 'No neighbours (spot only)', 'multi': 'Multi-slice'}
TITLE = {'Moffitt2018_real_d3': 'Hypothalamus (d3), 12 sections', 'Janesick2023_real_d4': 'Breast tumour (d4), 2 sections'}
GR = ['All', 'Scattered', 'Rich, not\nisolated', 'Rare types', 'Common\ntypes', 'Rare &\nscattered']


def save(fig, n):
    fig.patch.set_facecolor('white')
    for e in ('pdf', 'png'): fig.savefig(OUT + n + '.' + e, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('saved', n, flush=True)


DAT = {}
for name, ds, suf, _ in [REALS[1], REALS[0]]:
    truth, res = load(ds, suf, True); b = D + ds + '/results/simulations/'
    R = {'single': res['SpaDecoder-SingleSlice'], 'multi': res['SpaDecoder']}
    if 'xenium' in ds: R['multi'] = one(b + 'v2_sparse_default/deconv_multislice_variabletranscr_*bw_slices_8_num_augment_20_nspatialneigh_10_*_sc.pickle')
    ks = sorted([k[0] for k in truth], key=int); z = pickle.load(open(b + 'spot_only/spotonly.pickle', 'rb')); R['spotonly'] = {k: {0: z[k]} for k in ks}
    ty = sorted(R['single'][ks[0]][0].index); g, G, sec = [], [], []
    for i, k in enumerate(ks):
        a = truth[(k, 0)]; x = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values; x = x / x.sum(1, keepdims=True); p = np.asarray(a.obsm['spatial'])[:, :2]
        g.append(x); G.append(x[cKDTree(p).query(p, k=9)[1][:, 1:]].mean(1)); sec.append(np.full(len(x), i))
    g, G, sec = map(np.concatenate, (g, G, sec))
    Z = {m: np.concatenate([(lambda z: (z / z.sum()).T.values)(R[m][k][0].loc[ty]) for k in ks]) for m in M}
    rare = 100 * g.mean(0) < 5; th = np.array([np.quantile(g[g[:, j] > 0, j], .75) for j in range(len(ty))])
    iso = (g >= th) & (G < g / 2); rich = (g >= th) & ~iso; pres = g > 0
    masks = [np.ones_like(g, bool), iso, rich, pres & rare, pres & ~rare, iso & rare]
    DAT[name] = dict(sec=[{m: np.sqrt(((Z[m] - g) ** 2).mean(1))[sec == i].mean() for m in M} for i in range(len(ks))],
                     grp=[{m: np.abs(Z[m] - g)[u].mean() for m in M} for u in masks], n=[int(u.sum()) for u in masks])

# ---- overall ----
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.6), layout='constrained')
for ax, n in zip(axs, DAT):
    S = pd.DataFrame(DAT[n]['sec']); mu = S.mean(); x = np.arange(3)
    ax.bar(x, [mu[m] for m in M], width=.62, color=[COL[m] for m in M], zorder=2)
    for i in range(len(S)):
        ax.plot(x, [S.loc[i, m] for m in M], color='#c9c8c2', lw=.6, zorder=3)
        ax.scatter(x, [S.loc[i, m] for m in M], s=12, color='white', edgecolor=INK, lw=.6, zorder=4)
    for xi, m in zip(x, M):
        lab = f'{mu[m]:.4f}' + ('' if m == 'single' else f'\n{100 * (mu[m] / mu["single"] - 1):+.1f}%')
        ax.text(xi, S[m].max() + .0012, lab, ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(x, ['Single-slice', 'No neighbours\n(spot only)', 'Multi-slice']); ax.tick_params(axis='x', length=0)
    lo = S.values.min(); ax.set_ylim(lo * .9, S.values.max() * 1.07); ax.set_ylabel('Per-spot RMSE (mean over sections)'); ax.set_title(TITLE[n], fontsize=10, color=INK)
    ax.spines[['top', 'right']].set_visible(False); ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
fig.text(0, -.05, 'Dots: sections. y axis does not start at 0. % = change vs single-slice. Spot only: no in-plane neighbours, no imputed or adjacent slices.', fontsize=7.5, color=MUT)
save(fig, 'spotonly_bars_overall')

# ---- groups ----
fig, axs = plt.subplots(2, 1, figsize=(9.5, 6.6), layout='constrained')
w = .26
for ax, n in zip(axs, DAT):
    Gd = pd.DataFrame(DAT[n]['grp']); x = np.arange(len(GR))
    for j, m in enumerate(M):
        ax.bar(x + (j - 1) * (w + .02), Gd[m], width=w, color=COL[m], label=LAB[m], zorder=2)
        if m != 'single':
            for xi, v, s0 in zip(x, Gd[m], Gd['single']):
                ax.text(xi + (j - 1) * (w + .02), v + Gd.values.max() * .015, f'{100 * (v / s0 - 1):+.0f}%', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(x, [f'{gl}\n(n={k:,})' for gl, k in zip(GR, DAT[n]['n'])]); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Mean absolute error\nof cell-type proportion'); ax.set_title(TITLE[n], fontsize=10, color=INK, loc='left')
    ax.set_ylim(0, Gd.values.max() * 1.15); ax.spines[['top', 'right']].set_visible(False); ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside upper center', ncol=3, frameon=False)
fig.text(0, -.035, 'n = spot x cell-type pairs. % = change in error vs single-slice (negative = better). Scattered: type in the top quarter of spots containing it and more than twice\n'
         'the mean of its 8 nearest in-plane spots. Rare: type < 5% of tissue. d4 multi-slice and spot only: sparse code; single-slice: code_v2.', fontsize=7.5, color=MUT)
save(fig, 'spotonly_bars_groups')
