#!/usr/bin/env python
"""Cell-type recovery, single-slice vs multi-slice SpaDecoder (existing code_v2 fits, lambda 0, 500 iterations).
celltype_recovery_summary : per cell type, correlation with true proportion across all spots (top) and % reduction in RMSE of that proportion (bottom); every cell type shown
celltype_recovery_maps_*  : true / single-slice / multi-slice proportion in 2D, one colour scale per cell type (0 to 99th percentile of the truth among spots
                            containing the type); r = correlation with the truth in the section shown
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
from matplotlib.colors import LinearSegmentedColormap
OUT = H + '../fig2_supp5_single_vs_multi_celltype_recovery/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'axes.grid': False, 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 9, 'legend.fontsize': 10})
INK, MUT, GR, BL = '#1a1a19', '#6b6a66', '#9a9993', '#2a78d6'
SEQ = LinearSegmentedColormap.from_list('b', ['#eeeeea', '#b7d3f6', '#5598e7', '#1c5cab', '#0d366b'])
NAME = {'BCells': 'B cells', 'TCells': 'T cells', 'DCs': 'Dendritic cells', 'Mast': 'Mast cells', 'Endothelial': 'Endothelial', 'Perivascular-Like': 'Perivascular-like',
        'Stromal': 'Stroma', 'Tumor': 'Tumour', 'Ependymal': 'Ependymal', 'Mature oligodendrocyte': 'Mature oligodendrocyte'}
SET = [('Janesick2023_real_d4', REALS[1], True, 'Breast tumour (d4)\n2 real sections'), ('Moffitt2018_real_d3', REALS[0], True, 'Hypothalamus (d3)\n12 real sections'),
       ('Haviv2025_sim', SIMS[2], False, 'Haviv brain simulation\n11 simulated slices')]


def save(fig, n):
    fig.patch.set_facecolor('white')
    for e in ('pdf', 'png'): fig.savefig(OUT + n + '.' + e, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('saved', n)


DAT, tab = {}, []
for n, cfg, real, _ in SET:
    truth, res = load(cfg[1], cfg[2], real); DAT[n] = {}
    for k, a in truth.items():
        ty = sorted(res['SpaDecoder'][k[0]][k[1]].index); g = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values
        f = lambda m: (lambda z: (z / z.sum()).T.values)(res[m][k[0]][k[1]].loc[ty])
        DAT[n][k] = dict(ty=ty, xy=np.asarray(a.obsm['spatial'])[:, :2], g=g / g.sum(1, keepdims=True), S=f('SpaDecoder-SingleSlice'), M=f('SpaDecoder'))
    g, S, M = [np.concatenate([d[q] for d in DAT[n].values()]) for q in 'gSM']
    for j, t in enumerate(ty):
        r = lambda Z: np.corrcoef(Z[:, j], g[:, j])[0, 1]; e = lambda Z: np.sqrt(((Z[:, j] - g[:, j]) ** 2).mean())
        tab.append(dict(dataset=n, type=t, share_pct=100 * g[:, j].mean(), corr_single=r(S), corr_multi=r(M), rmse_single=e(S), rmse_multi=e(M), rmse_reduction_pct=100 * (1 - e(M) / e(S))))
tab = pd.DataFrame(tab); tab.to_csv(OUT + 'celltype_recovery.csv', index=False); print(tab.round(3).to_string())

fig, axs = plt.subplots(2, 3, figsize=(13, 7.6), layout='constrained'); fig.get_layout_engine().set(wspace=.06, hspace=.06)
for c, (n, _, _, title) in enumerate(SET):
    d = tab[tab.dataset == n].copy(); d['gain'] = d.corr_multi - d.corr_single; d = d.sort_values('gain'); y = np.arange(len(d))
    lab = [f'{NAME.get(t, t)} ({s:.1f}%)' for t, s in zip(d.type, d.share_pct)]
    ax = axs[0, c]; ax.hlines(y, d.corr_single, d.corr_multi, color='#c9c8c2', lw=2, zorder=1)
    ax.scatter(d.corr_single, y, s=52, color=GR, edgecolor='white', lw=1, zorder=2, label='Single-slice'); ax.scatter(d.corr_multi, y, s=52, color=BL, edgecolor='white', lw=1, zorder=3, label='Multi-slice')
    for yy, a_, b_ in zip(y, d.corr_single, d.corr_multi):
        if b_ - a_ >= .03:
            ax.text(a_ - .022, yy, f'{a_:.2f}', ha='right', va='center', color=MUT, fontsize=8); ax.text(b_ + .022, yy, f'{b_:.2f}', ha='left', va='center', color=INK, fontsize=8)
    ax.set_yticks(y, lab); ax.set_xlim(0, 1.03); ax.set_title(title, fontsize=11, color=INK); ax.set_xlabel('Correlation with true proportion')
    b = axs[1, c]; b.barh(y, d.rmse_reduction_pct, height=.55, color=[BL if v > 0 else GR for v in d.rmse_reduction_pct]); b.axvline(0, color=MUT, lw=.8)
    for yy, v in zip(y, d.rmse_reduction_pct): b.text(v + (.25 if v >= 0 else -.25), yy, f'{v:.1f}', ha='left' if v >= 0 else 'right', va='center', fontsize=8, color=INK)
    b.set_yticks(y, lab); b.set_xlim(-9, 14); b.set_xlabel('RMSE reduction with multi-slice (%)')
    for q in (ax, b):
        q.spines[['top', 'right', 'left']].set_visible(False); q.tick_params(axis='y', length=0); q.xaxis.grid(True, color='#e8e7e3', lw=.6); q.set_axisbelow(True); q.set_ylim(-.7, len(d) - .3)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside upper center', ncol=2, frameon=False)
fig.text(0.0, -.02, 'Percentages after cell type names: mean share of tissue.', fontsize=8, color=MUT)
save(fig, 'celltype_recovery_summary')


def maps(n, k, types, fn, size, title, w):
    d = DAT[n][k]; xy = d['xy']; asp = np.ptp(xy[:, 1]) / np.ptp(xy[:, 0])
    fig, axs = plt.subplots(len(types), 3, figsize=(3 * w + .8, len(types) * w * asp + .7), squeeze=False, layout='constrained')
    for i, t in enumerate(types):
        j = d['ty'].index(t); g = d['g'][:, j]; hi = np.percentile(g[g > 0], 99)
        for ax, q, lab in zip(axs[i], 'gSM', ['True proportion', 'Single-slice', 'Multi-slice']):
            v = d[q][:, j]; o = np.argsort(v, kind='stable')
            p = ax.scatter(xy[o, 0], xy[o, 1], c=v[o], cmap=SEQ, vmin=0, vmax=hi, s=size, lw=0)
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            ax.set_title((lab if i == 0 else '') + (('\n' if i == 0 else ' ') if q == 'g' else ('\n' if i == 0 else '') + f'r = {np.corrcoef(v, g)[0, 1]:.2f}'), fontsize=11, color=INK)
        axs[i, 0].set_ylabel(NAME.get(t, t), fontsize=12, color=INK)
        cb = fig.colorbar(p, ax=axs[i].tolist(), shrink=.6, aspect=18, pad=.01, extend='max'); cb.outline.set_visible(False); cb.set_label('Proportion', fontsize=8); cb.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=12); save(fig, fn)



def zoom(n, k, types, fn, size, title, half):
    """window centred on the spot whose surroundings have the highest TRUE proportion of the type (chosen from the truth only)"""
    d = DAT[n][k]; xy = d['xy']; lo, up = xy.min(0) + half, xy.max(0) - half
    fig, axs = plt.subplots(len(types), 3, figsize=(8.6, len(types) * 2.6 + .6), squeeze=False, layout='constrained')
    for i, t in enumerate(types):
        j = d['ty'].index(t); g = d['g'][:, j]; hi = np.percentile(g[g > 0], 99)
        C = np.clip(xy, lo, up); tot = [g[(np.abs(xy - c) <= half).all(1)].sum() for c in C]; c = C[int(np.argmax(tot))]; u = (np.abs(xy - c) <= half).all(1)
        es, em = [np.sqrt(((d[q][u, j] - g[u]) ** 2).mean()) for q in 'SM']
        print(fn, NAME.get(t, t), 'spots', u.sum(), 'RMSE in window single', es.round(4), 'multi', em.round(4))
        for ax, q, lab in zip(axs[i], 'gSM', ['True proportion', 'Single-slice', 'Multi-slice']):
            v = d[q][:, j]
            p = ax.scatter(xy[u, 0], xy[u, 1], c=v[u], cmap=SEQ, vmin=0, vmax=hi, s=size, edgecolor='#c9c8c2', lw=.3)
            ax.set_aspect('equal'); ax.set_xlim(c[0] - half * 1.06, c[0] + half * 1.06); ax.set_ylim(c[1] - half * 1.06, c[1] + half * 1.06); ax.set_xticks([]); ax.set_yticks([])
            [s_.set_color('#d9d8d3') for s_ in ax.spines.values()]
            sub = ('\n' if i == 0 else ' ') if q == 'g' else (('\n' if i == 0 else '') + f'RMSE {es if q == "S" else em:.3f}')
            ax.set_title((lab if i == 0 else '') + sub, fontsize=10, color=INK)
        axs[i, 0].set_ylabel(NAME.get(t, t), fontsize=11, color=INK)
        cb = fig.colorbar(p, ax=axs[i].tolist(), shrink=.7, aspect=16, pad=.01, extend='max'); cb.outline.set_visible(False); cb.set_label('Proportion', fontsize=8); cb.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=12); save(fig, fn)


for s in ('0', '1'):
    zoom('Janesick2023_real_d4', (s, 0), ['Mast', 'DCs', 'BCells', 'Macrophages', 'Endothelial', 'TCells'], f'celltype_recovery_zoom_d4_section{s}', 34,
         f'Breast tumour (d4), section {s}: area where each type is most abundant', .14)
for s in ('0', '1'):
    maps('Janesick2023_real_d4', (s, 0), ['Mast', 'DCs', 'BCells', 'Macrophages', 'Endothelial', 'TCells'], f'celltype_recovery_maps_d4_section{s}', 9, f'Breast tumour (d4), section {s}', 3.6)
maps('Haviv2025_sim', ('0', 7), ['Endothelial', 'Astrocyte', 'Oligodendrocyte'], 'celltype_recovery_maps_Haviv_sim7', 13, 'Haviv brain simulation, simulated slice 7', 3.6)
