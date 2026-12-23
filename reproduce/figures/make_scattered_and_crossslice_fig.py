#!/usr/bin/env python
"""Two cases, single- vs multi-slice SpaDecoder, with null controls (spadecoder_v2_sims/run_partner_null_real.py):
  own signal : adjacent-slice term (1-t) P^T X_B replaced by colsum(P) X_A  (no adjacent-slice information)
  shuffled   : adjacent-slice term given to randomly permuted target spots  (wrong information)
Multi-slice: d4 v2_sparse_default (same code as the controls), d3 v2_numaugment_test/out (code_v2; controls are code_v2_sparse).
scattered_*   : isolated-rich spots = true proportion >= 75th percentile of the spots containing the type AND mean of the 8 nearest
                in-plane neighbours < half of it. Zoom window = area with most isolated-rich spots of that type (chosen from truth only).
crossslice_*  : x = true proportion at the matched adjacent-slice spot(s) (OT plan, column-normalised, mean of neighbours) minus the
                spot's own true proportion, per spot and cell type (pairs where both are 0 left out);
                y = change of the predicted proportion relative to single-slice, and % change of absolute error.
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
OUT = H + '../fig2_supp5_single_vs_multi_celltype_recovery/'
plt.rcParams.update({'axes.grid': False, 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 9, 'legend.fontsize': 9})
INK, MUT, GRID = '#191919', '#666666', '#e8e7e3'
COL = {'single': '#9a9993', 'multi': '#257de0', 'self': '#f47230', 'shuffled': '#5f5e5a'}
LAB = {'single': 'Single-slice', 'multi': 'Multi-slice', 'self': 'Control: own signal only', 'shuffled': 'Control: adjacent slice shuffled'}
MK = {'multi': 'o', 'self': 's', 'shuffled': '^'}
SEQ = LinearSegmentedColormap.from_list('b', ['#eeeeea', '#b7d3f6', '#5598e7', '#1c5cab', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('d', ['#1757ac', '#84b9f3', '#efefef', '#f5a3a3', '#c42f30'])
NAME = {'BCells': 'B cells', 'TCells': 'T cells', 'DCs': 'Dendritic cells', 'Mast': 'Mast cells', 'Perivascular-Like': 'Perivascular-like', 'Stromal': 'Stroma', 'Tumor': 'Tumour',
        'Immature oligodendrocyte': 'Immature oligo.', 'Mature oligodendrocyte': 'Mature oligo.'}
nm = lambda t: NAME.get(t, t)


def save(fig, n):
    fig.patch.set_facecolor('white')
    for e in ('pdf', 'png'): fig.savefig(OUT + n + '.' + e, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('saved', n, flush=True)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False); ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)


DATA = {}
for name, ds, suf, _ in REALS:
    truth, res = load(ds, suf, True); b = D + ds + '/results/simulations/'
    PL = one(b + f'v2_numaugment_test/pickles/moscot_alignorig_{B}{suf}.pickle')
    R = {'single': res['SpaDecoder-SingleSlice'], 'multi': res['SpaDecoder']}
    if 'xenium' in ds: R['multi'] = one(b + 'v2_sparse_default/deconv_multislice_variabletranscr_*bw_slices_8_num_augment_20_nspatialneigh_10_*_sc.pickle')
    ks = sorted([k[0] for k in truth], key=int)
    for m in ('self', 'shuffled'):
        z = pickle.load(open(b + f'partner_null/{m}.pickle', 'rb')); assert all(k in z for k in ks); R[m] = {k: {0: z[k]} for k in ks}
    ty = sorted(R['single'][ks[0]][0].index); S = []
    for i, k in enumerate(ks):
        a = truth[(k, 0)]; g = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values; g = g / g.sum(1, keepdims=True)
        xy = np.asarray(a.obsm['spatial'])[:, :2]; nb = cKDTree(xy).query(xy, k=9)[1][:, 1:]
        S.append(dict(k=k, xy=xy, g=g, G=g[nb].mean(1), Z={m: (lambda z: (z / z.sum()).T.values)(R[m][k][0].loc[ty]) for m in R}))
    for i, s in enumerate(S):
        P = []
        for q in (i - 1, i + 1):
            if 0 <= q < len(ks):
                p = np.asarray(PL[(ks[q], ks[i])], float); P.append((p / p.sum(0)).T @ S[q]['g'])
        s['P'] = np.mean(P, 0)
    DATA[name] = (ty, S)
TITLE = {'Janesick2023_real_d4': 'Breast tumour (d4)', 'Moffitt2018_real_d3': 'Hypothalamus (d3)'}
ORDER = ['Janesick2023_real_d4', 'Moffitt2018_real_d3']

# ---------------- scattered: isolated-rich spots ----------------
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), layout='constrained', gridspec_kw=dict(width_ratios=[10, 8]))
tab = []
for ax, n in zip(axs, ORDER):
    ty, S = DATA[n]; g, G = [np.concatenate([s[q] for s in S]) for q in 'gG']; Z = {m: np.concatenate([s['Z'][m] for s in S]) for m in COL}
    rows = []
    for j, t in enumerate(ty):
        pos = g[:, j] > 0; th = np.quantile(g[pos, j], .75); iso = (g[:, j] >= th) & (G[:, j] < g[:, j] / 2)
        if iso.sum() < 30: continue
        rows.append(dict(type=t, n=iso.sum(), truth=g[iso, j].mean(), neighbours=G[iso, j].mean(), **{m: Z[m][iso, j].mean() for m in COL}))
    d = pd.DataFrame(rows); d['frac_gap_closed'] = (d.multi - d.single) / (d.truth - d.single); d = d.sort_values('truth'); tab.append(d.assign(dataset=n))
    y = np.arange(len(d))
    ax.hlines(y, d.single, d.truth, color='#e3e2dd', lw=6, zorder=0)
    ax.scatter(d.neighbours, y, marker='|', s=120, color=MUT, lw=1.5, zorder=1, label='True, mean of in-plane neighbours')
    ax.scatter(d.truth, y, marker='D', s=46, facecolor='white', edgecolor=INK, lw=1.4, zorder=4, label='True proportion at the spot')
    ax.scatter(d.single, y, s=60, color=COL['single'], edgecolor='white', lw=1, zorder=2, label=LAB['single'])
    for k_, m in enumerate(('self', 'shuffled')):
        ax.scatter(d[m], y + (.22 if k_ == 0 else -.22), marker=MK[m], s=22, color=COL[m], edgecolor='white', lw=.6, zorder=3, label=LAB[m])
    ax.scatter(d.multi, y, s=60, color=COL['multi'], edgecolor='white', lw=1, zorder=5, label=LAB['multi'])
    ax.set_yticks(y, [f'{nm(t)}  (n={v})' for t, v in zip(d.type, d.n)]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Mean proportion of the cell type at isolated-rich spots'); ax.set_title(TITLE[n], fontsize=11, color=INK)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.xaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlim(0, None)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside upper center', ncol=3, frameon=False)
fig.text(0, -.04, 'Isolated-rich spot: true proportion in the top quarter of spots containing the type, and more than twice the mean of its 8 in-plane neighbours.', fontsize=8, color=MUT)
save(fig, 'scattered_isolated_spots')
pd.concat(tab).round(4).to_csv(OUT + 'scattered_isolated_spots.csv', index=False)


def zoom_iso(n, types, fn, half, size):
    ty, S = DATA[n]
    fig, axs = plt.subplots(len(types), 3, figsize=(8.8, 2.75 * len(types) + .7), squeeze=False, layout='constrained')
    for i, t in enumerate(types):
        j = ty.index(t); g = np.concatenate([s['g'][:, j] for s in S]); th = np.quantile(g[g > 0], .75)
        best = None
        for s in S:
            iso = (s['g'][:, j] >= th) & (s['G'][:, j] < s['g'][:, j] / 2); xy = s['xy']; C = np.clip(xy, xy.min(0) + half, xy.max(0) - half)
            cnt = np.array([(iso & (np.abs(xy - c) <= half).all(1)).sum() for c in C]); c = C[cnt.argmax()]
            if best is None or cnt.max() > best[0]: best = (cnt.max(), s, c, iso)
        _, s, c, iso = best; xy = s['xy']; u = (np.abs(xy - c) <= half).all(1); hi = np.percentile(g[g > 0], 99)
        for ax, (q, lab) in zip(axs[i], [('g', 'True proportion'), ('single', 'Single-slice'), ('multi', 'Multi-slice')]):
            v = s['g'][:, j] if q == 'g' else s['Z'][q][:, j]
            ax.scatter(xy[u, 0], xy[u, 1], c=v[u], cmap=SEQ, vmin=0, vmax=hi, s=size, edgecolor='#c9c8c2', lw=.3)
            w = u & iso; ax.scatter(xy[w, 0], xy[w, 1], s=size * 2.6, facecolor='none', edgecolor='#c42f30', lw=1.1)
            if q != 'g':
                ax.text(.02, .02, f'isolated-rich spots: {v[w].mean():.3f}', transform=ax.transAxes, fontsize=8, color=INK, bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
            else:
                ax.text(.02, .02, f'isolated-rich spots: {v[w].mean():.3f}', transform=ax.transAxes, fontsize=8, color=INK, bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
            ax.set_aspect('equal'); ax.set_xlim(c[0] - half * 1.06, c[0] + half * 1.06); ax.set_ylim(c[1] - half * 1.06, c[1] + half * 1.06); ax.set_xticks([]); ax.set_yticks([])
            [z.set_color('#d9d8d3') for z in ax.spines.values()]
            if i == 0: ax.set_title(lab, fontsize=10, color=INK)
        axs[i, 0].set_ylabel(f'{nm(t)}\nsection {s["k"]}', fontsize=10, color=INK)
        sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, hi)); cb = fig.colorbar(sm, ax=axs[i].tolist(), shrink=.7, aspect=16, pad=.01, extend='max')
        cb.outline.set_visible(False); cb.set_label('Proportion', fontsize=8); cb.ax.tick_params(labelsize=8)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec='#c42f30', mew=1.1, ms=9, label='Isolated-rich spot (from the truth)')], loc='outside lower center', frameon=False)
    fig.suptitle(TITLE[n] + ': scattered cells', fontsize=12); save(fig, fn)


zoom_iso('Janesick2023_real_d4', ['Macrophages', 'Endothelial', 'BCells'], 'scattered_zoom_d4', .12, 40)

# ---------------- cross-slice: adjacent slice has more / less ----------------
edges = [-1, -.2, -.1, -.05, -.02, .02, .05, .1, .2, 1.0001]
xl = ['< −0.2', '−0.2 to\n−0.1', '−0.1 to\n−0.05', '−0.05 to\n−0.02', '±0.02', '0.02 to\n0.05', '0.05 to\n0.1', '0.1 to\n0.2', '> 0.2']
fig, axs = plt.subplots(2, 2, figsize=(12, 7.4), layout='constrained', sharex=True)
ctab = []
for c, n in enumerate(ORDER):
    ty, S = DATA[n]; g, P = [np.concatenate([s[q] for s in S]) for q in 'gP']; Z = {m: np.concatenate([s['Z'][m] for s in S]) for m in COL}
    dx = (P - g).ravel(); keep = ((P > 0) | (g > 0)).ravel(); qb = np.digitize(dx, edges[1:-1]); x = np.arange(len(xl))
    for m in ('multi', 'self', 'shuffled'):
        sh, er, nn = [], [], []
        for i in x:
            u = keep & (qb == i); nn.append(u.sum())
            sh.append(100 * (Z[m] - Z['single']).ravel()[u].mean()); er.append(100 * (1 - np.abs(Z[m] - g).ravel()[u].mean() / np.abs(Z['single'] - g).ravel()[u].mean()))
        ctab.append(pd.DataFrame(dict(dataset=n, method=m, bin=[l.replace('\n', ' ') for l in xl], n=nn, shift_pts=sh, abs_err_reduction_pct=er)))
        for r, yv in enumerate((sh, er)):
            axs[r, c].plot(x, yv, color=COL[m], lw=2, marker=MK[m], ms=6, mec='white', mew=1, label=LAB[m], zorder=3 if m == 'multi' else 2)
    for r in range(2):
        axs[r, c].axhline(0, color=MUT, lw=.8, zorder=1); style(axs[r, c])
        axs[r, c].axvspan(-.5, 3.5, color='#f3f6fb', zorder=0); axs[r, c].axvspan(4.5, 8.5, color='#fbf5f1', zorder=0)
    axs[0, c].text(1.5, .97, 'adjacent slice has LESS', transform=axs[0, c].get_xaxis_transform(), ha='center', va='top', fontsize=9, color=MUT)
    axs[0, c].text(6.5, .97, 'adjacent slice has MORE', transform=axs[0, c].get_xaxis_transform(), ha='center', va='top', fontsize=9, color=MUT)
    axs[0, c].set_title(f'{TITLE[n]}  (n = {keep.sum():,} spot × cell type pairs)', fontsize=11, color=INK)
    axs[1, c].set_xticks(x, xl); axs[1, c].set_xlabel('Adjacent-slice true proportion minus the spot\'s own true proportion (aligned spots)')
    print(n, 'n per bin', [int((keep & (qb == i)).sum()) for i in x])
axs[0, 0].set_ylabel('Change in predicted proportion\nvs single-slice (percentage points)'); axs[1, 0].set_ylabel('Reduction in absolute error\nvs single-slice (%)')
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside upper center', ncol=3, frameon=False)
save(fig, 'crossslice_more_less')
pd.concat(ctab).round(3).to_csv(OUT + 'crossslice_more_less.csv', index=False)


def zoom_cross(n, t, fn, half, size):
    ty, S = DATA[n]; j = ty.index(t); best = None
    for s in S:
        big = np.abs(s['P'][:, j] - s['g'][:, j]) > .15; xy = s['xy']; C = np.clip(xy, xy.min(0) + half, xy.max(0) - half)
        cnt = np.array([(big & (np.abs(xy - c) <= half).all(1)).sum() for c in C])
        if best is None or cnt.max() > best[0]: best = (cnt.max(), s, C[cnt.argmax()])
    _, s, c = best; xy = s['xy']; u = (np.abs(xy - c) <= half).all(1)
    g = np.concatenate([q['g'][:, j] for q in S]); hi = np.percentile(g[g > 0], 99)
    D1 = 100 * (s['Z']['multi'][:, j] - s['Z']['single'][:, j]); D2 = 100 * (s['Z']['multi'][:, j] - s['Z']['self'][:, j]); L = np.percentile(np.abs(np.r_[D1[u], D2[u]]), 98)
    panels = [(s['g'][:, j], 'This section, true', SEQ, (0, hi)), (s['P'][:, j], 'Adjacent section, true\n(aligned to this section)', SEQ, (0, hi)),
              (D1, 'Multi − single-slice\n(percentage points)', DIV, (-L, L)), (D2, 'Multi − own-signal control\n(adjacent-slice effect)', DIV, (-L, L))]
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.1), layout='constrained')
    for ax, (v, lab, cm, (lo, up)) in zip(axs, panels):
        p = ax.scatter(xy[u, 0], xy[u, 1], c=v[u], cmap=cm, vmin=lo, vmax=up, s=size, edgecolor='#c9c8c2', lw=.3)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [z.set_color('#d9d8d3') for z in ax.spines.values()]; ax.set_title(lab, fontsize=10, color=INK)
        cb = fig.colorbar(p, ax=ax, shrink=.75, aspect=18, pad=.02, extend='both' if cm is DIV else 'max'); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8)
    fig.suptitle(f'{TITLE[n]}, {nm(t)}, section {s["k"]}: red = estimate raised, blue = lowered', fontsize=12); save(fig, fn)
    w = u & (s['P'][:, j] - s['g'][:, j] > .15); v_ = u & (s['P'][:, j] - s['g'][:, j] < -.15)
    print(fn, 'adjacent more: n', w.sum(), 'multi-self', D2[w].mean().round(2), '| adjacent less: n', v_.sum(), 'multi-self', D2[v_].mean().round(2))


zoom_cross('Janesick2023_real_d4', 'Macrophages', 'crossslice_zoom_d4_macrophages', .12, 40)
zoom_cross('Janesick2023_real_d4', 'Endothelial', 'crossslice_zoom_d4_endothelial', .12, 40)
