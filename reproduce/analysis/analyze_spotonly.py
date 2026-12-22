#!/usr/bin/env python
"""Spot-only ablation (single slice, identity in-plane kernel; run_spotonly_real.py) vs single-slice, multi-slice and the two null controls, d3 / d4.
single = code_v2 (v2_numaugment_test/out); multi = d4 v2_sparse_default (code_v2_sparse, same code as controls and spot-only) and code_v2 dense
('multi_v2'); d3 multi = code_v2 dense. Metrics: mean per-spot cell_rmse/sqrt(T) (as analyze_partner_null.py); per-type correlation;
% MAE reduction vs single at scattered spot x type pairs (top quarter, > 2x mean of 8 nearest in-plane spots), rich-not-isolated pairs,
rare-type pairs (<5% share, present), common-type pairs; by heterogeneity quintile. CIs: spatial block bootstrap (tiles 1/10 of section)."""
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
H = _os.path.join(_REPO, 'reproduce', 'figures') + '/'
exec(open(H + 'make_correct_dom_single_vs_multi.py').read().split("\nrows = []")[0].replace('os.path.abspath(__file__)', "'" + H + "x'"))
from scipy.spatial import cKDTree
OUTF = FIGS_ROOT + 'fig2_supp5_single_vs_multi_celltype_recovery/'
rng = np.random.default_rng(0); NB = 2000; pd.set_option('display.width', 250); allrows = []
for name, ds, suf, _ in REALS:
    truth, res = load(ds, suf, True); b = D + ds + '/results/simulations/'
    R = {'single': res['SpaDecoder-SingleSlice'], 'multi': res['SpaDecoder']}
    if 'xenium' in ds:
        R['multi_v2'] = R['multi']; R['multi'] = one(b + 'v2_sparse_default/deconv_multislice_variabletranscr_*bw_slices_8_num_augment_20_nspatialneigh_10_*_sc.pickle')
    ks = sorted([k[0] for k in truth], key=int)
    for m, f in (('self', 'partner_null/self'), ('shuffled', 'partner_null/shuffled'), ('spotonly', 'spot_only/spotonly')):
        z = pickle.load(open(b + f + '.pickle', 'rb')); assert all(k in z for k in ks); R[m] = {k: {0: z[k]} for k in ks}
    ty = sorted(R['single'][ks[0]][0].index); T = len(ty)
    g, xy, tile, G, sec = [], [], [], [], []
    for i, k in enumerate(ks):
        a = truth[(k, 0)]; x = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values; x = x / x.sum(1, keepdims=True); p = np.asarray(a.obsm['spatial'])[:, :2]
        L = (p.max(0) - p.min(0)).max() / 10; t = np.floor((p - p.min(0)) / L).astype(int); tile.append(i * 10 ** 6 + t[:, 0] * 1000 + t[:, 1])
        g.append(x); G.append(x[cKDTree(p).query(p, k=9)[1][:, 1:]].mean(1)); sec.append(np.full(len(x), i))
    g, G, tile, sec = map(np.concatenate, (g, G, tile, sec)); tile = np.unique(tile, return_inverse=True)[1]
    Z = {m: np.concatenate([(lambda z: (z / z.sum()).T.values)(R[m][k][0].loc[ty]) for k in ks]) for m in R}
    e = {m: np.sqrt(((Z[m] - g) ** 2).sum(1)) for m in Z}; s = e['single']
    share = 100 * g.mean(0); rare = share < 5; th = np.array([np.quantile(g[g[:, j] > 0, j], .75) for j in range(T)])
    iso = (g >= th) & (G < g / 2); rich = (g >= th) & ~iso; pres = g > 0
    hq = np.digitize(np.sqrt(((g - G) ** 2).sum(1)), np.quantile(np.sqrt(((g - G) ** 2).sum(1)), [.2, .4, .6, .8]))
    A = {m: np.abs(Z[m] - g) for m in Z}
    groups = {'all spots (cell RMSE)': None, 'scattered pairs': iso, 'rich-not-isolated pairs': rich, 'rare-type pairs': pres & rare[None, :], 'common-type pairs': pres & ~rare[None, :],
              'rare & scattered pairs': iso & rare[None, :], **{f'heterogeneity Q{q + 1} (cell RMSE)': ('q', q) for q in range(5)}}
    tiles = np.unique(tile); tix = [np.where(tile == t_)[0] for t_ in tiles]
    def stat(m, grp, idx):
        if grp is None: return 100 * (1 - e[m][idx].sum() / s[idx].sum())
        if isinstance(grp, tuple): u = idx[hq[idx] == grp[1]]; return 100 * (1 - e[m][u].sum() / s[u].sum())
        w = grp[idx]; return 100 * (1 - A[m][idx][w].sum() / A['single'][idx][w].sum())
    B_ = [np.concatenate([tix[j] for j in rng.integers(0, len(tix), len(tix))]) for _ in range(NB)]
    full = np.arange(len(g)); rows = []
    for gl, grp in groups.items():
        r = dict(dataset=name, group=gl, n=int(len(g) if grp is None else (np.isin(hq, grp[1]).sum() if isinstance(grp, tuple) else grp.sum())))
        bs = {m: np.array([stat(m, grp, ix) for ix in B_]) for m in ('multi', 'self', 'spotonly')}
        for m in Z:
            if m != 'single': r[m] = round(stat(m, grp, full), 2)
        d = bs['spotonly'] - bs['multi']; r['spotonly_minus_multi'] = round(r['spotonly'] - r['multi'], 2); r['ci'] = f'{np.quantile(d, .025):.2f} to {np.quantile(d, .975):.2f}'
        r['p'] = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / NB); rows.append(r)
    D_ = pd.DataFrame(rows); allrows.append(D_)
    print(f'\n===== {name}: mean cell RMSE/sqrt(T)', {m: round(v.mean() / np.sqrt(T), 5) for m, v in e.items()})
    print('% reduction vs single-slice (cell RMSE for spot rows, abs error for pair rows); spotonly_minus_multi with block-bootstrap CI'); print(D_.drop(columns='dataset').to_string(index=False))
    C = pd.DataFrame([[t, share[j]] + [np.corrcoef(Z[m][:, j], g[:, j])[0, 1] for m in Z] for j, t in enumerate(ty)], columns=['type', 'share_pct'] + list(Z))
    print(C.sort_values('share_pct').round(3).to_string(index=False)); C.assign(dataset=name).round(4).to_csv(OUTF + f'spotonly_corr_{name}.csv', index=False)
pd.concat(allrows).to_csv(OUTF + 'spotonly_ablation.csv', index=False)
