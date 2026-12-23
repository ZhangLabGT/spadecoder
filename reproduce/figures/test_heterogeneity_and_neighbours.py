#!/usr/bin/env python
"""(1) Multi- vs single-slice gain by in-plane heterogeneity of the TRUE composition.
    h = sqrt(sum_types (true_spot - mean true of its 8 nearest in-plane spots)^2).  Gain per spot = cell_rmse(single) - cell_rmse(multi),
    cell_rmse = sqrt(sum_types (true - pred)^2).  Quintiles of h pooled over slices; % reduction = sum(gain)/sum(cell_rmse single).
    Same code for both modes (code_v2 fits used by the earlier analysis).  CIs: spatial block bootstrap (tiles of side 1/10 of the
    section, resampled within section, 4000 reps).
(2) Neighbours each spot of d3 / d4 gets in the multi-slice fit, read from the cached kernels and OT plans of those fits
    (v2_numaugment_test/pickles): in-plane kernel (variable neighbourhood, same for single-slice), imputed slices (kernel = identity,
    expression = (1-t) P^T X_adj + t colsum(P) X_own, K=20 per adjacent slice), real adjacent slice (alignment kernel), and the share of
    the fitted target that comes from the spot's own measurement / in-plane neighbours / adjacent slice (3D weights as in the runner,
    kernel3d_bw_slices 8 -> sigma 2).  Effective number of neighbours = 1 / sum(w^2) of the normalised neighbour weights."""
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
import os, glob
H = os.path.dirname(os.path.abspath(__file__)) + '/'
exec(open(H + 'make_correct_dom_single_vs_multi.py').read().split("\nrows = []")[0])
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
OUT = H + '../fig2_supp5_single_vs_multi_celltype_recovery/'
rng = np.random.default_rng(0); NB = 4000; KAUG = 20; SIG = int(8 / 2) / 2.0
pd.set_option('display.width', 250)
gk = lambda x: np.exp(-.5 * (x / SIG) ** 2) / (SIG * np.sqrt(2 * np.pi))
eff = lambda W: np.where(W.sum(0) > 0, W.sum(0) ** 2 / np.maximum((W ** 2).sum(0), 1e-300), 0.)   # columns = target spots
qrows, srows, nrows = [], [], []
for name, ds, suf, real in [(*x, False) for x in SIMS] + [(*x[:3], True) for x in REALS]:
    truth, res = load(ds, suf, real); X = []
    for (r, s), a in truth.items():
        if r not in res['SpaDecoder']: continue
        ty = sorted(res['SpaDecoder'][r][s].index); g = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values; g = g / g.sum(1, keepdims=True)
        f = lambda m: (lambda z: (z / z.sum()).T.values)(res[m][r][s].loc[ty])
        S, M = f('SpaDecoder-SingleSlice'), f('SpaDecoder'); xy = np.asarray(a.obsm['spatial'])[:, :2]
        nb = cKDTree(xy).query(xy, k=min(9, len(xy)))[1][:, 1:]; G = g[nb].mean(1)
        L = (xy.max(0) - xy.min(0)).max() / 10; t = np.floor((xy - xy.min(0)) / L).astype(int); tile = np.unique(t[:, 0] * 1000 + t[:, 1], return_inverse=True)[1]
        th = None
        X.append(dict(r=r, s=s, g=g, G=G, h=np.sqrt(((g - G) ** 2).sum(1)), es=np.sqrt(((S - g) ** 2).sum(1)), em=np.sqrt(((M - g) ** 2).sum(1)), tile=tile))
    h = np.concatenate([x['h'] for x in X]); cuts = np.quantile(h, [.2, .4, .6, .8])
    for x in X: x['q'] = np.digitize(x['h'], cuts)
    # per-section per-tile sums: [tiles, 5 quintiles, (sum es, sum gain)]
    T_ = []
    for x in X:
        a = np.zeros((x['tile'].max() + 1, 5, 2)); np.add.at(a, (x['tile'], x['q']), np.stack([x['es'], x['es'] - x['em']], 1)); T_.append(a)
    red = lambda a: 100 * a[:, 1] / a[:, 0]
    obs = red(sum(a.sum(0) for a in T_)); bs = np.array([red(sum(a[rng.integers(0, len(a), len(a))].sum(0) for a in T_)) for _ in range(NB)])
    gain = np.concatenate([x['es'] - x['em'] for x in X]); rho = spearmanr(h, gain).statistic
    # block bootstrap of Spearman: resample tiles
    idx_all = [np.split(np.argsort(x['tile'], kind='stable'), np.cumsum(np.bincount(x['tile']))[:-1]) for x in X]
    off = np.cumsum([0] + [len(x['h']) for x in X])[:-1]; rb = []
    for _ in range(500):
        sel = np.concatenate([o + np.concatenate([ii[k] for k in rng.integers(0, len(ii), len(ii))]) for o, ii in zip(off, idx_all)]); rb.append(spearmanr(h[sel], gain[sel]).statistic)
    d = bs[:, 4] - bs[:, 0]; p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / NB)
    srows.append(dict(dataset=name, n_spots=len(h), spearman_h_vs_gain=round(rho, 3), rho_ci_lo=round(np.quantile(rb, .025), 3), rho_ci_hi=round(np.quantile(rb, .975), 3),
                      top_minus_bottom_pts=round(obs[4] - obs[0], 2), diff_ci_lo=round(np.quantile(d, .025), 2), diff_ci_hi=round(np.quantile(d, .975), 2), p_boot=p,
                      overall_red_pct=round(100 * gain.sum() / np.concatenate([x['es'] for x in X]).sum(), 2)))
    for k in range(5):
        u = np.concatenate([x['q'] == k for x in X])
        qrows.append(dict(dataset=name, quintile=k + 1, h_range=f'{np.r_[h.min(), cuts, h.max()][k]:.3f}-{np.r_[h.min(), cuts, h.max()][k + 1]:.3f}', n=int(u.sum()),
                          rmse_single=np.concatenate([x['es'] for x in X])[u].mean(), red_pct=obs[k], ci_lo=np.quantile(bs[:, k], .025), ci_hi=np.quantile(bs[:, k], .975),
                          frac_spots_improved=(gain[u] > 0).mean()))
    print(name, 'done', flush=True)
    if not real: continue
    # ---------------- neighbours (d3, d4) ----------------
    pk = D + ds + '/results/simulations/v2_numaugment_test/pickles/'
    KER = pickle.load(open(glob.glob(pk + 'kernel_wt_fastcache*multislice*')[0], 'rb')); PL = one(pk + f'moscot_alignorig_{B}{suf}.pickle')
    KS = pickle.load(open(glob.glob(pk + 'kernel_wt_fastcache*singleslice*')[0], 'rb'))
    ks = sorted({x['r'] for x in X}, key=int); n_s = len(ks)
    for i, k in enumerate(ks):
        x = [x for x in X if x['r'] == k][0]; Kw = np.asarray(KER[f'{k}_{k}'], float)
        assert np.allclose(Kw, np.asarray(KS[f'{k}_{k}'], float)), 'single/multi in-plane kernels differ'
        kii = np.diag(Kw).copy(); Wo = Kw.copy(); np.fill_diagonal(Wo, 0)
        adj = [q for q in (i - 1, i + 1) if 0 <= q < n_s]
        # 3D weights, same sequence as the runner (merged imputed slices keep the same total weight)
        seq = []
        if i > 0: seq += [('real', i - 1, None)] + [('imp', i - 1, (m + 1) / (KAUG + 1)) for m in range(KAUG)]
        seq += [('tgt', i, None)]
        if i < n_s - 1: seq += [('imp', i + 1, (m + 1) / (KAUG + 1)) for m in reversed(range(KAUG))] + [('real', i + 1, None)]
        sidx = 0 if i == 0 else (len(seq) - 1 if i == n_s - 1 else len(seq) // 2)
        w = np.array([gk(abs(j - sidx)) for j in range(len(seq))]); w /= w.sum()
        n = Kw.shape[0]; own = np.zeros(n); nbr = np.zeros(n); oth = np.zeros(n); cnt = {}
        for (kind, q, tt), wj in zip(seq, w):
            if kind == 'tgt': own += wj * kii; nbr += wj * (1 - kii)
            elif kind == 'real': oth += wj * np.asarray(KER[f'{ks[q]}_{k}'], float).sum(0)
            else:
                P = np.asarray(PL[(ks[q], k)], float); c = P.sum(0); own += wj * tt * c; oth += wj * (1 - tt) * c
        tot = own + nbr + oth
        rec = dict(dataset=name, section=k, n_spots=n, n_adjacent_real=len(adj),
                   inplane_n_nonzero=(Wo > 0).sum(0), inplane_eff=eff(Wo), inplane_self_wt=kii)
        for j, q in enumerate(adj):
            Ka = np.asarray(KER[f'{ks[q]}_{k}'], float); P = np.asarray(PL[(ks[q], k)], float); Pn = P / P.sum(0, keepdims=True)
            srt = -np.sort(-Pn, 0); n90 = (np.cumsum(srt, 0) < .9).sum(0) + 1
            rec[f'adjreal_n_nonzero_{j}'] = (Ka > 0).sum(0); rec[f'adjreal_eff_{j}'] = eff(Ka)
            rec[f'imputed_P_eff_{j}'] = eff(P); rec[f'imputed_P_n90_{j}'] = n90; rec[f'imputed_P_nonzero_{j}'] = (P > 1e-12).sum(0)
        rec.update(share_own_single=kii, share_nbr_single=1 - kii, share_own_multi=own / tot, share_nbr_multi=nbr / tot, share_adj_multi=oth / tot,
                   wt_target_slice=w[sidx], wt_imputed_total=sum(wj for (kind, _, _), wj in zip(seq, w) if kind == 'imp'), wt_adjreal_total=sum(wj for (kind, _, _), wj in zip(seq, w) if kind == 'real'),
                   h=x['h'], q=x['q'])
        nrows.append(rec)
Q = pd.DataFrame(qrows); Sm = pd.DataFrame(srows); print(Sm.to_string()); print(Q.round(4).to_string())
Q.round(4).to_csv(OUT + 'heterogeneity_quintile_gain.csv', index=False); Sm.to_csv(OUT + 'heterogeneity_gain_stats.csv', index=False)
# neighbour summary: per spot table, then per dataset and per quintile means
sp = []
for rec in nrows:
    n = rec['n_spots']; base = {k: v for k, v in rec.items() if np.ndim(v) == 1 and len(v) == n}
    df = pd.DataFrame(base); df['dataset'] = rec['dataset']; df['section'] = rec['section']; df['n_adjacent_real'] = rec['n_adjacent_real']
    for kk in ('wt_target_slice', 'wt_imputed_total', 'wt_adjreal_total'): df[kk] = rec[kk]
    sp.append(df)
sp = pd.concat(sp, ignore_index=True)
for pre in ('adjreal_n_nonzero', 'adjreal_eff', 'imputed_P_eff', 'imputed_P_n90', 'imputed_P_nonzero'):
    c = [c for c in sp if c.startswith(pre + '_')]; sp[pre + '_per_adj_slice'] = sp[c].mean(1); sp[pre + '_total'] = sp[c].sum(1, min_count=1)
cols = ['inplane_n_nonzero', 'inplane_eff', 'inplane_self_wt', 'imputed_P_nonzero_per_adj_slice', 'imputed_P_n90_per_adj_slice', 'imputed_P_eff_per_adj_slice',
        'adjreal_n_nonzero_per_adj_slice', 'adjreal_eff_per_adj_slice', 'n_adjacent_real', 'wt_target_slice', 'wt_imputed_total', 'wt_adjreal_total',
        'share_own_single', 'share_nbr_single', 'share_own_multi', 'share_nbr_multi', 'share_adj_multi']
A = sp.groupby('dataset')[cols].agg(['mean', 'median']); print(A.T.round(3).to_string())
Bq = sp.groupby(['dataset', 'q'])[['inplane_n_nonzero', 'inplane_eff', 'inplane_self_wt', 'imputed_P_eff_per_adj_slice', 'adjreal_eff_per_adj_slice', 'share_own_single', 'share_own_multi', 'share_nbr_multi', 'share_adj_multi']].mean()
print(Bq.round(3).to_string())
A.round(4).to_csv(OUT + 'neighbours_per_dataset.csv'); Bq.round(4).to_csv(OUT + 'neighbours_by_heterogeneity_quintile.csv')
