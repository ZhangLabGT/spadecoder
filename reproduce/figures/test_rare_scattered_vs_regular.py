#!/usr/bin/env python
"""Is the multi- vs single-slice improvement larger for rare / scattered cells than for regular ones?
Same code for both modes (code_v2 fits in v2_numaugment_test, as in celltype_recovery_summary).
Rare type: mean share < 5% of the tissue.  Scattered (isolated-rich) spot x type: true prop in the top quarter of spots containing
the type and > 2x the mean of its 8 in-plane neighbours.  Comparison groups: rich-but-not-isolated (top quarter, neighbours >= half)
and all other spots containing the type.
Uncertainty: spatial block bootstrap (square tiles, side = 1/10 of the section's larger extent, resampled within section, 4000 reps).
Type-level: Mann-Whitney rare vs common on per-type % RMSE reduction, pooled over datasets (types are the units)."""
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
from scipy.stats import mannwhitneyu, spearmanr
OUT = H + '../fig2_supp5_single_vs_multi_celltype_recovery/'
SET = [('d4', REALS[1], True), ('d3', REALS[0], True), ('Haviv', SIMS[2], False)]
rng = np.random.default_rng(0); NB = 4000; RARE = 5.0
rows, trows, srows = [], [], []
for n, cfg, real in SET:
    truth, res = load(cfg[1], cfg[2], real); secs = []
    for k, a in truth.items():
        ty = sorted(res['SpaDecoder'][k[0]][k[1]].index); g = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values; g = g / g.sum(1, keepdims=True)
        f = lambda m: (lambda z: (z / z.sum()).T.values)(res[m][k[0]][k[1]].loc[ty])
        xy = np.asarray(a.obsm['spatial'])[:, :2]; nb = cKDTree(xy).query(xy, k=9)[1][:, 1:]
        L = (xy.max(0) - xy.min(0)).max() / 10; t = np.floor((xy - xy.min(0)) / L).astype(int); tile = np.unique(t[:, 0] * 1000 + t[:, 1], return_inverse=True)[1]
        secs.append(dict(g=g, S=f('SpaDecoder-SingleSlice'), M=f('SpaDecoder'), G=g[nb].mean(1), tile=tile))
    gall = np.concatenate([s['g'] for s in secs]); T = len(ty); share = 100 * gall.mean(0); rare = share < RARE
    th = np.array([np.quantile(gall[gall[:, j] > 0, j], .75) for j in range(T)])
    # per-tile sufficient statistics  -> arrays [tiles, T, stat]
    A_, B_ = [], []
    for s in secs:
        g, S, M, G, tl = s['g'], s['S'], s['M'], s['G'], s['tile']; nt = tl.max() + 1
        F = np.stack([np.ones_like(g), g, S, M, g * g, S * S, M * M, g * S, g * M, (S - g) ** 2, (M - g) ** 2], -1)   # spot x T x 11
        a = np.zeros((nt, T, F.shape[-1])); np.add.at(a, tl, F); A_.append(a)
        iso = (g >= th) & (G < g / 2); rich = (g >= th) & ~iso; oth = (g > 0) & (g < th)
        E = np.stack([np.abs(S - g), np.abs(M - g)], -1)                                                              # spot x T x 2
        b = np.zeros((nt, 3, T, 3))
        for q, msk in enumerate((iso, rich, oth)): np.add.at(b[:, q], tl, np.concatenate([msk[..., None], E * msk[..., None]], -1))
        B_.append(b)

    def rstat(a):  # a: T x 11 summed
        N, x, s, m, xx, ss, mm, xs, xm, es, em = a.T
        cor = lambda p, pp, xp: (xp - x * p / N) / np.sqrt((xx - x * x / N) * (pp - p * p / N))
        red = 100 * (1 - np.sqrt(em / es)); dc = cor(m, mm, xm) - cor(s, ss, xs)
        return red, dc
    def sstat(b):  # 3 x T x 3 -> per group pooled % MAE reduction over eligible types, and per-type
        return 100 * (1 - b[..., 2] / b[..., 1])
    def draw(arrs):
        return sum(x[rng.integers(0, len(x), len(x))].sum(0) for x in arrs)
    red0, dc0 = rstat(sum(a.sum(0) for a in A_)); b0 = sum(b.sum(0) for b in B_); ok = b0[0, :, 0] >= 30
    for j in range(T): trows.append(dict(dataset=n, type=ty[j], share_pct=share[j], rare=rare[j], rmse_red_pct=red0[j], corr_gain=dc0[j],
                                        n_iso=int(b0[0, j, 0]), mae_red_iso=sstat(b0)[0, j], mae_red_rich_noniso=sstat(b0)[1, j], mae_red_other=sstat(b0)[2, j]))
    def summ(b):
        p = b[:, ok].sum(1); r = 100 * (1 - p[:, 2] / p[:, 1]); pt = np.nanmean(sstat(b)[:, ok], 1); return r, pt
    obs = dict(rare_rmse=red0[rare].mean(), common_rmse=red0[~rare].mean(), rare_corr=dc0[rare].mean(), common_corr=dc0[~rare].mean())
    (ri, rr, ro), (pi, pr, po) = summ(b0)
    obs.update(iso_pooled=ri, rich_pooled=rr, other_pooled=ro, iso_mean=pi, rich_mean=pr, other_mean=po)
    bs = {k: [] for k in obs}
    for _ in range(NB):
        idx = [rng.integers(0, len(a), len(a)) for a in A_]
        r_, d_ = rstat(sum(a[i].sum(0) for a, i in zip(A_, idx))); (a1, a2, a3), (c1, c2, c3) = summ(sum(b[i].sum(0) for b, i in zip(B_, idx)))
        for k, v in zip(bs, [r_[rare].mean(), r_[~rare].mean(), d_[rare].mean(), d_[~rare].mean(), a1, a2, a3, c1, c2, c3]): bs[k].append(v)
    bs = {k: np.array(v) for k, v in bs.items()}
    def add(label, x, y):
        d = bs[x] - bs[y]; o = obs[x] - obs[y]; p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        rows.append(dict(dataset=n, comparison=label, group_a=round(obs[x], 3), group_b=round(obs[y], 3), diff=round(o, 3), ci_lo=round(np.quantile(d, .025), 3), ci_hi=round(np.quantile(d, .975), 3), p_boot=max(p, 1 / NB)))
    add('rare vs common types: mean per-type % RMSE reduction', 'rare_rmse', 'common_rmse')
    add('rare vs common types: mean per-type correlation gain', 'rare_corr', 'common_corr')
    add('scattered vs rich-not-isolated spots: % MAE reduction (pooled)', 'iso_pooled', 'rich_pooled')
    add('scattered vs other spots with the type: % MAE reduction (pooled)', 'iso_pooled', 'other_pooled')
    add('scattered vs rich-not-isolated: % MAE reduction (mean over types)', 'iso_mean', 'rich_mean')
    add('scattered vs other spots: % MAE reduction (mean over types)', 'iso_mean', 'other_mean')
    print(n, 'rare:', [t for t, r in zip(ty, rare) if r], 'scattered types:', [t for t, o in zip(ty, ok) if o], flush=True)
R = pd.DataFrame(rows); Tt = pd.DataFrame(trows)
for v in ('rmse_red_pct', 'corr_gain'):
    u = mannwhitneyu(Tt[Tt.rare][v], Tt[~Tt.rare][v]); s = spearmanr(Tt.share_pct, Tt[v])
    print(f'type-level pooled ({len(Tt)} types): {v}: rare median {Tt[Tt.rare][v].median():.3f} vs common {Tt[~Tt.rare][v].median():.3f}, MWU p={u.pvalue:.3f}; Spearman(share, {v}) rho={s.statistic:.2f} p={s.pvalue:.3f}')
pd.set_option('display.width', 250); print(R.to_string()); print(Tt.round(3).to_string())
R.to_csv(OUT + 'test_rare_scattered_vs_regular.csv', index=False); Tt.round(4).to_csv(OUT + 'test_rare_scattered_vs_regular_per_type.csv', index=False)
