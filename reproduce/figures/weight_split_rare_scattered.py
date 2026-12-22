#!/usr/bin/env python
"""Where the multi-slice fit weight goes (target slice: own spot / in-plane neighbours; imputed slices: own expression / adjacent mix),
averaged over spot x cell-type pairs of each group, d3 and d4; plus the true proportion of that cell type carried by each source.
Groups (cell type j at spot a):  scattered = true prop in top quarter of spots containing j and > 2x mean of 8 nearest in-plane spots;
rich-not-isolated = top quarter, neighbours >= half;  rare present = j rare (<5% of tissue) and present at a;  common present = j common and present.
Source contents for (a, j): own = true prop at a; in-plane = kernel-weighted mean true prop of a's kernel neighbours (self excluded);
adjacent = OT-weighted mean true prop of a's matched adjacent-slice spots.  Signal reaching the fit = sum(weight share x content);
retained = that / true prop at a.  Kernels, plans and 3D weights as in the fits (v2_numaugment_test/pickles, K=20, sigma 2)."""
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
OUT = H + '../fig2_supp5_single_vs_multi_celltype_recovery/'
KAUG = 20; SIG = 2.0; gk = lambda x: np.exp(-.5 * (x / SIG) ** 2); pd.set_option('display.width', 250)
allrows = []
for name, ds, suf, _ in REALS:
    truth, res = load(ds, suf, True); pk = D + ds + '/results/simulations/v2_numaugment_test/pickles/'
    KER = pickle.load(open(glob.glob(pk + 'kernel_wt_fastcache*multislice*')[0], 'rb')); PL = one(pk + f'moscot_alignorig_{B}{suf}.pickle')
    ks = sorted({k[0] for k in truth if k[0] in res['SpaDecoder']}, key=int); n_s = len(ks)
    ty = sorted(res['SpaDecoder'][ks[0]][0].index)
    G = {}
    for k in ks:
        a = truth[(k, 0)]; g = a.obs.reindex(columns=ty, fill_value=0.).astype(float).values; G[k] = (g / g.sum(1, keepdims=True), np.asarray(a.obsm['spatial'])[:, :2])
    gall = np.concatenate([G[k][0] for k in ks]); share = 100 * gall.mean(0); rare = share < 5
    th = np.array([np.quantile(gall[gall[:, j] > 0, j], .75) for j in range(len(ty))])
    for i, k in enumerate(ks):
        g, xy = G[k]; n = len(g); Kw = np.asarray(KER[f'{k}_{k}'], float); kii = np.diag(Kw).copy(); Wo = Kw.copy(); np.fill_diagonal(Wo, 0)
        nbr_c = (Wo / np.maximum(Wo.sum(0, keepdims=True), 1e-300)).T @ g                    # in-plane neighbour content
        seq = []
        if i > 0: seq += [('real', i - 1, None)] + [('imp', i - 1, (m + 1) / (KAUG + 1)) for m in range(KAUG)]
        seq += [('tgt', i, None)]
        if i < n_s - 1: seq += [('imp', i + 1, (m + 1) / (KAUG + 1)) for m in reversed(range(KAUG))] + [('real', i + 1, None)]
        sidx = 0 if i == 0 else (len(seq) - 1 if i == n_s - 1 else len(seq) // 2)
        w = np.array([gk(abs(j - sidx)) for j in range(len(seq))]); w /= w.sum()
        t_own, t_nbr = w[sidx] * kii, w[sidx] * (1 - kii); i_own = np.zeros(n); i_adj = np.zeros(n); adj_c = np.zeros_like(g); r_adj = np.zeros(n)
        for (kind, q, tt), wj in zip(seq, w):
            if kind == 'imp':
                P = np.asarray(PL[(ks[q], k)], float); c = P.sum(0); i_own += wj * tt * c; i_adj += wj * (1 - tt) * c
                adj_c += (wj * (1 - tt) * c)[:, None] * ((P / P.sum(0, keepdims=True)).T @ G[ks[q]][0])
            elif kind == 'real':
                Ka = np.asarray(KER[f'{ks[q]}_{k}'], float); r_adj += wj * Ka.sum(0)
        adj_c /= np.maximum(i_adj, 1e-300)[:, None]; tot = t_own + t_nbr + i_own + i_adj + r_adj
        nb = cKDTree(xy).query(xy, k=9)[1][:, 1:]; Gn = g[nb].mean(1)
        for j in range(len(ty)):
            pres = g[:, j] > 0; iso = (g[:, j] >= th[j]) & (Gn[:, j] < g[:, j] / 2); rich = (g[:, j] >= th[j]) & ~iso
            grp = np.where(iso, 'scattered', np.where(rich, 'rich, not isolated', np.where(pres, 'present, not rich', 'absent')))
            allrows.append(pd.DataFrame(dict(dataset=name, section=k, type=ty[j], rare=rare[j], group=grp,
                tgt_own=t_own / tot, tgt_nbr=t_nbr / tot, imp_own=i_own / tot, imp_adj=i_adj / tot, real_adj=r_adj / tot, self_wt_single=kii,
                c_own=g[:, j], c_nbr=nbr_c[:, j], c_adj=adj_c[:, j])))
A = pd.concat(allrows, ignore_index=True)
A['own_multi'] = A.tgt_own + A.imp_own; A['sig_single'] = A.self_wt_single * A.c_own + (1 - A.self_wt_single) * A.c_nbr
A['sig_multi'] = A.own_multi * A.c_own + A.tgt_nbr * A.c_nbr + (A.imp_adj + A.real_adj) * A.c_adj
GROUPS = [('All spots', lambda d: d.group.notna()), ('Scattered (isolated-rich)', lambda d: d.group == 'scattered'),
          ('Rich, not isolated', lambda d: d.group == 'rich, not isolated'), ('Rare type present', lambda d: d.rare & (d.group != 'absent')),
          ('Common type present', lambda d: ~d.rare & (d.group != 'absent')), ('Rare type, scattered', lambda d: d.rare & (d.group == 'scattered'))]
out = []
for ds_, d0 in A.groupby('dataset', sort=False):
    for lab, f in GROUPS:
        d = d0[f(d0)]
        if lab == 'All spots': d = d.drop_duplicates(['section', 'tgt_own'])  # one row per spot
        r = dict(dataset=ds_, group=lab, n_pairs=len(d), tgt_total=(d.tgt_own + d.tgt_nbr).mean(), tgt_own=d.tgt_own.mean(), tgt_nbr=d.tgt_nbr.mean(),
                 imp_total=(d.imp_own + d.imp_adj).mean(), imp_own=d.imp_own.mean(), imp_adj=d.imp_adj.mean(), real_adj=d.real_adj.mean(),
                 own_total=d.own_multi.mean(), nbr_total=d.tgt_nbr.mean(), adj_total=(d.imp_adj + d.real_adj).mean(), own_single=d.self_wt_single.mean())
        if lab != 'All spots':
            r.update(true_own=d.c_own.mean(), true_inplane_nbrs=d.c_nbr.mean(), true_adjacent=d.c_adj.mean(), signal_single=d.sig_single.mean(), signal_multi=d.sig_multi.mean(),
                     retained_single=d.sig_single.mean() / d.c_own.mean(), retained_multi=d.sig_multi.mean() / d.c_own.mean())
        out.append(r)
O = pd.DataFrame(out); print(O.round(3).T.to_string()); O.round(4).to_csv(OUT + 'weight_split_rare_scattered.csv', index=False)
print(A[A.group == 'scattered'].groupby(['dataset', 'type'])[['own_multi', 'tgt_nbr', 'imp_adj', 'self_wt_single', 'c_own', 'c_nbr', 'c_adj', 'sig_single', 'sig_multi']].mean().round(3).to_string())
