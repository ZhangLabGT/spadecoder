#!/usr/bin/env python
"""Score the thymus molecule-thinning denoising experiment (run_thymus_thinning.py + run_thinning_tools.py).

Target = held-out half B (per 1000 over the panel: B_norm). Every method m (and the noisy input A_norm itself) is scored per
gene g and section s across the spots of the section:
  pearson_m, spearman_m   corr(pred_m[:, g], B_norm[:, g])          (NaN if either is constant)
  mse_m                   mean over spots of (pred_m - B_norm)^2   (same per-1000 scale for every method and for A)
Each score is averaged over seeds within gene x section, then over sections within gene (sections where defined).
Per gene: paired difference vs the input A (pearson_m - pearson_input), fraction of genes improving; also mapping vs
type-mean (spadecoder - typemean, tangramsc - tangramsc_typemean). Strata by gene mean raw UMI per spot (tertiles).
A of seed<k>.pickle is re-derived from the raw counts with the same generator and checked.
Outputs in thymus_thinning/: table_gene_section.csv, table_gene.csv, summary.csv, summary_by_expression.csv,
thinning_scatter.{pdf,png}
"""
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
import os, glob, pickle
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = DATA_ROOT
OUT = ROOT + "spadecoder_v2_sims/thymus_thinning/"
TOOLS = ['tangram', 'card', 'cell2location', 'tacco']
METHODS = ['input', 'spadecoder', 'typemean', 'singleslice', 'typemean_single', 'tangramsc', 'tangramsc_typemean', 'tangram',
           'card_typemean', 'cell2location_typemean', 'tacco_typemean']
LAB = {'input': 'Noisy input A', 'spadecoder': 'SpaDecoder (mapping)', 'typemean': 'SpaDecoder (type mean)',
       'singleslice': 'SpaDecoder single-slice (mapping)', 'typemean_single': 'SpaDecoder single-slice (type mean)',
       'tangramsc': 'Tangram-sc (mapping)', 'tangramsc_typemean': 'Tangram-sc (type mean)', 'tangram': 'Tangram clusters (type mean)',
       'card_typemean': 'CARD (type mean)', 'cell2location_typemean': 'Cell2location (type mean)', 'tacco_typemean': 'TACCO (type mean)'}
plt.rcParams['pdf.fonttype'] = 42
SKIP = [x for x in os.environ.get('THIN_SKIP', '').split(',') if x]   # e.g. THIN_SKIP=cell2location for an interim run
TOOLS = [t for t in TOOLS if t not in SKIP]; METHODS = [m for m in METHODS if not any(m.startswith(x) for x in SKIP)]
spa_raw = pickle.load(open(ROOT + "dataset11_thymus_curated_TECsubsets/data/spatial_raw.pickle", "rb"))


def pcor(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    return float(np.corrcoef(a, b)[0, 1]) if (len(a) > 2 and a.std() > 0 and b.std() > 0) else np.nan


rk = lambda v: pd.Series(v).rank().to_numpy()
rows = []
seeds = sorted(int(os.path.basename(f)[4:-7]) for f in glob.glob(OUT + 'seed[0-9]*.pickle'))
used = []
for k in seeds:
    tf = {t: OUT + t + '_seed' + str(k) + '.pickle' for t in TOOLS}
    if not all(os.path.exists(f) for f in tf.values()):
        print('seed', k, 'skipped: baselines not finished'); continue
    st = pickle.load(open(OUT + 'seed' + str(k) + '.pickle', 'rb'))
    genes = st['genes']
    rng = np.random.default_rng(k)
    for s in st['sections']:                                                   # re-derive A (same generator, same order)
        Y = np.round(np.asarray(spa_raw[s][:, genes].X.toarray() if hasattr(spa_raw[s].X, 'toarray') else spa_raw[s][:, genes].X)).astype(np.int64)
        A = rng.binomial(Y, 0.5); t = A.sum(1).astype(float)
        An = A * np.divide(1000.0, t, out=np.zeros_like(t), where=t > 0)[:, None]
        assert np.allclose(An, st['A_norm'][s].to_numpy(), atol=1e-3), ('A mismatch', k, s)
    pred = dict(st['pred'])
    for t in TOOLS:
        pt = pickle.load(open(tf[t], 'rb')); assert pt['genes'] == genes and pt['seed'] == k
        pred.update(pt['pred'])
    pred['input'] = st['A_norm']
    used.append(k)
    for s in st['sections']:
        Bn = st['B_norm'][s]; idx = Bn.index
        Yraw = st['A_total'][s] + st['B_total'][s]
        P = {m: pred[m][s].loc[idx, genes].to_numpy(dtype=np.float64) for m in METHODS}
        Bv = Bn[genes].to_numpy(dtype=np.float64)
        for j, g in enumerate(genes):
            b = Bv[:, j]
            r = dict(seed=k, section=s, gene=g, B_constant=bool(b.std() == 0))
            for m in METHODS:
                p = P[m][:, j]
                r['pearson_' + m] = pcor(p, b); r['spearman_' + m] = pcor(rk(p), rk(b)) if np.isfinite(p).all() else pcor(p, b)
                r['mse_' + m] = float(np.nanmean((p - b) ** 2))
            rows.append(r)
    print('seed', k, 'scored', flush=True)
if not rows:
    raise SystemExit('nothing to evaluate')
T = pd.DataFrame(rows)
# gene mean raw UMI per spot (A + B = raw counts) for strata
umi = {}
for s in spa_raw:
    if s in T.section.unique():
        x = spa_raw[s][:, genes].X; x = x.toarray() if hasattr(x, 'toarray') else np.asarray(x)
        umi[s] = pd.Series(x.mean(0), index=genes)
T['mean_umi'] = [umi[s][g] for s, g in zip(T.section, T.gene)]
cols = [c for c in T.columns if c.split('_')[0] in ('pearson', 'spearman', 'mse')]
GS = T.groupby(['section', 'gene'])[cols + ['mean_umi']].mean().reset_index()            # average over seeds
GS.to_csv(OUT + 'table_gene_section.csv', index=False)
G = GS.groupby('gene')[cols + ['mean_umi']].mean().reset_index()                         # average over sections
G['n_sections'] = GS.groupby('gene').pearson_input.apply(lambda v: int(v.notna().sum())).values
G = G[G.n_sections > 0]
G['umi_tertile'] = pd.qcut(G.mean_umi, 3, labels=['low', 'mid', 'high'])
G.to_csv(OUT + 'table_gene.csv', index=False)


def summarise(g, label):
    out = []
    for m in METHODS:
        r = dict(stratum=label, method=m, label=LAB[m], n_genes=int(g['pearson_' + m].notna().sum()),
                 pearson_median=g['pearson_' + m].median(), spearman_median=g['spearman_' + m].median(),
                 mse_median=g['mse_' + m].median())
        if m != 'input':
            d = (g['pearson_' + m] - g.pearson_input).dropna()
            r.update(pearson_diff_vs_input_median=d.median(), pearson_diff_vs_input_mean=d.mean(),
                     frac_genes_improved_pearson=float((d > 0).mean()),
                     frac_genes_improved_spearman=float(((g['spearman_' + m] - g.spearman_input).dropna() > 0).mean()),
                     frac_genes_lower_mse=float(((g['mse_' + m] - g.mse_input).dropna() < 0).mean()))
        out.append(r)
    for mp, tm in [('spadecoder', 'typemean'), ('singleslice', 'typemean_single'), ('tangramsc', 'tangramsc_typemean')]:
        d = (g['pearson_' + mp] - g['pearson_' + tm]).dropna()
        out.append(dict(stratum=label, method=mp + '_vs_' + tm, label=LAB[mp] + ' minus ' + LAB[tm], n_genes=len(d),
                        pearson_diff_vs_input_median=np.nan, mapping_minus_typemean_pearson_median=d.median(),
                        frac_genes_mapping_better_pearson=float((d > 0).mean()),
                        frac_genes_mapping_lower_mse=float(((g['mse_' + mp] - g['mse_' + tm]).dropna() < 0).mean())))
    return out


S = pd.DataFrame(summarise(G, 'all')); S.to_csv(OUT + 'summary.csv', index=False)
SE = pd.DataFrame(sum([summarise(G[G.umi_tertile == q], q) for q in ['low', 'mid', 'high']], []))
SE.to_csv(OUT + 'summary_by_expression.csv', index=False)
pd.set_option('display.width', 250)
print('seeds', used, 'genes', len(G))
print(S.round(3).to_string())
print(SE[SE.method.isin(['input', 'spadecoder', 'typemean', 'tangramsc', 'card_typemean'])][
    ['stratum', 'method', 'pearson_median', 'frac_genes_improved_pearson', 'mse_median']].round(3).to_string())

show = [m for m in ['spadecoder', 'typemean', 'tangramsc', 'tangramsc_typemean', 'card_typemean', 'cell2location_typemean', 'tacco_typemean', 'tangram'] if m in METHODS]
fig, ax = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
for a_, m in zip(ax.ravel(), show):
    x_, y_ = G.pearson_input, G['pearson_' + m]
    a_.scatter(x_, y_, s=6, alpha=.5, color='#176f82', edgecolor='none')
    lo = np.nanmin([x_.min(), y_.min(), 0]); hi = np.nanmax([x_.max(), y_.max()])
    a_.plot([lo, hi], [lo, hi], color='.5', lw=1)
    d = (y_ - x_).dropna()
    a_.text(.03, .97, f'{len(d)} genes\nmedian diff {d.median():+.3f}\nimproved {100 * (d > 0).mean():.0f}%', transform=a_.transAxes,
            va='top', fontsize=9)
    a_.set_xlabel('corr(A, B)  noisy input'); a_.set_ylabel(f'corr({LAB[m]}, B)'); a_.set_title(LAB[m], fontsize=10)
fig.suptitle(f'Thymus Visium molecule thinning (A/B binomial 0.5 split, {len(used)} seeds): per-gene Pearson with the held-out half B, '
             'mean over seeds and sections')
fig.savefig(OUT + 'thinning_scatter.pdf', dpi=1200, bbox_inches='tight'); fig.savefig(OUT + 'thinning_scatter.png', dpi=300, bbox_inches='tight')
print('written to', OUT)
