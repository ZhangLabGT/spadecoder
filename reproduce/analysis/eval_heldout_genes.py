#!/usr/bin/env python
"""Evaluate run_heldout_genes.py (5 gene folds per dataset; every gene held out exactly once).
Per held-out gene g and measured section s (spots of that section only):
  pearson_<m>   Pearson correlation across spots between measured y and prediction of method m (NaN if either is constant)
  mae_<m>       mean absolute error, scale = counts per 1000 retained-gene counts (same size factors for measured and
                predicted: see run_heldout_genes.py); no per-gene rescaling
  detection     fraction of spots with measured y > 0;  mean_measured
methods: spadecoder (multi-slice, cell-level weights), typemean (sum_t p_t Bbar_gt with the same multi-slice p),
         singleslice (single-slice SpaDecoder, cell-level), typemean_single,
         tangramsc / tangram (Tangram mode='cells' / 'clusters' on the retained genes, held-out genes projected with the
         learnt map), tangramsc_typemean (type proportions from the cells-mode map x type means, as typemean;
         learnt map; run_heldout_tangram.py, heldout_genes/<dataset>/tangram_fold<f>.pickle)
Gene-level score = mean over sections of the within-section Pearson / Spearman / MAE / MSE (sections where defined).
Spot level: per spot, measured vs predicted profile over the held-out genes of the fold: Pearson, Spearman, cosine, MSE
  (table_spot.csv.gz; summary_spot.csv: median over spot x fold, fraction of spot x folds where SpaDecoder is better).
Outputs in spadecoder_v2_sims/heldout_genes/:
  table_gene_section.csv (every gene x section), table_gene.csv (supplementary table: one row per dataset x gene),
  summary.csv (median / IQR per dataset and method, # undefined), heldout_scatter.{pdf,png} (SpaDecoder vs type-mean and
  vs single-slice / Tangram-sc / Tangram, one point per gene), heldout_vs_detection.{pdf,png}, maps_<dataset>.{pdf,png} (25th / 50th / 75th
  percentile genes, measured vs SpaDecoder vs type-mean, one section)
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

OUT = DATA_ROOT + "spadecoder_v2_sims/heldout_genes/"
NAME = {'d3': 'Moffitt2018 (MERFISH)', 'd4': 'Janesick2023 (Xenium)', 'thymus': 'Thymus (Visium)'}
METHODS = ['spadecoder', 'typemean', 'singleslice', 'typemean_single', 'tangramsc', 'tangramsc_typemean', 'tangram',
           'card_typemean', 'cell2location_typemean', 'tacco_typemean']
TOOLS = ['card', 'cell2location', 'tacco']   # run_heldout_deconv_tools.py: <tool>_fold<f>.pickle
BASES = ['typemean', 'singleslice', 'tangramsc', 'tangram']
LAB = {'typemean': 'Cell-type-mean baseline', 'singleslice': 'Single-slice SpaDecoder', 'tangramsc': 'Tangram-sc (cells mode)',
       'tangram': 'Tangram (clusters mode)'}
plt.rcParams['pdf.fonttype'] = 42


def pcor(a, b):
    ok = np.isfinite(a) & np.isfinite(b)          # spots a tool dropped (NaN prediction) are excluded
    a, b = a[ok], b[ok]
    return float(np.corrcoef(a, b)[0, 1]) if (len(a) > 2 and np.std(a) > 0 and np.std(b) > 0) else np.nan


def rk(v):
    return pd.Series(v).rank().to_numpy()


rows, srows, store = [], [], {}
for ds in ['d3', 'd4', 'thymus']:
    fs = sorted(glob.glob(OUT + ds + '/fold[0-9].pickle'))
    if not fs:
        print('no folds yet for', ds); continue
    if not all(os.path.exists(f.replace('/fold', '/' + t_ + '_fold')) for f in fs for t_ in ['tangram'] + TOOLS):
        print('Tangram / CARD / Cell2location / TACCO not finished for', ds, '- skipped'); continue
    for f in fs:
        st = pickle.load(open(f, 'rb'))
        tgf = f.replace('/fold', '/tangram_fold')
        tg_ = pickle.load(open(tgf, 'rb'))
        assert list(tg_['genes_heldout']) == list(st['genes_heldout'])
        st['pred'].update(tg_['pred'])
        for t_ in TOOLS:
            tf = f.replace('/fold', '/' + t_ + '_fold')
            assert os.path.exists(tf), ('tool fold missing', tf)
            tt = pickle.load(open(tf, 'rb'))
            assert list(tt['genes_heldout']) == list(st['genes_heldout'])
            st['pred'].update(tt['pred'])
        for s in st['sections']:
            y = st['measured'][s]
            store[(ds, s)] = store.get((ds, s), {'y': [], **{m: [] for m in METHODS}, 'xy': None})
            store[(ds, s)]['y'].append(y)
            for m in METHODS:
                store[(ds, s)][m].append(st['pred'][m][s])
            for g in st['genes_heldout']:
                r = dict(dataset=ds, fold=st['fold'], section=s, gene=g, detection=float((y[g] > 0).mean()),
                         mean_measured=float(y[g].mean()), measured_constant=bool(y[g].std() == 0))
                for m in METHODS:
                    p = st['pred'][m][s][g]
                    r[m + '_constant'] = bool(np.nanstd(p) == 0)
                    r['pearson_' + m] = pcor(y[g].to_numpy(), p.to_numpy())
                    r['spearman_' + m] = pcor(rk(y[g].to_numpy()), rk(p.to_numpy()))
                    r['mae_' + m] = float(np.nanmean(np.abs(y[g] - p)))
                    r['mse_' + m] = float(np.nanmean((y[g] - p) ** 2))
                rows.append(r)
            # spot level: each spot's held-out-gene profile (genes of this fold), measured vs predicted
            Y = y[st['genes_heldout']].to_numpy(dtype=np.float64)
            for m in METHODS:
                Pm = st['pred'][m][s][st['genes_heldout']].loc[y.index].to_numpy(dtype=np.float64)
                Yr = np.apply_along_axis(rk, 1, Y); Pr = np.apply_along_axis(rk, 1, Pm)
                nrm = np.linalg.norm(Y, axis=1) * np.linalg.norm(Pm, axis=1)
                srows.append(pd.DataFrame(dict(dataset=ds, fold=st['fold'], section=s, spot=y.index, method=m,
                                               pearson=[pcor(Y[i], Pm[i]) for i in range(len(Y))],
                                               spearman=[pcor(Yr[i], Pr[i]) for i in range(len(Y))],
                                               cosine=np.where(nrm > 0, (Y * Pm).sum(1) / np.where(nrm > 0, nrm, 1), np.nan),
                                               mse=((Y - Pm) ** 2).mean(1))))
    print(ds, 'folds', len(fs))
if not rows:
    raise SystemExit('nothing to evaluate')
T = pd.DataFrame(rows)
T.to_csv(OUT + 'table_gene_section.csv', index=False)
G = T.groupby(['dataset', 'gene']).agg(detection=('detection', 'mean'), mean_measured=('mean_measured', 'mean'),
                                       n_sections=('section', 'size'),
                                       **{f'pearson_{m}': (f'pearson_{m}', 'mean') for m in METHODS},
                                       **{f'spearman_{m}': (f'spearman_{m}', 'mean') for m in METHODS},
                                       **{f'mae_{m}': (f'mae_{m}', 'mean') for m in METHODS},
                                       **{f'mse_{m}': (f'mse_{m}', 'mean') for m in METHODS},
                                       n_undefined_spadecoder=('pearson_spadecoder', lambda v: int(v.isna().sum()))).reset_index()
G.to_csv(OUT + 'table_gene.csv', index=False)
summ = []
for ds, g in G.groupby('dataset'):
    t = T[T.dataset == ds]
    r = dict(dataset=ds, n_genes=len(g), n_gene_sections=len(t), n_measured_constant=int(t.measured_constant.sum()))
    for m in METHODS:
        v = g['pearson_' + m].dropna()
        r.update({f'{m}_pearson_median': v.median(), f'{m}_pearson_q25': v.quantile(.25), f'{m}_pearson_q75': v.quantile(.75),
                  f'{m}_spearman_median': g['spearman_' + m].median(), f'{m}_mse_median': g['mse_' + m].median(),
                  f'{m}_mae_median': g['mae_' + m].median(), f'{m}_n_undefined_gene_sections': int(t['pearson_' + m].isna().sum()),
                  f'{m}_n_pred_constant': int(t[m + '_constant'].sum())})
    for base in BASES:
        dd = (g.pearson_spadecoder - g['pearson_' + base]).dropna()
        r[f'diff_vs_{base}_median'] = dd.median(); r[f'frac_above_{base}'] = float((dd > 0).mean())
        r[f'mae_diff_vs_{base}_median'] = (g.mae_spadecoder - g['mae_' + base]).median()
        r[f'frac_spearman_above_{base}'] = float(((g.spearman_spadecoder - g['spearman_' + base]).dropna() > 0).mean())
        r[f'frac_mse_below_{base}'] = float(((g.mse_spadecoder - g['mse_' + base]).dropna() < 0).mean())
    summ.append(r)
S = pd.DataFrame(summ); S.to_csv(OUT + 'summary.csv', index=False)
# spot-level summary: per dataset x method, median over spots (spots x folds: each fold = a different held-out gene set)
SP = pd.concat(srows, ignore_index=True)
SP.to_csv(OUT + 'table_spot.csv.gz', index=False)
sw = SP.pivot_table(index=['dataset', 'fold', 'section', 'spot'], columns='method', values=['pearson', 'spearman', 'cosine', 'mse'])
ss = []
for ds, d in SP.groupby('dataset'):
    for m, e in d.groupby('method'):
        r = dict(dataset=ds, method=m, n_spot_folds=len(e))
        for k in ['pearson', 'spearman', 'cosine', 'mse']:
            r[k + '_median'] = e[k].median()
            if m != 'spadecoder':
                w_ = sw.loc[ds, k]
                dd = (w_['spadecoder'] - w_[m]).dropna()
                r[f'{k}_frac_spadecoder_better'] = float((dd < 0).mean() if k == 'mse' else (dd > 0).mean())
        ss.append(r)
SS = pd.DataFrame(ss); SS.to_csv(OUT + 'summary_spot.csv', index=False)
print(SS.to_string())
print(S.T.to_string())

dsets = list(G.dataset.unique())
fig, ax = plt.subplots(len(BASES), len(dsets), figsize=(5 * len(dsets), 4.75 * len(BASES)), squeeze=False, constrained_layout=True)
for j, ds in enumerate(dsets):
    g = G[G.dataset == ds]
    for i, base in enumerate(BASES):
        a = ax[i, j]
        x_, y_ = g['pearson_' + base], g.pearson_spadecoder
        a.scatter(x_, y_, s=12, alpha=.7, color='#176f82', edgecolor='none')
        lo = np.nanmin([x_.min(), y_.min(), 0]); a.plot([lo, 1], [lo, 1], color='.5', lw=1)
        dd = (y_ - x_).dropna()
        a.text(.03, .97, f'{len(dd)} genes\nmedian diff {dd.median():+.3f}\nabove diagonal {100 * (dd > 0).mean():.0f}%',
               transform=a.transAxes, va='top', fontsize=9)
        a.set_xlabel(LAB[base] + ' (Pearson)')
        a.set_ylabel('SpaDecoder (Pearson)')
        a.set_title(NAME[ds])
fig.suptitle('Held-out genes (5-fold over genes): within-section Pearson across spots, mean over sections, one point per gene')
fig.savefig(OUT + 'heldout_scatter.pdf', dpi=1200, bbox_inches='tight'); fig.savefig(OUT + 'heldout_scatter.png', dpi=300, bbox_inches='tight')
plt.close(fig)

fig, ax = plt.subplots(1, len(dsets), figsize=(5 * len(dsets), 4.3), squeeze=False, constrained_layout=True)
for j, ds in enumerate(dsets):
    g = G[G.dataset == ds]; a = ax[0, j]
    for m, c in [('typemean', '.6'), ('tangramsc', '#d08c2f'), ('spadecoder', '#176f82')]:
        a.scatter(g.detection, g['pearson_' + m], s=10, alpha=.7, color=c, label=m, edgecolor='none')
    a.set_xlabel('Detection fraction (spots with measured > 0)'); a.set_ylabel('Pearson'); a.set_title(NAME[ds]); a.legend(fontsize=8)
fig.savefig(OUT + 'heldout_vs_detection.pdf', dpi=1200, bbox_inches='tight'); fig.savefig(OUT + 'heldout_vs_detection.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# maps: genes nearest the 25th / 50th / 75th percentile of SpaDecoder Pearson, middle section; log1p colour, shared scale per row
for ds in dsets:
    folds = {int(os.path.basename(f)[4]): pickle.load(open(f, 'rb')) for f in sorted(glob.glob(OUT + ds + '/fold[0-9].pickle'))}
    coords = next((st['coords'] for st in folds.values() if 'coords' in st), None)
    if coords is None:
        print('no coordinates saved yet for', ds, '- maps skipped'); continue
    secs = folds[min(folds)]['sections']; s = secs[len(secs) // 2]
    t = T[(T.dataset == ds) & (T.section == s)].dropna(subset=['pearson_spadecoder']).reset_index(drop=True)
    picks = [t.loc[(t.pearson_spadecoder - t.pearson_spadecoder.quantile(q)).abs().idxmin()] for q in (.25, .5, .75)]
    xy = coords[s]; ps = 6 if ds == 'thymus' else (25 if ds == 'd3' else 3)
    fig, ax = plt.subplots(3, 3, figsize=(12, 11.5), constrained_layout=True)
    for i, (q, r) in enumerate(zip(('25th', '50th', '75th'), picks)):
        st = folds[int(r.fold)]
        vals = [np.log1p(st['measured'][s][r.gene].to_numpy()), np.log1p(st['pred']['spadecoder'][s][r.gene].to_numpy()),
                np.log1p(st['pred']['typemean'][s][r.gene].to_numpy())]
        vmax = max(np.quantile(v, .99) for v in vals)
        for k, (lab, v) in enumerate(zip(['measured', f'SpaDecoder (r = {r.pearson_spadecoder:.2f})',
                                          f'cell-type mean (r = {r.pearson_typemean:.2f})'], vals)):
            a = ax[i, k]
            sc_ = a.scatter(xy.x, xy.y, c=v, s=ps, cmap='viridis', vmin=0, vmax=vmax, edgecolor='none')
            a.set_aspect('equal'); a.axis('off'); a.set_title(f'{r.gene} ({q} percentile) - {lab}', fontsize=9)
        fig.colorbar(sc_, ax=ax[i, :], shrink=.8, label='log1p(expression)')
    fig.suptitle(f'{NAME[ds]}, section {s}: held-out genes at the 25th / 50th / 75th percentile of SpaDecoder Pearson')
    fig.savefig(OUT + f'maps_{ds}.pdf', dpi=1200, bbox_inches='tight'); fig.savefig(OUT + f'maps_{ds}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
print('tables + figures written to', OUT)
