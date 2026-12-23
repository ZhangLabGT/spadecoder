#!/usr/bin/env python
"""Thymus (Visium 16-19 pcw, four donors): hold out an age and compare expression along the cortico-medullary axis (CMA).
Tests: 16 + 18 pcw -> 17 pcw, 17 + 19 pcw -> 18 pcw. Only the two endpoint ages are used to make the prediction.
Prediction = SpaDecoder's augmented (imputed) slice, made exactly as in SpaDecoder: PM.impute_slices on the endpoint pair with the cached
moscot plan of that pair (results/paired_stability/align_kernels_nonadjacent.pickle: align_pairs.py, same preprocessing as the SpaDecoder
runs: spatial_norm.pickle, coordinates rescaled to [0, 1]), num_mid = 1 -> t = 1/2 (the midpoint age), noise N(0, 0.1) as SpaDecoder.
As in SpaDecoder, the imputed slice lives on the TARGET endpoint's spots: each run uses one endpoint as the frame (target) and the other as
source; both frames are run and the final per-gene results pooled (mean over the two frames).
Anatomy of predicted spots = the CMA bin (manual_bin_cma_v2) of the frame endpoint's spot (assigned without the held-out age).
Profiles: per gene, mean normalised expression (per 1000) of the spots in each CMA bin ('unassigned' dropped; bins with < 20 spots in the
prediction frame or the held-out section dropped). Coarse bins: cortex (Sub-Capsular, Cortical level 1-3, Cortical CMJ) and medulla
(Medullar CMJ, Medullar level 1-3); Capsular kept as its own bin.
Scores per gene (genes expressed: mean > 0 in the held-out section): MAE across bins and Pearson correlation across bins between the
predicted and observed profiles; baseline = average of the two endpoint-age profiles (each endpoint binned by its own CMA bins).
Comparison: share of genes where the prediction beats the baseline, Wilcoxon signed-rank test on the paired per-gene scores.
Output: dataset11_thymus_curated_TECsubsets/results/heldout_age/{per_gene,summary,profiles}.csv + gradient plots"""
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
import pickle, numpy as np, pandas as pd, sys, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from scipy.sparse import issparse
ROOT = DATA_ROOT; sys.path.insert(0, ROOT)
import spadecoder.code.processing_for_model as PM
D = ROOT + 'dataset11_thymus_curated_TECsubsets/'; OUT = D + 'results/heldout_age/'
spa = pickle.load(open(D + 'data/spatial_norm.pickle', 'rb')); raw = pickle.load(open(D + 'data/spatial_raw.pickle', 'rb'))
SL = {}
for s, ad in spa.items():
    xy = ad.obsm['spatial']
    if xy.max() > 1.0 or xy.min() < 0.0: ad.obsm['spatial'] = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    if issparse(ad.X): ad.X = ad.X.toarray()
    SL[s] = ad
sym = raw['16thpcw'].var['feature_name'].reindex(SL['16thpcw'].var_names).astype(str).to_numpy()
P = pickle.load(open(D + 'results/paired_stability/align_kernels_nonadjacent.pickle', 'rb'))['Palign_orig']
FINE = ['Capsular', 'Sub-Capsular', 'Cortical level 1', 'Cortical level 2', 'Cortical level 3', 'Cortical CMJ', 'Medullar CMJ', 'Medullar level 1', 'Medullar level 2', 'Medullar level 3']
COARSE = {'Capsular': 'Capsular', 'Sub-Capsular': 'Cortex', 'Cortical level 1': 'Cortex', 'Cortical level 2': 'Cortex', 'Cortical level 3': 'Cortex', 'Cortical CMJ': 'Cortex',
          'Medullar CMJ': 'Medulla', 'Medullar level 1': 'Medulla', 'Medullar level 2': 'Medulla', 'Medullar level 3': 'Medulla'}
def profile(X, bins, order, minn=20):
    b = pd.Series(bins); out = {}
    for k in order:
        m = (b == k).to_numpy()
        out[k] = X[m].mean(0) if m.sum() >= minn else np.full(X.shape[1], np.nan)
    return pd.DataFrame(out, index=SL['16thpcw'].var_names)
TESTS = [('16thpcw', '17thpcw', '18thpcw'), ('17thpcw', '18thpcw', '19thpcw')]
rows, profs = [], {}
for e1, h, e2 in TESTS:
    for frame, src in ((e1, e2), (e2, e1)):
        torch.manual_seed(0)
        ex = PM.impute_slices({(src, frame): P[(src, frame)], (frame, src): P[(frame, src)]}, [SL[e1], SL[e2]], [e1, e2], num_mid=1, chunk_size=500)
        Xp = np.asarray(ex[(src, frame, '0')], float)
        for scheme, order, mp in (('fine', FINE, lambda x: x), ('coarse', ['Capsular', 'Cortex', 'Medulla'], lambda x: COARSE.get(x, 'unassigned'))):
            bf = [mp(x) for x in SL[frame].obs.manual_bin_cma_v2.astype(str)]
            pp = profile(Xp, bf, order)
            po = profile(SL[h].X, [mp(x) for x in SL[h].obs.manual_bin_cma_v2.astype(str)], order)
            p1 = profile(SL[e1].X, [mp(x) for x in SL[e1].obs.manual_bin_cma_v2.astype(str)], order)
            p2 = profile(SL[e2].X, [mp(x) for x in SL[e2].obs.manual_bin_cma_v2.astype(str)], order)
            pb = (p1 + p2) / 2
            ok = [k for k in order if pp[k].notna().all() and po[k].notna().all() and pb[k].notna().all()]
            expressed = SL[h].X.mean(0) > 0
            profs[(h, frame, scheme)] = dict(pred=pp[ok], obs=po[ok], base=pb[ok])
            for gi in np.where(expressed)[0]:
                a, o, bb = pp[ok].iloc[gi].to_numpy(), po[ok].iloc[gi].to_numpy(), pb[ok].iloc[gi].to_numpy()
                cp = np.corrcoef(a, o)[0, 1] if len(ok) > 2 and a.std() > 0 and o.std() > 0 else np.nan
                cb = np.corrcoef(bb, o)[0, 1] if len(ok) > 2 and bb.std() > 0 and o.std() > 0 else np.nan
                rows.append(dict(heldout=h, frame=frame, scheme=scheme, n_bins=len(ok), gene=SL[h].var_names[gi], symbol=sym[gi],
                                 mae_pred=np.abs(a - o).mean(), mae_base=np.abs(bb - o).mean(), corr_pred=cp, corr_base=cb))
        print(h, 'frame', frame, 'done', flush=True)
G = pd.DataFrame(rows); G.to_csv(OUT + 'per_gene.csv', index=False)
pooled = G.groupby(['heldout', 'scheme', 'gene', 'symbol'], as_index=False)[['mae_pred', 'mae_base', 'corr_pred', 'corr_base']].mean().assign(frame='pooled')
def summ(df):
    out = []
    for key, g in df.groupby(['heldout', 'frame', 'scheme']):
        d = dict(zip(['heldout', 'frame', 'scheme'], key)); d['n_genes'] = len(g)
        for m, better in (('mae', lambda p, b: p < b), ('corr', lambda p, b: p > b)):
            x = g[[m + '_pred', m + '_base']].dropna()
            d[m + '_pred'] = x[m + '_pred'].mean() if m == 'mae' else x[m + '_pred'].median(); d[m + '_base'] = x[m + '_base'].mean() if m == 'mae' else x[m + '_base'].median()
            d[m + '_pct_genes_pred_better'] = 100 * better(x[m + '_pred'], x[m + '_base']).mean()
            d[m + '_wilcoxon_p'] = wilcoxon(x[m + '_pred'], x[m + '_base']).pvalue if len(x) > 10 else np.nan
        out.append(d)
    return pd.DataFrame(out)
S = pd.concat([summ(G), summ(pooled.assign(frame='pooled'))]); S.to_csv(OUT + 'summary.csv', index=False)
pd.set_option('display.width', 250); print(S.round(4).to_string(index=False))
# gradient plots for marker genes (fine bins, pooled frames = mean of the two frames' profiles)
MK = ['PSMB11', 'PRSS16', 'CCL25', 'CD1A', 'PTCRA', 'RAG1', 'CCL19', 'CCL21', 'KRT15', 'CLDN4']
for h in ('17thpcw', '18thpcw'):
    fr = [f for (hh, f, sch) in profs if hh == h and sch == 'fine']
    fig, ax = plt.subplots(2, 5, figsize=(20, 7.5)); ax = ax.ravel()
    for i, g in enumerate(MK):
        gid = SL[h].var_names[list(sym).index(g)]
        ok = sorted(set.intersection(*[set(profs[(h, f, 'fine')]['obs'].columns) for f in fr]), key=FINE.index)
        o = profs[(h, fr[0], 'fine')]['obs'].loc[gid, ok]; b = profs[(h, fr[0], 'fine')]['base'].loc[gid, ok]
        p = np.mean([profs[(h, f, 'fine')]['pred'].loc[gid, ok].to_numpy() for f in fr], 0)
        x = np.arange(len(ok))
        ax[i].plot(x, o, '-o', color='#222222', lw=2, ms=6, label=f'measured {h}')
        ax[i].plot(x, p, '-o', color='#2a78d6', lw=2, ms=6, label='SpaDecoder augmented slice')
        ax[i].plot(x, b, '--s', color='#9a9993', lw=2, ms=5, label='endpoint average')
        ax[i].set_title(g); ax[i].set_xticks(x); ax[i].set_xticklabels(ok, rotation=60, ha='right', fontsize=8); ax[i].set_ylabel('mean expression per 1000')
        for s_ in ('top', 'right'): ax[i].spines[s_].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9)
    e1, e2 = {'17thpcw': ('16', '18'), '18thpcw': ('17', '19')}[h]
    fig.suptitle(f'Thymus: {h} held out, predicted from {e1} and {e2} pcw. Expression along the cortico-medullary axis (capsule -> medulla); prediction pooled over both endpoint frames', fontsize=12)
    fig.tight_layout()
    for e in ('png', 'pdf'): fig.savefig(OUT + f'cma_gradients_heldout_{h}.{e}', dpi=150)
print('saved')
