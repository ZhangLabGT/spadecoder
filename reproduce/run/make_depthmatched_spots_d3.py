#!/usr/bin/env python
"""Dataset 3 (Moffitt 2018 MERFISH, 12 real slices, simulated spots sptsz 50 Nswap 2) downsampled to Visium depth,
as dataset12_xenium/code/make_depthmatched_spots.py does for dataset 4.

Target depth: no genes are shared with the Janesick 2023 Visium section (human breast vs mouse hypothalamus), so the
Visium depth PER GENE is matched: each spot's target total = the Visium total on the 307 Visium/Xenium-shared genes at the
same quantile (ranked within each slice), x 135/307 (this panel's gene count / the Visium-matched gene count).
Sampling: the MERFISH spot values are not integers (normalisation-corrected source data), so binomial thinning is replaced
by its continuous equivalent, Poisson(p * x) per entry, p = target / spot total (seed 0).
Then the original normalisation (new_pipeline_process_st_spots_and_scrna.ipynb): genes of
../data/scrna_ref_normnolog_nov2024_1k.h5ad, sc.pp.normalize_total(target_sum=1000), no log.
Entry 0 of linear_0 only (the 12 real slices, as the dataset 3 real-slice pipeline uses).
Outputs (nothing existing overwritten):
  ../results/simulations/pickles_depthmatched/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2{,_normnolog_nov2024_1k}.pickle
  ../results/visium_vs_sim/{summary_d3.csv, d3_depthmatched_vs_original_vs_visium.{png,pdf}}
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
import os, pickle, numpy as np, pandas as pd, scanpy as sc, anndata, scipy.sparse as sp, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
D12 = FIGS_ROOT + "../dataset12_xenium/"
IN = FIGS_ROOT + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2.pickle"
OUTD = FIGS_ROOT + "results/simulations/pickles_depthmatched/"; FIG = FIGS_ROOT + "results/visium_vs_sim/"
STEM = "multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2"
os.makedirs(OUTD, exist_ok=True); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(0)

vis = sc.read_visium(D12 + "data/visium/", count_file="filtered_feature_bc_matrix.h5"); vis.var_names_make_unique()
vis = vis[vis.obs['in_tissue'] == 1]
xen = pickle.load(open(D12 + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2.pickle", "rb"))['linear_0'][0][0]
vshared = [g for g in xen.var_names if g in set(vis.var_names)]
V = np.asarray(vis[:, vshared].X.toarray()); vt = np.sort(V.sum(1))

L = pickle.load(open(IN, "rb"))['linear_0'][0]
ng = L[list(L)[0]].n_vars; scale = ng / len(vshared)
print(f"dataset 3: {len(L)} slices, {ng} genes; Visium per-gene depth scale {ng}/{len(vshared)} = {scale:.3f}, "
      f"target median {np.median(vt) * scale:.0f} counts/spot")
dense = lambda X: np.asarray(X.toarray() if sp.issparse(X) else X, dtype=float)
raw, stats = {}, []
for s, ad in L.items():
    X = dense(ad.X); t = X.sum(1)
    q = (pd.Series(t).rank(method='first').values - 0.5) / len(t)
    p = np.clip(np.quantile(vt, q) * scale / np.maximum(t, 1e-9), 0, 1)
    Y = rng.poisson(X * p[:, None]).astype(np.float32)
    a = ad.copy(); a.X = Y; raw[s] = a
    stats.append(dict(slice=s, spots=X.shape[0], kept_frac_median=np.median(Y.sum(1) / t), total_before=np.median(t),
                      total_after=np.median(Y.sum(1)), zeros_before=(X == 0).mean(), zeros_after=(Y == 0).mean(),
                      empty_spots=int((Y.sum(1) == 0).sum())))
st = pd.DataFrame(stats).set_index('slice'); print(st.round(3).to_string())
pickle.dump({'linear_0': {0: raw}}, open(OUTD + STEM + ".pickle", "wb"), protocol=pickle.HIGHEST_PROTOCOL)

ref = sc.read(FIGS_ROOT + "data/scrna_ref_normnolog_nov2024_1k.h5ad")
norm = {}
for s, ad in raw.items():
    genes = sorted(set(ref.var.index) & set(ad.var.index))
    a = anndata.AnnData(X=ad.to_df()[genes], obs=ad.obs, uns=ad.uns, obsm=ad.obsm)
    sc.pp.normalize_total(a, target_sum=1000); norm[s] = a
print(f"normnolog_nov2024_1k: {len(genes)} genes")
pickle.dump({'linear_0': {0: norm}}, open(OUTD + STEM + "_normnolog_nov2024_1k.pickle", "wb"), protocol=pickle.HIGHEST_PROTOCOL)

# ---- summary + figure (gene-agnostic panels; Visium on its 307 Xenium-shared genes) ----
O = np.vstack([dense(L[s].X) for s in L]); Dm = np.vstack([dense(raw[s].X) for s in raw])
M = {'Visium (307 genes)': V, 'Dataset 3 original': O, 'Dataset 3 depth-matched': Dm}
COL = {'Visium (307 genes)': '#257de0', 'Dataset 3 original': '#f47230', 'Dataset 3 depth-matched': '#00b894'}


def gstats(X):
    mu = X.mean(0); var = X.var(0, ddof=1); z = (X == 0).mean(0)
    return pd.DataFrame({'mean': mu, 'zero_frac': z, 'excess_zero': z - np.exp(-mu),
                         'phi': np.where(mu > 0, (var - mu) / np.maximum(mu, 1e-12) ** 2, np.nan)})


G = {k: gstats(X) for k, X in M.items()}
summ = pd.DataFrame({k: {'spots': X.shape[0], 'genes': X.shape[1], 'median_counts_per_spot': np.median(X.sum(1)),
                         'median_counts_per_gene_per_spot': np.median(X.sum(1)) / X.shape[1],
                         'zero_frac': (X == 0).mean(), 'median_spot_zero_frac': np.median((X == 0).mean(1)),
                         'median_gene_excess_zero': np.median(G[k]['excess_zero']), 'median_gene_phi': np.nanmedian(G[k]['phi'])}
                     for k, X in M.items()})
summ.to_csv(FIG + "summary_d3.csv"); st.to_csv(FIG + "per_slice_d3.csv")
print(summ.round(3).to_string())

plt.rcParams.update({'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.edgecolor': '#999999', 'font.size': 10})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
pg = {k: X.sum(1) / X.shape[1] for k, X in M.items()}
b = np.linspace(np.log10(min(v.min() for v in pg.values()) + 1e-2), np.log10(max(v.max() for v in pg.values())), 50)
for k in M:
    ax[0, 0].hist(np.log10(pg[k] + 1e-2), bins=b, density=True, histtype='step', lw=2, color=COL[k], label=k)
ax[0, 0].set(xlabel='log10 counts per gene per spot', ylabel='density', title='a  Depth per spot (per gene)')
for k, X in M.items():
    ax[0, 1].hist((X == 0).mean(1), bins=np.linspace(0, 1, 41), density=True, histtype='step', lw=2, color=COL[k], label=k)
ax[0, 1].set(xlabel='fraction of genes with zero counts in the spot', ylabel='density', title='b  Dropout per spot')
xx = np.logspace(-3, 3.5, 200)
for k in M:
    ax[0, 2].scatter(G[k]['mean'] + 1e-3, G[k]['zero_frac'], s=10, color=COL[k], alpha=0.6, edgecolor='none', label=k)
ax[0, 2].plot(xx, np.exp(-xx), color='#666666', lw=1.5, ls=':', label='Poisson, exp(-mean)')
ax[0, 2].set(xscale='log', xlabel='mean counts per spot', ylabel='fraction of spots with zero counts', title='c  Dropout per gene', ylim=(-0.03, 1.03))
for k in M:
    ax[1, 0].hist(G[k]['excess_zero'], bins=np.linspace(-0.2, 1, 49), density=True, histtype='step', lw=2, color=COL[k], label=k)
ax[1, 0].axvline(0, color='#666666', lw=1, ls=':')
ax[1, 0].set(xlabel='observed - Poisson-expected zero fraction (per gene)', ylabel='density', title='d  Excess zeros per gene')
for k in M:
    g = G[k][G[k]['mean'] > 0]
    ax[1, 1].scatter(g['mean'], g['phi'].clip(lower=1e-3), s=10, color=COL[k], alpha=0.6, edgecolor='none', label=k)
ax[1, 1].set(xscale='log', yscale='log', xlabel='mean counts per spot', ylabel='overdispersion φ = (var - mean) / mean²', title='e  Overdispersion per gene')
a = ax[1, 2]; a.axis('off')
tbl = summ.loc[['median_counts_per_spot', 'median_counts_per_gene_per_spot', 'zero_frac', 'median_gene_excess_zero', 'median_gene_phi']]
a.table(cellText=tbl.map(lambda v: f'{v:.3g}').values, rowLabels=['counts/spot', 'counts/gene/spot', 'zero fraction', 'excess zeros', 'φ'],
        colLabels=['Visium', 'D3 original', 'D3 depth-matched'], loc='center', cellLoc='center').scale(1, 1.6)
a.set_title('f  Medians')
for x in ax.flat[:5]:
    x.legend(fontsize=8, frameon=False)
fig.suptitle('Dataset 3 (Moffitt MERFISH, 12 slices, ~48 cells/spot) downsampled to Visium depth per gene (Poisson thinning) vs Janesick Visium', fontsize=11)
fig.tight_layout(); fig.savefig(FIG + "d3_depthmatched_vs_original_vs_visium.png", dpi=200); fig.savefig(FIG + "d3_depthmatched_vs_original_vs_visium.pdf")
print("saved", OUTD, FIG)
