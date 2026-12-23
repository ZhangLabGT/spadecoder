#!/usr/bin/env python
"""Supp Fig 4 kernel plots (variabletranscr neighbourhood kernel, Nswap 5, moscot, multislice) as in figures_s4.ipynb:
  * frequency: histogram of the number of within-slice neighbours per spot (kernel 'i_i' > 0, diagonal excluded),
    all real x simulated slices, median line; Moffitt2018, Choi2023, Haviv2025
  * kernel weights: within-slice weights of two example spots on simulated slice 5 (Moffitt real slice 3 spots 92/26
    and 93/38, Choi 20.0 spots 14/29, Haviv 0 spots 83/235), cmap bwr, vmin 0, vmax 0.83 (Moffitt) / 0.98
  * Haviv2025 neighbouring slice: weights of slice 4 and slice 6 spots for spot 320 of slice 5 (kernels '4_5', '6_5'),
    and (new, same style as the within-slice histogram) the number of neighbours per spot in the neighbouring slices
    (kernels '(i-1)_i' and '(i+1)_i')
Kernels: ../fig2_supp4_kernel_geary/<dataset>/kernel_wt_..._nbdswaps_5_..._gtalign_False_sim.pickle (the notebook's
files). The kernel does not depend on lambda; these are identical to the kernel caches the code_v2 runs used
(datasets/<ds>/results/simulations/pickles/, Haviv: _sample_0_ file, same values) and code_v2_sparse reproduces them.
  * same + neighbouring slice weight maps of ONE spot of slice 5 (new): its weights on slice 5 (kernel '5_5'),
    slice 4 ('4_5') and slice 6 ('6_5'); Moffitt real 3 spot 92, Choi 20.0 spot 14, Haviv 0 spot 320 (same style)
    -> spatial_<dataset>_spot<id>_weights_slice{5_same,4,6}_codev2
  * kernel weight histograms (new, same style as the neighbour histograms, 50 bins on [0, max weight]): all nonzero weights
    of the within-slice kernels (spot's weight on itself excluded) per dataset, and for Haviv2025 of the
    neighbouring-slice kernels -> <dataset>_kernel_weights_histogram{,_neighboring_slice}_codev2; and the within-slice
    histogram with the spot's own weight included (weight 1 = spot without other neighbours)
    -> <dataset>_kernel_weights_histogram_with_self_codev2
Fix vs notebook: the slice-6 plot coloured the slice-4 object (adata_spa[...][4]); here slice 6 is used.
Outputs in ../fig2_supp4_kernel_geary/ with suffix _codev2 (.pdf and .png; nothing existing is overwritten).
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
import os, pickle
import numpy as np, pandas as pd, scanpy as sc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig2_supp4_kernel_geary/"
SUF = "_codev2"
plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)


def load(dataset, dataset_full, suffix, nswaps_nbd=5):
    pickle_path = DATA_ROOT + '' + dataset_full + '/results/simulations/pickles/'
    adata_spa = pickle.load(open(pickle_path + 'multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_' + str(nswaps_nbd) + suffix + '.pickle', 'rb'))
    kernels = pickle.load(open(figdir + dataset + '/kernel_wt_sptsz_50_nneigh_10_nbdswaps_' + str(nswaps_nbd) + '_parbw_0.01' + suffix
                               + '_moscot_multislice_variabletranscr_gtalign_False_sim.pickle', 'rb'))
    return adata_spa, kernels


def histogram(values, dataset, name):            # figures_s4.ipynb cell 6
    plt.figure(figsize=(8, 5))
    sns.histplot(values, bins=range(0, max(values) + 2), color="#4C72B0", edgecolor="white", alpha=0.85, kde=True, linewidth=1.2)
    plt.axvline(np.median(values), color="#E15759", linestyle="--", linewidth=2, label=f"Median = {np.median(values):.1f}")
    plt.title(f"{dataset}", fontsize=30, weight='bold', pad=15)
    plt.xlabel("Number of Neighbors per Spot", fontsize=30)
    plt.ylabel("Frequency", fontsize=30)
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    plt.tight_layout()
    for ext, dpi in [('pdf', 1200), ('png', 400)]:
        plt.savefig(figdir + name + SUF + '.' + ext, dpi=dpi, bbox_inches="tight", transparent=True)
    plt.close()
    print(name, 'n =', len(values), 'median', np.median(values), 'range', min(values), max(values), flush=True)


def weight_histogram(values, dataset, name):
    values = np.asarray(values)
    plt.figure(figsize=(8, 5))
    sns.histplot(values, bins=np.linspace(0, values.max(), 51), color="#4C72B0", edgecolor="white", alpha=0.85, kde=True, linewidth=1.2)
    plt.axvline(np.median(values), color="#E15759", linestyle="--", linewidth=2, label=f"Median = {np.median(values):.2f}")
    plt.title(f"{dataset}", fontsize=30, weight='bold', pad=15)
    plt.xlabel("Kernel Weight", fontsize=30)
    plt.ylabel("Frequency", fontsize=30)
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    plt.tight_layout()
    for ext, dpi in [('pdf', 1200), ('png', 400)]:
        plt.savefig(figdir + name + SUF + '.' + ext, dpi=dpi, bbox_inches="tight", transparent=True)
    plt.close()
    print(name, 'n =', len(values), 'median %.3f' % np.median(values), 'range %.4f-%.4f' % (values.min(), values.max()), flush=True)


def within_weights(kernels, with_self=False):
    allw = []
    for entry in kernels.keys():
        for entry2 in range(11):
            k = np.array(kernels[entry][str(entry2) + '_' + str(entry2)], dtype=float)
            if not with_self:
                np.fill_diagonal(k, 0.0)
            allw.append(k[k > 0])
    return np.concatenate(allw)


def within_counts(adata_spa, kernels):
    allv = []
    for entry in kernels.keys():
        for entry2 in range(11):
            k = kernels[entry][str(entry2) + '_' + str(entry2)].copy()
            np.fill_diagonal(k, 0.0)
            allv.extend((k > 0).sum(axis=0))
    return allv


def set_weights(ad, K, spots, col, include_self=True):
    """notebook cells 13/16/44/50: obs[col] = weight of each neighbour (column `spot` of kernel K), incl. the spot itself."""
    ad.obs[col] = 0.0
    for spot in spots:
        if include_self:
            ad.obs.loc[spot, col] = K[int(spot), int(spot)]
        tmp = pd.DataFrame(K)[int(spot)]
        tmp = tmp[tmp > 0]
        for entry in tmp.index:
            ad.obs.loc[str(entry), col] = tmp[entry]


def same_and_neighbouring(adata_spa, kernels, real, spot, size, vmax, dataset):
    for s, tag in [(5, '5_same'), (4, '4'), (6, '6')]:
        ad = adata_spa['linear_0'][s][real]
        set_weights(ad, kernels[real][str(s) + '_5'], [spot], 'spaneigh_key', include_self=(s == 5))
        title = 'Nbd Weights Slice 5 (same)' if s == 5 else 'Nbd Weights Slice ' + str(s)
        weights_plot(ad, 'spaneigh_key', size, vmax, title, 'spatial_' + dataset + '_spot' + spot + '_weights_slice' + tag)


def weights_plot(ad, col, size, vmax, title, name, legend_none=True):
    ax = sc.pl.embedding(ad, 'spatial', size=size, show=False, frameon=False)
    kw = dict(legend_loc='none') if legend_none else {}
    sc.pl.embedding(ad[ad.obs[col] > 0.0], 'spatial', size=size, color=col, cmap='bwr', title=title, vmin=0, vmax=vmax,
                    ax=ax, show=False, **kw)
    fig = ax.get_figure()
    for ext in ['pdf', 'png']:
        fig.savefig(figdir + name + SUF + '.' + ext, dpi=400, bbox_inches='tight')
    plt.close(fig)
    print(name, 'max weight', round(float(ad.obs[col].max()), 3), 'n spots', int((ad.obs[col] > 0).sum()), flush=True)


# ---------------------------------------------------------------- Moffitt2018 (cells 6, 13-17)
sns.set_theme(style="whitegrid", context="talk")
adata_spa, kernels = load('Moffitt2018', 'dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k')
histogram(within_counts(adata_spa, kernels), 'Moffitt2018', 'Moffitt2018_neighbors_histogram')
weight_histogram(within_weights(kernels), 'Moffitt2018', 'Moffitt2018_kernel_weights_histogram')
weight_histogram(within_weights(kernels, with_self=True), 'Moffitt2018', 'Moffitt2018_kernel_weights_histogram_with_self')
ad = adata_spa['linear_0'][5]['3']
set_weights(ad, kernels['3']['5_5'], ['92', '26'], 'spaneigh_key')
weights_plot(ad, 'spaneigh_key', 1000, 0.83, 'Nbd Weights', 'spatial_spaneigh_key')
set_weights(ad, kernels['3']['5_5'], ['93', '38'], 'spaneigh_edge')
weights_plot(ad, 'spaneigh_edge', 1000, 0.83, 'Nbd Weights', 'spatial_spaneigh_wts', legend_none=False)
same_and_neighbouring(adata_spa, kernels, '3', '92', 1000, 0.83, 'moffitt2018')

# ---------------------------------------------------------------- Choi2023
sns.set_theme(style="whitegrid", context="talk")
adata_spa, kernels = load('Choi2023', 'dataset2_merfish_retina_2022', '_norm1knolog')
histogram(within_counts(adata_spa, kernels), 'Choi2023', 'Choi2023_neighbors_histogram')
weight_histogram(within_weights(kernels), 'Choi2023', 'Choi2023_kernel_weights_histogram')
weight_histogram(within_weights(kernels, with_self=True), 'Choi2023', 'Choi2023_kernel_weights_histogram_with_self')
ad = adata_spa['linear_0'][5]['20.0']
set_weights(ad, kernels['20.0']['5_5'], ['29', '14'], 'spaneigh_key')
weights_plot(ad, 'spaneigh_key', 500, 0.98, 'Nbd Weights', 'spatial_choi2023_spaneigh_weights')
same_and_neighbouring(adata_spa, kernels, '20.0', '14', 500, 0.98, 'choi2023')

# ---------------------------------------------------------------- Haviv2025 within slice + neighbouring slices
sns.set_theme(style="whitegrid", context="talk")
adata_spa, kernels = load('Haviv2025', 'dataset9_xenuim', '_norm1knolog')
histogram(within_counts(adata_spa, kernels), 'Haviv2025', 'Haviv2025_neighbors_histogram')
weight_histogram(within_weights(kernels), 'Haviv2025', 'Haviv2025_kernel_weights_histogram')
weight_histogram(within_weights(kernels, with_self=True), 'Haviv2025', 'Haviv2025_kernel_weights_histogram_with_self')
ad = adata_spa['linear_0'][5]['0']
set_weights(ad, kernels['0']['5_5'], ['235', '83'], 'spaneigh_key')
weights_plot(ad, 'spaneigh_key', 90, 0.98, 'Nbd Weights', 'spatial_haviv2025_spaneigh_weights')
for s in [4, 6]:
    ad = adata_spa['linear_0'][s]['0']
    set_weights(ad, kernels['0'][str(s) + '_5'], ['320'], 'spaneigh_key', include_self=False)
    weights_plot(ad, 'spaneigh_key', 90, 0.98, 'Nbd Weights Slice ' + str(s), 'spatial_haviv2025_spaneigh_weights_slice' + str(s))
same_and_neighbouring(adata_spa, kernels, '0', '320', 90, 0.98, 'haviv2025')
crossw = []
for entry in kernels.keys():
    for t in range(11):
        for s in (t - 1, t + 1):
            if 0 <= s <= 10:
                k = np.asarray(kernels[entry][str(s) + '_' + str(t)], dtype=float)
                crossw.append(k[k > 0])
weight_histogram(np.concatenate(crossw), 'Haviv2025 (neighboring slice)', 'Haviv2025_kernel_weights_histogram_neighboring_slice')
cross = []
for entry in kernels.keys():
    for t in range(11):
        for s in (t - 1, t + 1):
            if 0 <= s <= 10:
                cross.extend((kernels[entry][str(s) + '_' + str(t)] > 0).sum(axis=0))
histogram(cross, 'Haviv2025 (neighboring slice)', 'Haviv2025_neighbors_histogram_neighboring_slice')
print("done")
