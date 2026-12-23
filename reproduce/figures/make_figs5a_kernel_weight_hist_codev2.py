#!/usr/bin/env python
"""Supp Fig 5a kernel weight histograms, exactly as figures_s5a.ipynb (cells 5-6, 10-11, 14-16):
all nonzero weights (the spot's own weight included) of the within-slice kernels 'i_i' of every real x simulated slice,
sns.histplot(bins=50, kde=True), median line, titles '<dataset> Within Slice' / 'Haviv2025 Neighboring Slice'
(kernels '(i-1)_i' and '(i+1)_i'), x 'Kernel Weights', Nswap 2, variabletranscr, moscot, multislice.
Kernels: the kernel caches the code_v2 runs used (datasets/<ds>/results/simulations/pickles/kernel_wt_..._nbdswaps_2_...;
Haviv: _sample_0_ file). The notebook read ../fig2_supp5_fixed_vs_variable_neigh/<ds>/kernel/ (an earlier computation
of the same kernel: Haviv identical; Moffitt/Choi differ in 1-2 of ~121 spots per slice, permutation-test boundary).
Outputs in supp_5a_figures/ (as the notebook) with suffix _codev2, .pdf (dpi 1200) and .png (dpi 400).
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
import numpy as np, scanpy as sc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "supp_5a_figures/"
os.makedirs(figdir, exist_ok=True)
plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)


def load_kernels(dataset_full, suffix, cache=''):
    p = (DATA_ROOT + '' + dataset_full + '/results/simulations/pickles/kernel_wt_sptsz_50_nneigh_10_nbdswaps_2_parbw_0.01'
         + suffix + '_moscot_multislice_variabletranscr_gtalign_False' + cache + '_sim.pickle')
    k = pickle.load(open(p, 'rb'))
    return {'0': k} if cache else k


def hist(kernel_all, title, name):           # figures_s5a.ipynb cell 6
    sns.set_theme(style="whitegrid", context="talk")
    plt.figure(figsize=(8, 5))
    sns.histplot(kernel_all, bins=50, color="#4C72B0", edgecolor="white", alpha=0.85, kde=True, linewidth=1.2)
    plt.axvline(np.median(kernel_all), color="#E15759", linestyle="--", linewidth=2, label=f"Median = {np.median(kernel_all):.1f}")
    plt.title(title, fontsize=30, weight='bold', pad=15)
    plt.xlabel("Kernel Weights", fontsize=30)
    plt.ylabel("Frequency", fontsize=30)
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    plt.tight_layout()
    plt.savefig(figdir + name + "_codev2.pdf", dpi=1200, bbox_inches="tight", transparent=True)
    plt.savefig(figdir + name + "_codev2.png", dpi=400, bbox_inches="tight", transparent=True)
    plt.close()
    v = np.asarray(kernel_all)
    print(name, 'n', len(v), 'median %.3f' % np.median(v), 'n weight>=0.9999:', int((v >= 0.9999).sum()), flush=True)


def within(kernels):
    kernel_all = []
    for entry in kernels.keys():
        for entry2 in range(11):
            kernel_tmp = np.asarray(kernels[entry][str(entry2) + '_' + str(entry2)]).copy()
            kernel_tmp = kernel_tmp[kernel_tmp > 0]
            kernel_all.extend(kernel_tmp.tolist())
    return kernel_all


kernels = load_kernels('dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k')
hist(within(kernels), "Moffitt2018 Within Slice", "Moffitt2018_neighbors_histogram")

kernels = load_kernels('dataset2_merfish_retina_2022', '_norm1knolog')
hist(within(kernels), "Choi2023 Within Slice", "Choi2023_neighbors_histogram_same_slice")

kernels = load_kernels('dataset9_xenuim', '_norm1knolog', cache='_sample_0')
hist(within(kernels), "Haviv2025 Within Slice", "Haviv2025_neighbors_histogram")
kernel_all = []                               # cell 16
for entry in kernels.keys():
    for entry2 in range(11):
        for entry3 in range(11):
            if entry3 not in [int(entry2) - 1, int(entry2) + 1]:
                continue
            kernel_tmp = np.asarray(kernels[entry][str(entry3) + '_' + str(entry2)]).copy()
            kernel_tmp = kernel_tmp[kernel_tmp > 0]
            kernel_all.extend(kernel_tmp.tolist())
hist(kernel_all, "Haviv2025 Neighboring Slice", "Haviv2025_neighbors_histogram_neighboring_slice")
print("done")
