#!/usr/bin/env python
"""Figure 4 spatial cell-type proportion maps (dataset 12 Xenium, 2 real sections, sim 0) for Tumor, TCells, Stromal, Myoepithelial,
with the NEW SpaDecoder (code_v2: lambda 0, 500 iterations, single-cell start = log(cluster props); multislice,
variabletranscr, moscot, K=20, single-cell fit).

Same plot as figures_4_expr_and_location.ipynb cell 21 (setup cells 0-2, 4, 7):
  cmap 'gray_oranges' (#E0E0E0 -> #8C2D04, 256 bins), sc.pl.embedding(basis='spatial', legend_loc=None, frameon=False,
  ncols=6), figsize 8x8, autolayout, dpi_save 400, Arial.
  Colour range as cell 21: vmin / vmax = min / max over ALL cell types of that section (of the new result).
Input: datasets/dataset12_xenium/results/simulations/v2_numaugment_test/out/deconv_..._parlambda_0.0_..._num_augment_20_
       nspatialneigh_10_realalign_moscot_sc.pickle
Outputs (png + pdf per plot, nothing overwritten) in ../fig4a_main_realslices/:
  spatial_slice_<0|1>_<Tumor|TCells|Stromal|Myoepithelial>_celltype_prop_codev2.{png,pdf}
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
import scanpy as sc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams["figure.figsize"] = [8, 8]
plt.rcParams["figure.autolayout"] = True
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams["font.family"] = "Arial"
plt.rcParams['pdf.fonttype'] = 42
sc.settings.figdir = FIGS_ROOT + "fig4a_main_realslices/"

D = DATA_ROOT + "dataset12_xenium/"
adata_spa = pickle.load(open(D + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog.pickle", "rb"))
deconv_ms = pickle.load(open(D + "results/simulations/v2_numaugment_test/out/deconv_multislice_variabletranscr_sptsz_50_nneigh_10"
                             "_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True"
                             "_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle", "rb"))
CTYPES = ['Tumor', 'TCells', 'Stromal', 'Myoepithelial']

colors_list = ['#E0E0E0', '#FDD0A2', '#FDAE6B', '#FD8D3C', '#F16913', '#D94801', '#8C2D04']
cm = colors.LinearSegmentedColormap.from_list('gray_oranges', colors_list, N=256)

for entry in [0, 1]:
    adata_tmp = adata_spa['linear_0'][0][entry].copy()
    obs = deconv_ms[str(entry)][0].T
    assert list(map(str, obs.index)) == list(map(str, adata_tmp.obs.index)), "spot order differs"
    obs.index = adata_tmp.obs.index
    adata_tmp.obs = obs
    vmin, vmax = adata_tmp.obs.min().min(), adata_tmp.obs.max().max()
    print(f"slice {entry}: vmin {vmin:.4f} vmax {vmax:.4f}", flush=True)
    for entry2 in CTYPES:
        for ext in ["pdf", "png"]:
            sc.pl.embedding(adata_tmp, basis='spatial', legend_loc=None, frameon=False, ncols=6, color=entry2,
                            vmin=vmin, vmax=vmax, cmap=cm, show=False,
                            save='_slice_' + str(entry) + '_' + str(entry2) + '_celltype_prop_codev2.' + ext)
            plt.close('all')
print("done")
