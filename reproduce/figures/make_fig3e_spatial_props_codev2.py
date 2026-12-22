#!/usr/bin/env python
"""Figure 3e spatial maps of SpaDecoder cell-type proportions (Moffitt 2018 real slices, sim 0) with the NEW SpaDecoder
(code_v2: lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, K=20, variabletranscr, moscot, sc).
Same as figures_3e.ipynb cells 10-12 (spots of the Nswap-2 simulation pickle, obs = SpaDecoder proportions,
sc.pl.embedding(basis='spatial', vmin=0, vmax=0.9, frameon=False, legend_loc=None, title='<slice> <cell type>')),
only for slices 0 and 11 and Excitatory / Mature oligodendrocyte / Inhibitory.
Outputs (originals spatial_<s>_<type>_prop.pdf are not overwritten), in ../fig3_main_realslices/:
  spatial_<s>_<type>_prop_codev2.pdf/.png"""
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
import scanpy as sc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig3_main_realslices/"
sc.settings.figdir = figdir
DS = DATA_ROOT + "dataset1_merfish_moffitt2018/"
NEW = (DS + "results/simulations/v2_numaugment_test/out/deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2"
       "_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_8"
       "_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle")
adata_spa = pickle.load(open(DS + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k.pickle", "rb"))
SLICES = [0, 11]
TYPES = ['Excitatory', 'Mature oligodendrocyte', 'Inhibitory']
dec = {"codev2": pickle.load(open(NEW, "rb"))}


def slice_adata(which, s):
    a = adata_spa['linear_0'][0][str(s)].copy()
    p = dec[which][str(s)][0].T
    assert list(p.index) == list(a.obs_names), (which, s, "spot order")
    a.obs = p
    return a


for s in SLICES:                                                  # cell 12, new results
    a = slice_adata("codev2", s)
    for t in TYPES:
        for ext in ["pdf", "png"]:
            sc.pl.embedding(a, basis='spatial', vmin=0, vmax=0.9, color=t, frameon=False, legend_loc=None,
                            title=str(s) + ' ' + t, save='_' + str(s) + '_' + t.replace(' ', '_') + '_prop_codev2.' + ext,
                            show=False)

