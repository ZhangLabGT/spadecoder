#!/usr/bin/env python
"""Figure 3e stacked violin plot of the SpaDecoder cell-type proportions per slice (Moffitt 2018, 12 real slices,
sim 0) with the NEW SpaDecoder (code_v2: lambda 0, 500 iterations, single-cell start = log(cluster props);
multislice, K=20, variabletranscr, moscot, sc output).
Identical to figures_3e.ipynb cells 0-8 (figure parameters, concatenation of the 12 slices with obs['sample'],
sc.pl.stacked_violin(..., cmap='Oranges', colorbar_title='Median CellType\\nProportion', groupby='sample',
swap_axes=True)) except for the SpaDecoder input:
  datasets/dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/
  deconv_multislice_..._parlambda_0.0_..._num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle   (as 3b/3c/3f codev2)
Output (the original stacked_violin__ctype_proportion.pdf is not overwritten):
  ../fig3_main_realslices/stacked_violin__ctype_proportion_codev2.pdf / .png"""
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
import anndata, scanpy as sc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
sc.settings.figdir = FIGS_ROOT + "fig3_main_realslices/"
NEW = (DATA_ROOT + "dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/"
       "deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01"
       "_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10"
       "_realalign_moscot_sc.pickle")
dec = pickle.load(open(NEW, "rb"))
slices = sorted(int(s) for s in dec.keys())                       # cell 5
adata_concat = anndata.AnnData(dec['0'][0].T)                     # cell 6
adata_concat.obs['sample'] = '0'
for realslice in slices[1:]:
    tmp_adata = anndata.AnnData(dec[str(realslice)][0].T)
    tmp_adata.obs['sample'] = str(realslice)
    adata_concat = adata_concat.concatenate(tmp_adata)
print(adata_concat, "\nsamples:", adata_concat.obs['sample'].unique().tolist())
for ext in ["pdf", "png"]:                                        # cell 8
    sc.pl.stacked_violin(adata_concat, adata_concat.var.index, cmap='Oranges',
                         colorbar_title='Median CellType\nProportion', groupby="sample", swap_axes=True,
                         save='_ctype_proportion_codev2.' + ext, show=False)
