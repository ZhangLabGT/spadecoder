#!/usr/bin/env python
"""Figure 3g spatial gene-expression maps, slice 11 (Moffitt 2018 real slices, sim 0), with the NEW SpaDecoder
(code_v2: lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, K=20, variabletranscr, moscot, sc).

Same computation and plotting as figures_3g.ipynb:
  cells 16 / 35-36 / 72: cell-to-spot weights = sum_t res1[cell, t, spot] * proportion[t, spot];
                          expression = scRNA counts / normalisation factor * 1000 (cells 17-22) @ weights; log1p
  cell 80 (actual):      measured expression of the slice, log1p, cmap cividis_r, title 'Slice 11 <gene>'
  cells 77-78 (SpaDecoder expression): cmap magma_r, frameon False, title 'Slice 11 <gene>'
Genes: in the MERFISH panel (Slc17a6, Ttyh2, Gad1) -> actual + denoised (SpaDecoder reconstruction of the measured
gene); not in the panel (Nrn1, Aspa, Dlx1) -> predicted (imputed from the scRNA reference).
SpaDecoder inputs: datasets/dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/
  {deconv_..._sc, res1_..._sc_bulkctypes}.pickle   (parlambda_0.0, num_augment_20, nspatialneigh_10)
Outputs (one png + one pdf per plot; nothing existing is overwritten), in ../fig3g_expr/:
  spatial_Slice11_<gene>_actual_gene_expr_codev2      (Slc17a6, Ttyh2, Gad1)
  spatial_Slice11_<gene>_denoised_gene_expr_codev2    (Slc17a6, Ttyh2, Gad1)
  spatial_Slice11_<gene>_predicted_gene_expr_codev2   (Nrn1, Aspa, Dlx1)"""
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
import numpy as np, pandas as pd, torch, anndata, scanpy as sc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig3g_expr/"
sc.settings.figdir = figdir
plt.rcParams['figure.figsize'] = (8, 8)                            # cell 70
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams["font.family"] = "Arial"
plt.rcParams['pdf.fonttype'] = 42
DS = DATA_ROOT + "dataset1_merfish_moffitt2018/"
O = DS + "results/simulations/v2_numaugment_test/out/"
P = ("multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr"
     "_gtalign_False_augment_True_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_")
SLICE = '11'
MEASURED = ['Slc17a6', 'Ttyh2', 'Gad1']
UNMEASURED = ['Nrn1', 'Aspa', 'Dlx1']

adata_spa = pickle.load(open(DS + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k.pickle", "rb"))
deconv = pickle.load(open(O + "deconv_" + P + "sc.pickle", "rb"))
cellwts = pickle.load(open(O + "res1_" + P + "sc_bulkctypes.pickle", "rb"))
adata_scrna = sc.read(DS + "data/scrna_ref_normnolog_nov2024_1k.h5ad")
scrna_normfac = pd.read_csv(DS + "data/normalization_factors_for_scrna_use_in_spatial_gene_expr_pred.csv", index_col=0)
assert list(scrna_normfac.index) == list(adata_scrna.obs.index)    # cell 18
genes_needed = MEASURED + UNMEASURED
hdr = pd.read_csv(DS + "data/scrna_raw_counts.csv", index_col=0, nrows=0).columns
assert all(g in hdr for g in genes_needed)
# cells 19-22 (only the plotted genes are read: the expression of a gene depends only on its own column)
scrna_counts = pd.read_csv(DS + "data/scrna_raw_counts.csv", index_col=0, usecols=[0] + [hdr.get_loc(g) + 1 for g in genes_needed])
scrna_counts = scrna_counts.loc[adata_scrna.obs.index, genes_needed]
scrna_norm_counts_df = pd.DataFrame((np.array(scrna_counts) / np.array(scrna_normfac)) * 1000,
                                    index=scrna_counts.index, columns=scrna_counts.columns)

# cell 16: cell-to-spot weights; cells 35-36: expression; cell 72: AnnData + log1p
ctype_order = list(deconv[SLICE][0].index)
w = (torch.from_numpy(cellwts[SLICE][0]) * torch.from_numpy(np.array(deconv[SLICE][0].loc[ctype_order, ])).unsqueeze(0)).sum(dim=1)
pred = torch.from_numpy(np.array(scrna_norm_counts_df.T)).float() @ w.float()
spa = adata_spa['linear_0'][0][SLICE]
pred = pd.DataFrame(pred.T.numpy(), columns=scrna_norm_counts_df.columns, index=spa.obs.index)
adata_spa_new = anndata.AnnData(X=pred, obs=spa.obs, obsm=spa.obsm)
sc.pp.log1p(adata_spa_new)
adata_tmp = spa.copy()                                              # cell 80: original has a log
sc.pp.log1p(adata_tmp)

for g in MEASURED:
    for ext in ["pdf", "png"]:
        sc.pl.embedding(adata_tmp, 'spatial', color=g, color_map='cividis_r', title='Slice 11 ' + g, frameon=False,
                        save='_Slice11_' + g + '_actual_gene_expr_codev2.' + ext, show=False)
        sc.pl.embedding(adata_spa_new, 'spatial', color=g, color_map='magma_r', frameon=False, title='Slice 11 ' + g,
                        save='_Slice11_' + g + '_denoised_gene_expr_codev2.' + ext, show=False)
for g in UNMEASURED:
    for ext in ["pdf", "png"]:
        sc.pl.embedding(adata_spa_new, 'spatial', color=g, color_map='magma_r', frameon=False, title='Slice 11 ' + g,
                        save='_Slice11_' + g + '_predicted_gene_expr_codev2.' + ext, show=False)
print("done")
