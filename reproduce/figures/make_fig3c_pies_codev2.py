#!/usr/bin/env python
"""Figure 3c pie plots (Moffitt 2018, real slices as the z-stack, sim 0) for the NEW SpaDecoder (code_v2: lambda 0,
500 iterations, single-cell start = log(cluster props); multislice, K=20, variabletranscr, moscot, sc output).

Same as figures_3c.ipynb cell 18 (viz_slice_spots_one from cell 6, pie_size 0.04, no legend, title
"SpaDecoder Sample <r> Slice 0") but only for SpaDecoder: ground truth and baselines do not change, their pies already
exist in ../fig3_main_realslices/. SpaDecoder input:
  datasets/dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/
  deconv_multislice_variabletranscr_..._nbdswaps_2_..._parlambda_0.0_..._num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle
Outputs (nothing existing is overwritten):
  ../fig3_main_realslices/viz_slices_deconv_all_output_dataset_Moffitt2018_SpaDecoderSample_<r>Sim_0_codev2.pdf/.png"""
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
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

plt.rcParams["figure.figsize"] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams["pdf.fonttype"] = 42

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig3_main_realslices/"
DS = DATA_ROOT + "dataset1_merfish_moffitt2018/"
suffix = "_normnolog_nov2024_1k"
key = "Cell class (determined from clustering of all cells)"
V2 = (DS + "results/simulations/v2_numaugment_test/out/deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2"
      "_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_8"
      "_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle")

adata_sc = sc.read_h5ad(DS + "data/scrna_ref" + suffix + ".h5ad", backed="r")
celltype_colors = list(adata_sc.uns[key + "_colors"])
celltype_classes = list(adata_sc.obs[key].cat.categories)
gt = pickle.load(open(DS + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2" + suffix + ".pickle", "rb"))["linear_0"]
dec = pickle.load(open(V2, "rb"))


def viz_slice_spots_one(adata, celltype_classes, celltype_colors, pie_size=0.04, title="Tissue Slice", legend=True):
    """figures_3c.ipynb cell 6."""
    assert set(adata.obs.columns) == set(celltype_classes)
    adata.obs = adata.obs[celltype_classes]
    fig, ax = plt.subplots(1, 1, figsize=(20, 16))
    for i in range(adata.obs.shape[0]):
        wedges, _ = ax.pie(adata.obs.iloc[i].values, center=(adata.obsm["spatial"][i, 0], adata.obsm["spatial"][i, 1]),
                           radius=pie_size, colors=celltype_colors, wedgeprops={"linewidth": 0, "edgecolor": "none"})
    mina, maxa = adata.obsm["spatial"].min(axis=0), adata.obsm["spatial"].max(axis=0)
    ax.set_xlim(mina[0], maxa[0])
    ax.set_ylim(mina[1] - 0.06, maxa[1] + 0.06)
    ax.set_title(title, fontsize=50)
    ax.set_aspect("equal")
    if legend:
        fig.subplots_adjust(right=0.85)
        fig.legend(handles=wedges, labels=celltype_classes, title="CellTypes", loc="center left", bbox_to_anchor=(0.9, 0.5),
                   fontsize=10, title_fontsize=20)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig


simidx = 0
for realidx in dec.keys():                                   # '0'..'11'
    a = gt[simidx][realidx].copy()
    p = dec[realidx][simidx].T                                # spots x cell types
    assert list(p.index) == list(a.obs_names), (realidx, "spot order differs from ground truth")
    a.obs = p
    fig = viz_slice_spots_one(a, celltype_classes, celltype_colors, legend=False, pie_size=0.04,
                              title="SpaDecoder Sample " + str(realidx) + " Slice " + str(simidx))
    base = figdir + f"viz_slices_deconv_all_output_dataset_Moffitt2018_SpaDecoderSample_{realidx}Sim_{simidx}_codev2"
    fig.savefig(base + ".pdf", dpi=1200, bbox_inches="tight")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", base + ".pdf", flush=True)
