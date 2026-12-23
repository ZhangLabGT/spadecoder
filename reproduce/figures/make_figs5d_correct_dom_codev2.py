#!/usr/bin/env python
"""Supp Fig 5d correct dominant cell type maps (Haviv2025, Nswap 2, Sample 0 Sim 7) for SpaDecoder and
SpaDecoder-Fixed-10/20/30 with the NEW SpaDecoder (code_v2: lambda 0, 500 iterations, sc start = log(cluster props)).
Same code as figures_s5d.ipynb: eval_perspot (cell 2), per-spot metrics (cell 5),
  * correct_dom_<method>Sample:0Sim:7      : 0/1 correct dominant cell type, viridis, s 50, figsize 6x6 (cell 7, the
                                             version that wrote the existing correct_dom_<method>Sample:0Sim:7.pdf)
  * ..._diff_from_spadecoder               : SpaDecoder correct_dom minus method correct_dom, -1 blue / 0 lightgray /
                                             +1 red (cells 8-9)
Deconvolution (single-cell fit):
  SpaDecoder               datasets/dataset9_xenuim/results/simulations/slice_warps_v2/deconv_multislice_variabletranscr_..._nbdswaps_2_..._sc_sim.pickle
  SpaDecoder-Fixed-<nn>    datasets/dataset9_xenuim/results/simulations/slice_warps_v2_sparse/deconv_multislice_fixed_nspatialneigh_<nn>_..._sim7_sc.pickle
                           (spadecoder_v2_sims/run_haviv_fixed_sim.py)
Outputs in ../fig2_supp5_fixed_vs_variable_neigh/ with suffix _codev2 (.pdf dpi 1200, .png dpi 400); nothing overwritten.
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
import numpy as np, pandas as pd, scanpy as sc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig2_supp5_fixed_vs_variable_neigh/"
DS = DATA_ROOT + "dataset9_xenuim/results/simulations/"
plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42
SUF = "_codev2"
REAL, SIM = '0', 7
key_name = 'linear_0'
celltype_classes = ['Astrocyte', 'Endothelial', 'Excitatory Neuron', 'Fibroblast', 'Immune', 'Inhibitory Neuron', 'Oligodendrocyte', 'Tumor']


def eval_perspot(gnd_truth, deconv_res):          # figures_s5d.ipynb cell 2
    gnd_truth = gnd_truth.T
    deconv_res.columns = gnd_truth.columns
    assert set(deconv_res.index) == set(gnd_truth.index), "the ground truth and deconv results have different cell types"
    deconv_res = deconv_res.loc[gnd_truth.index, ]
    pearson_cor = gnd_truth.corrwith(deconv_res, axis=0, method='pearson')
    pred_dom_ct = deconv_res.idxmax()
    gt_dom_ct = gnd_truth.idxmax()
    is_correct_dom = (pred_dom_ct == gt_dom_ct).astype(int)
    gnd_truth_norm = np.array(gnd_truth / gnd_truth.sum())
    deconv_res = np.array(deconv_res / deconv_res.sum())
    cell_rmse = np.sqrt(((gnd_truth_norm - deconv_res) ** 2).sum(axis=0))
    per_cell_metrics = pd.DataFrame(index=gnd_truth.columns, columns=['pearson_cor', 'correct_dom', 'cell_rmse'])
    per_cell_metrics['pearson_cor'] = pearson_cor
    per_cell_metrics['correct_dom'] = is_correct_dom
    per_cell_metrics['cell_rmse'] = cell_rmse
    return per_cell_metrics


def save(fig, name):
    fig.savefig(figdir + name + SUF + ".pdf", dpi=1200, bbox_inches='tight', facecolor='white')
    fig.savefig(figdir + name + SUF + ".png", dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("saved", name + SUF, flush=True)


def viz_individual(x, y, plot_df, metric, cmap='viridis'):          # cell 7
    vmin, vmax = plot_df.min().min(), plot_df.max().max()
    for col in plot_df.columns:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(x, y, c=plot_df[col].values, cmap=cmap, s=50, vmin=vmin, vmax=vmax, edgecolor='black', linewidth=0.3)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(col, fontsize=16)
        sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax)); sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label(metric, fontsize=12)
        plt.tight_layout(); fig.patch.set_facecolor('white')
        save(fig, f"{metric}_{col}")


def viz_dom_ct_diff(x, y, plot_df, metric):                         # cell 8
    color_map = {-1: "blue", 0: "lightgray", 1: "red"}
    for col in plot_df.columns:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(x, y, c=plot_df[col].map(color_map), s=50, edgecolor='black', linewidth=0.3)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(col, fontsize=16)
        plt.tight_layout(); fig.patch.set_facecolor('white')
        save(fig, f"{metric}_{col}_diff_from_spadecoder")


adata_spa = pickle.load(open(DS + 'pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog.pickle', 'rb'))
f = glob.glob(DS + 'slice_warps_v2/deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_*_sc_sim.pickle')
assert len(f) == 1, f
all_algos = {'SpaDecoder': pickle.load(open(f[0], 'rb'))}
for nn in [10, 20, 30]:
    f = glob.glob(DS + 'slice_warps_v2_sparse/deconv_multislice_fixed_nspatialneigh_' + str(nn) + '_*_sim7_sc.pickle')
    assert len(f) == 1, f
    all_algos['SpaDecoder-Fixed-' + str(nn)] = pickle.load(open(f[0], 'rb'))

gnd = adata_spa[key_name][SIM][REAL].copy()
for e in set(celltype_classes) - set(gnd.obs.columns):
    gnd.obs[e] = 0.0
gnd.obs = gnd.obs[celltype_classes]
metrics_dict = {}
for algo_name, res in all_algos.items():
    samp = algo_name + 'Sample:' + REAL + 'Sim:' + str(SIM)
    metrics_dict[samp] = eval_perspot(gnd.obs, res[REAL][SIM].copy())
    print(samp, 'correct dominant cell type:', int(metrics_dict[samp]['correct_dom'].sum()), '/', len(metrics_dict[samp]), flush=True)

x, y = gnd.obsm['spatial'][:, 0], gnd.obsm['spatial'][:, 1]
metric = 'correct_dom'
plain = pd.DataFrame({s: m[metric] for s, m in metrics_dict.items()})
viz_individual(x, y, plain, metric)
base = metrics_dict['SpaDecoderSample:' + REAL + 'Sim:' + str(SIM)][metric]
diff = pd.DataFrame({s: base - m[metric] for s, m in metrics_dict.items()})
for s in diff.columns:
    print(s, 'diff from SpaDecoder: +1 (only SpaDecoder correct)', int((diff[s] == 1).sum()), ' -1 (only this correct)', int((diff[s] == -1).sum()))
viz_dom_ct_diff(x, y, diff, metric)
print("done")
