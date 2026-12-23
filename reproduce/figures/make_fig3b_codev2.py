#!/usr/bin/env python
"""Figure 3b bar plots (Moffitt 2018, real slices as the z-stack, sim 0 = the real slices) with the NEW SpaDecoder (code_v2:
lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, K=20, variabletranscr, moscot, sc output).

Identical to figures_3.ipynb "Fig 3b" (cells 24-31) except for the SpaDecoder metrics file:
  old  ../fig3_main_realslices/metrics/metrics_multislice_..._parlambda_0.1_..._realalign_moscot_sc.pickle
  new  datasets/dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/
       metrics_multislice_variabletranscr_..._nbdswaps_2_..._parlambda_0.0_..._num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle
       (run_dataset_spadecoder_nogtalign_V2.py, same 12 real slices / same spots as the old run)
Baselines (CARD, Cell2location dec2025_fig3_3k, Tangram, Tangramsc) are read from ../fig3_main_realslices/metrics/ as in the notebook.
Outputs (nothing existing is overwritten), in ../fig3_main_realslices/:
  {orig_rmse_avg,avg_corr_pe_avg,avg_jsd_avg}_codev2.pdf/.png  and  metrics_summary_codev2.csv"""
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
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)          # as the notebook
plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig3_main_realslices/"
metrics_dir = figdir + "metrics/"
V2 = (DATA_ROOT + "dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/"
      "metrics_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr"
      "_gtalign_False_augment_True_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle")
pre = metrics_dir + "metrics_st1_sptsz_50_nneigh_10_nbdswaps_2_"
class _NpCompat(pickle.Unpickler):                                   # some baseline pickles were written under NumPy 2
    def find_class(self, module, name):
        return super().find_class(module.replace("numpy._core", "numpy.core"), name)


load = lambda f: _NpCompat(open(f, "rb")).load()
all_algos = {"SpaDecoder": load(V2),
             "CARD": load(pre + "CARD.pickle")["linear_0"],
             "Cell2location": load(pre + "cell2location_dec2025_fig3_3k.pickle")["linear_0"],
             "Tangram": load(pre + "tangram.pickle")["linear_0"],
             "Tangramsc": load(pre + "tangramsc.pickle")["linear_0"]}
result_metrics = ["orig_rmse_avg", "avg_corr_pe_avg", "avg_jsd_avg"]
parts = []
for algo_name, algo_res in all_algos.items():
    for real_samp_name, d in algo_res.items():
        t = d.loc[result_metrics, :].T
        t["algo"] = algo_name; t["sample"] = real_samp_name
        parts.append(t)
res_df = pd.concat(parts)
res_df["dataset"] = "Moffitt2018"
res_df["simidx"] = res_df.index
res_df = res_df[res_df["simidx"] == 0]                                # sim 0 = the real slices
for a in all_algos:
    assert set(res_df[res_df.algo == a]["sample"]) == {str(i) for i in range(12)}, a
to_plot = ["SpaDecoder", "CARD", "Cell2location", "Tangram", "Tangramsc"]


def grouped_barplot(df, group_col, category_col, group_order, algo_order, value_col, save_path=None, ylabel="Value"):
    """figures_3.ipynb cell 30 (bars = mean over slices, error bars = min..max, mean written above)."""
    summary_df = df.groupby([group_col, category_col])[value_col].agg(["mean", "min", "max"]).reset_index()
    bar_width, group_spacing = 0.001, 0.001
    x = np.arange(len(group_order)) * (len(algo_order) * bar_width + group_spacing)
    fig, ax = plt.subplots(figsize=(4, 6))
    for i, category in enumerate(algo_order):
        subset = summary_df[summary_df[category_col] == category].copy()
        subset[group_col] = pd.Categorical(subset[group_col], categories=group_order, ordered=True)
        subset = subset.sort_values(by=group_col)
        xp = x + i * bar_width
        means = subset["mean"].values
        y_err = np.stack([means - subset["min"].values, subset["max"].values - means])
        ax.bar(xp, means, bar_width, yerr=y_err, capsize=5, label=category)
        for xpos, mean, err in zip(xp, means, y_err.T):
            ax.text(xpos, mean + err[1] + 0.001, f"{mean:.4f}", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x + bar_width * (len(algo_order) - 1) / 2)
    ax.set_xticklabels(group_order, rotation=0, fontsize=24)
    ax.tick_params(axis="y", labelsize=24)
    ax.set_ylabel(ylabel, fontsize=24)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path + ".pdf", dpi=1200, bbox_inches="tight")
        fig.savefig(save_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


names = {"orig_rmse_avg": "RMSE", "avg_corr_pe_avg": "Aver Corr", "avg_jsd_avg": "Aver JSD"}
for metric in result_metrics:
    grouped_barplot(res_df, "dataset", "algo", ["Moffitt2018"], to_plot, metric,
                    save_path=figdir + metric + "_codev2", ylabel=names[metric])
res_df.to_csv(figdir + "metrics_summary_codev2.csv")
print(res_df.groupby("algo", sort=False)[result_metrics].agg(["mean", "min", "max"]).round(4).to_string())
