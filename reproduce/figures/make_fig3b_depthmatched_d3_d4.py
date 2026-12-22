#!/usr/bin/env python
"""Fig 3b-style bar plots (figures_3.ipynb cells 24-31 settings, as make_fig3b_codev2.py: figsize 4x6, bar width 0.001,
mean +- min/max over slices, mean written above with 4 decimals at fontsize 12, tick/label fontsize 24, Arial) for the
DEPTH-MATCHED simulated spots of dataset 3 (Moffitt2018, 12 real slices) and dataset 4 (Janesick2023, 2 slices).
Depth-matched results only (table from summarize_depthmatched_d3_d4.py: ../depthmatched_d3_d4/depthmatched_vs_original.csv).
Methods: SpaDecoder, CARD, Cell2location, Tangram, Tangramsc, TACCO (all methods rerun on the depth-matched spots).
Outputs in ../depthmatched_d3_d4/: <metric>_<dataset>_depthmatched.{pdf,png}, legend_depthmatched.{pdf,png}"""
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
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
OUT = FIGS_ROOT + "depthmatched_d3_d4/"
T = pd.read_csv(OUT + "depthmatched_vs_original.csv")
T = T[T.depth == "depth-matched"]
T["dataset"] = T.dataset.map({"d3 Moffitt2018": "Moffitt2018", "d4 Janesick2023": "Janesick2023"})
to_plot = ["SpaDecoder", "CARD", "Cell2location", "Tangram", "Tangramsc", "TACCO"]
names = {"orig_rmse_avg": "RMSE", "avg_corr_pe_avg": "Aver Corr", "avg_jsd_avg": "Aver JSD"}


def grouped_barplot(df, group_col, category_col, group_order, algo_order, value_col, save_path=None, ylabel="Value"):
    summary_df = df.groupby([group_col, category_col])[value_col].agg(["mean", "min", "max"]).reset_index()
    bar_width, group_spacing = 0.001, 0.001
    x = np.arange(len(group_order)) * (len(algo_order) * bar_width + group_spacing)
    fig, ax = plt.subplots(figsize=(4, 6))
    for i, category in enumerate(algo_order):
        subset = summary_df[summary_df[category_col] == category].copy()
        assert len(subset) == len(group_order), category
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
    fig.savefig(save_path + ".pdf", dpi=1200, bbox_inches="tight")
    fig.savefig(save_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


for ds in ["Moffitt2018", "Janesick2023"]:
    d = T[T.dataset == ds]
    for metric in names:
        grouped_barplot(d, "dataset", "algo", [ds], to_plot, metric, save_path=OUT + metric + "_" + ds + "_depthmatched",
                        ylabel=names[metric])
    print(ds, "\n", d.groupby("algo")[list(names)].agg(["mean", "min", "max"]).loc[to_plot].round(4).to_string())
fig, ax = plt.subplots(figsize=(3, 3)); ax.axis("off")
cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
ax.legend(handles=[matplotlib.patches.Patch(color=cols[i], label=a) for i, a in enumerate(to_plot)], title="Methods",
          fontsize=16, title_fontsize=16, loc="center")
fig.savefig(OUT + "legend_depthmatched.pdf", dpi=1200, bbox_inches="tight"); fig.savefig(OUT + "legend_depthmatched.png", dpi=300, bbox_inches="tight")
