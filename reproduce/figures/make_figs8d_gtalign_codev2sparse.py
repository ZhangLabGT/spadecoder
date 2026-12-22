#!/usr/bin/env python
"""Supp Fig 8d (SpaDecoder vs SpaDecoder-GTAlign, Nswap 2/5/10/20/50, one plot per dataset and metric) with the NEW
SpaDecoder run with code_v2_sparse (lambda 0, 500 iterations, single-cell start = log(cluster props); multislice,
variabletranscr, K=20, single-cell fit; datasets/spadecoder_v2_sims/run_sim_sparse.py):
  SpaDecoder          Nswap 2-20: the existing code_v2 runs, <ds>/results/simulations/slice_warps_v2/metrics_multislice_..._gtalign_False_..._sc_sim.pickle
                      Nswap 50 (no code_v2 run): <ds>/results/simulations/slice_warps_v2_sparse/metrics_multislice_..._gtalign_False_..._sc_sim.pickle
                      (code_v2_sparse reproduces code_v2: max metric difference 2e-4 on Moffitt Nswap 2, real slice 3)
  SpaDecoder-GTAlign  <ds>/results/simulations/slice_warps_v2_sparse/metrics_multislice_..._gtalign_True_..._realalign_moscot_sc_sim.pickle
Same data assembly and grouped_barplot as figures_s8d.ipynb (bar = mean over all real x simulated slices, error bar =
min..max, mean written above each bar, figsize 18x6, default colours, pdf dpi 1200; title
'<dataset> <metric> SpaDecoder vs SpaDecoder-GTAlign ').
Outputs in ../fig2_supp8d_nswap_with_and_without_align/ (nothing existing is overwritten):
  <metric>_<dataset>_codev2sparse.{pdf,png}, metrics_summary_codev2sparse.csv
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

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
DS = DATA_ROOT + ""
figdir = FIGS_ROOT + "fig2_supp8d_nswap_with_and_without_align/"
plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42

DATASETS = {'Moffitt2018': 'dataset1_merfish_moffitt2018', 'Choi2023': 'dataset2_merfish_retina_2022', 'Haviv2025': 'dataset9_xenuim'}
NSWAPS = [2, 5, 10, 20, 50]
result_metrics = ['orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg']
result_metric_newname = {'orig_rmse_avg': 'RMSE', 'avg_corr_pe_avg': 'Aver Corr', 'avg_jsd_avg': 'Aver JSD'}
to_plot = ['SpaDecoder', 'SpaDecoder-GTAlign']


def metrics_file(ds_dir, n, gt):
    if not gt and n != 50:
        f = sorted(glob.glob(DS + ds_dir + '/results/simulations/slice_warps_v2/metrics_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_'
                             + str(n) + '_partesting_parlambda_0.0_*gtalign_False_*_num_augment_20_realalign_moscot_sc_sim.pickle'))
        assert len(f) == 1, (ds_dir, n, f)
        return f[0]
    return (DS + ds_dir + '/results/simulations/slice_warps_v2_sparse/metrics_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_'
            + str(n) + '_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_' + str(gt)
            + '_augment_True_kernel3d_bw_slices_8_num_augment_20_realalign_moscot_sc_sim.pickle')


def grouped_barplot(df, group_col, category_col, group_order, algo_order, value_col, save_base=None, xlabel="Groups",
                    ylabel="Value", title="Grouped Bar Plot"):            # figures_s8d.ipynb cell 37
    summary_df = df.groupby([group_col, category_col])[value_col].agg(['mean', 'min', 'max']).reset_index()
    groups = group_order
    categories = algo_order
    bar_width = 0.01
    group_spacing = 0.01
    x = np.arange(len(groups)) * (len(categories) * bar_width + group_spacing)
    fig, ax = plt.subplots(figsize=(18, 6))
    for i, category in enumerate(categories):
        subset = summary_df[summary_df[category_col] == category].copy()
        subset[group_col] = pd.Categorical(subset[group_col], categories=group_order, ordered=True)
        subset = subset.sort_values(by=group_col)
        assert list(subset[group_col]) == list(group_order), (category, list(subset[group_col]))
        x_positions = x + i * bar_width
        means = subset['mean'].values
        y_err = np.stack([subset['mean'].values - subset['min'].values, subset['max'].values - subset['mean'].values])
        ax.bar(x_positions, means, bar_width, yerr=y_err, capsize=5, label=category)
        for xpos, mean, err in zip(x_positions, means, y_err.T):
            ax.text(xpos, mean + err[1] + 0.001, f'{mean:.4f}', ha='center', va='bottom', fontsize=12)
    ax.set_xticks(x + bar_width * (len(categories) - 1) / 2)
    ax.set_xticklabels(groups, rotation=0, fontsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel(xlabel, fontsize=24)
    ax.set_ylabel(ylabel, fontsize=24)
    ax.set_title(title, fontsize=24)
    ax.legend(title="Categories", fontsize=24, title_fontsize=14, loc='upper left', bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    if save_base is not None:
        fig.savefig(save_base + ".pdf", dpi=1200, bbox_inches='tight')
        fig.savefig(save_base + ".png", dpi=400, bbox_inches='tight')
    plt.close(fig)


frames = []
for dataset, ds_dir in DATASETS.items():
    for n in NSWAPS:
        all_algos = {'SpaDecoder': pickle.load(open(metrics_file(ds_dir, n, False), 'rb')),
                     'SpaDecoder-GTAlign': pickle.load(open(metrics_file(ds_dir, n, True), 'rb'))}
        assert sorted(all_algos['SpaDecoder']) == sorted(all_algos['SpaDecoder-GTAlign']), (dataset, n)
        for algo_name, algo_res in all_algos.items():
            for real_samp_name in algo_res.keys():
                tmp_df = algo_res[real_samp_name].loc[result_metrics, :].T.astype(float)
                tmp_df['algo'] = algo_name
                tmp_df['sample'] = real_samp_name
                tmp_df['dataset'] = dataset + '-Swap' + str(n)
                frames.append(tmp_df)
res_df = pd.concat(frames)
res_df.to_csv(figdir + 'metrics_summary_codev2sparse.csv')

groups = ['Swap' + str(n) for n in NSWAPS]
for dataset_name in DATASETS:
    res_df_tmp = res_df[res_df['dataset'].isin([dataset_name + '-' + g for g in groups])].reset_index(drop=True)
    res_df_tmp['dataset'] = res_df_tmp['dataset'].astype('str').str.split('-').str[1]
    for metric in result_metrics:
        grouped_barplot(res_df_tmp, group_col="dataset", category_col="algo", group_order=groups, algo_order=to_plot,
                        save_base=figdir + metric + '_' + dataset_name + '_codev2sparse', value_col=metric, xlabel='Datasets',
                        ylabel=result_metric_newname[metric],
                        title=dataset_name + ' ' + result_metric_newname[metric] + ' SpaDecoder vs SpaDecoder-GTAlign ')
    tab = res_df_tmp.groupby(['algo', 'dataset'])[result_metrics].mean().unstack('dataset')
    print(f"\n===== {dataset_name}; n per bar:", res_df_tmp.groupby(['algo', 'dataset']).size().iloc[0])
    print(tab.round(4).T.loc[(slice(None), groups), :].to_string(), flush=True)
print("done")
