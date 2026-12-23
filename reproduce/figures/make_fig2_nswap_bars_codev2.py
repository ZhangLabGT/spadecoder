#!/usr/bin/env python
"""Figure 2a / 2b / Supp 8a / Supp 8b grouped bar plots (RMSE, Aver Corr, Aver JSD across Moffitt2018, Choi2023, Haviv2025)
for nswap 2, 5, 10, 20, with the NEW SpaDecoder (code_v2: lambda 0, multislice + single slice, variabletranscr, moscot,
K=20, single-cell fit) plus TACCO.

Same data assembly and grouped_barplot as figures_2a.ipynb / figures_2b.ipynb / figures_s8a.ipynb / figures_s8b.ipynb
(bar = mean over all real x simulated slices, error bar = min..max, mean written above each bar, figsize 18x6,
pdf dpi 1200). Methods:
  SpaDecoder              datasets/<ds>/results/simulations/slice_warps_v2/metrics_multislice_variabletranscr_..._sc_sim.pickle
  SpaDecoder-SingleSlice  datasets/<ds>/results/simulations/slice_warps_v2/metrics_singleslice_variabletranscr_..._sc_sim.pickle
  CARD, Cell2location, Tangram, Tangramsc   the files the original notebooks read (../<figfolder>/<dataset>/metrics/;
                          cell2location_dec2025_fig2_3k, for Haviv2025 cell2location_dec2025_fig2_1k)
  TACCO                   datasets/<ds>/results/simulations/slice_warps/metrics_st1_sptsz_50_nneigh_10_nbdswaps_<n>_tacco.pickle
Colours: the five published methods keep their published colours (matplotlib C0-C4); single slice = C5, TACCO = C6.
Outputs per folder (nothing existing is overwritten): <metric>_codev2.{pdf,png}, metrics_summary_codev2.csv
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
plt.rcParams['figure.figsize'] = (8, 8)
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42

FOLDERS = {2: "fig2_a_main_low_nswaps2", 5: "fig2_b_main_high_nswaps5", 10: "fig2_supp8a_nswap10", 20: "fig2_supp8b_nswap20"}
DATASETS = {'Moffitt2018': 'dataset1_merfish_moffitt2018', 'Choi2023': 'dataset2_merfish_retina_2022', 'Haviv2025': 'dataset9_xenuim'}
C2L = {'Moffitt2018': 'cell2location_dec2025_fig2_3k', 'Choi2023': 'cell2location_dec2025_fig2_3k', 'Haviv2025': 'cell2location_dec2025_fig2_1k'}
result_metrics = ['orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg']
result_metric_newname = {'orig_rmse_avg': 'RMSE', 'avg_corr_pe_avg': 'Aver Corr', 'avg_jsd_avg': 'Aver JSD'}
to_plot = ['SpaDecoder', 'SpaDecoder-SingleSlice', 'CARD', 'Cell2location', 'Tangram', 'Tangramsc', 'TACCO']
COLORS = {'SpaDecoder': 'C0', 'CARD': 'C1', 'Cell2location': 'C2', 'Tangram': 'C3', 'Tangramsc': 'C4',
          'SpaDecoder-SingleSlice': 'C5', 'TACCO': 'C6'}


def load(p):
    m = pickle.load(open(p, "rb"))
    return m['linear_0'] if 'linear_0' in m else m


def v2_file(ds_dir, mode, n):
    pat = (DS + ds_dir + "/results/simulations/slice_warps_v2/metrics_" + mode + "_variabletranscr_sptsz_50_nneigh_10_nbdswaps_"
           + str(n) + "_partesting_*_num_augment_20_realalign_moscot_sc_sim.pickle")
    f = sorted(glob.glob(pat))
    assert len(f) == 1, (pat, f)
    return f[0]


def grouped_barplot(df, group_col, category_col, group_order, algo_order, value_col, save_base=None, xlabel="Groups",
                    ylabel="Value", title="Grouped Bar Plot"):            # figures_2a.ipynb cell 21 (+ fixed colours)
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
        ax.bar(x_positions, means, bar_width, yerr=y_err, capsize=5, label=category, color=COLORS[category])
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


for n, folder in FOLDERS.items():
    figdir = FIGS_ROOT + "" + folder + "/"
    frames = []
    for dataset, ds_dir in DATASETS.items():
        metrics_dir = figdir + dataset + '/metrics/'
        st1 = lambda t: metrics_dir + 'metrics_st1_sptsz_50_nneigh_10_nbdswaps_' + str(n) + '_' + t + '.pickle'
        all_algos = {
            'SpaDecoder': load(v2_file(ds_dir, 'multislice', n)),
            'SpaDecoder-SingleSlice': load(v2_file(ds_dir, 'singleslice', n)),
            'CARD': load(st1('CARD')),
            'Cell2location': load(st1(C2L[dataset])),
            'Tangram': load(st1('tangram')),
            'Tangramsc': load(st1('tangramsc')),
            'TACCO': load(DS + ds_dir + '/results/simulations/slice_warps/metrics_st1_sptsz_50_nneigh_10_nbdswaps_' + str(n) + '_tacco.pickle'),
        }
        ref_keys = sorted(map(str, all_algos['CARD'].keys()))
        for algo_name, algo_res in all_algos.items():
            assert sorted(map(str, algo_res.keys())) == ref_keys, (n, dataset, algo_name, sorted(map(str, algo_res.keys())), ref_keys)
            for real_samp_name in algo_res.keys():
                tmp_df = algo_res[real_samp_name].loc[result_metrics, :].T.astype(float)
                assert tmp_df.shape[0] == all_algos['CARD'][real_samp_name].shape[1], (n, dataset, algo_name, real_samp_name)
                tmp_df['algo'] = algo_name
                tmp_df['sample'] = real_samp_name
                tmp_df['dataset'] = dataset
                frames.append(tmp_df)
    res_df = pd.concat(frames)
    res_df.to_csv(figdir + 'metrics_summary_codev2.csv')
    for metric in result_metrics:
        grouped_barplot(res_df, group_col="dataset", category_col="algo", group_order=list(DATASETS), algo_order=to_plot,
                        save_base=figdir + metric + '_codev2', value_col=metric, xlabel='Datasets',
                        ylabel=result_metric_newname[metric], title=result_metric_newname[metric] + 'SpaDecoder and Other Tools')
    tab = res_df.groupby(['dataset', 'algo'])[result_metrics].mean().unstack('dataset')
    print(f"\n===== nswap {n} ({folder}); n per bar:", res_df.groupby(['dataset', 'algo']).size().unstack('dataset').iloc[0].to_dict())
    print(tab.loc[to_plot].round(4).to_string(), flush=True)
print("done")
