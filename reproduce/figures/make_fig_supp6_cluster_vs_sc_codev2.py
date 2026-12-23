"""Supp 6 (SpaDecoder single-cell level vs cluster level), new SpaDecoder (code_v2: lambda 0, 500 iters).
Plot code/settings copied from figures_s6.ipynb. Inputs: datasets/<ds>/results/simulations/slice_warps_v2/ (multislice,
nswaps 2 = '-low', 5 = '-high'). Outputs (suffix _codev2, nothing overwritten) in ../fig2_supp6_cluster_vs_sc/."""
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
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
DS = DATA_ROOT + ""
figdir = FIGS_ROOT + "fig2_supp6_cluster_vs_sc/"
SUF = '_codev2'
plt.rcParams['pdf.fonttype'] = 42
SIMS = {'Moffitt2018': 'dataset1_merfish_moffitt2018', 'Choi2023': 'dataset2_merfish_retina_2022', 'Haviv2025': 'dataset9_xenuim'}
result_metrics = ['orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg']
result_metric_newname = {'orig_rmse_avg': 'RMSE', 'avg_corr_pe_avg': 'Aver Corr', 'avg_jsd_avg': 'Aver JSD'}


def load(ds, n, sc_type):
    f = sorted(glob.glob(DS + SIMS[ds] + '/results/simulations/slice_warps_v2/metrics_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_'
                         + str(n) + '_partesting_parlambda_0.0_parbw_0.01_*gtalign_False_*kernel3d_bw_slices_8_num_augment_20_realalign_moscot_'
                         + sc_type + '_sim.pickle'))
    assert len(f) == 1, f
    return pickle.load(open(f[0], 'rb'))


parts = []
for ds in SIMS:
    for n, lab in [(2, 'low'), (5, 'high')]:
        for algo, sc_type in [('SpaDecoder', 'sc'), ('SpaDecoder-Cluster', 'cluster')]:
            for real, df in load(ds, n, sc_type).items():
                t = df.loc[result_metrics, :].T.astype(float)
                t['algo'], t['sample'], t['dataset'] = algo, real, ds + '-' + lab
                parts.append(t)
res_df = pd.concat(parts)


def grouped_barplot(df, group_col, category_col, group_order, algo_order, value_col, save_base, xlabel, ylabel, title):
    summary_df = df.groupby([group_col, category_col])[value_col].agg(['mean', 'min', 'max']).reset_index()
    groups, categories = group_order, algo_order
    bar_width, group_spacing = 0.01, 0.01
    x = np.arange(len(groups)) * (len(categories) * bar_width + group_spacing)
    fig, ax = plt.subplots(figsize=(18, 6))
    for i, category in enumerate(categories):
        subset = summary_df[summary_df[category_col] == category].copy()
        subset[group_col] = pd.Categorical(subset[group_col], categories=group_order, ordered=True)
        subset = subset.sort_values(by=group_col)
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
    ax.tick_params(axis='x', labelrotation=45)
    plt.tight_layout()
    fig.savefig(save_base + '.pdf', dpi=1200, bbox_inches='tight')
    fig.savefig(save_base + '.png', dpi=400, bbox_inches='tight')
    plt.close(fig)


dataset = ['Moffitt2018-low', 'Moffitt2018-high', 'Choi2023-low', 'Choi2023-high', 'Haviv2025-low', 'Haviv2025-high']
to_plot = ['SpaDecoder', 'SpaDecoder-Cluster']
for metric in result_metrics:
    grouped_barplot(res_df, 'dataset', 'algo', dataset, to_plot, metric, figdir + metric + SUF, 'Datasets',
                    result_metric_newname[metric], result_metric_newname[metric] + ':SpaDecoder SingleCell Ablation')
res_df.to_csv(figdir + 'metrics_summary' + SUF + '.csv')

cols = ['t-stat-' + m for m in result_metrics] + ['p-value-' + m for m in result_metrics]
ttest = pd.DataFrame(index=dataset, columns=cols)
for entry in dataset:
    d = res_df[res_df['dataset'] == entry]
    a, b = d[d['algo'] == 'SpaDecoder'], d[d['algo'] == 'SpaDecoder-Cluster']
    for m in result_metrics:
        t, p = ttest_ind(a[m].values, b[m].values, alternative='greater' if m == 'avg_corr_pe_avg' else 'less')
        ttest.loc[entry, 't-stat-' + m], ttest.loc[entry, 'p-value-' + m] = f'{t:.7f}', f'{p:.7f}'
ttest.to_csv(figdir + 'ttest_results' + SUF + '.csv')
print(res_df.groupby(['dataset', 'algo'])[result_metrics].mean().reindex(dataset, level=0).round(4))
print(ttest[['p-value-' + m for m in result_metrics]])
