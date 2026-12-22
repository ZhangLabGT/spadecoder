#!/usr/bin/env python
"""Supp Figs 2 (imputation ablation), 5b (fixed vs variable kernel), 9b (spot size), 10b (kernel bandwidth) and 10c
(number of imputed slices x 3D kernel bandwidth) with the NEW SpaDecoder (code_v2 settings: lambda 0, 500 iterations,
single-cell start = log(cluster props); single-cell fit). Plot code and settings copied from figures_s2/s5b/s9b/s10b/s10c.ipynb.

Sources (existing code_v2 outputs reused as-is; only missing settings were run, with code_v2_sparse):
  default SpaDecoder (sptsz 50, variable kernel, bw 0.01, 3D bw 8, 20 imputed slices), simulations:
      <ds>/results/simulations/slice_warps_v2/metrics_..._sc_sim.pickle                       (code_v2)
  no imputation, number of imputed slices, spot size 10/25/75/100:
      <ds>/results/simulations/slice_warps_v2_sparse/                                          (code_v2_sparse)
  fixed 10/20/30, bandwidth 0.1/1/10, imputed slices x 3D bw:
      <ds>/results/simulations/slice_warps_v2_sparse_kernels/                                  (code_v2_sparse)
  real slices (Moffitt2018 = dataset1 nogtalign real slices, Janesick2023 = dataset12_xenium):
      default: <ds>/results/simulations/v2_numaugment_test/out/ (code_v2); others: v2_sparse_bandwidth/, v2_sparse_augment/
  other methods in Supp 9b (CARD, Cell2location, Tangram, Tangramsc): unchanged, ../fig2_supp9b_varying_spot_sz/<ds>/metrics/
      (except Haviv2025 sptsz 50 CARD/Tangramsc, which there are copies of Choi2023: taken from ../fig2_a_main_low_nswaps2/)
Run in the cell2location env (numpy 2: the other-method pickles need it): .../envs/cell2location/bin/python -s
Outputs (suffix _codev2sparse, nothing existing overwritten): one pdf (dpi 1200) + one png (dpi 400) per plot,
metrics_summary_codev2sparse.csv, and ttest_results_codev2sparse.csv for Supp 2 and 5b.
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
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
DS = DATA_ROOT + ""
FM = FIGS_ROOT + ""
plt.rcParams['pdf.fonttype'] = 42
SIMS = {'Moffitt2018': 'dataset1_merfish_moffitt2018', 'Choi2023': 'dataset2_merfish_retina_2022', 'Haviv2025': 'dataset9_xenuim'}
REALS = {'Moffitt2018': 'dataset1_merfish_moffitt2018', 'Janesick2023': 'dataset12_xenium'}
result_metrics = ['orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg']
result_metric_newname = {'orig_rmse_avg': 'RMSE', 'avg_corr_pe_avg': 'Aver Corr', 'avg_jsd_avg': 'Aver JSD'}
SUF = '_codev2sparse'


def one(pattern):
    f = sorted(glob.glob(pattern))
    assert len(f) == 1, (pattern, f)
    return f[0]


def sim_file(ds, n=2, N=50, kernel='variable', bw=0.01, b3=8, K=20, augment=True):
    sim = DS + SIMS[ds] + '/results/simulations/'
    if (N, kernel, bw, b3, K, augment) == (50, 'variable', 0.01, 8, 20, True):
        return one(sim + 'slice_warps_v2/metrics_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_' + str(n)
                   + '_partesting_parlambda_0.0_*gtalign_False_*_num_augment_20_realalign_moscot_sc_sim.pickle')
    nbd = 'variabletranscr' if kernel == 'variable' else 'fixed_nspatialneigh_' + str(kernel)
    nbdtype = 'variabletranscr' if kernel == 'variable' else 'fixed'
    sub = 'slice_warps_v2_sparse_kernels' if (kernel != 'variable' or bw != 0.01 or b3 != 8) else 'slice_warps_v2_sparse'
    return one(sim + sub + '/metrics_multislice_' + nbd + '_sptsz_' + str(N) + '_nneigh_10_nbdswaps_' + str(n)
               + '_partesting_parlambda_0.0_parbw_' + str(bw) + '_nbdtype_' + nbdtype + '_gtalign_False_augment_' + str(augment)
               + '_kernel3d_bw_slices_' + str(b3) + '_num_augment_' + str(K) + '_realalign_moscot_sc_sim.pickle')


def real_file(ds, bw=0.01, b3=8, K=20):
    sim = DS + REALS[ds] + '/results/simulations/'
    tail = ('metrics_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_' + str(bw)
            + '_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_' + str(b3) + '_num_augment_' + str(K)
            + '_nspatialneigh_10_realalign_moscot_sc.pickle')
    if (bw, b3, K) == (0.01, 8, 20):
        # Janesick2023: the code_v2 run's correlation was ~0.009 below all neighbouring sparse settings, so the default
        # point was rerun with code_v2_sparse (v2_sparse_default/) so that every Janesick2023 point comes from the same code
        sub = 'v2_sparse_default/' if ds == 'Janesick2023' else 'v2_numaugment_test/out/'
        return one(sim + sub + tail)
    return one(sim + 'v2_sparse_*/' + tail)


def to_df(res, algo, dataset):
    rows = []
    for samp, m in res.items():
        t = m.loc[result_metrics, :].T.astype(float)
        t['algo'], t['sample'], t['dataset'] = algo, samp, dataset
        rows.append(t)
    return pd.concat(rows)


def load(path):
    with open(path, 'rb') as h:
        return pickle.load(h)


def grouped_barplot(df, group_col, category_col, group_order, algo_order, value_col, save_base, xlabel, ylabel, title,
                    figsize, txt_fs, fs, fmt='{:.4f}', legend_title='Categories', legend_title_fs=14):
    summary_df = df.groupby([group_col, category_col])[value_col].agg(['mean', 'min', 'max']).reset_index()
    bar_width, group_spacing = 0.01, 0.01
    x = np.arange(len(group_order)) * (len(algo_order) * bar_width + group_spacing)
    fig, ax = plt.subplots(figsize=figsize)
    for i, category in enumerate(algo_order):
        subset = summary_df[summary_df[category_col] == category].copy()
        subset[group_col] = pd.Categorical(subset[group_col], categories=group_order, ordered=True)
        subset = subset.sort_values(by=group_col)
        assert list(subset[group_col]) == list(group_order), (category, list(subset[group_col]))
        xpos_all = x + i * bar_width
        means = subset['mean'].values
        y_err = np.stack([means - subset['min'].values, subset['max'].values - means])
        ax.bar(xpos_all, means, bar_width, yerr=y_err, capsize=5, label=category)
        for xpos, mean, err in zip(xpos_all, means, y_err.T):
            ax.text(xpos, mean + err[1] + 0.001, fmt.format(mean), ha='center', va='bottom', fontsize=txt_fs)
    ax.set_xticks(x + bar_width * (len(algo_order) - 1) / 2)
    ax.set_xticklabels(group_order, rotation=0, fontsize=fs)
    ax.tick_params(axis='y', labelsize=fs)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    ax.set_title(title, fontsize=fs)
    ax.legend(title=legend_title, fontsize=fs, title_fontsize=legend_title_fs, loc='upper left', bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    fig.savefig(save_base + '.pdf', dpi=1200, bbox_inches='tight')
    fig.savefig(save_base + '.png', dpi=400, bbox_inches='tight')
    plt.close(fig)


def plot_sorted_rmse(df, algo_col, rmse_col, metric, save_base, ylabel, title):     # figures_s10c.ipynb
    df = df.copy()
    summary = df.groupby(algo_col)[rmse_col].agg(['mean', 'median', 'min', 'max']).reset_index()
    summary = summary.sort_values(by='mean', ascending=('corr' not in rmse_col))
    algo_sorted = summary[algo_col].values
    df[algo_col] = pd.Categorical(df[algo_col], categories=algo_sorted, ordered=True)
    df = df.sort_values(by=algo_col)
    x = np.arange(len(algo_sorted))
    fig, ax = plt.subplots(figsize=(max(16, len(algo_sorted) * 0.7), 8))
    for i, algo in enumerate(algo_sorted):
        vals = df[df[algo_col] == algo][rmse_col]
        ax.scatter([i] * len(vals), vals, alpha=0.6, s=30, color="gray", edgecolor="k", linewidth=0.3)
    means = summary['mean'].values
    ax.plot(x, means, marker='o', linestyle='-', color='red', linewidth=2, label='Mean ' + result_metric_newname[metric])
    y_max = ax.get_ylim()[1]
    for xi, yi in zip(x, means):
        text_y = yi + 0.01 * y_max
        if text_y > y_max * 0.98:
            text_y = yi
        ax.text(xi, text_y, f'{yi:.3f}', ha='center', va='bottom', fontsize=24)
    ax.set_xticks(x)
    ax.set_xticklabels(algo_sorted, rotation=45, ha='right', fontsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_ylabel(ylabel, fontsize=32)
    ax.set_title(title, fontsize=32)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=24, loc='best', frameon=True, shadow=True, fancybox=True, framealpha=0.9, edgecolor='black', markerscale=1.5)
    plt.tight_layout()
    fig.savefig(save_base + '.pdf', dpi=1200, bbox_inches='tight')
    fig.savefig(save_base + '.png', dpi=400, bbox_inches='tight')
    plt.close(fig)


def ttests(res_df, datasets, a1, a2, out):
    cols = ['t-stat-' + m for m in result_metrics] + ['p-value-' + m for m in result_metrics]
    tt = pd.DataFrame(index=datasets, columns=cols)
    for entry in datasets:
        d = res_df[res_df['dataset'] == entry]
        for metric in result_metrics:
            alt = 'greater' if metric == 'avg_corr_pe_avg' else 'less'
            t, p = ttest_ind(d[d['algo'] == a1][metric].values, d[d['algo'] == a2][metric].values, alternative=alt)
            tt.loc[entry, 't-stat-' + metric], tt.loc[entry, 'p-value-' + metric] = f'{t:.7f}', f'{p:.7f}'
    tt.to_csv(out)
    print(tt.to_string())


def report(res_df, name):
    print('=====', name)
    print(res_df.groupby(['dataset', 'algo'], sort=False)[result_metrics].mean().round(4).to_string())


# ---------------- Supp 10b: kernel bandwidth ----------------
figdir = FM + 'fig2_supp10b_parbw/'
bws = [0.01, 0.1, 1.0, 10.0]
to_plot = ['SpaDecoder-' + str(b) for b in bws]
res_df = pd.concat([to_df(load(sim_file(ds, bw=b)), 'SpaDecoder-' + str(b), ds) for ds in SIMS for b in bws])
report(res_df, 'Supp 10b simulations')
for metric in result_metrics:
    grouped_barplot(res_df, 'dataset', 'algo', list(SIMS), to_plot, metric, figdir + metric + SUF, 'Datasets',
                    result_metric_newname[metric], result_metric_newname[metric] + ':Hyperparameter Bandwidth', (26, 6), 24, 32)
res_df.to_csv(figdir + 'metrics_summary' + SUF + '.csv')
res_df = pd.concat([to_df(load(real_file(ds, bw=b)), 'SpaDecoder-' + str(b), ds) for ds in REALS for b in bws])
report(res_df, 'Supp 10b real slices')
for metric in result_metrics:
    grouped_barplot(res_df, 'dataset', 'algo', list(REALS), to_plot, metric, figdir + metric + '_real' + SUF, 'Datasets',
                    result_metric_newname[metric], result_metric_newname[metric] + ':Hyperparameter Bandwidth', (26, 6), 24, 32)
res_df.to_csv(figdir + 'metrics_summary_real' + SUF + '.csv')

# ---------------- Supp 10c: number of imputed slices x 3D bandwidth (Choi not run) ----------------
figdir = FM + 'fig2_supp10c_kernel3Dbw_vs_numaugment/'
grid = [(K, b) for K in [5, 10, 15, 20] for b in [2, 4, 8, 16]]
for kind, sets, getf in [('', ['Moffitt2018', 'Haviv2025'], lambda ds, K, b: sim_file(ds, b3=b, K=K)),
                         ('_real', list(REALS), lambda ds, K, b: real_file(ds, b3=b, K=K))]:
    res_df = pd.concat([to_df(load(getf(ds, K, b)), 'Aug-' + str(K) + '-3DBW-' + str(b), ds) for ds in sets for K, b in grid])
    report(res_df, 'Supp 10c' + kind)
    res_df.to_csv(figdir + 'metrics_summary' + kind + SUF + '.csv')
    for ds in sets:
        for metric in result_metrics:
            nm = result_metric_newname[metric]
            plot_sorted_rmse(res_df[res_df['dataset'] == ds], 'algo', metric, metric,
                             figdir + 'sorted_' + ds + kind + '_' + nm.replace(' ', '_') + SUF, nm, ds + ':' + nm)

# ---------------- Supp 5b: fixed vs variable kernel ----------------
figdir = FM + 'fig2_supp5_fixed_vs_variable_neigh/'
to_plot = ['SpaDecoder', 'SpaDecoder-Fixed-10', 'SpaDecoder-Fixed-20', 'SpaDecoder-Fixed-30']
res_df = pd.concat([to_df(load(sim_file(ds)), 'SpaDecoder', ds) for ds in SIMS]
                   + [to_df(load(sim_file(ds, kernel=nn)), 'SpaDecoder-Fixed-' + str(nn), ds) for ds in SIMS for nn in [10, 20, 30]])
report(res_df, 'Supp 5b')
for metric in result_metrics:
    grouped_barplot(res_df, 'dataset', 'algo', list(SIMS), to_plot, metric, figdir + metric + SUF, 'Datasets',
                    result_metric_newname[metric], result_metric_newname[metric] + ':Fixed vs Variable Kernel', (28, 6), 24, 32)
res_df.to_csv(figdir + 'metrics_summary' + SUF + '.csv')
ttests(res_df, list(SIMS), 'SpaDecoder', 'SpaDecoder-Fixed-10', figdir + 'ttest_results' + SUF + '.csv')

# ---------------- Supp 2: imputation ablation (low = Nswap 2, high = Nswap 5) ----------------
figdir = FM + 'fig2_supp2_no_augment/'
groups = [ds + '-' + lvl for ds in SIMS for lvl in ['low', 'high']]
res_df = pd.concat([to_df(load(sim_file(ds, n=n)), 'SpaDecoder', ds + '-' + lvl)
                    for ds in SIMS for n, lvl in [(2, 'low'), (5, 'high')]]
                   + [to_df(load(sim_file(ds, n=n, augment=False)), 'SpaDecoder-NoImpute', ds + '-' + lvl)
                      for ds in SIMS for n, lvl in [(2, 'low'), (5, 'high')]])
report(res_df, 'Supp 2')
for metric in result_metrics:
    grouped_barplot(res_df, 'dataset', 'algo', groups, ['SpaDecoder', 'SpaDecoder-NoImpute'], metric, figdir + metric + SUF,
                    'Datasets', result_metric_newname[metric], result_metric_newname[metric] + ':SpaDecoder Imputation Ablation',
                    (18, 6), 12, 24)
res_df.to_csv(figdir + 'metrics_summary' + SUF + '.csv')
ttests(res_df, groups, 'SpaDecoder', 'SpaDecoder-NoImpute', figdir + 'ttest_results' + SUF + '.csv')
# number of imputed slices (same plot style as Supp 2)
Ks = [5, 10, 15, 20, 50, 100]
to_plot = ['SpaDecoder-NoImpute'] + ['SpaDecoder-Impute-' + str(K) for K in Ks]
res_df = pd.concat([to_df(load(sim_file(ds, n=n, augment=False)), 'SpaDecoder-NoImpute', ds + '-' + lvl)
                    for ds in SIMS for n, lvl in [(2, 'low'), (5, 'high')]]
                   + [to_df(load(sim_file(ds, n=n, K=K)), 'SpaDecoder-Impute-' + str(K), ds + '-' + lvl)
                      for ds in SIMS for n, lvl in [(2, 'low'), (5, 'high')] for K in Ks])
report(res_df, 'Supp 2 number of imputed slices')
for metric in result_metrics:
    grouped_barplot(res_df, 'dataset', 'algo', groups, to_plot, metric, figdir + 'numimpute_' + metric + SUF, 'Datasets',
                    result_metric_newname[metric], result_metric_newname[metric] + ':Number of Imputed Slices', (30, 6), 12, 24)
res_df.to_csv(figdir + 'metrics_summary_numimpute' + SUF + '.csv')

# ---------------- Supp 9b: spot size (other methods unchanged) ----------------
figdir = FM + 'fig2_supp9b_varying_spot_sz/'
N_spot = [10, 25, 50, 75, 100]
groups = ['SptSz-' + str(N) for N in N_spot]
to_plot = ['SpaDecoder', 'CARD', 'Cell2location', 'Tangram', 'Tangramsc']
others = {'CARD': '_CARD', 'Cell2location': '_cell2location_dec2025_fig2_3k', 'Tangram': '_tangram', 'Tangramsc': '_tangramsc'}
frames = []
for ds in SIMS:
    parts = [to_df(load(sim_file(ds, N=N)), 'SpaDecoder', 'SptSz-' + str(N)) for N in N_spot]
    for algo, tag in others.items():
        for N in N_spot:
            src = figdir + ds + '/metrics/'
            if ds == 'Haviv2025' and N == 50 and algo in ['CARD', 'Tangramsc']:
                # the files in fig2_supp9b_varying_spot_sz/Haviv2025/metrics/ for these two are byte-identical copies of the
                # Choi2023 ones; use the Haviv results of main Fig 2a (same setting: sptsz 50, Nswap 2)
                src = FM + 'fig2_a_main_low_nswaps2/Haviv2025/metrics/'
            if ds == 'Haviv2025' and algo == 'Cell2location':
                tag = '_cell2location_dec2025_fig2_1k'   # Haviv only: 1000-epoch Cell2location (Moffitt/Choi: 3000 epochs)
            m = load(src + 'metrics_st1_sptsz_' + str(N) + '_nneigh_10_nbdswaps_2' + tag + '.pickle')['linear_0']
            parts.append(to_df(m, algo, 'SptSz-' + str(N)))
    d = pd.concat(parts).reset_index(drop=True)
    report(d, 'Supp 9b ' + ds)
    for metric in result_metrics:
        grouped_barplot(d, 'dataset', 'algo', groups, to_plot, metric, figdir + metric + '_' + ds + SUF, 'Datasets',
                        result_metric_newname[metric], ds + ' ' + result_metric_newname[metric] + ' Deconvolution Across Spot Size ',
                        (18, 6), 24, 32, fmt='{:.3f}', legend_title='Methods', legend_title_fs=32)
    frames.append(d.assign(source_dataset=ds))
pd.concat(frames).to_csv(figdir + 'metrics_summary' + SUF + '.csv')
print('done')
