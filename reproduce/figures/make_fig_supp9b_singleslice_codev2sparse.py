#!/usr/bin/env python
"""Supp 9b (spot size 10/25/50/75/100, Nswaps 2) with SpaDecoder-SingleSlice added; otherwise identical to the 9b part of
make_figs_hyperparams_codev2sparse.py (same sources for SpaDecoder and the other methods, same plot call and settings:
figsize 18x6, text 24, fonts 32, '{:.3f}', legend 'Methods').
SpaDecoder-SingleSlice (sc fit, variable kernel; label as in figures_s1):
  sptsz 50:              <ds>/results/simulations/slice_warps_v2/metrics_singleslice_..._sc_sim.pickle         (code_v2)
  sptsz 10/25/75/100:    <ds>/results/simulations/slice_warps_v2_sparse/metrics_singleslice_..._sc_sim.pickle  (code_v2_sparse)
Run in the cell2location env: .../envs/cell2location/bin/python -s
Outputs in ../fig2_supp9b_varying_spot_sz/: <metric>_<ds>_singleslice_codev2sparse.{pdf,png}, metrics_summary_singleslice_codev2sparse.csv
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


def report(res_df, name):
    print('=====', name)
    print(res_df.groupby(['dataset', 'algo'], sort=False)[result_metrics].mean().round(4).to_string())


def single_file(ds, N):
    sim = DS + SIMS[ds] + '/results/simulations/' + ('slice_warps_v2/' if N == 50 else 'slice_warps_v2_sparse/')
    return one(sim + 'metrics_singleslice_variabletranscr_sptsz_' + str(N) + '_nneigh_10_nbdswaps_2_partesting_parlambda_0.0'
               '_parbw_0.01_nbdtype_variabletranscr_gtalign_False_*True_kernel3d_bw_slices_8_num_augment_20'
               '_realalign_moscot_sc_sim.pickle')


SUF = '_singleslice_codev2sparse'
figdir = FM + 'fig2_supp9b_varying_spot_sz/'
N_spot = [10, 25, 50, 75, 100]
groups = ['SptSz-' + str(N) for N in N_spot]
to_plot = ['SpaDecoder', 'SpaDecoder-SingleSlice', 'CARD', 'Cell2location', 'Tangram', 'Tangramsc']
others = {'CARD': '_CARD', 'Cell2location': '_cell2location_dec2025_fig2_3k', 'Tangram': '_tangram', 'Tangramsc': '_tangramsc'}
frames = []
for ds in SIMS:
    parts = [to_df(load(sim_file(ds, N=N)), 'SpaDecoder', 'SptSz-' + str(N)) for N in N_spot]
    parts += [to_df(load(single_file(ds, N)), 'SpaDecoder-SingleSlice', 'SptSz-' + str(N)) for N in N_spot]
    for algo, tag in others.items():
        for N in N_spot:
            src = figdir + ds + '/metrics/'
            if ds == 'Haviv2025' and N == 50 and algo in ['CARD', 'Tangramsc']:
                src = FM + 'fig2_a_main_low_nswaps2/Haviv2025/metrics/'   # 9b copies are Choi2023 duplicates
            if ds == 'Haviv2025' and algo == 'Cell2location':
                tag = '_cell2location_dec2025_fig2_1k'
            m = load(src + 'metrics_st1_sptsz_' + str(N) + '_nneigh_10_nbdswaps_2' + tag + '.pickle')['linear_0']
            parts.append(to_df(m, algo, 'SptSz-' + str(N)))
    d = pd.concat(parts).reset_index(drop=True)
    assert d.groupby(['dataset', 'algo']).size().nunique() == 1, d.groupby(['dataset', 'algo']).size()
    print('=====', ds); print(d.groupby(['dataset', 'algo'], sort=False)['orig_rmse_avg'].mean().unstack().loc[groups, to_plot].round(4).to_string())
    for metric in result_metrics:
        grouped_barplot(d, 'dataset', 'algo', groups, to_plot, metric, figdir + metric + '_' + ds + SUF, 'Datasets',
                        result_metric_newname[metric], ds + ' ' + result_metric_newname[metric] + ' Deconvolution Across Spot Size ',
                        (18, 6), 24, 32, fmt='{:.3f}', legend_title='Methods', legend_title_fs=32)
    frames.append(d.assign(source_dataset=ds))
pd.concat(frames).to_csv(figdir + 'metrics_summary' + SUF + '.csv')
print('done')
