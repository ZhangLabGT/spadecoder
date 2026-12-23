"""SpaDecoder (multi-slice, sc), SpaDecoder-SingleSlice (sc), SpaDecoder-Cluster (multi-slice, cluster fit) and
SpaDecoder-SingleSlice-Cluster (single-slice, cluster fit) vs baselines.
Ranks: each SpaDecoder variant is ranked only against the 5 external methods (1-6); external methods are ranked among themselves (1-5).
Reuses existing new-code (code_v2 / code_v2_sparse) metrics only; nothing is rerun.  Output: per-benchmark means + ranks."""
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
import pandas as pd, numpy as np, pickle, glob
F = DATA_ROOT + 'figures2/'
M = ['orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg']
REN = {'SpaDecoder new': 'SpaDecoder', 'SpaDecoder new single-slice': 'SpaDecoder-SingleSlice', 'Cell2location': 'cell2location',
       'Tangramsc': 'Tangram-sc', 'SpaDecoder multi-slice': 'SpaDecoder', 'SpaDecoder single-slice': 'SpaDecoder-SingleSlice'}
rows = []
def add(bench, t):
    for a, r in t.iterrows(): rows.append(dict(benchmark=bench, method=REN.get(a, a), **{m: r[m] for m in M}))
# simulations, Nswaps 2 and 5 (cluster runs exist only there)
c = pd.read_csv(FIGS_ROOT + 'fig2_supp6_cluster_vs_sc/metrics_summary_codev2.csv', index_col=0)
for n, N in [('moffitt', 'Moffitt2018'), ('choi', 'Choi2023'), ('haviv', 'Haviv2025')]:
    d = pd.read_csv(F + f'{n}_sim_nswaps_v2_metrics.csv')
    for ns, lv in [(2, 'low'), (5, 'high')]:
        t = d[d.nswaps == ns].groupby('algo')[M].mean()
        t.loc['SpaDecoder-Cluster'] = c[(c.dataset == f'{N}-{lv}') & (c.algo == 'SpaDecoder-Cluster')][M].mean()
        D = {'Moffitt2018': 'dataset1_merfish_moffitt2018', 'Choi2023': 'dataset2_merfish_retina_2022', 'Haviv2025': 'dataset9_xenuim'}[N]
        fs = [x for x in glob.glob(DATA_ROOT + f'{D}/results/simulations/slice_warps_v2/metrics_singleslice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_{ns}_*moscot_cluster_sim.pickle') if 'augment_False' not in x]
        assert len(fs) == 1, fs
        mm = pickle.load(open(fs[0], 'rb'))
        t.loc['SpaDecoder-SingleSlice-Cluster'] = [np.concatenate([pd.DataFrame(v).loc[m].values for v in mm.values()]).mean() for m in M]
        add(f'{N[:-4]} sims Nswaps {ns}', t)
# d3, d4, scCube
b = pd.read_csv(F + 'v2_spadecoder_vs_baselines_d3_d4_sccube_metrics.csv')
v = pd.read_csv(F + 'v2_ablations_metrics.csv'); v = v[v.figure == 'v2_ablation3_output']
for p, g in b.groupby('panel', sort=False):
    t = g.groupby('algo')[M].mean(); vp = v[v.panel == p]
    t.loc['SpaDecoder-Cluster'] = vp[vp.setting == 'multislice, cluster'][M].mean()
    t.loc['SpaDecoder-SingleSlice-Cluster'] = vp[vp.setting == 'single-slice, cluster'][M].mean()
    add(p.replace('\n', ' '), t)
# dataset25
d = pd.read_csv(DATA_ROOT + 'dataset25_cosmx_lung_pentimalli/results/simulations/compare_methods_mean.csv').set_index('method')
d = d.rename(columns={'orig_rmse': M[0], 'avg_corr_pe': M[1], 'avg_jsd': M[2]})[M]
a = pd.read_csv(DATA_ROOT + 'dataset25_cosmx_lung_pentimalli/results/simulations/v2_sparse_default/sc_vs_cluster_ablation.csv')
d.loc['SpaDecoder-Cluster'] = a[(a['mode'] == 'multi') & (a.ref == 'cluster')][M].mean()
d.loc['SpaDecoder-SingleSlice-Cluster'] = a[(a['mode'] == 'single') & (a.ref == 'cluster')][M].mean()
add('dataset25 CosMx NSCLC', d)
T = pd.DataFrame(rows)
T['is_spadecoder'] = T.method.str.startswith('SpaDecoder')
for m in M:
    asc = m != 'avg_corr_pe_avg'; T['rank_' + m] = 0
    for bm, g in T.groupby('benchmark'):
        ext = g[~g.is_spadecoder][m]
        for i, r in g.iterrows():
            others = ext.drop(i, errors='ignore')
            T.loc[i, 'rank_' + m] = 1 + int(((others < r[m]) if asc else (others > r[m])).sum())
T.to_csv(FIGS_ROOT + 'spadecoder_variants_vs_baselines.csv', index=False)
for m in M:
    print('\n==', m); print(T.pivot(index='benchmark', columns='method', values=m).reindex(T.benchmark.unique()).round(4).to_string())
    print(T.pivot(index='benchmark', columns='method', values='rank_' + m).reindex(T.benchmark.unique()).to_string())
