#!/usr/bin/env python
"""Datasets 3 (Moffitt2018 real slices) and 4 (Janesick2023 Xenium): deconvolution metrics on simulated spots depth-matched
to Visium (pickles_depthmatched/, made by make_depthmatched_spots{_d3,}.py) next to the original-depth results.
Depth-matched: <ds>/results/simulations/v2_sparse_depthmatched/ (SpaDecoder multi + single slice, sc) and slice_warps_depthmatched/
Original: d3 SpaDecoder v2_numaugment_test/out/, others ../fig3_main_realslices/metrics/; d4 SpaDecoder multi v2_sparse_default/,
single v2_numaugment_test/out/, others ../fig4a_main_realslices/, TACCO <ds>/results/simulations/slice_warps/.
Mean / min / max over slices of entry 0 (the real slices). Run in the cell2location env.
Output: ../depthmatched_d3_d4/depthmatched_vs_original.csv (per slice) and summary.csv"""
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
import glob, os, pickle, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
DS = DATA_ROOT + ""; FM = FIGS_ROOT + ""; OUT = FM + "depthmatched_d3_d4/"
M = ['orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg']
TAIL = ('_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True'
        '_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle')
ST = 'metrics_st1_sptsz_50_nneigh_10_nbdswaps_2_'


class U(pickle.Unpickler):
    def find_class(self, m, n):
        if m.startswith("numpy._core"):
            try: __import__(m)
            except ImportError: m = m.replace("numpy._core", "numpy.core", 1)
        return super().find_class(m, n)


def rows(path, ds, algo, depth):
    if path is None or not os.path.exists(path):
        print('missing', ds, algo, depth, path); return []
    r = U(open(path, 'rb')).load()
    r = r.get('linear_0', r)
    out = []
    for s, d in r.items():
        if isinstance(d, dict): d = d[0]
        out.append(dict(dataset=ds, algo=algo, depth=depth, slice=str(s), **{m: float(d.loc[m, 0]) for m in M}))
    return out


R = []
for ds, d, orig_others, c2l_dm, c2l_orig in [
        ('d3 Moffitt2018', 'dataset1_merfish_moffitt2018', FM + 'fig3_main_realslices/metrics/', 'cell2location_dec2025_fig3', 'cell2location_dec2025_fig3_3k'),
        ('d4 Janesick2023', 'dataset12_xenium', FM + 'fig4a_main_realslices/', 'cell2location', 'cell2location')]:
    S = DS + d + '/results/simulations/'
    dm_multi, dm_single = S + 'v2_sparse_depthmatched/metrics_multislice_variabletranscr' + TAIL, S + 'v2_sparse_depthmatched/metrics_singleslice_variabletranscr' + TAIL
    o_multi = S + ('v2_sparse_default/' if d == 'dataset12_xenium' else 'v2_numaugment_test/out/') + 'metrics_multislice_variabletranscr' + TAIL
    o_single = S + 'v2_numaugment_test/out/metrics_singleslice_variabletranscr' + TAIL
    R += rows(dm_multi, ds, 'SpaDecoder', 'depth-matched') + rows(o_multi, ds, 'SpaDecoder', 'original')
    R += rows(dm_single, ds, 'SpaDecoder-SingleSlice', 'depth-matched') + rows(o_single, ds, 'SpaDecoder-SingleSlice', 'original')
    for algo, tag in [('CARD', 'CARD'), ('Cell2location', None), ('Tangram', 'tangram'), ('Tangramsc', 'tangramsc'), ('TACCO', 'tacco')]:
        dm = S + 'slice_warps_depthmatched/' + ST + (c2l_dm if tag is None else tag) + '.pickle'
        o = (S + 'slice_warps/' + ST + 'tacco.pickle') if algo == 'TACCO' else orig_others + ST + (c2l_orig if tag is None else tag) + '.pickle'
        R += rows(dm, ds, algo, 'depth-matched') + rows(o, ds, algo, 'original')
T = pd.DataFrame(R); T.to_csv(OUT + 'depthmatched_vs_original.csv', index=False)
S_ = T.groupby(['dataset', 'algo', 'depth'], sort=False)[M].mean().unstack('depth')
S_.to_csv(OUT + 'summary.csv')
pd.set_option('display.width', 200)
for ds in T.dataset.unique():
    print('=====', ds, '(mean over slices; n slices', T[T.dataset == ds].groupby(['algo', 'depth']).size().unique(), ')')
    print(S_.loc[ds].round(4).to_string())
