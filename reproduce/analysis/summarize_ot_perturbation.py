#!/usr/bin/env python
"""Summary of run_ot_perturbation_{real,d4}.py. Run in the cell2location env (-s): some baseline pickles are numpy 2.
control = multi-slice SpaDecoder with the fitted plan (existing results - d3: v2_numaugment_test/out (code_v2), d4: v2_sparse_default).
Per target section: RMSE / Pearson / JSD over spots (RMSE, JSD as eval_deconv3: per spot, then averaged), all spots and only spots whose
plan changed; averaged over random draws, then over sections. gain kept = (single - perturbed) / (single - control), on section means.
Outputs: ot_perturbation_figs/{per_section,summary,baselines,plans}_<dataset>.csv
Usage: python summarize_ot_perturbation.py d3 d4"""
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
import sys, os, glob, pickle, warnings
import numpy as np, pandas as pd; warnings.filterwarnings('ignore')
ROOT = DATA_ROOT; OUT = ROOT + 'spadecoder_v2_sims/ot_perturbation_figs/'; os.makedirs(OUT, exist_ok=True)
B = 'sptsz_50_nneigh_10_nbdswaps_2'
CFG = {'d3': ('dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k', {'CARD': 'FIG3/%s_CARD', 'TACCO': '%s_tacco', 'Tangram': 'FIG3/%s_tangram',
              'Tangram-sc': 'FIG3/%s_tangramsc', 'cell2location': 'FIG3/%s_cell2location_dec2025_fig3_3k'}),
       'd4': ('dataset12_xenium', '_norm1knolog', {'CARD': 'FIG4/%s_CARD', 'TACCO': '%s_tacco', 'Tangram': 'FIG4/%s_tangram', 'Tangram-sc': 'FIG4/%s_tangramsc', 'cell2location': 'FIG4/%s_cell2location'})}


def spot(truth, x):
    """truth, x: types x spots -> per-spot rmse, pearson, jsd"""
    a, b = truth / truth.sum(0), x / x.sum(0); m = (a + b) / 2
    kl = lambda p: np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / m), 0).sum(0)
    az, bz = a - a.mean(0), b - b.mean(0)
    return np.sqrt(((a - b) ** 2).mean(0)), (az * bz).sum(0) / np.sqrt((az ** 2).sum(0) * (bz ** 2).sum(0)), (kl(a) + kl(b)) / 2


for ds in (sys.argv[1:] or ['d3', 'd4']):
    d, suf, base = CFG[ds]; SIM = ROOT + d + '/results/simulations/'
    L = pickle.load(open(SIM + f'v2_numaugment_test/pickles/multi_slice_simulated_{B}{suf}.pickle', 'rb'))['linear_0'][0]; ks = sorted(L, key=int)
    S = {int(os.path.basename(f)[4:-7]): pickle.load(open(f, 'rb')) for f in sorted(glob.glob(SIM + 'ot_perturbation/seed*.pickle'))}; types = S[min(S)]['types']
    truth = [L[k].obs.reindex(columns=types, fill_value=0.0).to_numpy(float).T for k in ks]
    f = glob.glob(SIM + 'v2_numaugment_test/out/deconv_singleslice_variabletranscr_*num_augment_20_nspatialneigh_10_*_sc.pickle'); assert len(f) == 1, f
    sg = pickle.load(open(f[0], 'rb')); single = [sg[str(k)][0].loc[types].to_numpy() for k in ks]
    cf = SIM + 'ot_perturbation/control.pickle'; C = pickle.load(open(cf, 'rb')) if os.path.exists(cf) else S[min(S)]['pred']
    ctrl = [np.asarray(C[(t, 'control', 0.0)]) for t in range(len(ks))]; rows = []
    M1, M0 = [spot(truth[t], single[t]) for t in range(len(ks))], [spot(truth[t], ctrl[t]) for t in range(len(ks))]
    for seed, r in S.items():
        for (t, mode, s), x in r['pred'].items():
            if mode == 'control':
                continue
            ch = r['changed'][(t, mode, s)]; y = ctrl[t].copy(); y[:, ch] = x[:, ch]; m = spot(truth[t], y)
            o = dict(dataset=ds, seed=seed, section=str(ks[t]), mode=mode, strength=s, frac_spots_changed=ch.mean(), mean_abs_change=np.abs(y - ctrl[t])[:, ch].mean(),
                     pct_spots_worse_than_control=100 * (m[0][ch] > M0[t][0][ch]).mean())
            for nm, v, v0, v1 in zip(('rmse', 'corr', 'jsd'), m, M0[t], M1[t]):
                o.update({nm: np.nanmean(v), nm + '_control': np.nanmean(v0), nm + '_single': np.nanmean(v1),
                          nm + '_changed': np.nanmean(v[ch]), nm + '_changed_control': np.nanmean(v0[ch]), nm + '_changed_single': np.nanmean(v1[ch])})
            rows.append(o)
    T = pd.DataFrame(rows); T.to_csv(OUT + f'per_section_{ds}.csv', index=False)
    G = T.groupby(['mode', 'strength', 'section']).mean(numeric_only=True).drop(columns='seed'); Z = G.groupby(['mode', 'strength']).mean()
    for p in ('', '_changed'):
        Z['gain_kept_pct' + p] = 100 * (Z[f'rmse{p}_single'] - Z['rmse' + p]) / (Z[f'rmse{p}_single'] - Z[f'rmse{p}_control'])
    Z['sections_better_than_single'] = (G.rmse < G.rmse_single).groupby(['mode', 'strength']).sum(); Z['n_sections'] = len(ks); Z['n_draws'] = len(S)
    Z['rmse_sd_over_draws'] = T.groupby(['mode', 'strength', 'seed']).rmse.mean().groupby(['mode', 'strength']).std()
    Z.to_csv(OUT + f'summary_{ds}.csv'); print(f'\n=== {ds}: {len(ks)} sections, draws {list(S)}'); print(Z.T.round(5).to_string())
    pl = pd.concat([r['plans'] for r in S.values()]); pl.to_csv(OUT + f'plans_{ds}.csv', index=False)
    print(pl.groupby(['mode', 'requested'])[['achieved', 'marginal_err', 'radius', 'cross_region_fitted', 'cross_region_perturbed', 'partner_shift_steps', 'targets_touched']].agg(['mean', 'max']).round(3).T.to_string())
    b = {'SpaDecoder multi-slice': [np.mean([np.nanmean(m[i]) for m in M0]) for i in range(3)], 'SpaDecoder single-slice': [np.mean([np.nanmean(m[i]) for m in M1]) for i in range(3)]}
    for nm, pth in base.items():
        p = pth % ('metrics_st1_' + B) + '.pickle'   # FIG3/FIG4: the copies the manuscript figures were plotted from
        for tag, fig in (('FIG3/', 'fig3'), ('FIG4/', 'fig4a')):
            p = p.replace(tag, ROOT + f'../files_for_manuscript/{fig}_main_realslices/metrics/')
        x = pickle.load(open(p if p.startswith('/') else SIM + 'slice_warps/' + p, 'rb')); x = x.get('linear_0', x)
        get = lambda k: x[k] if k in x else x[type(list(x)[0])(k)]
        b[nm] = [np.mean([float(get(k).loc[i, 0]) for k in ks]) for i in ('orig_rmse_avg', 'avg_corr_pe_avg', 'avg_jsd_avg')]
    b = pd.DataFrame(b, index=['rmse', 'corr', 'jsd']).T; b.to_csv(OUT + f'baselines_{ds}.csv'); print(b.round(4).to_string())
