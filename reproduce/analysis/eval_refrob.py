#!/usr/bin/env python
"""Evaluation of the reference-robustness tests (make_refrob_references.py, run_refrob.py).
Per slice, spots averaged: RMSE, Pearson, JSD = eval_deconv3 definitions (code_v2_sparse/evaluations.py), missing truth types = 0.
For the depleted type (d3 Excitatory, d4 Macrophages), per slice over spots: RMSE, Pearson of predicted vs true proportion, and
bias = mean predicted - mean true proportion.
100 % condition: 'full' runs of run_refrob.py; d4 SpaDecoder = existing code_v2_sparse fit (v2_sparse_default). The d3 manuscript
fit is dense code_v2, which differs from code_v2_sparse by ~3.5 % RMSE, so it is not used as the control here. Slices are averaged first, then mean and s.d. over the 3 draws of the perturbation.
Outputs ref_robustness/: refrob_per_slice.csv, refrob_summary.csv, refrob_depth.{png,pdf}, refrob_state.{png,pdf}
Env: cell2location (reads numpy 1 and 2 pickles)."""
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
import os, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import entropy
plt.rcParams['pdf.fonttype'] = 42
ROOT = DATA_ROOT; B = ROOT + "spadecoder_v2_sims/ref_robustness/"
CFG = {"d3": ("dataset1_merfish_moffitt2018", "_normnolog_nov2024_1k", "Excitatory", "Moffitt2018"), "d4": ("dataset12_xenium", "_norm1knolog", "Macrophages", "Janesick2023")}
TOOLS = {"spadecoder": "SpaDecoder", "card": "CARD", "cell2location": "Cell2location", "tacco": "TACCO", "tangram": "Tangram", "tangramsc": "Tangram-sc"}
COL = dict(zip(TOOLS, ['#08519c', '#e6842a', '#3a923a', '#c03d3e', '#8d69b8', '#84584e']))
LEV = {"depth": [100, 50, 25], "state": [100, 50, 25, 10, 5, 1]}


def metrics(T, P, state):
    T = T.T.astype(float); ty = sorted(set(T.index) | set(P.index)); T = T.reindex(ty).fillna(0); assert list(T.columns) == list(P.columns)
    assert set(P.index) >= set(T.index[T.sum(1) > 0]), 'tool misses a type'
    P = P.reindex(ty); ok = ~P.isna().any(axis=0).to_numpy(); T = T.loc[:, ok]; P = P.loc[:, ok]
    t = (T / T.sum()).to_numpy(); p = (P / P.sum()).to_numpy(); m = (t + p) / 2; i = ty.index(state)
    tc, pc = t - t.mean(0), p - p.mean(0)
    return dict(RMSE=np.sqrt(((t - p) ** 2).mean(0)).mean(), PCC=np.nanmean((tc * pc).sum(0) / np.sqrt((tc ** 2).sum(0) * (pc ** 2).sum(0))),
                JSD=(entropy(p, m, axis=0) / 2 + entropy(t, m, axis=0) / 2).mean(), state_RMSE=np.sqrt(((t[i] - p[i]) ** 2).mean()),
                state_PCC=np.corrcoef(t[i], p[i])[0, 1] if p[i].std() > 0 else 0.0, state_bias=p[i].mean() - t[i].mean(),
                state_true=t[i].mean(), spots_missing=int((~ok).sum()))


rows = []
for ds, (d, suf, state, name) in CFG.items():
    R = ROOT + d + "/results/simulations/v2_numaugment_test/"
    L = pickle.load(open(R + "pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2" + suf + ".pickle", "rb"))["linear_0"][0]; L = {str(k): v for k, v in L.items()}
    for tool in TOOLS:
        for test, lv in LEV.items():
            for l in lv:
                for s in ([0] if l == 100 else [0, 1, 2]):
                    if l == 100 and tool == "spadecoder" and ds == "d4":
                        f = ROOT + d + "/results/simulations/v2_sparse_default/deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle"
                    else:
                        f = B + f"{ds}/{tool}/" + ("full" if l == 100 else f"{test}{l}_s{s}") + ".pickle"
                    if not os.path.exists(f):
                        continue
                    D = pickle.load(open(f, "rb"))
                    for k, ad in L.items():
                        P = D[k] if k in D else D[int(k)]
                        if isinstance(P, dict):
                            P = P[0].copy(); P.columns = list(ad.obs_names)
                        rows.append(dict(dataset=ds, tool=tool, test=test, level=l, seed=s, slice=k, **metrics(ad.obs, P, state)))
X = pd.DataFrame(rows); X.to_csv(B + "refrob_per_slice.csv", index=False)
M = ['RMSE', 'PCC', 'JSD', 'state_RMSE', 'state_PCC', 'state_bias', 'state_true', 'spots_missing']
G = X.groupby(['dataset', 'test', 'tool', 'level', 'seed'])[M].mean().reset_index()
Y = G.groupby(['dataset', 'test', 'tool', 'level'])[M].agg(['mean', 'std']); Y.columns = ['_'.join(c) for c in Y.columns]
Y['n_draws'] = G.groupby(['dataset', 'test', 'tool', 'level']).size(); Y = Y.reset_index()
full = Y[Y.level == 100].set_index(['dataset', 'test', 'tool'])
for m in ['RMSE', 'PCC', 'JSD', 'state_RMSE', 'state_PCC']:
    b = [full[m + '_mean'].get(tuple(k), np.nan) for k in Y[['dataset', 'test', 'tool']].to_numpy()]; Y[m + '_pct_change'] = 100 * (Y[m + '_mean'] - b) / np.abs(b)
Y.to_csv(B + "refrob_summary.csv", index=False)
for test, ms in {"depth": ['RMSE', 'PCC', 'JSD'], "state": ['RMSE', 'PCC', 'JSD', 'state_RMSE', 'state_PCC', 'state_bias']}.items():
    dss = [d for d in CFG if d in set(Y[Y.level < 100].dataset)]
    if not dss:
        continue
    fig, axs = plt.subplots(len(dss), len(ms), figsize=(3.1 * len(ms), 3.1 * len(dss)), squeeze=False, constrained_layout=True)
    for r, ds in enumerate(dss):
        for a, m in zip(axs[r], ms):
            for tool, lab in TOOLS.items():
                g = Y[(Y.dataset == ds) & (Y.test == test) & (Y.tool == tool)].sort_values('level', ascending=False); x = [LEV[test].index(v) for v in g.level]
                a.errorbar(x, g[m + '_mean'], yerr=g[m + '_std'].fillna(0), marker='o', ms=4, lw=2 if tool == 'spadecoder' else 1.2, color=COL[tool], label=lab, capsize=2)
            a.set_xticks(range(len(LEV[test])), LEV[test]); a.set_title(CFG[ds][3], fontsize=9)
            a.set_xlabel('Reference counts retained (%)' if test == 'depth' else f'{CFG[ds][2]} reference cells retained (%)')
            a.set_ylabel(m if not m.startswith('state') else {'state_RMSE': f'RMSE, {CFG[ds][2]}', 'state_PCC': f'PCC across spots, {CFG[ds][2]}', 'state_bias': f'Predicted - true proportion, {CFG[ds][2]}'}[m])
            if m == 'state_bias': a.axhline(0, color='.6', lw=1)
    h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=6, frameon=False)
    for e in ('png', 'pdf'): fig.savefig(B + f"refrob_{test}.{e}", dpi=300, bbox_inches='tight')
    plt.close(fig)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print(Y[['dataset', 'test', 'tool', 'level', 'n_draws', 'RMSE_mean', 'RMSE_std', 'RMSE_pct_change', 'PCC_mean', 'JSD_mean', 'state_RMSE_mean', 'state_PCC_mean', 'state_bias_mean', 'state_true_mean', 'spots_missing_mean']].sort_values(['dataset', 'test', 'tool', 'level'], ascending=[True, True, True, False]).round(4).to_string(index=False))
