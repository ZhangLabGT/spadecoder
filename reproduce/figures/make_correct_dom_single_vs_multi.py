#!/usr/bin/env python
"""Correct-dominant-cell-type maps, single-slice vs multi-slice SpaDecoder (code_v2 settings), in the style of Supp Fig 5d.
Same eval_perspot definition and plot settings as figures_s5d.ipynb / make_figs5d_correct_dom_codev2.py:
  correct_dom_<method>...            0/1 correct dominant cell type, viridis
  ..._SingleSlice..._diff_from_spadecoder   multi minus single: +1 red (only multi correct), -1 blue (only single), 0 lightgray
Simulations (Nswaps 2): all slices scored, Sim 7 maps drawn (slice used in the published panel). Real (d3, d4): every section drawn.
Marker size is 50 as in the original, except d4 (20) because its 2-3k spots would overlap.
Existing deconvolution outputs only. Outputs: ../fig2_supp5_single_vs_multi_correct_dom/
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
import scanpy as sc
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
OUT = FIGS_ROOT + "fig2_supp5_single_vs_multi_correct_dom/"
D = DATA_ROOT + ""
sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
plt.rcParams['pdf.fonttype'] = 42
MODES = {'SpaDecoder': 'multislice', 'SpaDecoder-SingleSlice': 'singleslice'}
SIMS = [('Moffitt2018_sim', 'dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k'),
        ('Choi2023_sim', 'dataset2_merfish_retina_2022', '_norm1knolog'),
        ('Haviv2025_sim', 'dataset9_xenuim', '_norm1knolog')]
REALS = [('Moffitt2018_real_d3', 'dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k', 50),
         ('Janesick2023_real_d4', 'dataset12_xenium', '_norm1knolog', 20)]
B = 'sptsz_50_nneigh_10_nbdswaps_2'


def one(pattern):
    f = glob.glob(pattern); assert len(f) == 1, (pattern, f)
    return pickle.load(open(f[0], 'rb'))


def load(ds, suf, real):
    b = D + ds + '/results/simulations/'
    if real:
        b += 'v2_numaugment_test/'
        truth = one(b + f'pickles/multi_slice_simulated_{B}{suf}.pickle')['linear_0'][0]
        truth = {(str(r), 0): a for r, a in truth.items()}
        pat = b + 'out/deconv_{}_variabletranscr_' + B + '_partesting_parlambda_0.0_*_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle'
    else:
        t = one(b + f'pickles/multi_slice_simulated_{B}{suf}.pickle')['linear_0']
        truth = {(str(r), s): a for s in t for r, a in t[s].items()}
        pat = b + 'slice_warps_v2/deconv_{}_variabletranscr_' + B + '_partesting_parlambda_0.0_*_num_augment_20_realalign_moscot_sc_sim.pickle'
    return truth, {m: one(pat.format(k)) for m, k in MODES.items()}


def correct(gt, res):                    # figures_s5d.ipynb eval_perspot, correct_dom part
    gt = gt.T; res = res.copy()
    assert res.shape[1] == gt.shape[1] and set(res.index) == set(gt.index)
    assert np.isfinite(res.values).all()
    res.columns = gt.columns
    res = res.loc[gt.index]
    return (res.idxmax() == gt.idxmax()).astype(int)


def draw(path, title, xy, values, s, diff):
    fig, ax = plt.subplots(figsize=(6, 6))
    if diff:
        ax.scatter(xy[:, 0], xy[:, 1], c=values.map({-1: "blue", 0: "lightgray", 1: "red"}), s=s, edgecolor='black', linewidth=0.3)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], c=values.values, cmap='viridis', s=s, vmin=0, vmax=1, edgecolor='black', linewidth=0.3)
        sm = ScalarMappable(cmap='viridis', norm=Normalize(0, 1)); sm.set_array([])
        fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04).set_label('correct_dom', fontsize=12)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=16)
    plt.tight_layout(); fig.patch.set_facecolor('white')
    fig.savefig(path + '.pdf', dpi=1200, bbox_inches='tight', facecolor='white')
    fig.savefig(path + '.png', dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)


rows = []
for name, ds, suf, size, real in [(*x, 50, False) for x in SIMS] + [(*x, True) for x in REALS]:
    truth, res = load(ds, suf, real)
    os.makedirs(OUT + name, exist_ok=True)
    assert set(res['SpaDecoder']) == set(res['SpaDecoder-SingleSlice'])
    skipped = sorted({r for r, _ in truth} - set(res['SpaDecoder']))      # Choi: 18 small samples were never deconvolved
    print(name, 'samples without deconvolution in either mode:', skipped)
    for (r, s), a in truth.items():
        if r not in res['SpaDecoder']: continue
        types = list(res['SpaDecoder'][r][s].index)
        gt = a.obs.reindex(columns=types, fill_value=0.0).astype(float)
        c = {m: correct(gt, res[m][r][s]) for m in MODES}
        d = c['SpaDecoder'] - c['SpaDecoder-SingleSlice']
        v = np.sort(gt.values, axis=1)
        rows.append(dict(dataset=name, sample=r, sim=s, n_spots=len(d), multi_correct=c['SpaDecoder'].sum(),
                         single_correct=c['SpaDecoder-SingleSlice'].sum(), only_multi=(d == 1).sum(), only_single=(d == -1).sum(),
                         tied_truth=(v[:, -1] == v[:, -2]).sum()))
        if real or s == 7:
            tag = f'Sample:{r}' + ('' if real else f'Sim:{s}')
            xy = np.asarray(a.obsm['spatial'])
            for m in MODES: draw(f'{OUT}{name}/correct_dom_{m}{tag}', m + tag, xy, c[m], size, False)
            draw(f'{OUT}{name}/correct_dom_SpaDecoder-SingleSlice{tag}_diff_from_spadecoder', 'SpaDecoder-SingleSlice' + tag, xy, d, size, True)
    print('done', name, flush=True)
t = pd.DataFrame(rows); t.to_csv(OUT + 'correct_dom_per_slice.csv', index=False)
t['slices_better'] = t.multi_correct > t.single_correct
t['slices_worse'] = t.multi_correct < t.single_correct
t['n_slices'] = 1
g = t.drop(columns=['sample', 'sim']).groupby('dataset', sort=False).sum()
g['single_pct'] = 100 * g.single_correct / g.n_spots; g['multi_pct'] = 100 * g.multi_correct / g.n_spots
g['diff_pts'] = g.multi_pct - g.single_pct
g.round(2).to_csv(OUT + 'correct_dom_summary.csv'); print(g.round(2).T.to_string())
x = t[(t.sim == 7) | t.dataset.str.contains('real')]
print(x.drop(columns=['slices_better', 'slices_worse', 'n_slices']).to_string())
