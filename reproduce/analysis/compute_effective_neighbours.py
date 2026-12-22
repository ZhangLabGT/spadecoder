#!/usr/bin/env python
"""Effective neighbourhood of each spot in the default SpaDecoder multislice model (K=20 imputed slices per side,
kernel3d_bw_slices 8 -> sigma 2). Simulations (Moffitt2018, Choi2023, Haviv2025) at Nswaps 2 and 50, and real data
d3 (Moffitt2018, 12 sections), d4 (Janesick, 2 sections), thymus (4 sections). Kernels and plans are the cached ones the
runs used (no recomputation).
For target spot j of slice t the model combines, with normalised 3D weights w (stack [prev real, 20 imputed, target,
20 imputed, next real]):
  * within-slice LSTA kernel column K_tt[:, j]                                   weight w_target
  * imputed slice i (identity kernel): (1 - t_i) * P_src[:, j]^T X_src + t_i * c_j x_j, t_i = (i+1)/21, c_j = colsum
      (impute_slices); per spot the coefficients are normalised by c_j, so the target spot j itself gets
      sum_i w_i t_i and adjacent-slice spots s get sum_i w_i (1 - t_i) P_src[s, j] / c_j
  * real adjacent slice LSTA kernel K_st[:, j]: 3D weight ~2e-25 (< 1e-4), dropped (code_v2_sparse default)
Per spot: weights over target + adjacent spots normalised to sum 1 (p); ESS = 1 / sum p^2 (spot itself included);
n other spots with p >= 0.01 (within-slice / adjacent-slice); n other spots with p > 1e-6; weight share of each source.
Output: ../fig2_supp4_effective_neighbours/effective_neighbours_per_spot.csv"""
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
import os, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
R = DATA_ROOT + ""
OUT = FIGS_ROOT + "fig2_supp4_effective_neighbours/"
os.makedirs(OUT, exist_ok=True)
K_AUG, SIGMA, NZ, THR, ADJ_MIN = 20, 2.0, 1e-6, 0.01, 1e-4
THR2 = 1e-4                       # second neighbour-weight cutoff
import sys
ONLY_REAL = '--only-real' in sys.argv  # real datasets only -> effective_neighbours_per_spot_real.csv


def L(p): return pickle.load(open(p, 'rb'))


def dense(k):
    if isinstance(k, dict) and 'idx' in k:                       # SparseKernel numpy dump: idx/val (max_nb x n_tgt)
        M = np.zeros((k['n_src'], k['idx'].shape[1]))
        cols = np.broadcast_to(np.arange(k['idx'].shape[1]), k['idx'].shape)
        np.add.at(M, (k['idx'].ravel(), cols.ravel()), k['val'].ravel())
        return M
    return np.asarray(k, float)


def sims(folder, suf, nsw):
    pk = R + folder + '/results/simulations/pickles/'
    kern = L(pk + f'kernel_wt_sptsz_50_nneigh_10_nbdswaps_{nsw}_parbw_0.01{suf}_moscot_multislice_variabletranscr_gtalign_False_sim.pickle')
    plans = L(pk + f'moscot_alignorig_sptsz_50_nneigh_10_nbdswaps_{nsw}{suf}_sim.pickle')
    return [(r, sorted({k.split('_')[1] for k in kern[r]}, key=int), kern[r], plans[r]) for r in kern if r in plans]


def real(folder, kfile, pfile):
    pk = R + folder + '/results/simulations/v2_numaugment_test/pickles/'
    kern, plans = L(pk + kfile), L(pk + pfile)
    return [('real', sorted({k.split('_')[1] for k in kern}, key=int), kern, plans)]


def thymus():
    x = L(R + 'dataset11_thymus_curated_TECsubsets/results/simulations/slice_warps_v2_sparse/kernel_align_sparse.pickle')
    return [('real', ['16thpcw', '17thpcw', '18thpcw', '19thpcw'], x['kernel'], x['Palign_orig'])]


SETS = [('Moffitt2018', 'Sim, Nswaps 2', lambda: sims('dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k', 2)),
        ('Moffitt2018', 'Sim, Nswaps 50', lambda: sims('dataset1_merfish_moffitt2018', '_normnolog_nov2024_1k', 50)),
        ('Choi2023', 'Sim, Nswaps 2', lambda: sims('dataset2_merfish_retina_2022', '_norm1knolog', 2)),
        ('Choi2023', 'Sim, Nswaps 50', lambda: sims('dataset2_merfish_retina_2022', '_norm1knolog', 50)),
        ('Haviv2025', 'Sim, Nswaps 2', lambda: sims('dataset9_xenuim', '_norm1knolog', 2)),
        ('Haviv2025', 'Sim, Nswaps 50', lambda: sims('dataset9_xenuim', '_norm1knolog', 50)),
        ('Moffitt2018', 'Real, 12 sections', lambda: real('dataset1_merfish_moffitt2018',
            'kernel_wt_fastcache_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k_moscot_multislice_variabletranscr_parbw_0.01_minwt_0.0001_nspaneigh_1-29_nsim_1000_pval_0.05_seed_0_permbatch_2_gtalign_False_data_3dd8578156ac.pickle',
            'moscot_alignorig_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k.pickle')),
        ('Janesick2023', 'Real, 2 sections', lambda: real('dataset12_xenium',
            'kernel_wt_fastcache_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog_moscot_multislice_variabletranscr_parbw_0.01_minwt_0.0001_nspaneigh_1-29_nsim_1000_pval_0.05_seed_0_permbatch_2_gtalign_False_data_25ad75486a77.pickle',
            'moscot_alignorig_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog.pickle')),
        ('Thymus', 'Real, 4 sections', thymus)]


def stack_weights(n_sl, t):
    seq = []
    if t > 0: seq += [('real', -1, None)] + [('imp', -1, i) for i in range(K_AUG)]
    seq.append(('tgt', 0, None))
    if t < n_sl - 1: seq += [('imp', 1, i) for i in reversed(range(K_AUG))] + [('real', 1, None)]
    sidx = [k for k, s in enumerate(seq) if s[0] == 'tgt'][0]
    w = np.exp(-0.5 * ((np.arange(len(seq)) - sidx) / SIGMA) ** 2); w /= w.sum()
    return list(zip(seq, w))


rows = []
for name, setting, loader in SETS:
    if ONLY_REAL and not setting.startswith('Real'): continue
    for r, order, kern, plans in loader():
        n_sl = len(order)
        for t, tn in enumerate(order):
            Ktt = dense(kern[f'{tn}_{tn}']); n = Ktt.shape[0]
            sw = stack_weights(n_sl, t)
            w_t = [w for (kd, _, _), w in sw if kd == 'tgt'][0]
            tgt_self = np.zeros(n); adj = {}
            for (kind, side, i), w in sw:
                if kind == 'tgt': continue
                sn = order[t + side]
                if kind == 'imp':
                    ti = (i + 1) / (K_AUG + 1)
                    P = dense(plans[(sn, tn)]); P = P / np.maximum(P.sum(0, keepdims=True), 1e-300)
                    tgt_self += w * ti
                    adj[sn] = adj.get(sn, 0) + w * (1 - ti) * P
                elif w >= ADJ_MIN:
                    raise ValueError('adjacent real slice weight above threshold')
            for j in range(n):
                vt = w_t * Ktt[:, j].copy(); vt[j] += tgt_self[j]
                p = np.concatenate([vt] + [adj[s][:, j] for s in adj]); tot = p.sum(); p = p / tot
                q = p.copy(); q[j] = 0
                rows.append(dict(dataset=name, setting=setting, replicate=r, slice=tn, spot=j, edge=t in (0, n_sl - 1),
                                 ess=1.0 / (p ** 2).sum(), n_ge_0p01=int((q >= THR).sum()), n_nonzero=int((q > NZ).sum()),
                                 n_within_ge_0p01=int((q[:n] >= THR).sum()), n_adjacent_ge_0p01=int((q[n:] >= THR).sum()),
                                 n_ge_1em4=int((q >= THR2).sum()), n_within_ge_1em4=int((q[:n] >= THR2).sum()),
                                 n_adjacent_ge_1em4=int((q[n:] >= THR2).sum()),
                                 share_within_self=w_t * Ktt[j, j] / tot,
                                 share_within_other=w_t * (Ktt[:, j].sum() - Ktt[j, j]) / tot,
                                 share_imputed_self=tgt_self[j] / tot,
                                 share_adjacent_via_imputed=sum(adj[s][:, j].sum() for s in adj) / tot))
    print(name, setting, 'spots', sum(1 for x in rows if x['dataset'] == name and x['setting'] == setting), flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT + ('effective_neighbours_per_spot_real.csv' if ONLY_REAL else 'effective_neighbours_per_spot.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
g = df.groupby(['dataset', 'setting'], sort=False)
print(g[['ess', 'n_ge_0p01', 'n_within_ge_0p01', 'n_adjacent_ge_0p01', 'n_ge_1em4', 'n_within_ge_1em4', 'n_adjacent_ge_1em4', 'n_nonzero']].median())
print(g[['n_ge_1em4', 'n_within_ge_1em4', 'n_adjacent_ge_1em4']].quantile([0.25, 0.75]).unstack())
print(g['ess'].quantile([0.25, 0.75]).unstack().round(3))
print(g[[c for c in df if c.startswith('share')]].mean().round(4))
