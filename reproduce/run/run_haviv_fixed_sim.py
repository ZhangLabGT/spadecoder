#!/usr/bin/env python
"""Haviv2025 (dataset9) Nswap 2, real sample 0: SpaDecoder with a FIXED spatial neighbourhood (fixed_nn = 10/20/30
nearest spots, code_v2 get_fixed_bw) for selected simulated slices only (Supp Fig 5d correct_dom maps, Sample 0 Sim 7).

Settings as the code_v2 runs (lambda 0, 500 iterations, no early stopping, single-cell start = log(cluster props),
multislice, bandwidth 0.01, min_wt 1e-4, K = 20 imputed slices per side, kernel3d_bw_slices 8, moscot); only the
neighbourhood kernel differs (fixed instead of variabletranscr).
  * alignment: the cached moscot alignment the code_v2 Haviv run used
    (pickles/moscot_{align,alignorig}_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog_sample_0_sim.pickle)
  * kernel: code_v2_sparse.processing_for_model.get_fixed_bw (same as code_v2), converted to neighbour lists
  * fit: code_v2_sparse (imputed slices merged at their weighted mean), as run_sim_sparse.py
Output: ../dataset9_xenuim/results/simulations/slice_warps_v2_sparse/
  deconv_multislice_fixed_nspatialneigh_<nn>_sptsz_50_nneigh_10_nbdswaps_2_..._sim<s>_{sc,cluster}.pickle  {'0': {sim: df}}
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
import os, sys, time, pickle, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--fixed_nn", type=int, required=True)
ap.add_argument("--sims", type=int, nargs="+", default=[7])
ap.add_argument("--gpu_batch", type=int, default=128)
a = ap.parse_args()

ROOT = DATA_ROOT
D = ROOT + "dataset9_xenuim/"
PK = D + "results/simulations/pickles/"
OUT = D + "results/simulations/slice_warps_v2_sparse/"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
import torch
import spadecoder.code as S
from spadecoder.code.sparse_ops import ADJ_MIN_3DWT
import spadecoder.code.processing_for_model as PM
from spadecoder.code.sparse_ops import SparseKernel
import scanpy as sc
dev = S.device
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
K_AUG, REAL = 20, '0'

adata_scrna = sc.read(D + "data/scrna_ref_norm1knolog.h5ad")
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, "cell_type")
ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key="cell_type")
ct_identity_bulk = pd.DataFrame(np.diag(ct_props), index=list(ct_props.index), columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = adata_scrna.to_df().T

L = pickle.load(open(PK + "multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog.pickle", "rb"))["linear_0"]
slice_order = sorted(int(e) for e in L.keys())
slice_list = [L[s][REAL] for s in slice_order]
Palign_dis = pickle.load(open(PK + "moscot_align_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog_sample_0_sim.pickle", "rb"))
Palign_orig = pickle.load(open(PK + "moscot_alignorig_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog_sample_0_sim.pickle", "rb"))
log("data loaded; alignment pairs", len(Palign_dis))

kernel_dense = PM.get_fixed_bw(slice_order, slice_list, 'multislice', fixed_bw=0.01, fixed_nn=a.fixed_nn, Palign_dis=Palign_dis,
                               min_wt=0.0001, method='moscot', gt_align=False)
log("fixed kernel done")


def to_sparse(W):
    W = torch.as_tensor(np.asarray(W), dtype=torch.float32, device=dev)
    nz = W != 0
    M = max(int(nz.sum(dim=0).max().item()), 1)
    order = torch.argsort((~nz).to(torch.int8), dim=0, stable=True)[:M]        # nonzero rows first, ascending index
    return SparseKernel.from_entries(order, torch.gather(W, 0, order), W.shape[0])


extra = PM.impute_slices(Palign_orig, slice_list, slice_order, num_mid=K_AUG, chunk_size=500, key_name='linear_0')
log("imputation done")
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=False,
              batch_sz=100)
sigma = int(8 / 2) / 2.0
n_sl = len(slice_order)
out = {'cluster': {REAL: {}}, 'sc': {REAL: {}}}
for t in a.sims:
    tgt = str(slice_order[t]); seq = []
    if t != 0:
        src = str(slice_order[t - 1])
        seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(K_AUG)]
    seq.append(('real', t, tgt + '_' + tgt))
    if t != n_sl - 1:
        src = str(slice_order[t + 1])
        seq += [('imp', (src, tgt, str(i)), None) for i in reversed(range(K_AUG))]
        seq.append(('real', t + 1, src + '_' + tgt))
    sidx = 0 if t == 0 else (len(seq) - 1 if t == n_sl - 1 else int(len(seq) / 2))
    w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
    ads, kers, wts, imp_X, imp_w = [], [], [], [], []
    for (kind, pay, kkey), wj in zip(seq, w):
        if kind == 'real':
            if pay != t and wj < ADJ_MIN_3DWT:
                continue   # real adjacent slice with negligible 3D weight (< 1e-4): dropped (code_v2_sparse default, 2026-12-18)
            if pay == t:
                sidx_new = len(ads)
            ads.append(slice_list[pay]); wts.append(wj); kers.append(to_sparse(kernel_dense[kkey]))
        else:
            imp_X.append(extra[pay]); imp_w.append(wj)
    if imp_X:
        ad_m, Wm = S.merge_imputed_slices(slice_list[t], imp_X, imp_w)
        ads.append(ad_m); kers.append(SparseKernel.identity(slice_list[t].shape[0])); wts.append(Wm)
    wts = torch.tensor(np.array(wts))
    d_cl, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, Bbulk, ct_identity_bulk, adj_wts=wts, kernel_wt_list=kers,
                                               cell_mode='cluster', **common)
    d_sc, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl, adj_wts=wts,
                                               kernel_wt_list=kers, cell_mode='sc', **common)
    out['cluster'][REAL][slice_order[t]], out['sc'][REAL][slice_order[t]] = d_cl, d_sc
    m, _ = S.eval_deconv3(L[slice_order[t]][REAL].obs, d_sc)
    log(f"fixed {a.fixed_nn} sim {t}: sc", m.round(4).to_dict())

stem = ('multislice_fixed_nspatialneigh_' + str(a.fixed_nn) + '_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01'
        '_nbdtype_fixed_gtalign_False_augment_True_kernel3d_bw_slices_8_num_augment_20_realalign_moscot_sim' + '_'.join(map(str, a.sims)))
for k in ['sc', 'cluster']:
    pickle.dump(out[k], open(OUT + 'deconv_' + stem + '_' + k + '.pickle', 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
log("written", OUT + 'deconv_' + stem + '_{sc,cluster}.pickle')
