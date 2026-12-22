#!/usr/bin/env python
"""[noadjLSTA ablation, copy of run_realslices_sparse.py] Two arms fitted with the SAME kernels and imputed slices:
  default : stack = prev real (LSTA kernel), K imputed, target, K imputed, next real (LSTA kernel)  [= run_realslices_sparse.py]
  noadj   : same stack with the two real adjacent slices (and their adjacent-slice LSTA kernels) removed; other 3D weights unchanged
At K=20 / bw3d 8 the real adjacent slices have 3D weight ~2e-25, so the arms should agree.
Output: <dataset>/results/simulations/v2_sparse_noadjLSTA/ (deconv_/metrics_<arm>_..., weights_<arm>.pickle)

Original docstring:
Dataset 3 (dataset1_merfish_moffitt2018, nogtalign pipeline, 12 real slices) and dataset 4 (dataset12_xenium) with
code_v2_sparse, multislice, variabletranscr kernel, for the bandwidth hyperparameter test (Supp Fig 10b remake).

Same settings as the dense code_v2 runners (dataset1 .../run_dataset_spadecoder_nogtalign_V2.py, dataset12
.../run_dataset_spadecoder_V2.py): lambda 0, 500 Adam iterations, no early stopping, sc start = log(cluster props),
N 50, nneigh 10, Nswap 2, min_wt 1e-4, K = 20 imputed slices per side, kernel3d_bw_slices 8, moscot,
ct_identity_bulk = identity (as those runners), variabletranscr kernel 1-29 neighbours, 1000 permutations, batch 2, p 0.05.
Inputs = exactly those of the code_v2 baseline (results/simulations/v2_numaugment_test/pickles/, read only):
  multi_slice_simulated_..., moscot_align_/moscot_alignorig_... (cached alignment) and the K = 20 imputed slices
  impute_path_..._parbw_0.01_..._numaugment_20.pickle (imputation does not depend on the bandwidth).
Only --bandwidth changes (Gaussian kernel width = bandwidth x median spatial distance).
Implementation: neighbour-list kernels (get_variabletranscr_bw_sparse) + code_v2_sparse fit, imputed slices merged.
Output: <dataset>/results/simulations/v2_sparse_bandwidth/
  {deconv,metrics}_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2<partesting>_realalign_moscot_{sc,cluster}.pickle
  dict slice -> {0: df}, as the dense runners.
Usage: CUDA_VISIBLE_DEVICES=0 python run_realslices_sparse.py --dataset d3 --bandwidth 0.1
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
ap.add_argument("--dataset", required=True, choices=["d3", "d4"])
ap.add_argument("--bandwidth", type=float, default=0.01)
ap.add_argument("--gpu_batch", type=int, default=128)
ap.add_argument("--num_augment", type=int, default=20, help="K imputed slices per side (cached imputation of the code_v2 K ablation); 0 = no imputation (prev/target/next real slices only)")
ap.add_argument("--bw3d", type=int, nargs="+", default=[8], help="kernel3d_bw_slices values, fitted with the same kernel")
ap.add_argument("--out", default="v2_sparse_noadjLSTA", help="output folder under results/simulations/")
a = ap.parse_args()

ROOT = DATA_ROOT
CFG = {"d3": dict(dir="dataset1_merfish_moffitt2018", scrna="scrna_ref_normnolog_nov2024_1k.h5ad", suffix="_normnolog_nov2024_1k",
                  key="Cell class (determined from clustering of all cells)"),
       "d4": dict(dir="dataset12_xenium", scrna="scrna_ref_norm1knolog.h5ad", suffix="_norm1knolog", key="Anno")}[a.dataset]
D = ROOT + CFG["dir"] + "/"
PK = D + "results/simulations/v2_numaugment_test/pickles/"
OUT = D + "results/simulations/" + a.out + "/"
os.makedirs(OUT, exist_ok=True)
K_AUG, KEYNAME, SUF = a.num_augment, "linear_0", CFG["suffix"]

sys.path.insert(0, ROOT)
import torch
import spadecoder.code as S
import spadecoder.code.processing_for_model as PM
from spadecoder.code.evaluations import eval_deconv3
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
import scanpy as sc
dev = S.device
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
log("device", dev, "dataset", a.dataset, CFG["dir"], "bandwidth", a.bandwidth, "K", K_AUG, "bw3d", a.bw3d, "out", OUT)

def stem_of(b3):
    return ('multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_' + str(a.bandwidth) +
            '_nbdtype_variabletranscr_gtalign_False_augment_' + str(K_AUG > 0) + '_kernel3d_bw_slices_' + str(b3) + '_num_augment_' + str(K_AUG) +
            '_nspatialneigh_10_realalign_moscot')
ARMS = ['default', 'noadj']
BW3D = [b3 for b3 in a.bw3d if not all(os.path.exists(OUT + 'metrics_' + arm + '_' + stem_of(b3) + '_sc.pickle') for arm in ARMS)]
if not BW3D:
    log("done already"); sys.exit(0)

adata_scrna = sc.read(D + "data/" + CFG["scrna"])
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, CFG["key"])
ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key=CFG["key"])
ct_identity_bulk = pd.DataFrame(np.diag(np.ones(ct_props.shape[0])), index=list(ct_props.index),
                                columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = adata_scrna.to_df().T

adata_spa = pickle.load(open(PK + 'multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2' + SUF + '.pickle', 'rb'))
_L0 = adata_spa[KEYNAME][0]                                   # dataset 3: str slice keys, dataset 4: int slice keys
_keys = sorted(_L0.keys(), key=int)
slice_order = [str(k) for k in _keys]
slice_list = [_L0[k] for k in _keys]
Palign_dis = pickle.load(open(PK + 'moscot_align_sptsz_50_nneigh_10_nbdswaps_2' + SUF + '.pickle', 'rb'))
extra = pickle.load(open(PK + 'impute_path_sptsz_50_nneigh_10_nbdswaps_2_parbw_0.01' + SUF +
                         '_moscot_multislice_variabletranscr_numaugment_' + str(K_AUG) + '.pickle', 'rb')) if K_AUG > 0 else {}
log("slices", slice_order, "spots", [x.shape[0] for x in slice_list])

kernel_all, _ = get_variabletranscr_bw_sparse(slice_order, slice_list, list(range(1, 30)), 'multislice', fixed_bw=a.bandwidth,
                                              Palign_dis=Palign_dis, min_wt=0.0001, method='moscot', gt_align=False,
                                              batch_sz=2, nsim=1000)
log("kernel done")
common = dict(min_wt=0.0001, renorm=True, bandwidth=a.bandwidth, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=False,
              batch_sz=2)
result_metric = ['orig_rmse', 'avg_corr_pe', 'avg_jsd']
for arm in ARMS:
    for b3 in BW3D:
        sigma = int(b3 / 2) / 2.0
        cm = dict(common, kernel3d_bw_slices=b3)
        n_sl = len(slice_order)
        dec = {'cluster': {}, 'sc': {}}
        met = {'cluster': {}, 'sc': {}}
        wlog = {}
        for t in range(n_sl):
            tgt = slice_order[t]; seq = []
            if t != 0:
                src = slice_order[t - 1]
                seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(K_AUG)]
            seq.append(('real', t, tgt + '_' + tgt))
            if t != n_sl - 1:
                src = slice_order[t + 1]
                seq += [('imp', (src, tgt, str(i)), None) for i in reversed(range(K_AUG))]
                seq.append(('real', t + 1, src + '_' + tgt))
            sidx = 0 if t == 0 else (len(seq) - 1 if t == n_sl - 1 else int(len(seq) / 2))
            w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
            ads, kers, wts, imp_X, imp_w = [], [], [], [], []
            for (kind, pay, kkey), wj in zip(seq, w):
                if kind == 'real':
                    if arm == 'noadj' and pay != t:
                        continue                                  # drop real adjacent slice + its adjacent-slice LSTA kernel
                    if pay == t:
                        sidx_new = len(ads)
                    ads.append(slice_list[pay]); wts.append(wj); kers.append(kernel_all[kkey].to(dev))
                else:
                    imp_X.append(extra[pay]); imp_w.append(wj)
            if imp_X:
                ad_m, Wm = S.merge_imputed_slices(slice_list[t], imp_X, imp_w)
                ads.append(ad_m); kers.append(SparseKernel.identity(slice_list[t].shape[0])); wts.append(Wm)
            wlog[tgt] = dict(seq_w=w, used_w=np.array(wts), adj_real_w=[float(wj) for (kd, py, _), wj in zip(seq, w) if kd == 'real' and py != t])
            wts = torch.tensor(np.array(wts))
            d_cl, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, Bbulk, ct_identity_bulk, adj_wts=wts, kernel_wt_list=kers,
                                                       cell_mode='cluster', **cm)
            d_sc, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl, adj_wts=wts,
                                                       kernel_wt_list=kers, cell_mode='sc', **cm)
            dec['cluster'][tgt], dec['sc'][tgt] = {0: d_cl}, {0: d_sc}
            for k, d in [('cluster', d_cl), ('sc', d_sc)]:
                m = pd.DataFrame(index=[x + '_avg' for x in result_metric]); m[0], _ = eval_deconv3(slice_list[t].obs, d)
                met[k][tgt] = m
            log(f"[{arm}] adj real 3D wts {wlog[tgt]['adj_real_w']}  bw3d {b3} slice {tgt} ({t + 1}/{n_sl}): sc RMSE {met['sc'][tgt].loc['orig_rmse_avg', 0]:.4f}  cluster {met['cluster'][tgt].loc['orig_rmse_avg', 0]:.4f}")
        for k in ['sc', 'cluster']:
            pickle.dump(dec[k], open(OUT + 'deconv_' + arm + '_' + stem_of(b3) + '_' + k + '.pickle', 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
            pickle.dump(met[k], open(OUT + 'metrics_' + arm + '_' + stem_of(b3) + '_' + k + '.pickle', 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
        pickle.dump(wlog, open(OUT + 'weights_' + arm + '_' + stem_of(b3) + '.pickle', 'wb'))
        r = np.mean([met['sc'][s].loc['orig_rmse_avg', 0] for s in slice_order])
        log(f"DONE [{arm}] bandwidth {a.bandwidth} K {K_AUG} bw3d {b3}: mean sc RMSE {r:.4f}")
