#!/usr/bin/env python
"""Simulated multi-slice SpaDecoder runs (Moffitt2018 / Choi2023 / Haviv2025) with code_v2_sparse, moscot alignment or
ground-truth (GT) alignment, for the SpaDecoder vs SpaDecoder-GTAlign figure (Supp 8d) at Nswap 2-50.

Same settings as the code_v2 runners (run_dataset_spadecoder_simulatedslices_V2.py): lambda 0, 500 Adam iterations,
no early stopping, single-cell fit starts at log(cluster proportions); multislice, N = 50, nneigh 10, variabletranscr
kernel (1-29 neighbours, 1000 permutations, batch 2, p 0.05), bandwidth 0.01, min_wt 1e-4, K = 20 imputed slices per
side, kernel3d_bw_slices 8, ct_identity_bulk = diag(ct_props). Simulated slices: the cached
pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_<n><suffix>.pickle (read only).
Implementation as the thymus sparse run (dataset11 .../run_dataset_spadecoder_V2_sparse.py):
  * moscot alignment of neighbouring slices only, CUDA JAX env spadecoder_jaxgpu, JAX_DEFAULT_MATMUL_PRECISION=highest
    (spadecoder/code_v2_sparse/align_pairs.py, fixnans=True as code_v2 get_align_moscot)
  * GT alignment (--gt_align 1): identity alignment between corresponding spots, as code_v2 with gt_align=True
  * neighbour-list (sparse) kernels and permutation test; the K imputed slices of a side merged at their weighted mean
Outputs in <dataset>/results/simulations/slice_warps_v2_sparse/ (V2 file names, gtalign_<True|False>):
  {deconv,metrics}_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_<n><partesting>_realalign_moscot_{sc,cluster}_sim.pickle
  partial_<...>.pickle after every real slice (resumed from if present). Existing sc metrics files are skipped.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python run_sim_sparse.py --dataset moffitt --gt_align 1 --nswaps 2 5 10 20 50
Spot-size test (Supp 9b): --sptsz <N> (default 50) reads multi_slice_simulated_sptsz_<N>_..., file names carry sptsz_<N>;
--cached reuses the code_v2 caches in pickles/ (moscot_align[orig]_sptsz_<N>_nneigh_10_nbdswaps_<n><suffix>[_sample_0]_sim.pickle
and kernel_wt_sptsz_<N>_..._moscot_multislice_variabletranscr_gtalign_False[_sample_0]_sim.pickle) instead of recomputing the
moscot alignment and the variabletranscr kernel (dense cached kernels converted to neighbour lists).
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
import os, sys, time, pickle, argparse, subprocess, tempfile
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["moffitt", "choi", "haviv"])
ap.add_argument("--gt_align", type=int, required=True, choices=[0, 1])
ap.add_argument("--nswaps", type=int, nargs="+", default=[2, 5, 10, 20, 50])
ap.add_argument("--no_augment", action="store_true",
                help="no imputed slices (code_v2 do_augment=False): each slice fitted with its real neighbouring slices only")
ap.add_argument("--num_augment", type=int, default=20, help="K imputed slices per side (code_v2 default 20)")
ap.add_argument("--gpu_batch", type=int, default=128)
ap.add_argument("--max_real", type=int, default=0, help="test only: first n real slices, outputs to --out")
ap.add_argument("--reals", nargs="+", default=None, help="only these real slices (use with --out)")
ap.add_argument("--out", default=None)
ap.add_argument("--sptsz", type=int, default=50, help="simulated spot size N (pickles multi_slice_simulated_sptsz_<N>_...)")
ap.add_argument("--cached", action="store_true", help="reuse cached code_v2 moscot alignments + variabletranscr kernels")
a = ap.parse_args()

ROOT = DATA_ROOT
ENVS = ENVS_ROOT
CFG = {
    "moffitt": dict(dir="dataset1_merfish_moffitt2018", scrna="scrna_ref_normnolog_nov2024_1k.h5ad", suffix="_normnolog_nov2024_1k",
                    key="Cell class (determined from clustering of all cells)", batch_sz=500),
    "choi": dict(dir="dataset2_merfish_retina_2022", scrna="scrna_ref_norm1knolog.h5ad", suffix="_norm1knolog", key="majorclass", batch_sz=500),
    "haviv": dict(dir="dataset9_xenuim", scrna="scrna_ref_norm1knolog.h5ad", suffix="_norm1knolog", key="cell_type", batch_sz=100),
}[a.dataset]
D = ROOT + CFG["dir"] + "/"
OUT = a.out or (D + "results/simulations/slice_warps_v2_sparse/")
os.makedirs(OUT, exist_ok=True)
GT = bool(a.gt_align)
AUG = not a.no_augment
K_AUG, KEYNAME = a.num_augment, "linear_0"

sys.path.insert(0, ROOT)
import torch
import spadecoder.code as S
from spadecoder.code.sparse_ops import ADJ_MIN_3DWT
import spadecoder.code.processing_for_model as PM
from spadecoder.code.evaluations import eval_deconv3
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
import scanpy as sc
dev = S.device
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
log("device", dev, "sptsz", a.sptsz, "cached", a.cached, "dataset", a.dataset, "gt_align", GT, "augment", AUG, "K", K_AUG, "nswaps", a.nswaps, "gpu_batch", a.gpu_batch, "out", OUT)

# ------------------------------------------------------------------ reference (as the V2 sim runners)
adata_scrna = sc.read(D + "data/" + CFG["scrna"])
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, CFG["key"])
ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key=CFG["key"])
ct_identity_bulk = pd.DataFrame(np.diag(ct_props), index=list(ct_props.index), columns=list(ct_props.index))
ct_identity_bulk = ct_identity_bulk.loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = adata_scrna.to_df().T

partesting_str = ('_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_' + str(GT) + '_augment_' + str(AUG) +
                  '_kernel3d_bw_slices_8_num_augment_' + str(K_AUG))
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=GT,
              batch_sz=CFG["batch_sz"])
result_metric = ['orig_rmse', 'avg_corr_pe', 'avg_jsd']


def align_moscot(slice_order, slice_list):
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        pin, pout = td + "/in.pickle", td + "/out.pickle"
        pickle.dump({"slice_order": slice_order, "slice_list": slice_list, "fixnans": True, "all_pairs": False},
                    open(pin, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest")
        r = subprocess.run([ENVS + "spadecoder_jaxgpu/bin/python", REPO_CODE + "align_pairs.py", pin, pout],
                           env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(4)
        res = pickle.load(open(pout, "rb"))
    return res["Palign_dis"], res["Palign_orig"]


def align_gt(slice_order, slice_list):
    Pd = {}
    for i in range(len(slice_order)):
        for j in (i - 1, i + 1):
            if 0 <= j < len(slice_order):
                P = np.zeros((slice_list[j].shape[0], slice_list[i].shape[0])); np.fill_diagonal(P, 1.0)
                Pd[(str(slice_order[j]), str(slice_order[i]))] = P
    return Pd, {k: v.copy() for k, v in Pd.items()}


def to_sparse(W):
    W = torch.as_tensor(np.asarray(W), dtype=torch.float32, device=dev)
    nz = W != 0
    M = max(int(nz.sum(dim=0).max().item()), 1)
    order = torch.argsort((~nz).to(torch.int8), dim=0, stable=True)[:M]        # nonzero rows first, ascending index
    return SparseKernel.from_entries(order, torch.gather(W, 0, order), W.shape[0])


def load_cache(kind, n):
    """code_v2 cache {real: {...}}; the single-real '_sample_0_' variant is wrapped as {'0': ...}."""
    PK = D + 'results/simulations/pickles/'
    if kind == 'kernel':
        base = (PK + 'kernel_wt_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + '_parbw_0.01' + CFG["suffix"] +
                '_moscot_multislice_variabletranscr_gtalign_False')
    else:
        base = PK + kind + '_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + CFG["suffix"]
    if os.path.exists(base + '_sim.pickle'):
        log('cache', base.split('/')[-1] + '_sim.pickle'); return pickle.load(open(base + '_sim.pickle', 'rb'))
    log('cache', base.split('/')[-1] + '_sample_0_sim.pickle'); return {'0': pickle.load(open(base + '_sample_0_sim.pickle', 'rb'))}


CACHE = {}


def run_real(slice_order, slice_list, sims_obs, r=None):
    """One real slice: alignment, kernel, imputation, stacks, cluster + sc fit and evaluation of every simulated slice."""
    if a.cached:
        Palign_dis, Palign_orig = CACHE['moscot_align'][r], CACHE['moscot_alignorig'][r]
        kernel_all = {}
        for t in range(len(slice_order)):
            for j in (t - 1, t, t + 1):
                if 0 <= j < len(slice_order):
                    kk = str(slice_order[j]) + '_' + str(slice_order[t])
                    kernel_all[kk] = to_sparse(CACHE['kernel'][r][kk])
    else:
        Palign_dis, Palign_orig = align_gt(slice_order, slice_list) if GT else align_moscot(slice_order, slice_list)
        kernel_all, _ = get_variabletranscr_bw_sparse(slice_order, slice_list, list(range(1, 30)), 'multislice', fixed_bw=0.01,
                                                      Palign_dis=Palign_dis, min_wt=0.0001, method='moscot', gt_align=GT,
                                                      batch_sz=2, nsim=1000)
    if not AUG:
        return run_real_noaug(slice_order, slice_list, sims_obs, kernel_all)
    extra = PM.impute_slices(Palign_orig, slice_list, slice_order, num_mid=K_AUG, chunk_size=500, key_name=KEYNAME)
    sigma = int(8 / 2) / 2.0
    n_sl = len(slice_order)
    out = {k: {} for k in ['cluster', 'sc']}
    met = {k: pd.DataFrame(index=[m + '_avg' for m in result_metric]) for k in ['cluster', 'sc']}
    for t in range(n_sl):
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
                ads.append(slice_list[pay]); wts.append(wj); kers.append(kernel_all[kkey].to(dev))
            else:
                imp_X.append(extra[pay]); imp_w.append(wj)
        if imp_X:
            ad_m, Wm = S.merge_imputed_slices(slice_list[t], imp_X, imp_w)
            ads.append(ad_m); kers.append(SparseKernel.identity(slice_list[t].shape[0])); wts.append(Wm)
        wts = torch.tensor(np.array(wts))
        sim = slice_order[t]
        d_cl, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, Bbulk, ct_identity_bulk, adj_wts=wts,
                                                   kernel_wt_list=kers, cell_mode='cluster', **common)
        d_sc, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl,
                                                   adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **common)
        out['cluster'][sim], out['sc'][sim] = d_cl, d_sc
        met['cluster'][sim], _ = eval_deconv3(sims_obs[t], d_cl)
        met['sc'][sim], _ = eval_deconv3(sims_obs[t], d_sc)
    return out, met


def run_real_noaug(slice_order, slice_list, sims_obs, kernel_all):
    """code_v2 runner, do_augment False: stack = [previous real slice], slice, [next real slice] with their kernels;
    3D weights gaussian_kernel_for3d(|j - sidx|, sigma 2), normalised; sidx 0 / last / middle."""
    sigma = int(8 / 2) / 2.0
    n_sl = len(slice_order)
    out = {k: {} for k in ['cluster', 'sc']}
    met = {k: pd.DataFrame(index=[m + '_avg' for m in result_metric]) for k in ['cluster', 'sc']}
    for t in range(n_sl):
        tgt = str(slice_order[t])
        ads, kers = [], []
        if t != 0:
            ads.append(slice_list[t - 1]); kers.append(kernel_all[str(slice_order[t - 1]) + '_' + tgt].to(dev))
        ads.append(slice_list[t]); kers.append(kernel_all[tgt + '_' + tgt].to(dev))
        if t != n_sl - 1:
            ads.append(slice_list[t + 1]); kers.append(kernel_all[str(slice_order[t + 1]) + '_' + tgt].to(dev))
        sidx = 0 if t == 0 else (len(ads) - 1 if t == n_sl - 1 else int(len(ads) / 2))
        w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(ads))]); w = w / w.sum()
        wts = torch.tensor(w)
        sim = slice_order[t]
        d_cl, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, Bbulk, ct_identity_bulk, adj_wts=wts,
                                                   kernel_wt_list=kers, cell_mode='cluster', **common)
        d_sc, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl,
                                                   adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **common)
        out['cluster'][sim], out['sc'][sim] = d_cl, d_sc
        met['cluster'][sim], _ = eval_deconv3(sims_obs[t], d_cl)
        met['sc'][sim], _ = eval_deconv3(sims_obs[t], d_sc)
    return out, met


for n in a.nswaps:
    stem = 'multislice_variabletranscr_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + partesting_str + '_realalign_moscot'
    if os.path.exists(OUT + 'metrics_' + stem + '_sc_sim.pickle'):
        log('skip nswaps', n, '(done)'); continue
    t_n = time.time()
    adata_spa = pickle.load(open(D + 'results/simulations/pickles/multi_slice_simulated_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n)
                                 + CFG["suffix"] + '.pickle', 'rb'))
    L = adata_spa[KEYNAME]
    slice_order = sorted(int(e) for e in L.keys())
    reals = list(L[0].keys())
    if a.dataset == 'choi':   # samples_to_keep of dataset2 run_dataset_spadecoder_simulatedslices_V2.py
        reals = ['20.0', '21.0', '22.0', '23.0', '24.0', '25.0', '26.0', '40.0', '41.0', '42.0', '43.0', '44.0', '45.0', '46.0',
                 '50.0', '51.0', '52.0', '53.0', '54.0', '55.0', '56.0', '10.0', '14.0', '15.0', '16.0']
    if a.reals:
        assert set(a.reals) <= set(reals), (a.reals, reals)
        reals = [r for r in reals if r in a.reals]
    if a.max_real:
        reals = reals[:a.max_real]
    if a.cached:
        assert not GT, '--cached: the caches are moscot alignments'
        CACHE.clear()
        for kind in ['moscot_align', 'moscot_alignorig', 'kernel']:
            CACHE[kind] = load_cache(kind, n)
            miss = [r for r in reals if r not in CACHE[kind]]
            assert not miss, (kind, 'cache lacks reals', miss[:5])
    part = OUT + 'partial_' + stem + '.pickle'
    state = pickle.load(open(part, 'rb')) if os.path.exists(part) else {'deconv': {'cluster': {}, 'sc': {}}, 'metrics': {'cluster': {}, 'sc': {}}}
    for ri, r in enumerate(reals):
        if r in state['metrics']['sc']:
            continue
        t_r = time.time()
        slice_list = [L[s][r] for s in slice_order]
        o, m = run_real(slice_order, slice_list, [L[s][r].obs for s in slice_order], r)
        for k in ['cluster', 'sc']:
            state['deconv'][k][r], state['metrics'][k][r] = o[k], m[k]
        pickle.dump(state, open(part, 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
        log(f"nswaps {n} real {r} ({ri + 1}/{len(reals)}): {time.time() - t_r:.0f}s  sc RMSE {m['sc'].loc['orig_rmse_avg'].mean():.4f}"
            f"  corr {m['sc'].loc['avg_corr_pe_avg'].mean():.4f}  peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        torch.cuda.reset_peak_memory_stats()
    for k in ['sc', 'cluster']:
        for kind in ['deconv', 'metrics']:
            with open(OUT + kind + '_' + stem + '_' + k + '_sim.pickle', 'wb') as h:
                pickle.dump({r: state[kind][k][r] for r in reals}, h, protocol=pickle.HIGHEST_PROTOCOL)
    os.remove(part)
    log(f"DONE nswaps {n} gt_align {GT}: {time.time() - t_n:.0f}s")
log("all done")
