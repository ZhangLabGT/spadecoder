#!/usr/bin/env python
"""SINGLE-SLICE COPY of run_sim_sparse_kernels.py (code_v2 mode != multislice): every simulated slice is fitted alone with its
own variable kernel (get_variabletranscr_bw_sparse mode singleslice); no alignment, no imputed slices, no 3D weights.
Outputs {deconv,metrics}_singleslice_variabletranscr_..._{sc,cluster}_sim.pickle (same names as the code_v2 single-slice files).

Original docstring:
Supp Fig 5b with code_v2_sparse: SpaDecoder (variable kernel) vs SpaDecoder-Fixed (10 / 20 / 30 spatial neighbours) on the
Nswap simulations of Moffitt2018 / Choi2023 / Haviv2025 (multislice, moscot alignment, K = 20 imputed slices per side).

Copy of run_sim_sparse.py (same settings: lambda 0, 500 Adam iterations, no early stopping, sc start = log(cluster props),
N 50, nneigh 10, bandwidth 0.01, min_wt 1e-4, kernel3d_bw_slices 8, same reals per dataset) with several kernels per process:
alignment and imputation are computed ONCE per real slice and shared by all kernels; only the neighbourhood kernel differs.
  variable : get_variabletranscr_bw_sparse (1-29 neighbours, 1000 permutations, batch 2, p 0.05) - as run_sim_sparse.py
  fixedNN  : code_v2 get_fixed_bw formula (Gaussian bw 0.01 * median distance, NN+1 nearest spots on the same slice incl.
             itself, NN nearest aligned spots on the neighbouring slices, min_wt, column-normalised), computed for the
             neighbouring-slice pairs only (the only pairs the fit uses), converted to neighbour lists.
Outputs: <dataset>/results/simulations/slice_warps_v2_sparse_kernels/  (own folder; run_sim_sparse.py outputs untouched)
  {deconv,metrics}_multislice_<variabletranscr|fixed_nspatialneigh_NN>_sptsz_50_nneigh_10_nbdswaps_<n><partesting>_realalign_moscot_{sc,cluster}_sim.pickle
  partial_<...>.pickle per kernel after every real slice (resumed from).
Usage: CUDA_VISIBLE_DEVICES=0 python run_sim_sparse_kernels.py --dataset moffitt --kernels variable fixed10 --nswaps 2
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
ap.add_argument("--gt_align", type=int, default=0, choices=[0])
ap.add_argument("--kernels", nargs="+", default=["variable", "fixed10", "fixed20", "fixed30"])
ap.add_argument("--bandwidth", type=float, default=0.01, help="spatial kernel bandwidth (x median distance)")
ap.add_argument("--reuse_cache", type=int, default=1, help="use cached moscot alignment / variable kernel / imputation from results/simulations/pickles/ when present (as the dense code_v2 runs)")
ap.add_argument("--bw3d", type=int, nargs="+", default=[8], help="kernel3d_bw_slices values (3D slice-weight width), all fitted with the same kernel")
ap.add_argument("--nswaps", type=int, nargs="+", default=[2])
ap.add_argument("--no_augment", action="store_true",
                help="no imputed slices (code_v2 do_augment=False): each slice fitted with its real neighbouring slices only")
ap.add_argument("--num_augment", type=int, default=20, help="K imputed slices per side (code_v2 default 20)")
ap.add_argument("--gpu_batch", type=int, default=128)
ap.add_argument("--max_real", type=int, default=0, help="test only: first n real slices, outputs to --out")
ap.add_argument("--reals", nargs="+", default=None, help="only these real slices (use with --out)")
ap.add_argument("--out", default=None)
ap.add_argument("--sptsz", type=int, default=50, help="simulated spot size N (Supp 9b); file names carry sptsz_<N>")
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
OUT = a.out or (D + "results/simulations/slice_warps_v2_sparse_kernels/")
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
log("device", dev, "sptsz", a.sptsz, "dataset", a.dataset, "gt_align", GT, "augment", AUG, "kernels", a.kernels, "bandwidth", a.bandwidth, "bw3d", a.bw3d, "K", K_AUG, "nswaps", a.nswaps, "gpu_batch", a.gpu_batch, "out", OUT)

# ------------------------------------------------------------------ reference (as the V2 sim runners)
adata_scrna = sc.read(D + "data/" + CFG["scrna"])
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, CFG["key"])
ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key=CFG["key"])
ct_identity_bulk = pd.DataFrame(np.diag(ct_props), index=list(ct_props.index), columns=list(ct_props.index))
ct_identity_bulk = ct_identity_bulk.loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = adata_scrna.to_df().T

def nbdtype(kn):
    return 'variabletranscr' if kn == 'variable' else 'fixed'
def modenbd(kn):
    return 'variabletranscr' if kn == 'variable' else 'fixed_nspatialneigh_' + kn[len('fixed'):]
def partesting(kn, b3=8):
    return ('_partesting_parlambda_0.0_parbw_' + str(a.bandwidth) + '_nbdtype_' + nbdtype(kn) + '_gtalign_' + str(GT) + '_augment_' + str(AUG) +
            '_kernel3d_bw_slices_' + str(b3) + '_num_augment_' + str(K_AUG))
for kn in a.kernels:
    assert kn == 'variable' or (kn.startswith('fixed') and kn[5:].isdigit()), kn
common = dict(min_wt=0.0001, renorm=True, bandwidth=a.bandwidth, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=GT,
              batch_sz=CFG["batch_sz"])
result_metric = ['orig_rmse', 'avg_corr_pe', 'avg_jsd']


PKS = D + "results/simulations/pickles/"
CACHE = {}


def load_cache(n):
    """Cached inputs of the dense code_v2 simulation runs (run_dataset_spadecoder_simulatedslices_V2.py), all real slices:
    moscot_align/alignorig_<...>_sim.pickle {real: {(src, tgt): array}}, kernel_wt_<...>_parbw_<bw>_..._variabletranscr_gtalign_False_sim.pickle
    {real: {'src_tgt': dense array}}. Imputation caches are per real (impute_file)."""
    CACHE.clear()
    if not a.reuse_cache or GT:
        return
    s = 'sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + CFG["suffix"]
    files = {'align': PKS + 'moscot_align_' + s + '_sim.pickle', 'alignorig': PKS + 'moscot_alignorig_' + s + '_sim.pickle'}
    if 'variable' in a.kernels:
        files['kernel'] = (PKS + 'kernel_wt_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + '_parbw_' + str(a.bandwidth) + CFG["suffix"]
                           + '_moscot_multislice_variabletranscr_gtalign_False_sim.pickle')
    for k, p in files.items():
        if os.path.exists(p):
            CACHE[k] = pickle.load(open(p, 'rb')); log('cache', k, os.path.basename(p), 'reals', list(CACHE[k])[:30])
        else:
            log('no cache', k, os.path.basename(p))


def impute_file(n, r):
    return (PKS + 'impute_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + CFG["suffix"] + '_align_moscot_gtalign_False_sample_' + str(r)
            + '_numaugment_' + str(K_AUG) + '_sim.pickle')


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


def fixed_kernel(slice_order, slice_list, Palign_dis, fixed_nn, fixed_bw=0.01, min_wt=0.0001):
    """code_v2 processing_for_model.get_fixed_bw (multislice, moscot, gt_align False) for the pairs in Palign_dis only."""
    kernel_all = {}
    for c, cidx in enumerate(slice_order):
        spacoord = torch.tensor(slice_list[c].obsm['spatial'])
        Dspa = torch.cdist(spacoord, spacoord, p=2).to(dev)
        Dspa.masked_fill_(Dspa < 1e-7, 0.0)
        Dspa /= Dspa.max()
        tmp_med = torch.median(Dspa)
        mdis = 0.5 * fixed_bw * tmp_med
        k = torch.exp(- Dspa.pow(2) / mdis)
        ranks = torch.argsort(torch.argsort(Dspa, dim=0), dim=0)
        k = (k * (ranks < (fixed_nn + 1))).masked_fill(k * (ranks < (fixed_nn + 1)) < min_wt, 0.0)
        kernel_all[str(cidx) + '_' + str(cidx)] = to_sparse((k / k.sum(dim=0, keepdim=True)).cpu().numpy())
        for o in slice_order:
            if o != cidx and (str(o), str(cidx)) in Palign_dis:
                Dspa = torch.from_numpy(Palign_dis[(str(o), str(cidx))]).to(dev)
                k = torch.exp(- Dspa.pow(2) / mdis)
                ranks = torch.argsort(torch.argsort(Dspa, dim=0), dim=0)
                k = (k * (ranks < fixed_nn)).masked_fill(k * (ranks < fixed_nn) < min_wt, 0.0)
                kernel_all[str(o) + '_' + str(cidx)] = to_sparse((k / (k.sum(dim=0, keepdim=True) + 0.000001)).cpu().numpy())
    return kernel_all


def run_real(slice_order, slice_list, sims_obs, variants, r=None, n=None):
    """One real slice: alignment + imputation once (cached if available), then for every kernel: kernel, stacks, fit, evaluation."""
    ns = len(slice_order)
    adj = [(str(slice_order[j]), str(slice_order[i])) for i in range(ns) for j in (i - 1, i + 1) if 0 <= j < ns]
    if 'align' in CACHE and 'alignorig' in CACHE and r in CACHE['align'] and r in CACHE['alignorig']:
        Palign_dis = {k: CACHE['align'][r][k] for k in adj}; Palign_orig = CACHE['alignorig'][r]; log('   cached alignment', r)
    else:
        Palign_dis, Palign_orig = align_moscot(slice_order, slice_list)
    extra = None
    if AUG:
        fi = impute_file(n, r)
        if a.reuse_cache and not GT and os.path.exists(fi):
            extra = pickle.load(open(fi, 'rb')); log('   cached imputation', os.path.basename(fi))
        else:
            extra = PM.impute_slices(Palign_orig, slice_list, slice_order, num_mid=K_AUG, chunk_size=500, key_name=KEYNAME)
    res = {}
    for kn in dict.fromkeys(v[0] for v in variants):
        t_k = time.time()
        if kn == 'variable' and 'kernel' in CACHE and r in CACHE['kernel']:
            keys = [str(slice_order[i]) + '_' + str(slice_order[i]) for i in range(ns)] + [p + '_' + q for p, q in adj]
            kernel_all = {k: to_sparse(CACHE['kernel'][r][k]) for k in keys}; log('   cached variable kernel', r)
        elif kn == 'variable':
            kernel_all, _ = get_variabletranscr_bw_sparse(slice_order, slice_list, list(range(1, 30)), 'multislice', fixed_bw=a.bandwidth,
                                                          Palign_dis=Palign_dis, min_wt=0.0001, method='moscot', gt_align=GT,
                                                          batch_sz=2, nsim=1000)
        else:
            kernel_all = fixed_kernel(slice_order, slice_list, Palign_dis, int(kn[5:]), fixed_bw=a.bandwidth)
        for v in [v for v in variants if v[0] == kn]:
            res[v] = (run_real_noaug(slice_order, slice_list, sims_obs, kernel_all) if not AUG
                      else fit_all(slice_order, slice_list, sims_obs, kernel_all, extra, v[1]))
            log(f"   kernel {kn} bw3d {v[1]}: {time.time() - t_k:.0f}s  sc RMSE {res[v][1]['sc'].loc['orig_rmse_avg'].mean():.4f}")
    return res


def fit_all(slice_order, slice_list, sims_obs, kernel_all, extra, b3=8):
    sigma = int(b3 / 2) / 2.0
    cm = dict(common, kernel3d_bw_slices=b3)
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
                                                   kernel_wt_list=kers, cell_mode='cluster', **cm)
        d_sc, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx_new, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl,
                                                   adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **cm)
        out['cluster'][sim], out['sc'][sim] = d_cl, d_sc
        met['cluster'][sim], _ = eval_deconv3(sims_obs[t], d_cl)
        met['sc'][sim], _ = eval_deconv3(sims_obs[t], d_sc)
    return out, met


def run_real_ss(slice_order, slice_list, sims_obs):
    kernel_all, _ = get_variabletranscr_bw_sparse([str(x) for x in slice_order], slice_list, list(range(1, 30)), 'singleslice',
                                                  fixed_bw=a.bandwidth, Palign_dis=None, min_wt=0.0001, method='moscot',
                                                  gt_align=False, batch_sz=2, nsim=1000)
    out = {k: {} for k in ['cluster', 'sc']}
    met = {k: pd.DataFrame(index=[m + '_avg' for m in result_metric]) for k in ['cluster', 'sc']}
    for t in range(len(slice_order)):
        tgt = str(slice_order[t]); sim = slice_order[t]
        kers = [kernel_all[tgt + '_' + tgt].to(dev)]
        d_cl, _, _ = S.spadecoder_slice_wrapper_ms([slice_list[t]], 0, Bbulk, ct_identity_bulk, adj_wts=None,
                                                   kernel_wt_list=kers, cell_mode='cluster', **common)
        d_sc, _, _ = S.spadecoder_slice_wrapper_ms([slice_list[t]], 0, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl,
                                                   adj_wts=None, kernel_wt_list=kers, cell_mode='sc', **common)
        out['cluster'][sim], out['sc'][sim] = d_cl, d_sc
        met['cluster'][sim], _ = eval_deconv3(sims_obs[t], d_cl)
        met['sc'][sim], _ = eval_deconv3(sims_obs[t], d_sc)
    return {('variable', 8): (out, met)}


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
    stems = {(kn, b3): 'singleslice_' + modenbd(kn) + '_sptsz_' + str(a.sptsz) + '_nneigh_10_nbdswaps_' + str(n) + partesting(kn, b3) + '_realalign_moscot'
             for kn in a.kernels for b3 in a.bw3d}
    todo = [kn for kn in stems if not os.path.exists(OUT + 'metrics_' + stems[kn] + '_sc_sim.pickle')]
    if not todo:
        log('skip nswaps', n, '(done)'); continue
    t_n = time.time()
    load_cache(n)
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
    part = {kn: OUT + 'partial_' + stems[kn] + '.pickle' for kn in todo}
    state = {kn: (pickle.load(open(part[kn], 'rb')) if os.path.exists(part[kn])
                  else {'deconv': {'cluster': {}, 'sc': {}}, 'metrics': {'cluster': {}, 'sc': {}}}) for kn in todo}
    for ri, r in enumerate(reals):
        need = [kn for kn in todo if r not in state[kn]['metrics']['sc']]
        if not need:
            continue
        t_r = time.time()
        slice_list = [L[s][r] for s in slice_order]
        res = run_real_ss(slice_order, slice_list, [L[s][r].obs for s in slice_order])
        for kn, (o, m) in res.items():
            for k in ['cluster', 'sc']:
                state[kn]['deconv'][k][r], state[kn]['metrics'][k][r] = o[k], m[k]
            pickle.dump(state[kn], open(part[kn], 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
        log(f"nswaps {n} real {r} ({ri + 1}/{len(reals)}): {time.time() - t_r:.0f}s  " +
            "  ".join(f"{kn[0]}/bw3d{kn[1]} sc RMSE {res[kn][1]['sc'].loc['orig_rmse_avg'].mean():.4f}" for kn in need) +
            f"  peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        torch.cuda.reset_peak_memory_stats()
    for kn in todo:
        for k in ['sc', 'cluster']:
            for kind in ['deconv', 'metrics']:
                with open(OUT + kind + '_' + stems[kn] + '_' + k + '_sim.pickle', 'wb') as h:
                    pickle.dump({r: state[kn][kind][k][r] for r in reals}, h, protocol=pickle.HIGHEST_PROTOCOL)
        os.remove(part[kn])
    log(f"DONE nswaps {n} kernels {todo}: {time.time() - t_n:.0f}s")
log("all done")
