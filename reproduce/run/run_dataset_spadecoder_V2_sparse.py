#!/usr/bin/env python
"""Thymus Visium (dataset11, sections 16-19 pcw) SpaDecoder run with code_v2_sparse.

Same settings as run_dataset_spadecoder_V2.py (code_v2: lambda 0, 500 Adam iterations, no early stopping,
single-cell fit starts from log(cluster proportions); multislice, variabletranscr kernel (1-29 neighbours, 1000
permutations, batch 2, p 0.05), bandwidth 0.01, min_wt 1e-4, moscot alignment, K=20 imputed slices per side,
kernel3d_bw_slices 8, annotation cell_type_level_0_episub). Differences are implementation only:
  * moscot alignment of neighbouring section pairs only (bit-identical to all pairs on CPU), run in the CUDA-JAX env
    spadecoder_jaxgpu with JAX_DEFAULT_MATMUL_PRECISION=highest (spadecoder/code_v2_sparse/align_pairs.py)
  * neighbour-list (sparse) kernels and permutation test (same RNG draws as code_v2)
  * the K imputed slices of each side are merged into one slice at their weighted mean (code_fast #2)
  * the fit gathers neighbours per GPU batch; --gpu_batch spots per GPU step (default 128)
Outputs in ../results/simulations/slice_warps_v2_sparse/ (same file names as the V2 run):
  {deconv,res1,alpha}_multislice_variabletranscr<partesting>moscot_{sc,cluster}.pickle   dict section -> {0: ...}
  partial_deconv_..._sc_cluster.pickle (after every section), kernel_align_sparse.pickle, run log
Usage: CUDA_VISIBLE_DEVICES=<gpu> python run_dataset_spadecoder_V2_sparse.py [--gpu_batch 128]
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
ap.add_argument("--gpu_batch", type=int, default=128)
ap.add_argument("--num_augment", type=int, default=20)
ap.add_argument("--nsim", type=int, default=1000)
a = ap.parse_args()

ROOT = DATA_ROOT
D = ROOT + "dataset11_thymus_curated_TECsubsets/"
ENVS = ENVS_ROOT
KEY = "cell_type_level_0_episub"
OUT = D + "results/simulations/slice_warps_v2_sparse/"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
import torch
import spadecoder.code as S
import spadecoder.code.processing_for_model as PM
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
import scanpy as sc
from scipy.sparse import issparse
dev = S.device
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
log("device", dev, "gpu_batch", a.gpu_batch)

SECTIONS = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
partesting_str = ('_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True'
                  '_kernel3d_bw_slices_8_num_augment_' + str(a.num_augment) + '_anno_' + KEY)
BASE = 'multislice_variabletranscr' + partesting_str + 'moscot'

# ------------------------------------------------------------------ reference
adata_scrna = sc.read(D + "data/scRNA_norm.h5ad")
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, KEY)
ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key=KEY)
ct_identity_bulk = pd.DataFrame(np.diag(np.ones(ct_props.shape[0])), index=list(ct_props.index),
                                columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = adata_scrna.to_df().T

# ------------------------------------------------------------------ spatial (as the V2 runner: coords to [0,1], dense X)
spa = pickle.load(open(D + "data/spatial_norm.pickle", "rb"))
slice_list = []
for s in SECTIONS:
    ad = spa[s]
    xy = ad.obsm['spatial']
    if xy.max() > 1.0 or xy.min() < 0.0:
        ad.obsm['spatial'] = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0))
    if issparse(ad.X):
        ad.X = ad.X.toarray()
    slice_list.append(ad)
log("spots per section:", [x.shape[0] for x in slice_list])

# ------------------------------------------------------------------ alignment (neighbouring pairs, CUDA JAX, full precision)
with tempfile.TemporaryDirectory(dir=OUT) as td:
    pin, pout = td + "/in.pickle", td + "/out.pickle"
    pickle.dump({"slice_order": SECTIONS, "slice_list": slice_list, "fixnans": False, "all_pairs": False},
                open(pin, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest")
    r = subprocess.run([ENVS + "spadecoder_jaxgpu/bin/python", REPO_CODE + "align_pairs.py", pin, pout],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(4)
    res = pickle.load(open(pout, "rb"))
Palign_dis, Palign_orig = res["Palign_dis"], res["Palign_orig"]
log(f"alignment done ({len(Palign_dis)} pairs, solve {res['seconds']:.0f}s on {res['jax_devices']})")

# ------------------------------------------------------------------ kernel
kernel_all, geary = get_variabletranscr_bw_sparse(SECTIONS, slice_list, list(range(1, 30)), 'multislice', fixed_bw=0.01,
                                                  Palign_dis=Palign_dis, min_wt=0.0001, method='moscot',
                                                  batch_sz=2, nsim=a.nsim)
pickle.dump({"kernel": {k: v.numpy() for k, v in kernel_all.items()}, "geary": geary, "Palign_dis": Palign_dis,
             "Palign_orig": Palign_orig}, open(OUT + "kernel_align_sparse.pickle", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
log("kernel done")

# ------------------------------------------------------------------ imputation + stacks (merged imputed slices)
extra_slices = PM.impute_slices(Palign_orig, slice_list, SECTIONS, num_mid=a.num_augment, chunk_size=500)
log("imputation done")
sigma = int(8 / 2) / 2.0
stacks, eye = {}, {}
n_sl = len(SECTIONS)
for t in range(n_sl):
    tgt = SECTIONS[t]; seq = []
    if t != 0:
        src = SECTIONS[t - 1]
        seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(a.num_augment)]
    seq.append(('real', t, tgt + '_' + tgt))
    if t != n_sl - 1:
        src = SECTIONS[t + 1]
        seq += [('imp', (src, tgt, str(i)), None) for i in reversed(range(a.num_augment))]
        seq.append(('real', t + 1, src + '_' + tgt))
    sidx = 0 if t == 0 else (len(seq) - 1 if t == n_sl - 1 else int(len(seq) / 2))
    w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
    n_t = slice_list[t].shape[0]
    if n_t not in eye:
        eye[n_t] = SparseKernel.identity(n_t)
    ads, kers, wts, imp_X, imp_w = [], [], [], [], []
    for (kind, pay, kkey), wj in zip(seq, w):
        if kind == 'real':
            if pay == t:
                sidx_new = len(ads)
            ads.append(slice_list[pay]); wts.append(wj); kers.append(kernel_all[kkey].to(dev))
        else:
            imp_X.append(extra_slices[pay]); imp_w.append(wj)
    if imp_X:
        ad_m, Wm = S.merge_imputed_slices(slice_list[t], imp_X, imp_w)
        ads.append(ad_m); kers.append(eye[n_t]); wts.append(Wm)
    stacks[t] = (ads, kers, torch.tensor(np.array(wts)), sidx_new)
del extra_slices
log("stacks built")

# ------------------------------------------------------------------ fits
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=False)
deconv = {'cluster': {}, 'sc': {}}; res1 = {'cluster': {}, 'sc': {}}; alpha = {'cluster': {}, 'sc': {}}
for t in range(n_sl):
    name = SECTIONS[t]
    ads, kers, wts, sidx = stacks[t]
    for k in deconv:
        deconv[k][name], res1[k][name], alpha[k][name] = {}, {}, {}
    d, r1, al = S.spadecoder_slice_wrapper_ms(list(ads), sidx, Bbulk, ct_identity_bulk, adj_wts=wts, kernel_wt_list=kers,
                                              cell_mode='cluster', **common)
    deconv['cluster'][name][0], res1['cluster'][name][0], alpha['cluster'][name][0] = d, r1, al
    log(f"{name}: cluster fit done")
    d, r1, al = S.spadecoder_slice_wrapper_ms(list(ads), sidx, adata_sc_df, ct_identity_sc,
                                              adata_bulk_init=deconv['cluster'][name][0], adj_wts=wts, kernel_wt_list=kers,
                                              cell_mode='sc', **common)
    deconv['sc'][name][0], res1['sc'][name][0], alpha['sc'][name][0] = d, r1, al
    log(f"{name}: single-cell fit done (peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")
    torch.cuda.reset_peak_memory_stats()
    pickle.dump({'sc': deconv['sc'], 'cluster': deconv['cluster']},
                open(OUT + 'partial_deconv_' + BASE + '_sc_cluster.pickle', 'wb'), protocol=pickle.HIGHEST_PROTOCOL)

for kind, obj in [('deconv', deconv), ('res1', res1), ('alpha', alpha)]:
    for mode in ['sc', 'cluster']:
        with open(OUT + kind + '_' + BASE + '_' + mode + '.pickle', 'wb') as h:
            pickle.dump(obj[mode], h, protocol=pickle.HIGHEST_PROTOCOL)
log("all outputs written to", OUT)
