#!/usr/bin/env python
"""Held-out-gene expression prediction benchmark (5-fold over genes) on measured sections:
  d3 = Moffitt2018 MERFISH real slices (12), d4 = Janesick2023 Xenium (2), thymus = thymus Visium 16-19 pcw (4).

Genes = the genes shared by the spatial panel and the scRNA reference (all of them in these datasets), split into 5 folds
(seed 0). Fold f is removed from EVERY spatial section before normalisation and before every step that uses expression:
alignment (moscot), variable kernels (permutation test), imputation of intermediate slices, deconvolution.
Normalisation: both sides are total-count normalised to 1000 over the panel genes (spots and reference cells), so removing
genes and rescaling every spot / reference cell to 1000 over the RETAINED genes equals normalising the raw counts on the
retained genes. Held-out genes are put on the same scale with the same size factors:
  measured  y_ig = X_ig * 1000 / sum_{g' retained} X_ig'          (spot i)
  reference B'_gc = R_cg * 1000 / sum_{g' retained} R_cg'          (cell c)
Prediction (existing equation, figures_3g / make_fig3g_expr_codev2.py): cell-to-spot weights
  w[c, i] = sum_t res1[c, t, i] * p[t, i]          (SpaDecoder single-cell fit; res1 = softmax over cells within type t)
  zhat_gi = sum_c B'_gc w[c, i]                     (no alpha, as in the figure code)
Baselines with the same fits:
  type-mean : zhat_gi = sum_t p[t, i] Bbar_gt, Bbar = mean of B' over the reference cells of type t (get_ref_for_spatialloc)
              (p from the multi-slice fit; also from the single-slice fit)
  single-slice SpaDecoder: same equation with the single-slice fit (each section alone, its own self kernel).
Settings as the paper runs: code_v2_sparse, lambda 0, 500 Adam iterations, bw 0.01, min_wt 1e-4, variabletranscr kernels
(1-29 neighbours, 1000 permutations), moscot (adjacent sections), K = 20 imputed slices per side, kernel3d_bw_slices 8,
merged imputed slices, cluster fit then sc fit from log(cluster props); d3/d4 as run_realslices_sparse.py (batch_sz 2,
ct_identity_bulk identity), thymus as run_dataset_spadecoder_V2_sparse.py (batch_sz 500, identity).
Outputs: spadecoder_v2_sims/heldout_genes/<dataset>/fold<f>.pickle
  {'genes_heldout', 'genes_retained', 'sections', 'measured': {s: df spots x held}, 'pred': {method: {s: df}},
   'props': {'multi'|'single': {s: df types x spots}}}
Usage: CUDA_VISIBLE_DEVICES=<gpu> python run_heldout_genes.py --dataset d3 --fold 0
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
ap.add_argument("--dataset", required=True, choices=["d3", "d4", "thymus"])
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--nfolds", type=int, default=5)
ap.add_argument("--gpu_batch", type=int, default=128)
a = ap.parse_args()
ROOT = DATA_ROOT
ENVS = ENVS_ROOT
OUT = ROOT + "spadecoder_v2_sims/heldout_genes/" + a.dataset + "/"
os.makedirs(OUT, exist_ok=True)
OUTF = OUT + "fold" + str(a.fold) + ".pickle"
K_AUG, BW3D = 20, 8
sys.path.insert(0, ROOT)
import torch, anndata
import spadecoder.code as S
from spadecoder.code.sparse_ops import ADJ_MIN_3DWT
import spadecoder.code.processing_for_model as PM
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
import scanpy as sc
from scipy.sparse import issparse
dev = S.device
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
dense = lambda x: x.toarray() if issparse(x) else np.asarray(x)

# ------------------------------------------------------------------ data (normalised, as the paper runs)
if a.dataset in ("d3", "d4"):
    cfg = {"d3": ("dataset1_merfish_moffitt2018", "scrna_ref_normnolog_nov2024_1k.h5ad", "_normnolog_nov2024_1k",
                  "Cell class (determined from clustering of all cells)"),
           "d4": ("dataset12_xenium", "scrna_ref_norm1knolog.h5ad", "_norm1knolog", "Anno")}[a.dataset]
    D = ROOT + cfg[0] + "/"
    ref = sc.read(D + "data/" + cfg[1]); KEY = cfg[3]
    L0 = pickle.load(open(D + "results/simulations/v2_numaugment_test/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2"
                          + cfg[2] + ".pickle", "rb"))["linear_0"][0]
    keys = sorted(L0.keys(), key=int)
    SECTIONS = [str(k) for k in keys]
    SL = [L0[k] for k in keys]
    FIXNANS, BATCH = True, 2
else:
    D = ROOT + "dataset11_thymus_curated_TECsubsets/"
    ref = sc.read(D + "data/scRNA_norm.h5ad"); KEY = "cell_type_level_0_episub"
    spa = pickle.load(open(D + "data/spatial_norm.pickle", "rb"))
    SECTIONS = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
    SL = []
    for s in SECTIONS:
        ad = spa[s]; xy = ad.obsm['spatial']
        if xy.max() > 1.0 or xy.min() < 0.0:
            ad.obsm['spatial'] = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0))
        SL.append(ad)
    FIXNANS, BATCH = False, 500
genes = sorted(set.intersection(*[set(x.var_names) for x in SL]) & set(ref.var_names))
rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(genes), a.nfolds)
held = sorted(folds[a.fold]); keep = [g for g in genes if g not in set(held)]
log("dataset", a.dataset, "sections", SECTIONS, "spots", [x.shape[0] for x in SL], "genes", len(genes),
    "fold", a.fold, "held out", len(held), "retained", len(keep))


def split_norm(X, cols):
    """X (n x genes, normalised to 1000 over the panel) -> retained part renormalised to 1000, held-out part on the same scale"""
    X = pd.DataFrame(dense(X), columns=cols)
    f = 1000.0 / X[keep].sum(axis=1).to_numpy()
    f[~np.isfinite(f)] = 0.0
    return X[keep].to_numpy() * f[:, None], X[held].to_numpy() * f[:, None]


SLr, MEAS = [], {}
for s, ad in zip(SECTIONS, SL):
    Xk, Xh = split_norm(ad.X, list(ad.var_names))
    n = anndata.AnnData(X=Xk.astype(np.float32), obs=ad.obs.copy(), var=pd.DataFrame(index=keep))
    n.obsm['spatial'] = np.asarray(ad.obsm['spatial'])
    SLr.append(n)
    MEAS[s] = pd.DataFrame(Xh, index=ad.obs_names, columns=held)
Rk, Rh = split_norm(ref.X, list(ref.var_names))
ref_k = anndata.AnnData(X=Rk.astype(np.float32), obs=ref.obs.copy(), var=pd.DataFrame(index=keep))
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(ref_k, KEY)
ct_props = PM.get_ct_props_in_ref(ref_k, Bbulk, ct_key=KEY)
ct_identity_bulk = pd.DataFrame(np.diag(np.ones(ct_props.shape[0])), index=list(ct_props.index),
                                columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = ref_k.to_df().T
TYPES = list(Bbulk.columns)
Bh = pd.DataFrame(Rh, index=ref.obs_names, columns=held)                                   # cells x held
Bbar = Bh.groupby(ref.obs[KEY].values).mean().loc[TYPES]                                   # types x held
cell_order = list(ct_identity_sc.index)
assert list(adata_sc_df.columns) == cell_order
Bh_np = Bh.loc[cell_order].to_numpy().T.astype(np.float64)                                 # held x cells
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=BW3D, gt_align=False,
              batch_sz=BATCH)

# ------------------------------------------------------------------ alignment, kernels, imputation on retained genes
with tempfile.TemporaryDirectory(dir=OUT) as td:
    pin, pout = td + "/in.pickle", td + "/out.pickle"
    pickle.dump({"slice_order": SECTIONS, "slice_list": SLr, "fixnans": FIXNANS, "all_pairs": False},
                open(pin, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest")
    r = subprocess.run([ENVS + "spadecoder_jaxgpu/bin/python", REPO_CODE + "align_pairs.py", pin, pout],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(4)
    res = pickle.load(open(pout, "rb"))
Palign_dis, Palign_orig = res["Palign_dis"], res["Palign_orig"]
log("alignment done")
kernel_all, _ = get_variabletranscr_bw_sparse(SECTIONS, SLr, list(range(1, 30)), 'multislice', fixed_bw=0.01,
                                              Palign_dis=Palign_dis, min_wt=0.0001, method='moscot', gt_align=False,
                                              batch_sz=2, nsim=1000)
log("kernels done")
extra = PM.impute_slices(Palign_orig, SLr, SECTIONS, num_mid=K_AUG, chunk_size=500)
log("imputation done")


def fit(ads, sidx, kers, wts):
    d_cl, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, Bbulk, ct_identity_bulk, adj_wts=wts, kernel_wt_list=kers,
                                               cell_mode='cluster', **common)
    d_sc, res1, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, adata_sc_df, ct_identity_sc, adata_bulk_init=d_cl,
                                                  adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **common)
    Vr = d_sc.loc[list(ct_identity_sc.columns)].to_numpy().astype(np.float32)               # types (res1 order) x spots
    W = np.einsum('ctn,tn->cn', np.asarray(res1, dtype=np.float32), Vr, optimize=True)      # cells x spots (CPU)
    del res1
    zc = (Bh_np @ W.astype(np.float64)).T                                                    # spots x held
    zt = d_sc.loc[TYPES].to_numpy().T @ Bbar.to_numpy()                                      # spots x held
    return d_sc, zc, zt


state = pickle.load(open(OUTF + ".partial", "rb")) if os.path.exists(OUTF + ".partial") else \
    {'pred': {'spadecoder': {}, 'typemean': {}, 'singleslice': {}, 'typemean_single': {}}, 'props': {'multi': {}, 'single': {}}}
sigma = int(BW3D / 2) / 2.0
n_sl = len(SECTIONS)
for t in range(n_sl):
    tgt = SECTIONS[t]
    if tgt in state['props']['multi'] and tgt in state['props']['single']:
        continue
    seq = []
    if t != 0:
        src = SECTIONS[t - 1]
        seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(K_AUG)]
    seq.append(('real', t, tgt + '_' + tgt))
    if t != n_sl - 1:
        src = SECTIONS[t + 1]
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
            ads.append(SLr[pay]); wts.append(wj); kers.append(kernel_all[kkey].to(dev))
        else:
            imp_X.append(extra[pay]); imp_w.append(wj)
    if imp_X:
        ad_m, Wm = S.merge_imputed_slices(SLr[t], imp_X, imp_w)
        ads.append(ad_m); kers.append(SparseKernel.identity(SLr[t].shape[0])); wts.append(Wm)
    idx = SLr[t].obs_names
    d, zc, zt = fit(ads, sidx_new, kers, torch.tensor(np.array(wts)))
    state['props']['multi'][tgt] = d
    state['pred']['spadecoder'][tgt] = pd.DataFrame(zc, index=idx, columns=held)
    state['pred']['typemean'][tgt] = pd.DataFrame(zt, index=idx, columns=held)
    d, zc, zt = fit([SLr[t]], 0, [kernel_all[tgt + '_' + tgt].to(dev)], None)
    state['props']['single'][tgt] = d
    state['pred']['singleslice'][tgt] = pd.DataFrame(zc, index=idx, columns=held)
    state['pred']['typemean_single'][tgt] = pd.DataFrame(zt, index=idx, columns=held)
    y = MEAS[tgt]
    cor = lambda p: np.nanmedian([np.corrcoef(y[g], p[g])[0, 1] if y[g].std() > 0 and p[g].std() > 0 else np.nan for g in held])
    log(f"{tgt} ({t + 1}/{n_sl}): median gene corr  spadecoder {cor(state['pred']['spadecoder'][tgt]):.3f}  "
        f"typemean {cor(state['pred']['typemean'][tgt]):.3f}  singleslice {cor(state['pred']['singleslice'][tgt]):.3f}  "
        f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    torch.cuda.reset_peak_memory_stats()
    pickle.dump(state, open(OUTF + ".partial", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
state.update(genes_heldout=held, genes_retained=keep, sections=SECTIONS, measured=MEAS,
             coords={s_: pd.DataFrame(np.asarray(n_.obsm['spatial'])[:, :2], index=n_.obs_names, columns=['x', 'y']) for s_, n_ in zip(SECTIONS, SLr)}, dataset=a.dataset, fold=a.fold)
pickle.dump(state, open(OUTF, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
os.remove(OUTF + ".partial")
log("done", OUTF)
