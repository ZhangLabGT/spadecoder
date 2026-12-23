#!/usr/bin/env python
"""Thymus Visium denoising by molecule thinning (copy of run_heldout_genes.py: same SpaDecoder pipeline and settings).

For each section and seed: raw UMI counts Y (spatial_raw.pickle, in-tissue spots, the paper's 1141-gene panel = the genes of
spatial_norm.pickle / scRNA_norm.h5ad) are split into two disjoint halves of the molecules
    A_ig ~ Binomial(Y_ig, 0.5),  B_ig = Y_ig - A_ig        (numpy default_rng(seed), sections in order)
SpaDecoder sees ONLY A, preprocessed as the paper's spatial_norm (normalize_total to 1000 over the panel genes, spots with
0 counts left at 0): alignment (moscot), variable kernels, imputation, multi-slice fit, and the single-slice fit.
Reconstruction of every panel gene (existing equation, make_fig3g_expr_codev2.py; no alpha):
    Xhat_gi = sum_c B'_gc w[c, i],  w[c, i] = sum_t res1[c, t, i] p[t, i]       B' = scRNA_norm (per 1000 over the panel)
also typemean (sum_t p_ti Bbar_gt) and the single-slice versions. B is never used by the pipeline; it is the scoring target
(eval_thymus_thinning.py), with A and Xhat compared to B on the same per-1000 scale: B_norm = B / sum_panel(B) * 1000.
Gene panel: fixed to the paper's panel (selected once from the full data: scRNA DE genes x spatial HVGs); identical for A
and Xhat, so it does not favour either.
Outputs: spadecoder_v2_sims/thymus_thinning/seed<k>.pickle {'seed', 'sections', 'genes', 'A_norm', 'B_norm', 'A_total',
         'B_total', 'pred': {'spadecoder'|'typemean'|'singleslice'|'typemean_single': {s: df spots x genes}}, 'props'}
Usage: CUDA_VISIBLE_DEVICES=<gpu> python run_thymus_thinning.py --seed 0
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
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--gpu_batch", type=int, default=128)
a = ap.parse_args()
ROOT = DATA_ROOT
ENVS = ENVS_ROOT
OUT = ROOT + "spadecoder_v2_sims/thymus_thinning/"
os.makedirs(OUT, exist_ok=True)
OUTF = OUT + "seed" + str(a.seed) + ".pickle"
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

# ------------------------------------------------------------------ data: thinning of the raw thymus counts
D = ROOT + "dataset11_thymus_curated_TECsubsets/"
ref = sc.read(D + "data/scRNA_norm.h5ad"); KEY = "cell_type_level_0_episub"
spa_norm = pickle.load(open(D + "data/spatial_norm.pickle", "rb"))
spa_raw = pickle.load(open(D + "data/spatial_raw.pickle", "rb"))
SECTIONS = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
genes = list(ref.var_names)
assert all(list(spa_norm[s].var_names) == genes for s in SECTIONS), 'panel differs between reference and spatial_norm'
held = genes; keep = genes                       # names used by fit(): every panel gene is reconstructed
rng = np.random.default_rng(a.seed)
SLr, A_N, B_N, A_T, B_T = [], {}, {}, {}, {}
for s in SECTIONS:
    r = spa_raw[s]; n = spa_norm[s]
    assert (r.obs_names == n.obs_names).all()
    Y = dense(r[:, genes].X)
    assert np.allclose(Y, np.round(Y)) and Y.min() >= 0, 'raw counts expected'
    Y = np.round(Y).astype(np.int64)
    A = rng.binomial(Y, 0.5); B = Y - A
    def nz(X):
        t = X.sum(1).astype(np.float64)
        return X * np.divide(1000.0, t, out=np.zeros_like(t), where=t > 0)[:, None], t
    An, At = nz(A); Bn, Bt = nz(B)
    x = anndata.AnnData(X=An.astype(np.float32), obs=n.obs.copy(), var=pd.DataFrame(index=genes))
    xy = np.asarray(n.obsm['spatial'])
    if xy.max() > 1.0 or xy.min() < 0.0:
        xy = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0))
    x.obsm['spatial'] = xy
    SLr.append(x)
    A_N[s] = pd.DataFrame(An, index=n.obs_names, columns=genes); B_N[s] = pd.DataFrame(Bn, index=n.obs_names, columns=genes)
    A_T[s] = pd.Series(At, index=n.obs_names); B_T[s] = pd.Series(Bt, index=n.obs_names)
MEAS = B_N
FIXNANS, BATCH = False, 500
log("seed", a.seed, "sections", SECTIONS, "spots", [x.shape[0] for x in SLr], "genes", len(genes),
    "median UMI per spot A / B", [int(np.median(A_T[s])) for s in SECTIONS], [int(np.median(B_T[s])) for s in SECTIONS])
ref_k = anndata.AnnData(X=dense(ref.X).astype(np.float32), obs=ref.obs.copy(), var=pd.DataFrame(index=genes))
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(ref_k, KEY)
ct_props = PM.get_ct_props_in_ref(ref_k, Bbulk, ct_key=KEY)
ct_identity_bulk = pd.DataFrame(np.diag(np.ones(ct_props.shape[0])), index=list(ct_props.index),
                                columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = ref_k.to_df().T
TYPES = list(Bbulk.columns)
Bh = pd.DataFrame(dense(ref.X), index=ref.obs_names, columns=genes)                       # cells x genes (per 1000)
Bbar = Bh.groupby(ref.obs[KEY].values).mean().loc[TYPES]
cell_order = list(ct_identity_sc.index)
assert list(adata_sc_df.columns) == cell_order
Bh_np = Bh.loc[cell_order].to_numpy().T.astype(np.float64)                                 # genes x cells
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
state.update(seed=a.seed, genes=genes, sections=SECTIONS, A_norm=A_N, B_norm=B_N, A_total=A_T, B_total=B_T,
             coords={s_: pd.DataFrame(np.asarray(n_.obsm['spatial'])[:, :2], index=n_.obs_names, columns=['x', 'y']) for s_, n_ in zip(SECTIONS, SLr)})
pickle.dump(state, open(OUTF, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
os.remove(OUTF + ".partial")
log("done", OUTF)
