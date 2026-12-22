#!/usr/bin/env python
"""Real sections, d3 (dataset1_merfish_moffitt2018, 12 sections) or d4 (dataset12_xenium, 2 sections): robustness of multi-slice SpaDecoder to errors in the OT alignment.
Fitted moscot plans are perturbed with ot_perturb_real.py ('basic', 'boundary'; 5 / 10 / 20% of the mass redirected, row and
column sums unchanged) and the default multi-slice fit is redone (settings of run_realslices_sparse.py: lambda 0, 500 Adam
iterations, cluster then sc fit, K = 20, bw3d 8, bandwidth 0.01, ct_identity_bulk = identity, batch_sz 2).
Every neighbour's plan is perturbed (interior sections have two).
Control = existing result (d4: v2_sparse_default; d3: v2_numaugment_test/out, code_v2). The same cached imputed slices (same noise) are used here, shifted only by the change of plan:
  merged imputed slice += sum_m w_m (1 - t_m) / W * (P~ - P)^T X_B.
Spots are fitted independently, so only spots whose plan column changed are refitted; all others keep the control result.
The measured neighbour itself has slice weight ~1e-25 (below float32 resolution) and is left out of the stack.
--check: refits 150 unperturbed spots and compares with the control; also checks that the cached imputed slices belong to the cached plan.
Output: <dataset>/results/simulations/ot_perturbation/seed<k>.pickle
Usage: CUDA_VISIBLE_DEVICES=3 python run_ot_perturbation_real.py --dataset d3 --seed 0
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
import os, sys, time, pickle, argparse, glob
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["d3", "d4"], required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--check", action="store_true"); ap.add_argument("--control", action="store_true", help="refit the unperturbed control of every spot -> control.pickle (used for d3, whose existing control is code_v2)")
ap.add_argument("--k_regions", type=int, default=3); ap.add_argument("--gpu_batch", type=int, default=128); a = ap.parse_args()
ROOT = DATA_ROOT; 
CFG = {"d3": ("dataset1_merfish_moffitt2018", "scrna_ref_normnolog_nov2024_1k.h5ad", "_normnolog_nov2024_1k",
              "Cell class (determined from clustering of all cells)", "v2_numaugment_test/out"),
       "d4": ("dataset12_xenium", "scrna_ref_norm1knolog.h5ad", "_norm1knolog", "Anno", "v2_sparse_default")}[a.dataset]
SIM = ROOT + CFG[0] + "/results/simulations/"; SUF, KEY = CFG[2], CFG[3]
PK = SIM + "v2_numaugment_test/pickles/"; OUT = SIM + "ot_perturbation/"; os.makedirs(OUT, exist_ok=True)
STR, K, B = [0.05, 0.10, 0.20], 20, 'sptsz_50_nneigh_10_nbdswaps_2'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "spadecoder_v2_sims")
import torch, anndata, scanpy as sc
import spadecoder.code as S
import spadecoder.code.processing_for_model as PM
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
from ot_perturb_real import perturb, regions
dev = S.device; T0 = time.time(); log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
ref = sc.read(ROOT + CFG[0] + "/data/" + CFG[1])
Bbulk, id_sc = PM.get_ref_for_spatialloc(ref, KEY); ct_props = PM.get_ct_props_in_ref(ref, Bbulk, ct_key=KEY)
id_bulk = pd.DataFrame(np.eye(len(ct_props)), index=list(ct_props.index), columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
refdf = ref.to_df().T
L = pickle.load(open(PK + f'multi_slice_simulated_{B}{SUF}.pickle', 'rb'))['linear_0'][0]
ks = sorted(L, key=int); so = [str(k) for k in ks]; sl = [L[k] for k in ks]; xy = [np.asarray(s.obsm['spatial'], float) for s in sl]; types = list(id_sc.columns); assert all(set(x.obs.columns) <= set(types) for x in sl)
Porig = pickle.load(open(PK + f'moscot_alignorig_{B}{SUF}.pickle', 'rb'))
extra = pickle.load(open(PK + f'impute_path_{B}_parbw_0.01{SUF}_moscot_multislice_variabletranscr_numaugment_{K}.pickle', 'rb'))
f = glob.glob(SIM + CFG[4] + '/deconv_multislice_variabletranscr_*bw_slices_8_num_augment_20_nspatialneigh_10_*_sc.pickle'); assert len(f) == 1
CTRL = pickle.load(open(f[0], 'rb'))
pr = [(lambda x: x / x.sum(1, keepdims=True))(s.obs.reindex(columns=types, fill_value=0.0).to_numpy(float)) for s in sl]
lab, cen = regions(pr, xy, a.k_regions)
kern, _ = get_variabletranscr_bw_sparse(so, sl, list(range(1, 30)), 'singleslice', fixed_bw=0.01, min_wt=0.0001, method='moscot',
                                        gt_align=False, batch_sz=2, nsim=1000)
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500, n_spatial_neigh=10,
              nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=False, batch_sz=2)
tm = (np.arange(K) + 1) / (K + 1); g3 = lambda d: PM.gaussian_kernel_for3d(d, 2.0)


def weights(nn):
    """slice weights with nn measured neighbours: target, imputed (per side, m = 0..K-1), partner share"""
    wi = np.array([g3(K - m) for m in range(K)]); Z = g3(0) + nn * (wi.sum() + g3(K + 1))
    return g3(0) / Z, wi / Z


for nn in (1, 2):
    wA, wi = weights(nn); log(nn, 'neighbour(s): weight target', round(wA, 4), 'partner share in total', round(nn * (wi * (1 - tm)).sum(), 4))


def fit(t, X, I, wA, Wm):
    """deconvolution of target spots I of slice t with merged imputed expression X (len(I) x genes)"""
    if len(I) % 2:
        I, X = np.append(I, I[-1]), np.vstack([X, X[-1:]])
    obs = sl[t].obs.iloc[I].copy(); obs.index = [str(v) for v in range(len(I))]
    mk = anndata.AnnData(X=X.astype(np.float32), obs=obs, var=sl[t].var.copy())
    k = kern[so[t] + '_' + so[t]]; It = torch.as_tensor(I, device=dev); kw_ = max(int((k.val[:, It] != 0).sum(0).max()), 1)   # trim the neighbour list to this subset (zeros are last)
    kb = SparseKernel(k.idx[:kw_, It], k.val[:kw_, It], sl[t].shape[0])
    kw = dict(adj_wts=torch.tensor(np.array([Wm, wA])), kernel_wt_list=[SparseKernel.identity(len(I)), kb], **common)
    cl = S.spadecoder_slice_wrapper_ms([mk, sl[t]], 0, Bbulk, id_bulk, cell_mode='cluster', **kw)[0]
    return S.spadecoder_slice_wrapper_ms([mk, sl[t]], 0, refdf, id_sc, adata_bulk_init=cl, cell_mode='sc', **kw)[0].loc[types].to_numpy()


res = dict(types=types, regions=lab, region_centers=pd.DataFrame(cen, columns=types), plans=[], pred={}, changed={}, moved={})
part = OUT + f'partial_seed{a.seed}.pickle'; done = set()
if os.path.exists(part) and not (a.check or a.control):
    res, done = pickle.load(open(part, 'rb')); log('resume, sections done', sorted(done))
for t in range(len(sl)):
    if t in done:
        continue
    nb = [q for q in (t - 1, t + 1) if 0 <= q < len(sl)]; wA, wi = weights(len(nb))
    PP = {q: np.asarray(Porig[(so[q], so[t])], np.float64) for q in nb}; XB = {q: np.asarray(sl[q].X, np.float64) for q in nb}
    ad_m, Wm = S.merge_imputed_slices(sl[t], [extra[(so[q], so[t], str(m))] for q in nb for m in range(K)], list(wi) * len(nb)); Xc = np.asarray(ad_m.X, np.float64)
    ctrl = CTRL[so[t]][0].loc[types].to_numpy(); res['pred'][(t, 'control', 0.0)] = ctrl
    if a.check:
        m = 5; q = nb[0]; P = PP[q]
        e = np.asarray(extra[(so[q], so[t], str(m))], np.float64) - ((1 - tm[m]) * P.T @ XB[q] + tm[m] * P.sum(0)[:, None] * np.asarray(sl[t].X, np.float64))
        log(f'slice {t}: cached imputed slice minus formula: mean {e.mean():.4f} sd {e.std():.4f} (expected 0, 0.1)')
        n = min(128, len(Xc)); I = np.sort(np.random.default_rng(1).choice(len(Xc), n, replace=False)); t1 = time.time(); x = fit(t, Xc[I], I, wA, Wm)[:, :n]
        log(f'slice {t}: {n} unperturbed spots refitted in {time.time() - t1:.0f}s, vs control: max |diff| {np.abs(x - ctrl[:, I]).max():.2e}, mean |diff| '
            f'{np.abs(x - ctrl[:, I]).mean():.2e}; mean |control - truth| {np.abs(ctrl[:, I].T - pr[t][I]).mean():.3f}')
        if t >= 1:
            break
        continue
    if a.control:
        res['pred'][(t, 'control', 0.0)] = fit(t, Xc, np.arange(len(Xc)), wA, Wm)[:, :len(Xc)]; log(f'control slice {t}'); continue
    rowsX, rowsI, seen, cnt, where = [], [], {}, 0, {}
    for mi, mode in enumerate(('basic', 'boundary')):
        pt = {q: perturb(PP[q], xy[t], xy[q], STR, mode, [a.seed, t, q, mi], lab[t], lab[q]) for q in nb}
        for s in STR:
            dX, tc, mv = np.zeros_like(Xc), np.zeros(len(Xc), bool), np.zeros(len(Xc))
            for q in nb:
                Q, info = pt[q][s]; dif = Q - PP[q]; tc |= np.abs(dif).sum(0) > 1e-9; mv += np.clip(dif, 0, None).sum(0) / len(nb)
                dX += float((wi * (1 - tm)).sum() / Wm) * (dif.T @ XB[q]); res['plans'].append(dict(seed=a.seed, target=t, partner=q, mode=mode, **info))
            ch = np.where(tc)[0]; ix = []
            for i in ch:
                key = (i, dX[i].round(7).tobytes())
                if key not in seen:
                    seen[key] = cnt; cnt += 1; rowsX.append(Xc[i] + dX[i]); rowsI.append(i)
                ix.append(seen[key])
            where[(mode, s)] = (ch, np.array(ix)); res['changed'][(t, mode, s)] = tc; res['moved'][(t, mode, s)] = mv
    log(f'slice {t}: {cnt} spot fits'); out = []
    for c in range(0, cnt, 1024):
        I = np.array(rowsI[c:c + 1024]); out.append(fit(t, np.array(rowsX[c:c + 1024]), I, wA, Wm)[:, :len(I)]); log(f'   {min(c + 1024, cnt)}/{cnt}')
    out = np.concatenate(out, 1)
    for (mode, s), (ch, ix) in where.items():
        x = ctrl.copy(); x[:, ch] = out[:, ix]; res['pred'][(t, mode, s)] = x
    done.add(t); pickle.dump((res, done), open(part + '.tmp', 'wb'), protocol=4); os.replace(part + '.tmp', part)
if a.control:
    pickle.dump(res['pred'], open(OUT + 'control.pickle', 'wb'), protocol=4)
elif not a.check:
    res['plans'] = pd.DataFrame(res['plans']); print(res['plans'].round(3).to_string())
    pickle.dump(res, open(OUT + f'seed{a.seed}.pickle', 'wb'), protocol=4)
    os.remove(part)
log('all done')
