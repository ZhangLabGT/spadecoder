#!/usr/bin/env python
"""d4 (dataset12_xenium, two real Xenium sections): robustness of multi-slice SpaDecoder to errors in the OT alignment.
Fitted moscot plans are perturbed with ot_perturb_real.py ('basic', 'boundary'; 5 / 10 / 20% of the mass redirected, row and
column sums unchanged) and the default multi-slice fit is redone (settings of run_realslices_sparse.py: lambda 0, 500 Adam
iterations, cluster then sc fit, K = 20, bw3d 8, bandwidth 0.01, ct_identity_bulk = identity, batch_sz 2).
Control = existing v2_sparse_default result. The same cached imputed slices (same noise) are used here, shifted only by the change of plan:
  merged imputed slice += sum_m w_m (1 - t_m) / W * (P~ - P)^T X_B.
Spots are fitted independently, so only spots whose plan column changed are refitted; all others keep the control result.
The measured neighbour itself has slice weight ~1e-25 (below float32 resolution) and is left out of the stack.
--check: refits 150 unperturbed spots and compares with the control; also checks that the cached imputed slices belong to the cached plan.
Output: dataset12_xenium/results/simulations/ot_perturbation/seed<k>.pickle
Usage: CUDA_VISIBLE_DEVICES=3 python run_ot_perturbation_d4.py --seed 0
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
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--check", action="store_true")
ap.add_argument("--k_regions", type=int, default=3); ap.add_argument("--gpu_batch", type=int, default=128); a = ap.parse_args()
ROOT = DATA_ROOT; SIM = ROOT + "dataset12_xenium/results/simulations/"
PK = SIM + "v2_numaugment_test/pickles/"; OUT = SIM + "ot_perturbation/"; os.makedirs(OUT, exist_ok=True)
STR, K, B = [0.05, 0.10, 0.20], 20, 'sptsz_50_nneigh_10_nbdswaps_2'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "spadecoder_v2_sims")
import torch, anndata, scanpy as sc
import spadecoder.code as S
import spadecoder.code.processing_for_model as PM
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
from ot_perturb_real import perturb, regions
dev = S.device; T0 = time.time(); log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
ref = sc.read(ROOT + "dataset12_xenium/data/scrna_ref_norm1knolog.h5ad")
Bbulk, id_sc = PM.get_ref_for_spatialloc(ref, "Anno"); ct_props = PM.get_ct_props_in_ref(ref, Bbulk, ct_key="Anno")
id_bulk = pd.DataFrame(np.eye(len(ct_props)), index=list(ct_props.index), columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
refdf = ref.to_df().T
L = pickle.load(open(PK + f'multi_slice_simulated_{B}_norm1knolog.pickle', 'rb'))['linear_0'][0]
sl = [L[0], L[1]]; xy = [np.asarray(s.obsm['spatial'], float) for s in sl]; types = list(sl[0].obs.columns)
Porig = pickle.load(open(PK + f'moscot_alignorig_{B}_norm1knolog.pickle', 'rb'))
extra = pickle.load(open(PK + f'impute_path_{B}_parbw_0.01_norm1knolog_moscot_multislice_variabletranscr_numaugment_{K}.pickle', 'rb'))
f = glob.glob(SIM + 'v2_sparse_default/deconv_multislice*num_augment_20_*_sc.pickle'); assert len(f) == 1
CTRL = pickle.load(open(f[0], 'rb'))
pr = [(lambda x: x / x.sum(1, keepdims=True))(s.obs[types].to_numpy(float)) for s in sl]
lab, cen = regions(pr, xy, a.k_regions)
kern, _ = get_variabletranscr_bw_sparse(['0', '1'], sl, list(range(1, 30)), 'singleslice', fixed_bw=0.01, min_wt=0.0001, method='moscot',
                                        gt_align=False, batch_sz=2, nsim=1000)
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500, n_spatial_neigh=10,
              nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=False, batch_sz=2)
dist = np.array([0] + [K - m for m in range(K)] + [K + 1]); w = np.array([PM.gaussian_kernel_for3d(d, 2.0) for d in dist]); w = w / w.sum()
wA, wi = w[0], w[1:K + 1]; tm = (np.arange(K) + 1) / (K + 1)
log('weights: target', wA, 'imputed', wi.sum(), 'measured neighbour', w[-1], '| partner share', (wi * (1 - tm)).sum())


def fit(t, X, I):
    """deconvolution of target spots I of slice t with merged imputed expression X (len(I) x genes)"""
    if len(I) % 2:
        I, X = np.append(I, I[-1]), np.vstack([X, X[-1:]])
    obs = sl[t].obs.iloc[I].copy(); obs.index = [str(v) for v in range(len(I))]
    mk = anndata.AnnData(X=X.astype(np.float32), obs=obs, var=sl[t].var.copy())
    k = kern[f'{t}_{t}']; It = torch.as_tensor(I, device=dev); kb = SparseKernel(k.idx[:, It], k.val[:, It], sl[t].shape[0])
    kw = dict(adj_wts=torch.tensor(np.array([wi.sum(), wA])), kernel_wt_list=[SparseKernel.identity(len(I)), kb], **common)
    cl = S.spadecoder_slice_wrapper_ms([mk, sl[t]], 0, Bbulk, id_bulk, cell_mode='cluster', **kw)[0]
    return S.spadecoder_slice_wrapper_ms([mk, sl[t]], 0, refdf, id_sc, adata_bulk_init=cl, cell_mode='sc', **kw)[0].loc[types].to_numpy()


res = dict(types=types, regions=lab, region_centers=pd.DataFrame(cen, columns=types), plans=[], pred={}, changed={}, moved={})
for t in (0, 1):
    q = 1 - t; P = np.asarray(Porig[(str(q), str(t))], np.float64)
    XA, XB = (np.asarray(sl[v].X, np.float64) for v in (t, q))
    ad_m, Wm = S.merge_imputed_slices(sl[t], [extra[(str(q), str(t), str(m))] for m in range(K)], list(wi)); Xc = np.asarray(ad_m.X, np.float64)
    ctrl = CTRL[str(t)][0].loc[types].to_numpy(); res['pred'][(t, 'control', 0.0)] = ctrl
    if a.check:
        m = 5; e = np.asarray(extra[(str(q), str(t), str(m))], np.float64) - ((1 - tm[m]) * P.T @ XB + tm[m] * P.sum(0)[:, None] * XA)
        log(f'slice {t}: cached imputed slice minus formula: mean {e.mean():.4f} sd {e.std():.4f} (expected 0, 0.1)')
        I = np.sort(np.random.default_rng(1).choice(len(Xc), 150, replace=False)); t1 = time.time(); x = fit(t, Xc[I], I)[:, :150]
        log(f'slice {t}: 150 unperturbed spots refitted in {time.time() - t1:.0f}s, vs control: max |diff| {np.abs(x - ctrl[:, I]).max():.2e}, mean |diff| '
            f'{np.abs(x - ctrl[:, I]).mean():.2e}; mean |single control spot - truth| {np.abs(ctrl[:, I].T - pr[t][I]).mean():.3f}')
        continue
    rowsX, rowsI, seen, cnt, where = [], [], {}, 0, {}
    for mi, mode in enumerate(('basic', 'boundary')):
        for s, (Q, info) in perturb(P, xy[t], xy[q], STR, mode, [a.seed, t, mi], lab[t], lab[q]).items():
            dif = Q - P; ch = np.where(np.abs(dif).sum(0) > 1e-9)[0]; dX = float((wi * (1 - tm)).sum() / wi.sum()) * (dif.T @ XB)
            ix = []
            for i in ch:
                key = (i, dX[i].round(7).tobytes())
                if key not in seen:
                    seen[key] = cnt; cnt += 1; rowsX.append(Xc[i] + dX[i]); rowsI.append(i)
                ix.append(seen[key])
            where[(mode, s)] = (ch, np.array(ix)); res['plans'].append(dict(seed=a.seed, target=t, mode=mode, **info))
            res['changed'][(t, mode, s)] = np.isin(np.arange(len(Xc)), ch); res['moved'][(t, mode, s)] = np.clip(dif, 0, None).sum(0)
    log(f'slice {t}: {cnt} spot fits'); out = []
    for c in range(0, cnt, 1024):
        I = np.array(rowsI[c:c + 1024]); out.append(fit(t, np.array(rowsX[c:c + 1024]), I)[:, :len(I)]); log(f'   {min(c + 1024, cnt)}/{cnt}')
    out = np.concatenate(out, 1)
    for (mode, s), (ch, ix) in where.items():
        x = ctrl.copy(); x[:, ch] = out[:, ix]; res['pred'][(t, mode, s)] = x
if not a.check:
    res['plans'] = pd.DataFrame(res['plans']); print(res['plans'].round(3).to_string())
    pickle.dump(res, open(OUT + f'seed{a.seed}.pickle', 'wb'), protocol=4)
log('all done')
