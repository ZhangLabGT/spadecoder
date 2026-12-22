#!/usr/bin/env python
"""Robustness of multi-slice SpaDecoder to errors in the OT alignment (Moffitt / Choi / Haviv simulations).
The fitted moscot plans of both neighbours (B -> A, cached moscot_alignorig_*) are perturbed (ot_perturb.py: 'basic',
'boundary'; mass-preserving swaps) and the DEFAULT multi-slice fit (both neighbours, K = 20 imputed slices per side, lambda 0,
500 Adam iterations, cluster fit then sc fit; as run_sim_sparse.py) is redone with the same seed for the imputation noise, so
control (fitted plan) and perturbed fits differ only in the plan.

The plan enters the fit through the imputed slices: x_m = (1 - t_m) P^T X_B + t_m colsum(P) X_A + noise. Its other use, the
cross-slice kernel of the measured neighbour, has slice weight ~1e-25 and is below float32 resolution, so the measured
neighbours are left out of the stack (--check compares with the full stack).
Spots are fitted independently (lambda 0, no early stopping), so a target spot whose plan columns are unchanged has exactly the control
result: one batch = all control spots + each distinct changed (spot, plan columns).

Outputs <dataset>/results/simulations/ot_perturbation/
  spots_nbdswaps_<n>.csv (per condition, real, target, spot), slices_nbdswaps_<n>.csv (eval_deconv3 rmse/corr/jsd per target),
  plans_nbdswaps_<n>.csv (achieved change etc. per pair), deconv_nbdswaps_<n>.pickle {real: {target: {condition: df}}}
Usage: CUDA_VISIBLE_DEVICES=3 python run_ot_perturbation.py --dataset moffitt --nswaps 2 [--targets 0 1 ...] [--tag a]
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
import os, sys, time, pickle, argparse, glob, zlib
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["moffitt", "choi", "haviv"])
ap.add_argument("--nswaps", type=int, required=True)
ap.add_argument("--reals", nargs="+", default=None)
ap.add_argument("--targets", type=int, nargs="+", default=None)
ap.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.10, 0.20])
ap.add_argument("--gpu_spots", type=int, default=250)
ap.add_argument("--tag", default="")
ap.add_argument("--check", action="store_true", help="first real/target only: control vs the full run_sim_sparse stack")
a = ap.parse_args()
ROOT = DATA_ROOT
CFG = {
    "moffitt": dict(dir="dataset1_merfish_moffitt2018", scrna="scrna_ref_normnolog_nov2024_1k.h5ad", suffix="_normnolog_nov2024_1k",
                    key="Cell class (determined from clustering of all cells)", batch_sz=500, reals=['0', '3', '6', '9']),
    "choi": dict(dir="dataset2_merfish_retina_2022", scrna="scrna_ref_norm1knolog.h5ad", suffix="_norm1knolog", key="majorclass",
                 batch_sz=500, reals=['20.0', '23.0', '43.0', '53.0', '15.0']),
    "haviv": dict(dir="dataset9_xenuim", scrna="scrna_ref_norm1knolog.h5ad", suffix="_norm1knolog", key="cell_type", batch_sz=100, reals=['0']),
}[a.dataset]
D = ROOT + CFG["dir"] + "/"; PKS = D + "results/simulations/pickles/"; OUT = D + "results/simulations/ot_perturbation/"
os.makedirs(OUT, exist_ok=True)
K, n = 20, a.nswaps
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "spadecoder_v2_sims")
import torch, anndata, scanpy as sc
import spadecoder.code as S
import spadecoder.code.processing_for_model as PM
from spadecoder.code.evaluations import eval_deconv3
from spadecoder.code.sparse_ops import SparseKernel
from ot_perturb import perturb, regions_pair
dev = S.device; T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)

adata_scrna = sc.read(D + "data/" + CFG["scrna"])
Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, CFG["key"])
ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key=CFG["key"])
ct_identity_bulk = pd.DataFrame(np.diag(ct_props), index=list(ct_props.index), columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
adata_sc_df = adata_scrna.to_df().T
types = list(ct_identity_sc.columns)
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, max_iter_adam=500, n_spatial_neigh=10, nn_only=True,
              par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8, gt_align=False)


def to_sparse(W):
    W = torch.as_tensor(np.asarray(W), dtype=torch.float32, device=dev); nz = W != 0
    M = max(int(nz.sum(dim=0).max().item()), 1)
    order = torch.argsort((~nz).to(torch.int8), dim=0, stable=True)[:M]
    return SparseKernel.from_entries(order, torch.gather(W, 0, order), W.shape[0])


def fit(ads, sidx, kers, wts, batch_sz, gpu_batch):
    kw = dict(adj_wts=torch.tensor(np.array(wts)), batch_sz=batch_sz, gpu_batch=gpu_batch, **common)
    cl, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, Bbulk, ct_identity_bulk, kernel_wt_list=kers, cell_mode='cluster', **kw)
    return S.spadecoder_slice_wrapper_ms(list(ads), sidx, adata_sc_df, ct_identity_sc, adata_bulk_init=cl, kernel_wt_list=kers, cell_mode='sc', **kw)[0]


def props(ad):
    x = ad.obs.reindex(columns=types, fill_value=0.0).to_numpy(dtype=np.float64); t = x.sum(1, keepdims=True)
    assert set(ad.obs.columns) <= set(types)
    return np.divide(x, t, out=np.full_like(x, np.nan), where=t > 0)


def load(kind):
    p = PKS + kind + f'_sptsz_50_nneigh_10_nbdswaps_{n}'
    p = (p + '_parbw_0.01' + CFG["suffix"] + '_moscot_multislice_variabletranscr_gtalign_False_sim.pickle') if kind == 'kernel_wt' else p + CFG["suffix"] + '_sim.pickle'
    log('load', os.path.basename(p)); return pickle.load(open(p, 'rb'))


L = pickle.load(open(PKS + f'multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_{n}' + CFG["suffix"] + '.pickle', 'rb'))['linear_0']
PALL, KALL = load('moscot_alignorig'), load('kernel_wt')
sf = glob.glob(D + 'results/simulations/slice_warps_v2' + ('_sparse' if n == 50 else '') + f'/deconv_singleslice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_{n}'
               '_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_*kernel3d_bw_slices_8_num_augment_20_realalign_moscot_sc_sim.pickle')
assert len(sf) == 1, sf
SINGLE = pickle.load(open(sf[0], 'rb'))
so = sorted(int(e) for e in L)
conds = [(m, s) for m in ('basic', 'boundary') for s in a.strengths]
w0 = lambda d: PM.gaussian_kernel_for3d(d, 2.0)
tmid = (np.arange(K) + 1) / (K + 1)
name = f'nbdswaps_{n}' + (f'_{a.tag}' if a.tag else '')
part = OUT + 'partial_' + name + '.pickle'
state = pickle.load(open(part, 'rb')) if os.path.exists(part) and not a.check else {}

for r in (a.reals or CFG['reals']):
    todo = [t for t in range(len(so)) if (a.targets is None or so[t] in a.targets) and (r, so[t]) not in state]
    if not todo:
        continue
    sl = [L[s][r] for s in so]; P = PALL[r]; PR = [props(x) for x in sl]
    xy = np.asarray(sl[0].obsm['spatial'], float); ns = len(xy)
    for x in sl:
        assert np.allclose(np.asarray(x.obsm['spatial'], float), xy) and (x.obs_names == sl[0].obs_names).all()
    for t in todo:
        t1 = time.time(); A = str(so[t]); nb = [q for q in (t - 1, t + 1) if 0 <= q < len(so)]
        # ---- control: imputed slices (as the default run) for this target only, fixed noise seed
        torch.manual_seed(zlib.crc32(f'{a.dataset}_{n}_{r}_{A}'.encode()))
        extra = {}
        for q in nb:
            pair = [q, t] if q < t else [t, q]
            e = PM.impute_slices({(str(so[q]), A): P[(str(so[q]), A)], (A, str(so[q])): P[(A, str(so[q]))]},
                                 [sl[v] for v in pair], [so[v] for v in pair], num_mid=K, chunk_size=500, key_name='linear_0')
            extra.update({k: v for k, v in e.items() if k[1] == A})
        dist = [K - m for m in range(K)]
        Z = w0(0) + len(nb) * (sum(w0(d) for d in dist) + w0(K + 1))
        wimp = np.array([w0(d) for d in dist]) / Z; wA, wB = w0(0) / Z, w0(K + 1) / Z
        ad_m, Wm = S.merge_imputed_slices(sl[t], [extra[(str(so[q]), A, str(m))] for q in nb for m in range(K)], list(wimp) * len(nb))
        Xc = np.asarray(ad_m.X, dtype=np.float64); cpart = float((wimp * (1 - tmid)).sum())
        # ---- perturbed plans -> changed rows of the merged imputed slice
        dX = {c: np.zeros_like(Xc) for c in conds}; touched = {c: np.zeros(ns, bool) for c in conds}; plans = []
        mis = {c: np.zeros(ns) for c in conds}
        for q in nb:
            B = str(so[q]); P0 = np.asarray(P[(B, A)], dtype=np.float64); rA, rB = regions_pair(PR[t], PR[q], xy)
            XB = np.asarray(sl[q].X, dtype=np.float64)
            for mode in ('basic', 'boundary'):
                o = perturb(P0, xy, a.strengths, mode, zlib.crc32(f'{a.dataset}_{n}_{r}_{A}_{B}_{mode}'.encode()), rA, rB)
                for s, (Q, info) in o.items():
                    c = (mode, s); dif = Q - P0
                    dX[c] += cpart * (dif.T @ XB) / Wm
                    touched[c] |= np.abs(dif).sum(0) > 1e-9; mis[c] += np.clip(dif, 0, None).sum(0) / len(nb)
                    plans.append(dict(dataset=a.dataset, nswaps=n, real=r, target=A, partner=B, mode=mode, n_regions=len(set(rA)),
                                      boundary_pairs_cross=float((rB[:, None] != rA[None]).mean()), **info))
        rows_X, rows_i, where = [Xc], [np.arange(ns)], {c: np.arange(ns) for c in conds}; seen = {}; cnt = ns
        for c in conds:
            for i in np.where(touched[c])[0]:
                key = (i, np.round(dX[c][i], 7).tobytes())
                if key not in seen:
                    seen[key] = cnt; cnt += 1; rows_X.append((Xc[i] + dX[c][i])[None]); rows_i.append([i])
                where[c][i] = seen[key]
        # gradient scale: cost is averaged over a convergence group, keep the group size of the default run
        g = min(ns, CFG['batch_sz']); padn = (-cnt) % g
        rows_X.append(Xc[np.arange(padn) % ns]); rows_i.append(np.arange(padn) % ns)
        X, I = np.vstack(rows_X).astype(np.float32), np.concatenate(rows_i).astype(int)
        kAA = to_sparse(KALL[r][A + '_' + A]); It = torch.as_tensor(I, device=dev)
        kb = SparseKernel(kAA.idx[:, It], kAA.val[:, It], ns)
        mk = anndata.AnnData(X=X, obs=sl[t].obs.iloc[I].reset_index(drop=True).set_axis([str(v) for v in range(len(I))], axis=0), var=sl[t].var.copy())
        res = fit([mk, sl[t]], 0, [SparseKernel.identity(len(I)), kb], [Wm, wA], g, max(g, a.gpu_spots // g * g))
        arr = res.loc[types].to_numpy()
        mkdf = lambda ix: pd.DataFrame(arr[:, ix], index=types, columns=sl[t].obs_names)
        pred = {('control', 0.0): mkdf(np.arange(ns)), **{c: mkdf(where[c]) for c in conds}}
        ds = SINGLE[r][int(A)].copy(); ds.columns = sl[t].obs_names; pred[('single', 0.0)] = ds
        if a.check:
            ads = [sl[t]]; kers = [kAA]; wts = [wA]
            for q in nb:
                ads.append(sl[q]); kers.append(to_sparse(KALL[r][str(so[q]) + '_' + A])); wts.append(wB)
            ads.append(ad_m); kers.append(SparseKernel.identity(ns)); wts.append(Wm)
            full = fit(ads, 0, kers, wts, CFG['batch_sz'], 128).loc[types].to_numpy()
            # one perturbed condition fitted on its own, full stack
            c = conds[-1]; ad_p = ad_m.copy(); ad_p.X = (Xc + dX[c]).astype(np.float32); ads[-1] = ad_p
            fp = fit(ads, 0, kers, wts, CFG['batch_sz'], 128).loc[types].to_numpy()
            e = lambda x: float(eval_deconv3(sl[t].obs.copy(), pd.DataFrame(x, index=types, columns=sl[t].obs_names))[0][0])
            log('CHECK control  max|diff|', np.abs(full - pred[('control', 0.0)].to_numpy()).max(), 'RMSE', e(full), e(pred[('control', 0.0)].to_numpy()))
            log('CHECK', c, 'max|diff|', np.abs(fp - pred[c].to_numpy()).max(), 'RMSE', e(fp), e(pred[c].to_numpy()), '| effect size', np.abs(fp - full).max())
        pA = PR[t]; rs, rl = [], []
        for c, d in pred.items():
            m, _ = eval_deconv3(sl[t].obs.copy(), d.copy())
            x = d.loc[types].to_numpy(np.float64).T; x = x / x.sum(1, keepdims=True)
            lab = dict(dataset=a.dataset, nswaps=n, real=r, target=A, mode=c[0], strength=c[1])
            rl.append(dict(lab, rmse=float(m[0]), corr=float(m[1]), jsd=float(m[2])))
            rs.append(pd.DataFrame(dict(spot=sl[t].obs_names, mse=((pA - x) ** 2).mean(1), moved_mass=mis.get(c, np.zeros(ns)),
                                        changed=touched.get(c, np.zeros(ns, bool)))).assign(**lab))
        state[(r, so[t])] = dict(spots=pd.concat(rs), slices=pd.DataFrame(rl), plans=pd.DataFrame(plans), deconv=pred)
        z = state[(r, so[t])]['slices']
        log(f'real {r} target {A}: {time.time() - t1:.0f}s, {ns} control + {cnt - ns} changed spots |',
            ' '.join(f"{m[:4]}{s * 100:.0f} {v:.4f}" for m, s, v in z[['mode', 'strength', 'rmse']].values), f'| GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
        if a.check:
            print(pd.DataFrame(plans).drop(columns=['dataset']).round(3).to_string()); sys.exit()
        pickle.dump(state, open(part + '.tmp', 'wb'), protocol=4); os.replace(part + '.tmp', part)
for k in ('spots', 'slices', 'plans'):
    pd.concat([v[k] for v in state.values()]).to_csv(OUT + f'{k}_{name}.csv', index=False)
dec = {}
for (r, t), v in state.items():
    dec.setdefault(r, {})[t] = v['deconv']
pickle.dump(dec, open(OUT + f'deconv_{name}.pickle', 'wb'), protocol=4); os.remove(part)
log('all done')
