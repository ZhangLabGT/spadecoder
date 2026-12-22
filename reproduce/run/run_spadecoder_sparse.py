#!/usr/bin/env python
"""dataset25 (Pentimalli 2025 CosMx NSCLC, 6 real sections 4..34, 30 um apart; Kim 2020 reference): single- and multi-slice SpaDecoder
with code_v2_sparse and the d3/d4 defaults (run_realslices_sparse.py / run_sim_sparse_singleslice.py): lambda 0, 500 Adam iterations,
cluster fit then sc fit started from log(cluster props), min_wt 1e-4, bandwidth 0.01, variabletranscr kernel (1-29 neighbours, 1000
permutations, batch 2), moscot alignment (get_align_moscot), K = 20 imputed slices per side (impute_slices, merged), kernel3d_bw_slices 8,
ct_identity_bulk = identity. Truth = cell counts per spot (eval_deconv3 normalises).
Cached in ../results/simulations/pickles/: moscot_align_/moscot_alignorig_/impute_path_... ; kernels are recomputed (fast).
Outputs ../results/simulations/v2_sparse_default/{deconv,metrics}_{singleslice,multislice}_..._{sc,cluster}.pickle  (slice -> {0: df})
Usage: CUDA_VISIBLE_DEVICES=0 python run_spadecoder_sparse.py --modes singleslice multislice"""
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
ap = argparse.ArgumentParser(); ap.add_argument('--modes', nargs='+', default=['singleslice', 'multislice']); ap.add_argument('--gpu_batch', type=int, default=128)
a = ap.parse_args()
ROOT = DATA_ROOT; D = ROOT + 'dataset25_cosmx_lung_pentimalli/'
PK = D + 'results/simulations/pickles/'; OUT = D + 'results/simulations/v2_sparse_default/'; os.makedirs(OUT, exist_ok=True)
SUF, K_AUG, BW, B3 = '_norm1knolog', 20, 0.01, 8
sys.path.insert(0, ROOT)
import torch, scanpy as sc
import spadecoder.code as S
import spadecoder.code.processing_for_model as PM
from spadecoder.code.evaluations import eval_deconv3
from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
dev = S.device; T0 = time.time(); log = lambda *x: print(f'[{time.time() - T0:7.0f}s]', *x, flush=True)
ref = sc.read(D + 'data/scrna_ref_norm1knolog.h5ad')
Bbulk, id_sc = PM.get_ref_for_spatialloc(ref, 'Anno'); ct_props = PM.get_ct_props_in_ref(ref, Bbulk, ct_key='Anno')
id_bulk = pd.DataFrame(np.eye(len(ct_props)), index=list(ct_props.index), columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
refdf = ref.to_df().T
L = pickle.load(open(PK + 'real_slices_spots_sptsz_50' + SUF + '.pickle', 'rb'))['linear_0'][0]
so = sorted(L, key=int); sl = [L[k] for k in so]; log('device', dev, 'slices', so, 'spots', [x.n_obs for x in sl])
common = dict(min_wt=0.0001, renorm=True, bandwidth=BW, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500, n_spatial_neigh=10,
              nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=B3, gt_align=False, batch_sz=2)
RM = ['orig_rmse', 'avg_corr_pe', 'avg_jsd']
stem = {'singleslice': 'singleslice_variabletranscr_sptsz_50_parlambda_0.0_parbw_0.01',
        'multislice': f'multislice_variabletranscr_sptsz_50_parlambda_0.0_parbw_0.01_kernel3d_bw_slices_{B3}_num_augment_{K_AUG}_realalign_moscot'}


def fit_and_save(mode, stacks):
    dec, met = {'cluster': {}, 'sc': {}}, {'cluster': {}, 'sc': {}}
    for t, (ads, sidx, kers, wts) in enumerate(stacks):
        d_cl, _, _ = S.spadecoder_slice_wrapper_ms(ads, sidx, Bbulk, id_bulk, adj_wts=wts, kernel_wt_list=kers, cell_mode='cluster', **common)
        d_sc, _, _ = S.spadecoder_slice_wrapper_ms(ads, sidx, refdf, id_sc, adata_bulk_init=d_cl, adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **common)
        for k, d in (('cluster', d_cl), ('sc', d_sc)):
            dec[k][so[t]] = {0: d}; m = pd.DataFrame(index=[x + '_avg' for x in RM]); m[0], _ = eval_deconv3(sl[t].obs, d); met[k][so[t]] = m
        log(f'{mode} slice {so[t]}: sc RMSE {met["sc"][so[t]].loc["orig_rmse_avg", 0]:.4f}  corr {met["sc"][so[t]].loc["avg_corr_pe_avg", 0]:.3f}  cluster RMSE {met["cluster"][so[t]].loc["orig_rmse_avg", 0]:.4f}')
    for k in ('sc', 'cluster'):
        pickle.dump(dec[k], open(OUT + f'deconv_{stem[mode]}_{k}.pickle', 'wb'), protocol=4)
        pickle.dump(met[k], open(OUT + f'metrics_{stem[mode]}_{k}.pickle', 'wb'), protocol=4)
    log(f'DONE {mode}: mean sc RMSE {np.mean([met["sc"][s].loc["orig_rmse_avg", 0] for s in so]):.4f}')


if 'singleslice' in a.modes and not os.path.exists(OUT + f'metrics_{stem["singleslice"]}_sc.pickle'):
    ker, _ = get_variabletranscr_bw_sparse(so, sl, list(range(1, 30)), 'singleslice', fixed_bw=BW, min_wt=0.0001, method='moscot', gt_align=False, batch_sz=2, nsim=1000)
    log('single-slice kernels done')
    fit_and_save('singleslice', [([sl[t]], 0, [ker[so[t] + '_' + so[t]].to(dev)], None) for t in range(len(sl))])

if 'multislice' in a.modes and not os.path.exists(OUT + f'metrics_{stem["multislice"]}_sc.pickle'):
    fa, fo = PK + f'moscot_align_sptsz_50{SUF}.pickle', PK + f'moscot_alignorig_sptsz_50{SUF}.pickle'
    if os.path.exists(fa):
        Pdis, Porig = pickle.load(open(fa, 'rb')), pickle.load(open(fo, 'rb'))
    else:
        Pdis, Porig = PM.get_align_moscot(so, sl, min_wt=0.0001)
        pickle.dump(Pdis, open(fa, 'wb'), protocol=4); pickle.dump(Porig, open(fo, 'wb'), protocol=4)
    log('moscot alignment done')
    fi = PK + f'impute_path_sptsz_50_parbw_0.01{SUF}_moscot_multislice_variabletranscr_numaugment_{K_AUG}.pickle'
    if os.path.exists(fi):
        extra = pickle.load(open(fi, 'rb'))
    else:
        torch.manual_seed(0); extra = PM.impute_slices(Porig, sl, so, num_mid=K_AUG, chunk_size=500, key_name='linear_0'); pickle.dump(extra, open(fi, 'wb'), protocol=4)
    log('imputation done')
    kern, _ = get_variabletranscr_bw_sparse(so, sl, list(range(1, 30)), 'multislice', fixed_bw=BW, Palign_dis=Pdis, min_wt=0.0001, method='moscot', gt_align=False, batch_sz=2, nsim=1000)
    log('multi-slice kernels done')
    sigma, n, stacks = int(B3 / 2) / 2.0, len(so), []
    for t in range(n):   # same stack as run_realslices_sparse.py: prev real, K imputed, target, K imputed reversed, next real
        tgt, seq = so[t], []
        if t != 0:
            src = so[t - 1]; seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(K_AUG)]
        seq.append(('real', t, tgt + '_' + tgt))
        if t != n - 1:
            src = so[t + 1]; seq += [('imp', (src, tgt, str(i)), None) for i in reversed(range(K_AUG))]; seq.append(('real', t + 1, src + '_' + tgt))
        sidx = 0 if t == 0 else (len(seq) - 1 if t == n - 1 else int(len(seq) / 2))
        w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
        ads, kers, wts, iX, iw = [], [], [], [], []
        for (kind, pay, kk), wj in zip(seq, w):
            if kind == 'real':
                if pay == t: snew = len(ads)
                ads.append(sl[pay]); wts.append(wj); kers.append(kern[kk].to(dev))
            else:
                iX.append(extra[pay]); iw.append(wj)
        ad_m, Wm = S.merge_imputed_slices(sl[t], iX, iw); ads.append(ad_m); kers.append(SparseKernel.identity(sl[t].n_obs)); wts.append(Wm)
        stacks.append((ads, snew, kers, torch.tensor(np.array(wts))))
    fit_and_save('multislice', stacks)
log('all done')
