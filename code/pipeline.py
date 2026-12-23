"""One-call SpaDecoder pipeline with the defaults used in the paper.

    from code_v2_sparse import run_spadecoder
    out = run_spadecoder(slice_list, adata_scrna, cell_type_key='cell_type')
    out['sc']['0']        # cell types x spots proportions of section '0' (single-cell fit)

Steps (identical to the run scripts used for the paper):
  1. genes shared by all sections and the reference
  2. moscot alignment of neighbouring sections only (align_pairs.get_align_moscot_adjacent)
  3. LSTA (variabletranscr) kernels: local Geary permutation test, 1-29 neighbours, bandwidth 0.01, 1000 permutations
  4. K = 20 imputed slices per side from the alignment (impute_slices)
  5. per target section, the 3D stack [previous section, K imputed, target, K imputed, next section] with Gaussian
     3D weights on slice position (sigma = int(BW3D / 2) / 2, BW3D = 8), normalised; imputed slices of each side merged
     into one slice; real neighbouring sections whose 3D weight is < 1e-4 are dropped with their LSTA kernel
     (at K = 20 their weight is ~2e-25)
  6. cluster-level fit, then single-cell-level fit started from log(cluster proportions); lambda = 0, 500 Adam
     iterations, learning rate 0.01, no early stopping
"""
import os, sys, pickle, subprocess, tempfile
import numpy as np
import pandas as pd
import torch
import anndata

from .processing_for_model import (device, get_ref_for_spatialloc, get_ct_props_in_ref, impute_slices,
                                   gaussian_kernel_for3d)
from .sparse_ops import get_variabletranscr_bw_sparse, SparseKernel, ADJ_MIN_3DWT
from .spadecoder import spadecoder_slice_wrapper_ms, merge_imputed_slices

__all__ = ['run_spadecoder', 'align_sections']


def _dense(X):
    """Dense array, input precision kept (float64 and float32 inputs give slightly different LSTA permutation
    results, so the data are not cast); non-float input is converted to float64."""
    X = np.asarray(X.toarray() if hasattr(X, 'toarray') else X)
    return X if np.issubdtype(X.dtype, np.floating) else X.astype(np.float64)


def align_sections(slice_order, slice_list, fixnans=True, align_python=None):
    """moscot alignment of neighbouring sections. Returns (Palign_dis, Palign_orig) keyed by (source, target) names.
    align_python: path to a Python interpreter of another environment (e.g. one with CUDA-enabled JAX) in which
    align_pairs.py is run as a subprocess; None = run in this process (JAX on whatever device it finds)."""
    if align_python is None:
        from .align_pairs import get_align_moscot_adjacent
        return get_align_moscot_adjacent(slice_order, slice_list, fixnans=fixnans)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'align_pairs.py')
    with tempfile.TemporaryDirectory() as td:
        pin, pout = os.path.join(td, 'in.pickle'), os.path.join(td, 'out.pickle')
        with open(pin, 'wb') as h:
            pickle.dump({'slice_order': list(slice_order), 'slice_list': slice_list, 'fixnans': fixnans,
                         'all_pairs': False}, h, protocol=pickle.HIGHEST_PROTOCOL)
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_DEFAULT_MATMUL_PRECISION='highest')
        r = subprocess.run([align_python, script, pin, pout], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError('alignment failed:\n' + r.stdout[-3000:] + r.stderr[-3000:])
        with open(pout, 'rb') as h:
            res = pickle.load(h)
    return res['Palign_dis'], res['Palign_orig']


def run_spadecoder(slice_list, adata_scrna, cell_type_key, slice_order=None,
                   num_augment=20, kernel3d_bw_slices=8, bandwidth=0.01, par_lambda=0.0,
                   max_iter_adam=500, par_lr_adam=0.01, var_nspaneigh=tuple(range(1, 30)), nsim=1000,
                   min_wt=0.0001, adj_min_3dwt=ADJ_MIN_3DWT, single_cell=True, gpu_batch=128,
                   normalize_coords=True, fixnans=True, align=None, align_python=None, imputed_slices=None,
                   seed=None, verbose=True):
    """Run SpaDecoder on consecutive tissue sections with the paper's default settings.

    slice_list      list of AnnData, one per section, in z order (normalised expression in .X, coordinates in
                    .obsm['spatial']). One section = single-slice SpaDecoder.
    adata_scrna     reference AnnData (cells x genes, same normalisation), cell type labels in .obs[cell_type_key]
    slice_order     section names (default '0', '1', ...); used as keys of the output
    num_augment     K, imputed slices per side (paper: 20; 0 = no imputation)
    kernel3d_bw_slices  BW3D (paper: 8, i.e. sigma 2 slice positions)
    bandwidth, var_nspaneigh, nsim, min_wt   LSTA kernel settings (paper: 0.01, 1-29, 1000, 1e-4)
    par_lambda, max_iter_adam, par_lr_adam   optimisation (paper: 0, 500, 0.01)
    adj_min_3dwt    real neighbouring sections with a smaller 3D weight are dropped (paper: 1e-4)
    single_cell     also run the single-cell-level fit (paper: True); otherwise cluster level only
    normalize_coords  min-max scale each section's coordinates to [0, 1] if they are outside (bandwidth 0.01 is
                    defined on that scale)
    align           optional precomputed (Palign_dis, Palign_orig) from align_sections
    align_python    interpreter of another environment for the alignment subprocess (see align_sections)
    imputed_slices  optional precomputed impute_slices output (to reproduce a run exactly; imputation adds noise)
    seed            optional seed for torch / numpy (imputation noise)

    Returns dict with 'cluster' and (if single_cell) 'sc': {section name: DataFrame cell types x spots}, plus
    'genes', 'kernels', 'align' (Palign_dis, Palign_orig) and 'stack_weights' {section: weights of the fitted slices}.
    """
    log = (lambda *x: print('[run_spadecoder]', *x, flush=True)) if verbose else (lambda *x: None)
    if seed is not None:
        torch.manual_seed(seed); np.random.seed(seed)
    n_sl = len(slice_list)
    slice_order = [str(s) for s in (slice_order if slice_order is not None else range(n_sl))]
    assert len(slice_order) == n_sl, 'slice_order must have one name per section'

    # 1. shared genes, coordinates
    genes = set(adata_scrna.var_names)
    for ad in slice_list:
        genes &= set(ad.var_names)
    genes = sorted(genes)
    if len(genes) == 0:
        raise ValueError('no genes shared by all sections and the reference')
    SL = []
    for ad in slice_list:
        x = anndata.AnnData(X=_dense(ad[:, genes].X), obs=ad.obs.copy(),
                            var=pd.DataFrame(index=genes))
        xy = np.asarray(ad.obsm['spatial'], dtype=np.float64)
        if normalize_coords and (xy.max() > 1.0 or xy.min() < 0.0):
            xy = (xy - xy.min(axis=0)) / np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-12)
        x.obsm['spatial'] = xy
        SL.append(x)
    ref = anndata.AnnData(X=_dense(adata_scrna[:, genes].X), obs=adata_scrna.obs.copy(),
                          var=pd.DataFrame(index=genes))
    log(f'{n_sl} section(s), spots {[x.shape[0] for x in SL]}, {len(genes)} shared genes, {ref.shape[0]} reference cells')

    # reference: cell type means (cluster level), cell -> type identity (single-cell level), type proportions
    Bbulk, ct_identity_sc = get_ref_for_spatialloc(ref, cell_type_key)
    ct_props = get_ct_props_in_ref(ref, Bbulk, ct_key=cell_type_key)
    ct_identity_bulk = pd.DataFrame(np.eye(ct_props.shape[0]), index=list(ct_props.index),
                                    columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
    ref_df = ref.to_df().T
    common = dict(min_wt=min_wt, renorm=True, bandwidth=bandwidth, par_lambda=par_lambda, gpu_batch=gpu_batch,
                  max_iter_adam=max_iter_adam, n_spatial_neigh=10, nn_only=True, par_lr_adam=par_lr_adam,
                  ct_props=ct_props, kernel3d_bw_slices=kernel3d_bw_slices, gt_align=False, batch_sz=2)

    def fit(ads, sidx, kers, wts):
        d_cl, _, _ = spadecoder_slice_wrapper_ms(list(ads), sidx, Bbulk, ct_identity_bulk, adj_wts=wts,
                                                 kernel_wt_list=kers, cell_mode='cluster', **common)
        if not single_cell:
            return d_cl, None
        d_sc, _, _ = spadecoder_slice_wrapper_ms(list(ads), sidx, ref_df, ct_identity_sc, adata_bulk_init=d_cl,
                                                 adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **common)
        return d_cl, d_sc

    out = {'cluster': {}, 'genes': genes, 'stack_weights': {}}
    if single_cell:
        out['sc'] = {}

    # single section
    if n_sl == 1:
        kernel_all, _ = get_variabletranscr_bw_sparse(slice_order, SL, list(var_nspaneigh), 'singleslice',
                                                      fixed_bw=bandwidth, min_wt=min_wt, method='moscot',
                                                      gt_align=False, batch_sz=2, nsim=nsim)
        s = slice_order[0]
        d_cl, d_sc = fit([SL[0]], 0, [kernel_all[s + '_' + s].to(device)], None)
        out['cluster'][s] = d_cl
        if single_cell: out['sc'][s] = d_sc
        out['kernels'], out['align'], out['stack_weights'][s] = kernel_all, None, np.array([1.0])
        return out

    # 2. alignment of neighbouring sections
    if align is None:
        log('aligning neighbouring sections (moscot)')
        align = align_sections(slice_order, SL, fixnans=fixnans, align_python=align_python)
    Palign_dis, Palign_orig = align

    # 3. LSTA kernels (between-section kernels only where the neighbouring section keeps 3D weight >= adj_min_3dwt)
    log('LSTA kernels')
    kernel_all, _ = get_variabletranscr_bw_sparse(slice_order, SL, list(var_nspaneigh), 'multislice',
                                                  fixed_bw=bandwidth, Palign_dis=Palign_dis, min_wt=min_wt,
                                                  method='moscot', gt_align=False, batch_sz=2, nsim=nsim,
                                                  num_augment=num_augment, kernel3d_bw_slices=kernel3d_bw_slices,
                                                  adj_min_3dwt=adj_min_3dwt)

    # 4. imputed slices
    K = int(num_augment)
    if K > 0 and imputed_slices is None:
        log(f'imputing {K} slices per side')
        imputed_slices = impute_slices(Palign_orig, SL, slice_order, num_mid=K, chunk_size=500)

    # 5-6. stack per target section and fit
    sigma = int(kernel3d_bw_slices / 2) / 2.0
    for t in range(n_sl):
        tgt = slice_order[t]; seq = []
        if t != 0:
            src = slice_order[t - 1]
            seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(K)]
        seq.append(('real', t, tgt + '_' + tgt))
        if t != n_sl - 1:
            src = slice_order[t + 1]
            seq += [('imp', (src, tgt, str(i)), None) for i in reversed(range(K))]
            seq.append(('real', t + 1, src + '_' + tgt))
        sidx = 0 if t == 0 else (len(seq) - 1 if t == n_sl - 1 else int(len(seq) / 2))
        w = np.array([gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
        ads, kers, wts, imp_X, imp_w = [], [], [], [], []
        for (kind, pay, kkey), wj in zip(seq, w):
            if kind == 'real':
                if pay != t and wj < adj_min_3dwt:
                    continue              # neighbouring section with negligible 3D weight: dropped with its kernel
                if pay == t:
                    sidx_new = len(ads)
                ads.append(SL[pay]); wts.append(wj); kers.append(kernel_all[kkey].to(device))
            else:
                imp_X.append(imputed_slices[pay]); imp_w.append(wj)
        if imp_X:
            ad_m, Wm = merge_imputed_slices(SL[t], imp_X, imp_w)
            ads.append(ad_m); kers.append(SparseKernel.identity(SL[t].shape[0])); wts.append(Wm)
        d_cl, d_sc = fit(ads, sidx_new, kers, torch.tensor(np.array(wts)))
        out['cluster'][tgt] = d_cl
        if single_cell: out['sc'][tgt] = d_sc
        out['stack_weights'][tgt] = np.array(wts)
        log(f'section {tgt} done ({t + 1}/{n_sl})')
    out['kernels'], out['align'] = kernel_all, align
    return out
