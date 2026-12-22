#!/usr/bin/env python
"""Spot-only ablation on d3 / d4 (code_v2_sparse, default settings: lambda 0, 500 Adam iterations, cluster then sc fit, log start).
  spotonly : single slice, in-plane kernel = identity (no neighbours, no imputed or adjacent slices) - the spot's own measurement only
  (standard single-slice fits already exist: v2_numaugment_test/out, code_v2)
Setup taken from run_ot_perturbation_real.py. Output: <dataset>/results/simulations/spot_only/<mode>.pickle {slice: types x spots}
Usage: CUDA_VISIBLE_DEVICES=0 python run_spotonly_real.py --dataset d4"""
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
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_ot_perturbation_real.py')).read()
exec(src.split("\nres = dict(types=types")[0])
OUT2 = SIM + 'spot_only/'; os.makedirs(OUT2, exist_ok=True)
for mode in ('spotonly',):
    fn = OUT2 + mode + '.pickle'; R = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else {}
    for t in range(len(sl)):
        if so[t] in R: continue
        n = sl[t].shape[0]; kw_ = {k: v for k, v in common.items()}
        ker = SparseKernel.identity(n) if mode == 'spotonly' else kern[so[t] + '_' + so[t]]
        kw = dict(adj_wts=torch.tensor(np.array([1.0])), kernel_wt_list=[ker], **kw_)
        cl = S.spadecoder_slice_wrapper_ms([sl[t]], 0, Bbulk, id_bulk, cell_mode='cluster', **kw)[0]
        o = S.spadecoder_slice_wrapper_ms([sl[t]], 0, refdf, id_sc, adata_bulk_init=cl, cell_mode='sc', **kw)[0].loc[types]
        R[so[t]] = pd.DataFrame(o.to_numpy(), index=types); pickle.dump(R, open(fn, 'wb'), protocol=4); log(mode, 'slice', t, 'done')
log('all done')
