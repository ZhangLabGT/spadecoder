#!/usr/bin/env python
"""Where does the multi-slice gain come from? Null controls for multi-slice SpaDecoder on d3 / d4 (default settings, code_v2_sparse).
The partner contribution (1-t_m) P^T X_B of the cached imputed slices is replaced, everything else (weights, cached noise) is kept:
  self      P^T X_B -> colsum(P) * X_A : no information from the adjacent slice, only extra weight on the spot itself
  shuffled  P^T X_B -> same matrix with target spots permuted : adjacent slice information at the wrong place
Setup code is taken from run_ot_perturbation_real.py. Output: <dataset>/results/simulations/partner_null/<mode>.pickle {slice: types x spots}
Usage: CUDA_VISIBLE_DEVICES=0 python run_partner_null_real.py --dataset d3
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
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_ot_perturbation_real.py')).read()
exec(src.split("\nres = dict(types=types")[0])
OUT2 = SIM + 'partner_null/'; os.makedirs(OUT2, exist_ok=True)
for mode in ('self', 'shuffled'):
    fn = OUT2 + mode + '.pickle'; R = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else {}
    for t in range(len(sl)):
        if so[t] in R: continue
        nb = [q for q in (t - 1, t + 1) if 0 <= q < len(sl)]; wA, wi = weights(len(nb)); XA = np.asarray(sl[t].X, np.float64)
        ad_m, Wm = S.merge_imputed_slices(sl[t], [extra[(so[q], so[t], str(m))] for q in nb for m in range(K)], list(wi) * len(nb))
        X = np.asarray(ad_m.X, np.float64); n = len(X); perm = np.random.default_rng([0, t]).permutation(n)
        for q in nb:
            P = np.asarray(Porig[(so[q], so[t])], np.float64); C = P.T @ np.asarray(sl[q].X, np.float64)
            new = P.sum(0)[:, None] * XA if mode == 'self' else C[perm]
            X = X + float((wi * (1 - tm)).sum() / Wm) * (new - C)
        o = []
        for c in range(0, n, 1024):
            I = np.arange(c, min(c + 1024, n)); o.append(fit(t, X[I], I, wA, Wm)[:, :len(I)])
        R[so[t]] = pd.DataFrame(np.concatenate(o, 1), index=types); pickle.dump(R, open(fn, 'wb'), protocol=4); log(mode, 'slice', t, 'done')
log('all done')
