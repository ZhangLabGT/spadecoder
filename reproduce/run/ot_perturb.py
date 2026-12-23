"""Controlled errors in a fitted slice-to-slice transport plan (mass-preserving swaps). numpy only.
Plan P: n_B x n_A (partner spots x target spots), as moscot_alignorig_*.pickle.

One swap: two existing matches i->j, i'->j' (P[j,i], P[j',i'] >= MIN_MATCH) each lose delta, the crossed matches i->j' and
i'->j each gain delta, so every row sum and column sum of P is unchanged. Rules for both versions:
  * neither crossed match is the true one (j' != i, j != i'; spots of simulated slices share one grid)
  * an entry that lost mass never gains and vice versa, so ||P~ - P||_1 = 4 sum(delta) exactly (no cancelling)
  * delta = min(remaining original mass of the two matches), the last one cut to hit the requested strength
Strength = ||P~ - P||_1 / (2 sum P). Strengths are nested: the 5% swaps are the first swaps of the 10% plan, etc.
  basic    : the two matches are drawn at random from the whole slice, regions ignored
  boundary : i and i' in different regions, each crossed match joins different regions, and both crossed partners lie
             within R of the target spot; R starts at 1.5 grid steps and grows by 1 only when no swap is left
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
import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

MIN_MATCH = 0.01


def grid_step(xy):
    return float(np.median(cKDTree(xy).query(xy, 2)[0][:, 1]))


def regions_pair(pA, pB, xy, seed=0):
    """Spatial regions shared by two adjacent slices (no anatomical labels exist in the simulations; both slices use one
    spot grid): k-means on ground-truth composition averaged over the two slices and over each spot with its adjacent grid
    spots; k = 4 (3 if < 70 spots); clusters with < 5% of the spots are merged into the nearest one."""
    nb = cKDTree(xy).query_ball_point(xy, 1.5 * grid_step(xy))
    C = np.nan_to_num(np.nanmean(np.stack([pA, pB]), 0))
    S = np.stack([C[i].mean(0) for i in nb])
    km = KMeans(4 if len(xy) >= 70 else 3, n_init=20, random_state=seed).fit(S)
    lab, cen = km.labels_.copy(), km.cluster_centers_
    sz = np.bincount(lab, minlength=len(cen)); big = np.where(sz >= 0.05 * len(S))[0]
    if len(big) < 2:                                           # keep at least two regions
        return (lambda l: (l, l))(KMeans(2, n_init=20, random_state=seed).fit(S).labels_)
    for c in np.setdiff1d(np.arange(len(cen)), big):
        lab[lab == c] = big[np.argmin(((cen[big] - cen[c]) ** 2).sum(1))]
    return lab, lab


def perturb(P, xy, strengths, mode, seed, regA, regB):
    """Returns {strength: (P~, info)}."""
    P = np.asarray(P, dtype=np.float64); rng = np.random.default_rng(seed)
    M, n = P.sum(), P.shape[1]
    D = cdist(xy, xy) / grid_step(xy)                           # partner x target, same grid, in grid steps
    J, I = np.where(P >= MIN_MATCH)
    rem = P[J, I].copy(); gained = np.zeros(P.shape, bool); lost = np.zeros(P.shape, bool)
    delta_tot, Q, out = 0.0, P.copy(), {}
    R = np.inf if mode == 'basic' else 1.5
    targets = sorted(strengths); tix = 0
    ok_reg = regA[I][None, :] != regA[I][:, None] if mode == 'boundary' else None

    def partners(e, R):
        """admissible second matches f for match e"""
        ok = (I != I[e]) & (J != J[e]) & (J != I[e]) & (I != J[e]) & (rem > 1e-9)
        ok &= ~gained[J, I] & ~lost[J, I[e]] & ~lost[J[e], I]
        if mode == 'boundary':
            ok &= ok_reg[e] & (regB[J] != regA[I[e]]) & (regB[J[e]] != regA[I])
            ok &= (D[J, I[e]] <= R) & (D[J[e], I] <= R)
        return np.where(ok)[0]

    Rmax = D.max() + 1
    while tix < len(targets):
        progress = False
        # matches visited in proportion to their mass (random order)
        live = np.where((rem > 1e-9) & ~gained[J, I])[0]
        order = live[np.argsort(-np.log(rng.random(len(live))) / rem[live])]
        for e in order:
            if rem[e] <= 1e-9 or gained[J[e], I[e]]:
                continue
            f = partners(e, R)
            if not len(f):
                continue
            f = rng.choice(f, p=rem[f] / rem[f].sum())
            while tix < len(targets):
                need = targets[tix] * M / 2 - delta_tot            # strength = 2 sum(delta) / M
                d = min(rem[e], rem[f], need)
                if d > 0:
                    Q[J[e], I[e]] -= d; Q[J[f], I[f]] -= d; Q[J[f], I[e]] += d; Q[J[e], I[f]] += d
                    rem[e] -= d; rem[f] -= d; delta_tot += d
                    lost[J[e], I[e]] = lost[J[f], I[f]] = True; gained[J[f], I[e]] = gained[J[e], I[f]] = True
                    progress = True
                if delta_tot >= targets[tix] * M / 2 - 1e-9:
                    out[targets[tix]] = (Q.copy(), dict(radius=R)); tix += 1
                else:
                    break
            if tix >= len(targets):
                break
        if tix < len(targets) and not progress:
            if R >= Rmax:
                for s in targets[tix:]:
                    out[s] = (Q.copy(), dict(radius=R, exhausted=True))
                break
            R += 1.0
    for s, (q, info) in out.items():
        np.clip(q, 0, None, out=q)
        dif = q - P; new = np.clip(dif, 0, None); reg = regB[:, None] != regA[None, :]
        info.update(requested=s, achieved=np.abs(dif).sum() / (2 * M), exhausted=info.get('exhausted', False),
                    max_marginal_err=max(np.abs(dif.sum(0)).max(), np.abs(dif.sum(1)).max()), min_entry=q.min(),
                    moved_cross_region=(new * reg).sum() / new.sum(), moved_dist_mean=(new * D).sum() / new.sum(),
                    true_mass_fitted=np.trace(P) / M, true_mass_perturbed=np.trace(q) / M,
                    targets_touched=(np.abs(dif).sum(0) > 1e-9).mean())
    return out
