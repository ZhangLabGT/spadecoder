"""Mass-preserving errors in a fitted transport plan between two REAL slices with different spots (d4). numpy only.
Same swap as ot_perturb.py: matches i->j and i'->j' each lose delta, i->j' and i'->j each gain delta (row and column sums
unchanged; no entry both gains and loses, so ||P~ - P||_1 = 4 sum(delta)). Strength = ||P~ - P||_1 / (2 sum P); nested strengths.
There is no known true partner in real slices, so a crossed match counts as incorrect if the fitted plan does not already use
it (P < MIN_MATCH / 10).
  basic    : both matches drawn at random over the whole slice (probability ~ mass), regions ignored
  boundary : i, i' lie in different regions and so do j, j'; each crossed match joins different regions; i, i' are within R grid
             steps in slice A and j, j' within R grid steps in slice B (R = 1.5, +1 only when no swap is left)
P: n_B x n_A (partner spots x target spots).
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
MIN_MATCH = 0.01


def grid_step(xy):
    return float(np.median(cKDTree(xy).query(xy, 2)[0][:, 1]))


def regions(props, xys, k=4, seed=0):
    """Joint k-means of both slices on ground-truth composition averaged over each spot and its adjacent grid spots."""
    S = []
    for p, xy in zip(props, xys):
        nb = cKDTree(xy).query_ball_point(xy, 1.5 * grid_step(xy))
        S.append(np.nan_to_num(np.stack([np.nanmean(p[i], 0) for i in nb])))
    km = KMeans(k, n_init=20, random_state=seed).fit(np.vstack(S))
    return np.split(km.labels_, np.cumsum([len(x) for x in xys])[:-1]), km.cluster_centers_


def perturb(P, xyA, xyB, strengths, mode, seed, regA, regB):
    P = np.asarray(P, dtype=np.float64); rng = np.random.default_rng(seed); M = P.sum()
    A, B = xyA / grid_step(xyA), xyB / grid_step(xyB)
    J, I = np.where(P >= MIN_MATCH)
    rem = P[J, I].copy(); Q = P.copy(); free = P < MIN_MATCH / 10
    gained, lost = np.zeros(P.shape, bool), np.zeros(P.shape, bool)
    by_tgt = [np.where(I == i)[0] for i in range(P.shape[1])]
    tA = cKDTree(A); R = 1.5 if mode == 'boundary' else np.inf
    targets = sorted(strengths); tix, tot, out, moved = 0, 0.0, {}, []
    while tix < len(targets):
        progress = False
        live = np.where((rem > 1e-9) & ~gained[J, I])[0]
        for e in live[np.argsort(-np.log(rng.random(len(live))) / rem[live])]:
            if rem[e] <= 1e-9:
                continue
            i, j = I[e], J[e]
            if mode == 'boundary':
                nbr = [v for v in tA.query_ball_point(A[i], R) if regA[v] != regA[i]]
                if not nbr:
                    continue
                f = np.concatenate([by_tgt[v] for v in nbr])
                f = f[(regB[J[f]] != regB[j]) & (regB[J[f]] != regA[i]) & (regB[j] != regA[I[f]]) & (np.linalg.norm(B[J[f]] - B[j], axis=1) <= R)]
            else:
                f = rng.choice(len(I), 200, p=rem / rem.sum())
            f = f[(I[f] != i) & (J[f] != j) & (rem[f] > 1e-9)]
            f = f[free[J[f], i] & free[j, I[f]]]
            f = f[~lost[J[f], i] & ~lost[j, I[f]]]
            if not len(f):
                continue
            f = f[0] if mode == 'basic' else rng.choice(f, p=rem[f] / rem[f].sum())
            i2, j2 = I[f], J[f]
            while tix < len(targets):
                d = min(rem[e], rem[f], targets[tix] * M / 2 - tot)
                if d > 0:
                    Q[j, i] -= d; Q[j2, i2] -= d; Q[j2, i] += d; Q[j, i2] += d
                    rem[e] -= d; rem[f] -= d; tot += d; progress = True
                    lost[j, i] = lost[j2, i2] = True; gained[j2, i] = gained[j, i2] = True
                    moved.append((d, np.linalg.norm(B[j] - B[j2]), np.linalg.norm(A[i] - A[i2])))
                if tot >= targets[tix] * M / 2 - 1e-9:
                    out[targets[tix]] = (np.clip(Q, 0, None), dict(radius=R, n_swaps=len(moved), exhausted=False), np.array(moved)); tix += 1
                else:
                    break
            if tix >= len(targets):
                break
        if tix < len(targets) and not progress:
            if not np.isfinite(R) or R > 20:
                for s in targets[tix:]:
                    out[s] = (np.clip(Q, 0, None), dict(radius=R, n_swaps=len(moved), exhausted=True), np.array(moved))
                break
            R += 1.0
    res = {}
    for s, (q, info, mv) in out.items():
        dif = q - P; new = np.clip(dif, 0, None); reg = regB[:, None] != regA[None, :]
        info.update(requested=s, achieved=np.abs(dif).sum() / (2 * M), marginal_err=max(np.abs(dif.sum(0)).max(), np.abs(dif.sum(1)).max()),
                    cross_region_fitted=(P * reg).sum() / M, cross_region_perturbed=(q * reg).sum() / M, moved_cross_region=(new * reg).sum() / new.sum(),
                    partner_shift_steps=np.average(mv[:, 1], weights=mv[:, 0]), target_gap_steps=np.average(mv[:, 2], weights=mv[:, 0]),
                    targets_touched=(np.abs(dif).sum(0) > 1e-9).mean())
        res[s] = (q, info)
    return res
