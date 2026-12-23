#!/usr/bin/env python
"""D3 (Moffitt 2018 MERFISH, animal 1, 12 sections, Bregma +0.26 to -0.29 mm in 50 um steps): hold out a measured section - step 1
(prediction, registration, overlays; no scoring). All on the existing pseudo-spots (v2_numaugment_test/pickles/
multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k.pickle ['linear_0'][0], keys '0'..'11' = ascending Bregma).
Triplets A, B, C = sections k-1, k, k+1 (k = 1..10); B is exactly halfway, t = 1/2.
Prediction of B = SpaDecoder's augmented slice from A and C only, made as in SpaDecoder: moscot plan of the pair (PM.get_align_moscot on
[A, C]), PM.impute_slices with num_mid = 1 (t = 1/2) and its noise N(0, 0.1); target = A (the prediction lives on A's spots).
Registration of B (and C, for the baseline) onto A's frame, on the spots, using cell-type composition only (never expression):
  none  : the sections' own [0, 1] frames
  rigid : rotation + translation minimising the mean half-L1 between each A spot's composition and the B composition field at the mapped
          location (Gaussian-weighted average of B spots, bandwidth = spot spacing h) + 0.5 x fraction of A spots with no B spot within h;
          grid search (rotation -30..30 deg step 2, shift -0.3..0.3 step 0.02) then Nelder-Mead.
Matching: each A spot is paired with the nearest registered B (C) spot within h; A spots without one are dropped from scoring.
Output: dataset1_merfish_moffitt2018/results/heldout_section/prepared.pickle and overlays_{none,rigid}.png/pdf"""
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
import pickle, sys, numpy as np, pandas as pd, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial import cKDTree
ROOT = DATA_ROOT; sys.path.insert(0, ROOT)
import spadecoder.code.processing_for_model as PM
D = ROOT + 'dataset1_merfish_moffitt2018/'; OUT = D + 'results/heldout_section/'
L = pickle.load(open(D + 'results/simulations/v2_numaugment_test/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_normnolog_nov2024_1k.pickle', 'rb'))['linear_0'][0]
raw = pickle.load(open(D + 'data/spatial_data.pickle', 'rb')); breg = {k: float(raw[k].obs.Bregma.iloc[0]) / 100 for k in raw}
types = sorted(set().union(*[L[k].obs.columns for k in L]))   # union over sections (section 9 has no ependymal cells)
comp = lambda s: (lambda o: o / np.clip(o.sum(1, keepdims=True), 1e-9, None))(s.obs.reindex(columns=types, fill_value=0.0).to_numpy(float))
xy = lambda s: np.asarray(s.obsm['spatial'], float)
def rot(p, th, t, c): R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return (p - c) @ R.T + c + t
def register(A, B):
    pa, pb, ca, cb = xy(A), xy(B), comp(A), comp(B); h = np.median(cKDTree(pa).query(pa, 2)[0][:, 1]); c = pb.mean(0)
    def cost(v):
        q = rot(pb, np.deg2rad(v[0]), v[1:], c); d2 = ((pa[:, None, :] - q[None]) ** 2).sum(-1); w = np.exp(-d2 / (2 * h * h)); cov = d2.min(1) <= h * h
        f = (w @ cb) / np.clip(w.sum(1, keepdims=True), 1e-12, None); e = .5 * np.abs(f - ca).sum(1)
        return (e[cov].mean() if cov.any() else 1.0) + .5 * (1 - cov.mean())
    best = min(((cost((th, tx, ty)), (th, tx, ty)) for th in range(-30, 31, 2) for tx in np.arange(-.3, .301, .02) for ty in np.arange(-.3, .301, .02)), key=lambda x: x[0])
    r = minimize(cost, np.array(best[1], float), method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-5, maxiter=600))
    return dict(theta_deg=float(r.x[0]), shift=r.x[1:].tolist(), centre=c.tolist(), h=float(h), cost=float(r.fun), cost_none=float(cost((0, 0, 0))), xy=rot(pb, np.deg2rad(r.x[0]), r.x[1:], c))
def match(pa, q, h):
    d, j = cKDTree(q).query(pa); return np.where(d <= h, j, -1)
res = {}
for k in range(1, 11):
    a, b, c_ = str(k - 1), str(k), str(k + 1); A, B, C = L[a], L[b], L[c_]
    _, Porig = PM.get_align_moscot([a, c_], [A, C], min_wt=0.0001)
    torch.manual_seed(k); ex = PM.impute_slices(Porig, [A, C], [a, c_], num_mid=1, chunk_size=500)
    pred = np.asarray(ex[(c_, a, '0')], float)
    rB, rC = register(A, B), register(A, C); h = rB['h']
    reg = {'none': {'B': xy(B), 'C': xy(C)}, 'rigid': {'B': rB['xy'], 'C': rC['xy']}}
    res[k] = dict(A=a, B=b, C=c_, bregma=(breg[a], breg[b], breg[c_]), pred=pred, plan=np.asarray(Porig[(c_, a)]), h=h, regB=rB, regC=rC,
                  match={m: {s: match(xy(A), reg[m][s], h) for s in 'BC'} for m in reg}, reg_xy=reg)
    print(f'triplet {k}: sections {a},{b},{c_} (Bregma {breg[a]:+.2f}/{breg[b]:+.2f}/{breg[c_]:+.2f} mm) | B rigid: rot {rB["theta_deg"]:+.1f} deg, shift ({rB["shift"][0]:+.3f},{rB["shift"][1]:+.3f}), '
          f'cost {rB["cost_none"]:.3f} -> {rB["cost"]:.3f}; matched A spots none {np.mean(res[k]["match"]["none"]["B"] >= 0):.2f} rigid {np.mean(res[k]["match"]["rigid"]["B"] >= 0):.2f} | '
          f'C rigid rot {rC["theta_deg"]:+.1f}, cost {rC["cost_none"]:.3f} -> {rC["cost"]:.3f}', flush=True)
pickle.dump(dict(triplets=res, types=types), open(OUT + 'prepared.pickle', 'wb'), protocol=4)
pal = ['#2a78d6', '#eb6834', '#3e9e57', '#d4a017', '#8f5bd6', '#c94078', '#4fb3bf', '#7a7a7a']
for m in ('none', 'rigid'):
    fig, ax = plt.subplots(10, 3, figsize=(10.5, 34))
    for r_, k in enumerate(range(1, 11)):
        t = res[k]; pa = xy(L[t['A']])
        for cI, (s, lab) in enumerate((('A', 'A'), ('B', 'B (held out)'), ('C', 'C'))):
            a_ = ax[r_, cI]; sec = L[t[s]]; p = pa if s == 'A' else t['reg_xy'][m][s]
            a_.scatter(*pa.T, s=150, marker='s', facecolors='none', edgecolors='#cccccc', lw=.8)
            a_.scatter(*p.T, s=55, c=[pal[i] for i in comp(sec).argmax(1)], edgecolors='none')
            if s != 'A': a_.set_title(f'{lab} sec {t[s]} ({t["bregma"]["ABC".index(s)]:+.2f} mm); matched {np.mean(t["match"][m][s] >= 0):.0%}', fontsize=9)
            else: a_.set_title(f'A sec {t["A"]} ({t["bregma"][0]:+.2f} mm)', fontsize=9)
            a_.set_xticks([]); a_.set_yticks([]); a_.set_aspect('equal'); a_.set_xlim(-.15, 1.15); a_.set_ylim(-.15, 1.15)
        ax[r_, 0].set_ylabel(f'triplet {k}', fontsize=11)
    h_ = [plt.Line2D([], [], marker='o', ls='', color=pal[i], label=t_) for i, t_ in enumerate(types)]
    fig.legend(handles=h_, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f'D3 held-out section: registration "{m}" - B and C spots (dominant cell type) in A\'s frame; grey squares = A spot footprints', fontsize=11)
    fig.tight_layout(rect=(0, .02, 1, .985))
    for e in ('png', 'pdf'): fig.savefig(OUT + f'overlays_{m}.{e}', dpi=110)
print('saved')
