"""code_v2_sparse: moscot alignment of NEIGHBOURING slices only (no torch import, so it can run in the
CUDA-JAX env spadecoder_jaxgpu; torch 2.3.1 needs cuDNN 8, CUDA jaxlib 0.5 needs cuDNN 9).

code_v2 get_align_moscot solves one 'star' problem per slice (reference = that slice), i.e. all S(S-1) ordered
pairs, but only pairs (s-1 -> s) and (s+1 -> s) are used (kernel and imputation). moscot prepares every
sub-problem from the two slices alone (pairwise local PCA, per-pair spatial normalisation), so restricting the
star problem to the target and its two neighbours gives the same alignments: 2(S-1) solves instead of S(S-1).
Post-processing of the transport matrix is identical to code_v2 (columns scaled to sum 1, -log distance).

CLI (used by the pipeline when run in the other env):
    python align_pairs.py <in.pickle> <out.pickle>
in.pickle: {'slice_order': [...], 'slice_list': [AnnData,...], 'fixnans': bool}
out.pickle: {'Palign_dis': {...}, 'Palign_orig': {...}, 'seconds': float, 'jax_devices': str}
"""
import sys, time, pickle
import numpy as np


def get_align_moscot_adjacent(slice_order, slice_list, fixnans=True, min_wt=0.0001, verbose=True, all_pairs=False):
    from moscot.problems.space import AlignmentProblem
    Palign, Palign_orig = {}, {}
    S = len(slice_order)
    n_pairs = 0
    for c in range(S):
        others = list(range(S)) if all_pairs else [o for o in (c - 1, c + 1) if 0 <= o < S]
        others = [o for o in others if o != c]
        if not others:
            continue
        members = sorted(others + [c])
        # star problem on the target + its neighbours only, original batch labels ('0'..'S-1') kept
        ad = slice_list[members[0]].concatenate([slice_list[m] for m in members[1:]],
                                                batch_categories=[str(m) for m in members])
        if fixnans:
            for colname in ad.obs.columns:
                if ad.obs[colname].isnull().any():
                    ad.obs[colname] = ad.obs[colname].fillna(0)
        ap = AlignmentProblem(adata=ad)
        ap = ap.prepare(batch_key="batch", policy="star", reference=str(c))
        assert set(ap.problems.keys()) == {(str(o), str(c)) for o in others}, sorted(ap.problems.keys())
        ap = ap.solve()
        for o in others:
            P = np.asarray(ap.solutions[(str(o), str(c))].transport_matrix)
            P = P * P.shape[1]
            key = (str(slice_order[o]), str(slice_order[c]))
            Palign_orig[key] = P.copy()
            P_norm = P / P.max()
            d = -np.log(np.clip(P_norm, 0.00001, 1.0))
            Palign[key] = d / d.max()
            n_pairs += 1
    if verbose:
        print(f"solved {n_pairs} slice pairs", flush=True)
    return Palign, Palign_orig


if __name__ == "__main__":
    import jax
    inp = pickle.load(open(sys.argv[1], "rb"))
    t = time.time()
    dis, orig = get_align_moscot_adjacent(inp["slice_order"], inp["slice_list"], fixnans=inp.get("fixnans", True),
                                          all_pairs=inp.get("all_pairs", False))
    sec = time.time() - t
    with open(sys.argv[2], "wb") as h:
        pickle.dump({"Palign_dis": dis, "Palign_orig": orig, "seconds": sec, "jax_devices": str(jax.devices())},
                    h, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"alignment done in {sec:.1f}s on {jax.devices()}", flush=True)
