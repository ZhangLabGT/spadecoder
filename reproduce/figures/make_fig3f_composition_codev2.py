#!/usr/bin/env python
"""Figure 3f composition-change analysis (Moffitt 2018, 12 real slices, sim 0) with the NEW SpaDecoder (code_v2: lambda 0,
500 iterations, single-cell start = log(cluster props); multislice, K=20, variabletranscr, moscot, sc output).

Same analysis as figures_3f.ipynb (cells 3, 9, 24, 32, 34, 39, 65, 71, 28/76):
  * per slice, spots binned on a 6x6 grid over [0,1]^2 (np.digitize, edges linspace(0,1,7)); region = occupied bin,
    numbered in groupby order; region composition = mean SpaDecoder proportion of its spots
  * null: 100 permutations per slice of the proportions over the spots (cumulative re-ordering, as cell 32),
    re-binned the same way
  * for every region and every pair of neighbouring slices (s, s+1): distance between the region's composition in s
    and s+1 over the 8 cell types of the notebook, vs the 100 x 100 distances between permuted compositions;
    p = fraction of permuted distances STRICTLY greater than the observed one (cells 39 / 71)
  * distance: Jensen-Shannon distance only (the notebook's jenson_shannon_distance, cells 58/65; the Wasserstein
    version of cell 34 is not used)
  * regions changing composition = p < 0.1 (as cell 76), drawn as in cell 76 (sc.pl.embedding of the region)
Differences from the notebook (do not change the analysis):
  * fixed random seed (the notebook has none, so its p-values change on every run); the OLD SpaDecoder result is
    re-run with the same seed for a like-for-like comparison
  * the 4.4 M distance evaluations per result are vectorised (exact same formulas; checked against scipy on random entries)
Inputs:
  old  ../fig3_main_realslices/deconv/deconv_multislice_..._parlambda_0.1_..._realalign_moscot_sc.pickle   (as cell 3)
  new  datasets/dataset1_merfish_moffitt2018/results/simulations/v2_numaugment_test/out/
       deconv_multislice_..._parlambda_0.0_..._num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle   (as 3b/3c codev2)
Outputs (nothing existing is overwritten), in ../fig3_main_realslices/composition_codev2/:
  composition_change_with_next_slice_in_corresponding_region_jsd_{codev2,old_seed0}.csv   (all regions, notebook format)
  regions_changing_composition_jsd_pval_lt0.1_{codev2,old_seed0}.csv   (p < 0.1, with both compositions)
  regions_pval_lt0.1_jsd_{codev2,old_seed0}/slice<s>_region<r>.png/.pdf
  significant_regions_old_vs_codev2.csv, all_regions_jsd_old_vs_codev2.csv
Usage: python make_fig3f_composition_codev2.py [--seed 0] [--nperm 100]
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
import os, pickle, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc
from scipy.stats import entropy

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--nperm", type=int, default=100)
a = ap.parse_args()
plt.rcParams["pdf.fonttype"] = 42

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig3_main_realslices/"
OUT = figdir + "composition_codev2/"; os.makedirs(OUT, exist_ok=True)
DS = DATA_ROOT + "dataset1_merfish_moffitt2018/"
suffix = "_normnolog_nov2024_1k"
OLD = figdir + ("deconv/deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.1_parbw_0.01"
                "_nbdtype_variabletranscr_realalign_moscot_sc.pickle")
NEW = (DS + "results/simulations/v2_numaugment_test/out/deconv_multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2"
       "_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_8"
       "_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle")
ctypes = ['Astrocyte', 'Endothelial', 'Ependymal', 'Excitatory', 'Immature oligodendrocyte', 'Inhibitory',
          'Mature oligodendrocyte', 'Microglia']
adata_spa = pickle.load(open(DS + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2" + suffix + ".pickle", "rb"))
slices = sorted(int(s) for s in adata_spa['linear_0'][0].keys())


def binned_means(obs, xy):
    """cells 24 / 32: 6x6 bins over [0,1]; mean proportion per occupied bin, groupby order; returns (spot labels, array)"""
    xb = np.digitize(xy[:, 0], np.linspace(0, 1, 7)) - 1
    yb = np.digitize(xy[:, 1], np.linspace(0, 1, 7)) - 1
    assert ((xb >= 0) & (xb <= 6) & (yb >= 0) & (yb <= 6)).all()
    o = obs.copy(); o['x_bin_idx'] = xb; o['y_bin_idx'] = yb
    g = o.groupby(['x_bin_idx', 'y_bin_idx']).mean().fillna(0).reset_index()
    labels = (g['x_bin_idx'].astype(str) + ' ' + g['y_bin_idx'].astype(str)).tolist()
    return labels, g[ctypes].values.astype(float)


def jsd(P, Q):
    """notebook jenson_shannon_distance (cell 58): sqrt(0.5 KL(q||m) + 0.5 KL(p||m)), m = (p+q)/2, scipy.stats.entropy
    normalisation of pk/qk; vectorised over the last axis"""
    def kl(x, y):
        x = x / x.sum(-1, keepdims=True); y = y / y.sum(-1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(x > 0, x * np.log(x / y), 0.0)
        return t.sum(-1)
    M = (P + Q) * 0.5
    return np.sqrt(0.5 * kl(Q, M) + 0.5 * kl(P, M))


def analyse(dec, tag):
    rng_state = np.random.RandomState(a.seed)
    obs_list, xy_list, labels, comp, perm = [], [], {}, {}, {}
    for s in slices:
        sp = adata_spa['linear_0'][0][str(s)]
        o = dec[str(s)][0].T.copy()                                                       # spots x cell types (cell 9)
        assert list(o.index) == list(sp.obs_names), (tag, s, "spot order")
        xy = np.asarray(sp.obsm['spatial'])
        labels[s], comp[s] = binned_means(o, xy)
        # cell 32: nperm permutations (cumulative: each re-orders the previous order), re-binned
        idx = list(o.index); perms = np.array([rng_state.permutation(idx) for _ in range(a.nperm)])
        cur = o.copy(); P = []
        for k in range(a.nperm):
            cur = cur.loc[perms[k, :], :]
            lab, m = binned_means(cur.set_axis(o.index, axis=0), xy)                      # proportions on new spots
            assert lab == labels[s]
            P.append(m)
        perm[s] = np.stack(P)                                                             # nperm x regions x 8
    rows = []
    for i in range(len(slices) - 1):
        s, t = slices[i], slices[i + 1]
        assert labels[s] == labels[t], (tag, s, t, "regions differ between neighbouring slices")
        for r in range(len(labels[s])):
            p1, p2 = comp[s][r], comp[t][r]
            A = perm[s][:, r, :][:, None, :]; B = perm[t][:, r, :][None, :, :]           # 100 x 1 x 8, 1 x 100 x 8
            j_obs = float(jsd(p1, p2)); j_perm = jsd(A, B).ravel()
            rows.append(dict(key=f"{s} {r}", slice=s, next_slice=t, region=r, bin=labels[s][r],
                             js_dist=j_obs, pvalue=float((j_perm > j_obs).mean()),
                             **{f"{c} (slice {s})": v for c, v in zip(ctypes, p1)},
                             **{f"{c} (slice {t})": v for c, v in zip(ctypes, p2)}))
    df = pd.DataFrame(rows).set_index("key")
    # check the vectorised distances against scipy on random entries
    rs = np.random.RandomState(1)
    for _ in range(200):
        s = slices[rs.randint(len(slices) - 1)]; t = slices[slices.index(s) + 1]; r = rs.randint(len(labels[s]))
        u, v = perm[s][rs.randint(a.nperm), r], perm[t][rs.randint(a.nperm), r]
        den = (u + v) * 0.5
        ref = np.sqrt(0.5 * entropy(pk=v, qk=den) + 0.5 * entropy(pk=u, qk=den))
        assert abs(ref - jsd(u, v)) < 1e-12
    # notebook-format CSVs
    df[['pvalue', 'js_dist']].to_csv(OUT + f"composition_change_with_next_slice_in_corresponding_region_jsd_{tag}.csv")
    df[df.pvalue < 0.1].to_csv(OUT + f"regions_changing_composition_jsd_pval_lt0.1_{tag}.csv")
    # region plots (cells 28 / 76): significant (p < 0.1) region highlighted on its slice
    for dist, col in [("jsd", "pvalue")]:
        d = OUT + f"regions_pval_lt0.1_{dist}_{tag}/"; os.makedirs(d, exist_ok=True)
        for key in df.index[df[col] < 0.1]:
            s, r = [int(x) for x in key.split(' ')]
            sp = adata_spa['linear_0'][0][str(s)].copy()
            xb = np.digitize(sp.obsm['spatial'][:, 0], np.linspace(0, 1, 7)) - 1
            yb = np.digitize(sp.obsm['spatial'][:, 1], np.linspace(0, 1, 7)) - 1
            lab = [f"{x} {y}" for x, y in zip(xb, yb)]
            sp.obs = pd.DataFrame(index=sp.obs_names)
            sp.obs['spot_num'] = pd.Categorical([labels[s].index(l) for l in lab])
            ax = sc.pl.embedding(sp, 'spatial', color='spot_num', groups=[r], size=5000, show=False,
                                 title=f"slice {s} region {r} ({tag}, p={df.loc[key, col]:.3f})")
            ax.figure.savefig(d + f"slice{s}_region{r}.png", dpi=150, bbox_inches="tight")
            ax.figure.savefig(d + f"slice{s}_region{r}.pdf", bbox_inches="tight"); plt.close(ax.figure)
    print(f"[{tag}] {len(df)} region comparisons; JSD p<0.1: {int((df.pvalue < 0.1).sum())}, p<0.05: {int((df.pvalue < 0.05).sum())}", flush=True)
    return df


res = {"old_seed0": analyse(pickle.load(open(OLD, "rb")), "old_seed0"),
       "codev2": analyse(pickle.load(open(NEW, "rb")), "codev2")}
both = pd.concat({k: v for k, v in res.items()}, axis=1)
both[[(k, c) for k in res for c in ['js_dist', 'pvalue']]].to_csv(OUT + "all_regions_jsd_old_vs_codev2.csv")
sig = []
for dist, col in [("JSD", "pvalue")]:
    o = set(res["old_seed0"].index[res["old_seed0"][col] < 0.1]); n = set(res["codev2"].index[res["codev2"][col] < 0.1])
    for k in sorted(o | n, key=lambda x: [int(y) for y in x.split()]):
        sig.append(dict(distance=dist, slice_region=k, old_p=res["old_seed0"].loc[k, col], codev2_p=res["codev2"].loc[k, col],
                        in_old=k in o, in_codev2=k in n))
    print(f"{dist}: p<0.1 old {len(o)}, codev2 {len(n)}, both {len(o & n)}  | old: {sorted(o)}  codev2: {sorted(n)}")
# the notebook's published lists (unseeded runs) for reference
for f, col in [("composition_change_with_next_slice_in_corresponding_region_jsd.csv", "JSD")]:
    pub = pd.read_csv(figdir + f, index_col=0)
    print(f"published {col} csv: p<0.1 {sorted(pub.index[pub['pvalue'] < 0.1])}")
pd.DataFrame(sig).to_csv(OUT + "significant_regions_old_vs_codev2.csv", index=False)
print("outputs in", OUT)
