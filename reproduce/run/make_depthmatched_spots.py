#!/usr/bin/env python
"""Dataset 4 simulated spots depth-matched to the Janesick 2023 Visium CytAssist section (GSM7782699).

Input : ../results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2.pickle (raw Xenium counts, 313 genes)
        entry 0 only (the real slices 0 and 1, the entry the manuscript's dataset 4 comparison scores)
Thinning (as compare_visium_vs_simspots.py): each spot's target total = the Visium total (on the genes shared with Visium)
        at the same quantile; every count in the spot (all 313 genes) is binomially thinned with p = target / spot total
        (spot total on the shared genes). Seed 0.
Then the original pipeline normalisation (new_pipeline_process_st_spots_and_scrna.ipynb, cell 58): genes = those of
        ../data/scrna_ref_norm1knolog.h5ad, sc.pp.normalize_total(target_sum=1000), no log.
Outputs (nothing existing is overwritten):
  ../results/simulations/pickles_depthmatched/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2{,_norm1knolog}.pickle
  ../../CARD_CSVS/d4_depthmatched/dataset12_xenium/  CARD inputs (raw thinned counts, 313 genes, as CARD_CSVS/dataset12;
        reference = ../data/scrnaseq_raw.csv with celltype = Anno)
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
import os, pickle, numpy as np, pandas as pd, scanpy as sc, anndata, scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
IN = FIGS_ROOT + "results/simulations/pickles/multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2.pickle"
OUTD = FIGS_ROOT + "results/simulations/pickles_depthmatched/"
CARD = FIGS_ROOT + "../CARD_CSVS/d4_depthmatched/dataset12_xenium/"
STEM = "multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2"
os.makedirs(OUTD, exist_ok=True); os.makedirs(CARD + "pickles", exist_ok=True)
rng = np.random.default_rng(0)

vis = sc.read_visium(FIGS_ROOT + "data/visium/", count_file="filtered_feature_bc_matrix.h5")
vis.var_names_make_unique(); vis = vis[vis.obs['in_tissue'] == 1]
L = pickle.load(open(IN, "rb"))['linear_0'][0]
shared = [g for g in L[0].var_names if g in set(vis.var_names)]
vt = np.sort(np.asarray(vis[:, shared].X.sum(1)).ravel())
print(f"shared genes {len(shared)}, Visium spots {len(vt)}, Visium total min/median {vt.min():.0f}/{np.median(vt):.0f}")

raw = {}
for s, ad in L.items():
    X = ad.X.toarray() if sp.issparse(ad.X) else np.asarray(ad.X)
    t = X[:, [ad.var_names.get_loc(g) for g in shared]].sum(1)
    q = (pd.Series(t).rank(method='first').values - 0.5) / len(t)
    p = np.clip(np.quantile(vt, q) / np.maximum(t, 1), 0, 1)
    Xd = rng.binomial(X.astype(np.int64), p[:, None]).astype(np.float32)
    a = ad.copy(); a.X = Xd; raw[s] = a
    print(f"slice {s}: {a.n_obs} spots, median total {np.median(X.sum(1)):.0f} -> {np.median(Xd.sum(1)):.0f}, "
          f"zero entries {(X == 0).mean():.3f} -> {(Xd == 0).mean():.3f}, spots with no counts {(Xd.sum(1) == 0).sum()}")
pickle.dump({'linear_0': {0: raw}}, open(OUTD + STEM + ".pickle", "wb"), protocol=pickle.HIGHEST_PROTOCOL)

ref = sc.read(FIGS_ROOT + "data/scrna_ref_norm1knolog.h5ad")
norm = {}
for s, ad in raw.items():
    genes = sorted(set(ref.var.index) & set(ad.var.index))
    a = anndata.AnnData(X=ad.to_df()[genes], obs=ad.obs, uns=ad.uns, obsm=ad.obsm)
    sc.pp.normalize_total(a, target_sum=1000); norm[s] = a
print(f"norm1knolog: {len(genes)} genes")
pickle.dump({'linear_0': {0: norm}}, open(OUTD + STEM + "_norm1knolog.pickle", "wb"), protocol=pickle.HIGHEST_PROTOCOL)

for s, ad in raw.items():
    pre = f"{CARD}pickles/{STEM}_warptype_linear_0_realslicenum_{s}_simadjslicenum_0"
    ad.to_df().to_csv(pre + "_counts.csv")
    pd.DataFrame(ad.obsm["spatial"], index=ad.obs_names).to_csv(pre + "_spatialloc.csv")
meta = pd.read_csv(FIGS_ROOT + "data/scrnaseq_metadata.csv", index_col=0)
meta[["Anno"]].rename(columns={"Anno": "celltype"}).to_csv(CARD + "scrnaseq_metadata.csv")
if not os.path.exists(CARD + "scrnaseq_raw.csv"):
    os.symlink(os.path.realpath(FIGS_ROOT + "data/scrnaseq_raw.csv"), CARD + "scrnaseq_raw.csv")
print("saved", OUTD, CARD)
