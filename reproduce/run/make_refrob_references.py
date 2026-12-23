#!/usr/bin/env python
"""Perturbed scRNA-seq references for the reference-robustness tests on real slices (d3 = Moffitt2018, d4 = Janesick2023).
Every method reads the SAME files, so differences between methods never come from different random draws.
  full            unperturbed reference
  depth<p>_s<k>   raw counts binomially thinned to p % (p = 50, 25), all cells. Nested: 25 % = Binomial(50 % counts, 0.5), which
                  is marginally Binomial(raw, 0.25). Cells left with 0 counts are dropped (filter_cells(min_counts=1), as the pipeline)
  state<p>_s<k>   p % (50, 25, 10, 5, 1) of the cells of ONE type kept, all other cells untouched, counts untouched. Nested
                  subsets within a seed. Type: d3 Excitatory, d4 Macrophages (both abundant in the reference, present in most
                  spots but not dominant, and with a transcriptionally similar type: Inhibitory / DCs)
Then the original normalisation: sc.pp.normalize_total(target_sum=1000) over the same genes, no log.
Output: ref_robustness/<ds>/refs/<cond>.h5ad  X = normalised (dense float32), layers['counts'] = raw counts, obs['ct'] = type;
        ref_robustness/<ds>/refs/summary.csv
Usage: python make_refrob_references.py"""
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
import os, numpy as np, pandas as pd, scanpy as sc, anndata
from scipy.sparse import issparse
import warnings; warnings.filterwarnings('ignore')
ROOT = DATA_ROOT
CFG = {"d3": ("dataset1_merfish_moffitt2018", "scrna_ref_normnolog_nov2024_1k.h5ad", "Cell class (determined from clustering of all cells)", "Excitatory"),
       "d4": ("dataset12_xenium", "scrna_ref_norm1knolog.h5ad", "Anno", "Macrophages")}
dense = lambda x: x.toarray() if issparse(x) else np.asarray(x)
SEEDS = [0, 1, 2]
for ds, (d, f, KEY, STATE) in CFG.items():
    O = ROOT + f"spadecoder_v2_sims/ref_robustness/{ds}/refs/"; os.makedirs(O, exist_ok=True)
    ref = sc.read(ROOT + d + "/data/" + f); raw = sc.read(ROOT + d + "/data/scrnaseq_raw.h5ad")
    C = dense(raw[ref.obs_names][:, ref.var_names].X); assert np.allclose(C, np.round(C)); C = np.round(C).astype(np.int64)
    ct = ref.obs[KEY].astype(str).to_numpy(); rows = []

    def save(cond, M, idx):
        a = anndata.AnnData(X=M[idx].astype(np.float32), obs=pd.DataFrame({'ct': pd.Categorical(ct[idx])}, index=ref.obs_names[idx]),
                            var=pd.DataFrame(index=ref.var_names))
        n0 = a.n_obs; sc.pp.filter_cells(a, min_counts=1); a.obs = a.obs[['ct']]
        a.layers['counts'] = a.X.copy(); sc.pp.normalize_total(a, target_sum=1000)
        assert set(a.obs.ct) == set(ct), cond
        if cond == 'full':
            assert np.abs(a.X - dense(ref.X)).max() < 1e-3, 'full reference differs from the paper reference'
        a.write(O + cond + '.h5ad')
        rows.append(dict(cond=cond, cells=a.n_obs, dropped_empty=n0 - a.n_obs, median_counts=np.median(a.layers['counts'].sum(1)),
                         genes_detected=int((a.layers['counts'].sum(0) > 0).sum()), state=STATE, state_cells=int((a.obs.ct == STATE).sum()),
                         min_type_cells=int(a.obs.ct.value_counts().min())))
    al = np.arange(len(ct)); save('full', C, al)
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s); M50 = rng.binomial(C, .5); save(f'depth50_s{s}', M50, al)
        save(f'depth25_s{s}', rng.binomial(M50, .5), al)
        rng = np.random.default_rng(2000 + s); st = rng.permutation(np.where(ct == STATE)[0]); other = np.where(ct != STATE)[0]
        for p in [50, 25, 10, 5, 1]:
            save(f'state{p}_s{s}', C, np.sort(np.r_[other, st[:int(round(len(st) * p / 100))]]))
    T = pd.DataFrame(rows); T.to_csv(O + 'summary.csv', index=False); print(ds); print(T.to_string(index=False), flush=True)
