"""Mapped scRNA cells (SpaDecoder code_v2_sparse, fig5 location assignment) along the cortico-medullary axis (cma_v2,
Yayon et al. 2024) of the spot each cell was placed on. One row per reference cell type, dots jittered vertically,
coloured by reference cell type (fig5 colours). Grey top row = all spots (with a cma_v2 value) for reference."""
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
import pickle, numpy as np, pandas as pd, anndata as ad, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = DATA_ROOT + 'dataset11_thymus_curated_TECsubsets/'
OUT = FIGS_ROOT + 'fig5_main/compartment_enrichment/'
KEY = 'cell_type_level_0_episub'
asg = pd.read_csv(OUT + 'assignment_with_compartment.csv', index_col=0)
spa = pickle.load(open(D + 'data/spatial_norm.pickle', 'rb'))
spots = []
for z, a in spa.items():
    a = a[0] if isinstance(a, (list, tuple)) else a
    spots.append(pd.DataFrame({'z': z, 'spot': a.obs_names, 'cma': a.obs['cma_v2'].values,
                               'comp': a.obs['annotations_level_0'].astype(str).values}))
spots = pd.concat(spots)
print(spots.groupby('comp')['cma'].median())                       # sign check
df = asg.merge(spots[['z', 'spot', 'cma']], on=['z', 'spot'], how='left')
print('cells without cma:', df['cma'].isna().sum(), 'of', len(df)); df = df.dropna(subset=['cma'])
sc_ = ad.read_h5ad(D + 'data/scRNA_norm.h5ad', backed='r')
cats = list(sc_.obs[KEY].astype('category').cat.categories); cols = dict(zip(cats, sc_.uns[KEY + '_colors']))
order = df.groupby(KEY)['cma'].median().sort_values().index.tolist()
n = df[KEY].value_counts()
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8, 0.5 * (len(order) + 1) + 1))
sp = spots.dropna(subset=['cma'])
ax.scatter(sp['cma'], len(order) + rng.uniform(-0.3, 0.3, len(sp)), s=3, c='#999999', alpha=0.4, linewidths=0)
for i, ct in enumerate(order):
    x = df.loc[df[KEY] == ct, 'cma'].values
    a = 0.15 if len(x) > 3000 else 0.35 if len(x) > 300 else 0.8
    ax.scatter(x, i + rng.uniform(-0.3, 0.3, len(x)), s=3, c=cols[ct], alpha=a, linewidths=0, rasterized=True)
    ax.plot([np.median(x)] * 2, [i - 0.38, i + 0.38], c='k', lw=1.5)
ax.set_yticks(range(len(order) + 1)); ax.set_yticklabels([f'{c} (n={n[c]:,})' for c in order] + ['all spots'])
ax.set_xlabel('cortico-medullary axis (cma_v2) of assigned spot\n← cortex / edge          medulla →')
ax.axvline(0, c='#cccccc', lw=0.8, zorder=0)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.set_ylim(-0.6, len(order) + 0.6)
plt.tight_layout()
fig.savefig(OUT + 'mapped_cells_along_cma.png', dpi=400, bbox_inches='tight')
fig.savefig(OUT + 'mapped_cells_along_cma.pdf', dpi=400, bbox_inches='tight')
df.groupby(KEY)['cma'].describe().loc[order].to_csv(OUT + 'mapped_cells_along_cma_summary.csv')
print(df.groupby(KEY)['cma'].describe().loc[order].round(2).to_string())
