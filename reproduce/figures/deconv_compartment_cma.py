"""Thymus (dataset11, 16-19 pcw Visium): deconvolution proportions of SpaDecoder (code_v2) and baselines vs histology.
(1) Compartment enrichment per cell type: obs = share of the type's proportion mass on Cortex/Medulla/Edge spots
    (eligible spots = Cortex+Medulla+Edge, Yayon et al. 2024 annotations_level_0); expected = compartment share of eligible
    spots (pooled: expected weighted by the type's mass per section); enrichment = obs/expected.
    p = one-sided permutation test (10,000 shuffles of compartment labels across eligible spots within each section).
(2) CMA plots: x = cma_v2 of the spot, y (within each cell-type row) = proportion; tick = proportion-weighted median CMA.
    One figure per section + one pooled; columns = methods.
Run in the cell2location env (tool pickles are numpy-2)."""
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
OUT = FIGS_ROOT + 'fig5_main/compartment_enrichment/deconv/'
import os; os.makedirs(OUT, exist_ok=True)
KEY = 'cell_type_level_0_episub'; SECT = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']; COMPS = ['Cortex', 'Medulla', 'Edge']
BASE = ("multislice_variabletranscr_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True"
        "_kernel3d_bw_slices_8_num_augment_20_anno_cell_type_level_0_episubmoscot")
DC = FIGS_ROOT + 'fig5_main/deconv_coarse/deconv_st1_anno_type_cell_type_level_0_episub_'
FD = DATA_ROOT + 'spadecoder_v2_sims/full_deconv/thymus/'
SRC = {'SpaDecoder': (D + 'results/simulations/slice_warps_v2/deconv_' + BASE + '_sc.pickle', 'dict0'),
       'Cell2location': (DC + 'cell2location.pickle', 'df'), 'Tangram': (DC + 'tangram.pickle', 'dict0'),
       'Tangram-sc': (DC + 'tangramsc.pickle', 'dict0'), 'CARD': (FD + 'card.pickle', 'props'), 'TACCO': (FD + 'tacco.pickle', 'props')}
EXPECT = {'T_DP': 'Cortex', 'T_SP': 'Medulla', 'T_DN': 'Edge', 'cTEC': 'Cortex', 'mTEC': 'Medulla', 'mTEC-mimetic': 'Medulla',
          'mcTEC': None, 'Myeloid': 'Medulla', 'B': 'Medulla', 'Stroma': 'Edge', 'RBC': None, 'Schwann': None}
spa = pickle.load(open(D + 'data/spatial_norm.pickle', 'rb'))
meta = {s: pd.DataFrame({'cma': spa[s].obs['cma_v2'].astype(float).values,
                         'comp': spa[s].obs['annotations_level_0'].astype(str).values}, index=spa[s].obs_names) for s in SECT}
P = {}
for m, (f, kind) in SRC.items():
    d = pickle.load(open(f, 'rb'))
    P[m] = {}
    for s in SECT:
        x = d['props'][s] if kind == 'props' else d[s][0] if kind == 'dict0' else d[s]
        x = x.reindex(columns=meta[s].index).astype(float)
        assert x.notna().all(axis=0).mean() > 0.9, (m, s)
        P[m][s] = (x / x.sum(axis=0)).T          # spots x types, rows sum to 1 (NaN for spots a tool dropped)
types = list(EXPECT)
rng = np.random.default_rng(0); NP = 10000
rows = []
for m in SRC:
    mass = {}; perm = {}
    for s in SECT:
        el = meta[s]['comp'].isin(COMPS).values
        X = P[m][s].loc[el, types].fillna(0).to_numpy(); comp = meta[s]['comp'].values[el]
        mass[s] = (X, comp)
        onehot = np.stack([comp == c for c in COMPS], 1).astype(float)
        obs = X.T @ onehot                                             # types x comps
        null = np.empty((NP, len(types), len(COMPS)))
        for k in range(NP):
            null[k] = X.T @ onehot[rng.permutation(len(comp))]
        perm[s] = (obs, null, onehot.mean(0), X.sum(0))
    for scope in SECT + ['pooled']:
        ss = SECT if scope == 'pooled' else [scope]
        obs = sum(perm[s][0] for s in ss); null = sum(perm[s][1] for s in ss); tot = sum(perm[s][3] for s in ss)
        expf = sum(perm[s][3][:, None] * perm[s][2][None, :] for s in ss) / np.maximum(tot[:, None], 1e-12)
        enr = (obs / np.maximum(tot[:, None], 1e-12)) / expf
        p = ((null >= obs[None] - 1e-12).sum(0) + 1) / (NP + 1)
        for i, t in enumerate(types):
            for j, c in enumerate(COMPS):
                rows.append(dict(method=m, scope=scope, cell_type=t, compartment=c, enrichment=enr[i, j], p_enriched=p[i, j],
                                 mass=tot[i], obs_frac=obs[i, j] / max(tot[i], 1e-12), expected_frac=expf[i, j]))
res = pd.DataFrame(rows); res.to_csv(OUT + 'deconv_compartment_enrichment_all.csv', index=False)
BONF = 0.05 / (len(types) * len(COMPS))
def table(m, scope='pooled'):
    r = res[(res.method == m) & (res.scope == scope)]
    out = []
    for t in types:
        q = r[r.cell_type == t].set_index('compartment')
        best = q['enrichment'].idxmax(); e = EXPECT[t]
        sig = q.loc[best, 'p_enriched'] < BONF
        match = '—' if e is None else ('✔' if (best == e and sig) else ('✔ (not significant)' if best == e else '✘ ' + best))
        out.append({'Cell type': t, 'mass (Σp)': round(q['mass'].iloc[0], 1),
                    **{f'{c} (p)': f"{q.loc[c, 'enrichment']:.2f} ({q.loc[c, 'p_enriched']:.1e})" for c in COMPS},
                    'Expected': e or 'none / mixed', 'Matches?': match})
    return pd.DataFrame(out)
with open(OUT + 'deconv_compartment_tables.md', 'w') as fh:
    for m in SRC:
        tb = table(m); tb.to_csv(OUT + f'table_pooled_{m}.csv', index=False)
        fh.write(f'## {m} (pooled 16-19 pcw)\n\n' + tb.to_string(index=False) + '\n\n')
        print('==', m); print(tb.to_string(index=False))
# ---------------- CMA plots
sc_ = ad.read_h5ad(D + 'data/scRNA_norm.h5ad', backed='r')
cats = list(sc_.obs[KEY].astype('category').cat.categories); cols = dict(zip(cats, sc_.uns[KEY + '_colors']))
def wmed(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w); return x[np.searchsorted(c, c[-1] / 2)]
def stack(m, ss):
    df = pd.concat([P[m][s].join(meta[s]) for s in ss]); return df.dropna(subset=['cma'])
order = sorted(types, key=lambda t: wmed(*(lambda d: (d['cma'].values, d[t].fillna(0).values))(stack('SpaDecoder', SECT))))[::-1]
for scope in SECT + ['pooled']:
    ss = SECT if scope == 'pooled' else [scope]
    fig, axes = plt.subplots(1, len(SRC), figsize=(3.2 * len(SRC), 0.55 * len(order) + 1.2), sharey=True)
    for ax, m in zip(axes, SRC):
        d = stack(m, ss)
        for i, t in enumerate(order):
            y = d[t].fillna(0).values; x = d['cma'].values
            sc = max(np.quantile(y, 0.99), 1e-6)
            ax.scatter(x, i - 0.4 + 0.8 * np.clip(y / sc, 0, 1), s=1.5, c=cols[t], alpha=0.5, linewidths=0, rasterized=True)
            if y.sum() > 0:
                md = wmed(x, y); ax.plot([md, md], [i - 0.45, i + 0.45], c='k', lw=1.3)
        ax.axvline(0, c='#cccccc', lw=0.8, zorder=0); ax.set_title(m, fontsize=11)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
        ax.set_xlabel('cma_v2 of spot\n← cortex/edge   medulla →', fontsize=8)
        for sp_ in ['top', 'right']: ax.spines[sp_].set_visible(False)
    fig.suptitle(f'Deconvolved proportions along the cortico-medullary axis — {"16–19 pcw pooled" if scope == "pooled" else scope}'
                 '\n(within each row: proportion, scaled to its 99th percentile; tick = proportion-weighted median)', fontsize=10)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT + f'deconv_along_cma_{scope}.{ext}', dpi=300 if ext == 'png' else 400, bbox_inches='tight')
    plt.close(fig)
wm = pd.DataFrame({m: {t: wmed(*(lambda d: (d['cma'].values, d[t].fillna(0).values))(stack(m, SECT))) for t in order} for m in SRC})
wm.to_csv(OUT + 'weighted_median_cma_pooled.csv'); print(wm.round(2).to_string())
