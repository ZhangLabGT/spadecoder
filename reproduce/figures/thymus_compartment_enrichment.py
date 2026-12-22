#!/usr/bin/env python
"""Does the Fig. 5h cell-to-spot mapping put reference populations in the expected thymic compartment?

Assignment = exactly the one plotted in Fig. 5h (make_fig5_codev2sparse.py --part location): every scRNA cell goes to its
highest-weight spot over the 4 sections (saved as ../fig5_main/predicted_location_scrna_codev2sparse.csv; the x, y of the
spot are matched back to the spot, distance must be 0).

Compartments are independent of SpaDecoder: obs['annotations_level_0'] of the Visium objects (Cortex / Medulla / Edge, plus
Artifacts / lymph), the histology (H&E) annotations shipped with the thymus atlas data. Eligible spots = Cortex, Medulla
and Edge (Artifacts and lymph excluded; cells mapped to those spots are counted in n_assigned but not in the fractions).

Preselected tests (expectations stated in the manuscript): T_DP -> Cortex, mTEC -> Medulla. Per section:
  n_assigned          cells of that population whose top spot lies in this section
  n_eligible          of those, cells on an eligible spot
  obs_frac            fraction of eligible cells on spots of the expected compartment
  spot_frac           fraction of eligible spots in that compartment (what a placement that ignores biology would give)
  enrichment          obs_frac / spot_frac
  n_spots_used, spot_level_frac, spot_level_enrichment: same using the distinct receiving spots (each counted once), so a
                      few spots that receive many cells cannot drive the result
  p_binom             one-sided binomial test of obs vs spot_frac, treating cells as independent (anti-conservative,
                      cells pile onto the same spots), p_binom_spots the same over distinct spots
Pooled row 'all': spot_frac = mean over the eligible cells of the spot fraction of the section each cell went to (pooling
the raw spot fractions would inflate enrichment when a population sits mostly in one section).
Sensitivity: Edge counted as cortex (subcapsular cortex) for T_DP. Secondary rows (not preselected): cTEC -> Cortex,
T_SP -> Medulla, and the full population x compartment table.
Outputs in ../fig5_main/compartment_enrichment/: compartment_enrichment.csv (preselected + sensitivity + secondary),
crosstab_all_types.csv, compartment_enrichment.{pdf,png}, compartment_maps.{pdf,png}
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
import os, pickle
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
D = DATA_ROOT + "dataset11_thymus_curated_TECsubsets/"
OUT = FIGS_ROOT + "fig5_main/compartment_enrichment/"
os.makedirs(OUT, exist_ok=True)
KEY = "cell_type_level_0_episub"
timepts = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
ELIG = ['Cortex', 'Medulla', 'Edge']
plt.rcParams['pdf.fonttype'] = 42

spa = pickle.load(open(D + "data/spatial_norm.pickle", "rb"))
loc = pd.read_csv(FIGS_ROOT + "fig5_main/predicted_location_scrna_codev2sparse.csv", index_col=0)
loc['spot'], loc['compartment'] = None, None
for s in timepts:
    xy = np.asarray(spa[s].obsm['spatial'])[:, :2].astype(float)
    m = (loc.z == s).to_numpy()
    d, i = NearestNeighbors(n_neighbors=1).fit(xy).kneighbors(loc.loc[m, ['x', 'y']].to_numpy(float))
    assert d.max() < 1e-9, (s, d.max())
    loc.loc[m, 'spot'] = spa[s].obs_names[i[:, 0]]
    loc.loc[m, 'compartment'] = spa[s].obs['annotations_level_0'].astype(str).to_numpy()[i[:, 0]]
loc.to_csv(OUT + "assignment_with_compartment.csv")

TESTS = [('T_DP', ['Cortex'], 'preselected'), ('mTEC', ['Medulla'], 'preselected'),
         ('T_DP', ['Cortex', 'Edge'], 'sensitivity: Edge counted as cortex'),
         ('cTEC', ['Cortex'], 'secondary'), ('T_SP', ['Medulla'], 'secondary')]
rows = []
for ct, comp, kind in TESTS:
    for s in list(timepts) + ['all']:
        L = loc[(loc[KEY] == ct) & ((loc.z == s) if s != 'all' else True)]
        E = L[L.compartment.isin(ELIG)]
        secs = timepts if s == 'all' else [s]
        lab = pd.concat([spa[x].obs['annotations_level_0'].astype(str) for x in secs])
        lab = lab[lab.isin(ELIG)]
        sf = lab.isin(comp).mean()
        if s == 'all':          # pooled expectation = per-section spot fraction weighted by where the cells / spots went
            frac_s = {x: spa[x].obs['annotations_level_0'].astype(str).pipe(lambda v: v[v.isin(ELIG)].isin(comp).mean()) for x in timepts}
            sf = E.z.map(frac_s).mean() if len(E) else np.nan
            sf_spots = E.drop_duplicates(['z', 'spot']).z.map(frac_s).mean() if len(E) else np.nan
        else:
            sf_spots = sf
        k = int(E.compartment.isin(comp).sum()); n = len(E)
        us = E.drop_duplicates(['z', 'spot'])
        ks, ns = int(us.compartment.isin(comp).sum()), len(us)
        rows.append(dict(population=ct, expected='+'.join(comp), kind=kind, section=s, n_assigned=len(L), n_eligible=n,
                         n_in_expected=k, obs_frac=k / n if n else np.nan, n_eligible_spots=len(lab), spot_frac=sf, spot_frac_for_spot_level=sf_spots,
                         enrichment=(k / n) / sf if n else np.nan,
                         p_binom=binomtest(k, n, sf, alternative='greater').pvalue if n else np.nan,
                         n_spots_used=ns, spot_level_frac=ks / ns if ns else np.nan,
                         spot_level_enrichment=(ks / ns) / sf_spots if ns else np.nan,
                         p_binom_spots=binomtest(ks, ns, sf_spots, alternative='greater').pvalue if ns else np.nan))
R = pd.DataFrame(rows)
R.to_csv(OUT + "compartment_enrichment.csv", index=False)
pd.crosstab([loc.z, loc[KEY]], loc.compartment).to_csv(OUT + "crosstab_all_types.csv")
with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.3g}'.format):
    print(R.drop(columns=['kind']).to_string(index=False))

# figure: preselected tests, observed fraction vs compartment spot fraction per section, enrichment + n annotated
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for a, (ct, comp) in zip(ax, [('T_DP', 'Cortex'), ('mTEC', 'Medulla')]):
    r = R[(R.population == ct) & (R.expected == comp)].set_index('section').loc[timepts + ['all']]
    x = np.arange(len(r)); w = .38
    a.bar(x - w / 2, r.obs_frac, w, color='#176f82', label=f'mapped {ct} cells in {comp.lower()}')
    a.bar(x + w / 2, r.spot_frac, w, color='.75', label=f'eligible spots in {comp.lower()}')
    a.scatter(x - w / 2, r.spot_level_frac, marker='_', s=250, color='k', zorder=3, label='distinct receiving spots in ' + comp.lower())
    for xi, (_, q) in zip(x, r.iterrows()):
        a.text(xi, max(q.obs_frac, q.spot_frac) + .03, f'{q.enrichment:.2f}x\nn={q.n_eligible}', ha='center', va='bottom', fontsize=8.5)
    a.set_xticks(x); a.set_xticklabels([t.replace('thpcw', ' pcw') for t in timepts] + ['all'])
    a.set_ylim(0, 1.18); a.set_ylabel('fraction'); a.set_title(f'{ct} -> {comp} (histology annotation)')
    a.legend(fontsize=7.5, loc='lower right', framealpha=.9)
fig.suptitle('Fig. 5h top-spot assignment vs histological compartments; label = enrichment (observed / spot fraction), n = cells on eligible spots')
for ext, dpi in [('pdf', 1200), ('png', 300)]:
    fig.savefig(OUT + 'compartment_enrichment.' + ext, dpi=dpi, bbox_inches='tight')
plt.close(fig)

# maps: annotation per spot, receiving spots of T_DP and mTEC on top
COL = {'Cortex': '#c9b6d9', 'Medulla': '#f3d27a', 'Edge': '#a9cfa4', 'Artifacts': '#eeeeee', 'lymph': '#eeeeee'}
fig, ax = plt.subplots(2, 4, figsize=(18, 9.5), constrained_layout=True)
for j, s in enumerate(timepts):
    xy = np.asarray(spa[s].obsm['spatial'])[:, :2]; lab = spa[s].obs['annotations_level_0'].astype(str)
    for i, (ct, c) in enumerate([('T_DP', '#3b4cc0'), ('mTEC', '#b40426')]):
        a = ax[i, j]
        a.scatter(xy[:, 0], xy[:, 1], c=[COL.get(v, '#eeeeee') for v in lab], s=14, edgecolor='none')
        cnt = loc[(loc.z == s) & (loc[KEY] == ct)].spot.value_counts()
        ii = spa[s].obs_names.get_indexer(cnt.index)
        a.scatter(xy[ii, 0], xy[ii, 1], s=6 + 4 * np.sqrt(cnt.to_numpy()), facecolor='none', edgecolor=c, lw=.8)
        a.set_aspect('equal'); a.invert_yaxis(); a.axis('off')
        a.set_title(f'{s.replace("thpcw", " pcw")}: {ct} ({cnt.sum()} cells, {len(cnt)} spots)', fontsize=10)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=COL[k], label=k) for k in ELIG], loc='lower center', ncol=3, frameon=False)
fig.suptitle('Histology annotation (fill) and spots receiving mapped cells (circles, area ~ number of cells)')
for ext, dpi in [('pdf', 1200), ('png', 300)]:
    fig.savefig(OUT + 'compartment_maps.' + ext, dpi=dpi, bbox_inches='tight')
plt.close(fig)
print('written to', OUT)
