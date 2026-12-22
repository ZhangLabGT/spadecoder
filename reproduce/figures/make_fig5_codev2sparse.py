#!/usr/bin/env python
"""Figure 5 (thymus Visium, dataset11_thymus_curated_TECsubsets, sections 16-19 pcw) remade with the NEW SpaDecoder run
with code_v2_sparse (lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, variabletranscr,
moscot, K=20, gpu_batch 128, single-cell fit; results/simulations/slice_warps_v2_sparse/). Same plot calls / settings as
the original notebooks; only the SpaDecoder input changes. Every plot is one png + one pdf in ../fig5_main/ with the
suffix _codev2sparse (nothing existing is overwritten).

--part pies      figures_5a_coarse.ipynb cells 0, 8, 12 (viz_slice_spots_one, figsize 20x16, pie radius 0.008,
                 scRNA colours; pdf dpi 1200, png dpi 400, bbox tight)
                 -> viz_slices_deconv_output_dataset_11_algo_SpaDecoder_realslice_<s>_individuals_codev2sparse
--part props     figures_5a_coarse.ipynb cell 13 (cmap managua_r, size 20, frameon False, legend_loc None,
                 vmin / vmax = min / max over all 12 cell types of that section) for Stroma, T_DN, T_DP, T_SP, cTEC, mTEC
                 + the _no_legend version of the published figure (no colour bar, no title)
                 -> spatial_slice_<s>_celltype_<ct>_slice_prop{,_no_legend}_codev2sparse
--part regions   figures_5dh.ipynb cells 0-1, 20, 22 (= figures_5_expr_and_location_coarse.ipynb cell 41):
                 segment_tumor_regions(deconv proportion, threshold 'otsu', k_graph 8, min_size 2, smooth_k 0), figure 6x6,
                 background #dddddd s 10 alpha 0.5, regions s 12; as the published GT_timept_* files: with title + axes,
                 and without (axis off)
                 -> GT_timept_<s>_celltype_<cTEC|mTEC>_{with,no}_title_legend_codev2sparse
--part location  figures_5dh.ipynb cells 11-17: cell-to-spot weights = res1 * deconv summed over cell types; every scRNA
                 cell goes to its top-weight spot over the 4 sections; sc.pl.embedding(size 50, frameon False)
                 -> tmp_embed_<s>_{with,no}_legend_title_scrna_on_spatial_codev2sparse
--part sci       figures_5_colocation_part2.ipynb cells 0-19 (needs make_fig5_sci_compute_codev2sparse.py)
                 global 3D SCI heatmap (significant two-sided pairs coloured bwr, others grey, figsize 10x8)
                 -> heatmap_global_sci_interactions_codev2sparse
                 local 3D SCI of every cell-type pair on the aligned stack (moscot sequential, affine, reference
                 16thpcw; significant spots coloured bwr centred at 0, all spots underneath; size 50)
                 -> seq_warp_local_sci_<a>_<b>_codev2sparse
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
import os, json, pickle, argparse, warnings
import numpy as np, pandas as pd, anndata, scanpy as sc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")

ap_ = argparse.ArgumentParser()
ap_.add_argument("--part", nargs="+", choices=["pies", "props", "regions", "location", "sci", "all"], default=["all"])
A = ap_.parse_args()
PARTS = {"pies", "props", "regions", "location", "sci"} if "all" in A.part else set(A.part)

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig5_main/"
SCI = figdir + "sci_codev2sparse/"
SUF = "_codev2sparse"
EXTS = ["pdf", "png"]
dataset_full = 'dataset11_thymus_curated_TECsubsets'
D = DATA_ROOT + "" + dataset_full + "/"
RESDIR = D + "results/simulations/slice_warps_v2_sparse/"
BASE = ("multislice_variabletranscr_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True"
        "_kernel3d_bw_slices_8_num_augment_20_anno_cell_type_level_0_episubmoscot")
KEY = "cell_type_level_0_episub"
timepts = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
celltypes = ['B', 'Myeloid', 'RBC', 'Schwann', 'Stroma', 'T_DN', 'T_DP', 'T_SP',
             'cTEC', 'mTEC', 'mTEC-mimetic', 'mcTEC']

# matplotlib 3.10 'managua' (this env has 3.8.4): exact colour table exported from matplotlib 3.10.0
_mg = json.load(open(HERE + "managua_cmap_mpl310.json"))["colors"]
MANAGUA_R = ListedColormap(_mg, name="managua").reversed()          # == plt.colormaps['managua_r'] in mpl 3.10


def rc_simple():                     # figures_5a_coarse / figures_5_colocation_part2 cell 0
    matplotlib.rcdefaults()
    plt.rcParams['figure.figsize'] = (8, 8)
    sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
    plt.rcParams['pdf.fonttype'] = 42
    sc.settings.figdir = figdir


def rc_5dh():                        # figures_5dh cells 0-1 (Arial is not installed -> default font)
    rc_simple()
    plt.rcParams["figure.figsize"] = [8, 8]
    plt.rcParams["figure.autolayout"] = True
    sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
    plt.rcParams['pdf.fonttype'] = 42
    sc.settings.figdir = figdir


def embed_save(plot_fn, name):
    """call plot_fn(save=...) once per extension (scanpy's own save: dpi_save 400, bbox tight)"""
    for ext in EXTS:
        plot_fn(save=name + SUF + "." + ext)
        plt.close('all')


# ---------------------------------------------------------------- segment_tumor_regions (figures_5dh cell 20, verbatim logic)
def _otsu_threshold(vals):
    x = np.clip((vals * 255).astype(np.uint8), 0, 255)
    hist = np.bincount(x, minlength=256).astype(float)
    prob = hist / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom == 0] = 1e-12
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    return np.argmax(sigma_b2) / 255.0


def segment_tumor_regions(x, y, values, threshold=0.1, k_graph=6, radius=None, min_size=1, smooth_k=0):
    x = np.asarray(x).ravel(); y = np.asarray(y).ravel(); v = np.asarray(values).ravel()
    assert x.shape == y.shape == v.shape
    N = x.size
    pts = np.c_[x, y]
    nbrs = NearestNeighbors(n_neighbors=min(k_graph + 1, max(2, N)), algorithm="auto").fit(pts)
    dists, idxs = nbrs.kneighbors(pts)
    if smooth_k and smooth_k > 0:
        k_use = min(smooth_k + 1, idxs.shape[1])
        v = np.mean(v[idxs[:, :k_use]], axis=1)
    if threshold == "otsu":
        thr = _otsu_threshold(np.nan_to_num(v, nan=0.0))
    elif isinstance(threshold, tuple) and threshold[0] == "quantile":
        thr = np.quantile(v, threshold[1])
    elif isinstance(threshold, (float, int)):
        thr = float(threshold)
    else:
        raise ValueError("threshold must be 'otsu', ('quantile', q), or a float")
    active = v >= thr
    if radius is None:
        base = np.median(dists[:, 2]) if dists.shape[1] > 2 else np.median(dists[:, 1])
        radius = 1.8 * base
    neighbors = [[] for _ in range(N)]
    k_use = min(k_graph + 1, idxs.shape[1])
    for i in range(N):
        if not active[i]:
            continue
        for jcol in range(1, k_use):
            j = idxs[i, jcol]
            if active[j] and dists[i, jcol] <= radius:
                neighbors[i].append(j); neighbors[j].append(i)
    labels = np.full(N, -1, dtype=int)
    comp_id = 0
    for i in range(N):
        if not active[i] or labels[i] != -1:
            continue
        queue = [i]; labels[i] = comp_id; head = 0
        while head < len(queue):
            u = queue[head]; head += 1
            for wj in neighbors[u]:
                if labels[wj] == -1:
                    labels[wj] = comp_id; queue.append(wj)
        comp_id += 1
    if comp_id > 0 and min_size > 1:
        sizes = np.bincount(labels[labels >= 0], minlength=comp_id)
        remove = np.where(sizes < min_size)[0]
        if len(remove) > 0:
            labels[np.isin(labels, remove)] = -1
        kept = np.setdiff1d(np.arange(comp_id), remove)
        remap = {old: (k + 1) for k, old in enumerate(kept)}
        out = np.full_like(labels, -1)
        for old, new in remap.items():
            out[labels == old] = new
        labels = out; comp_id = len(kept)
    else:
        labels[labels >= 0] += 1
    return labels, None, thr


# ---------------------------------------------------------------- inputs
adata_spa = pickle.load(open(D + "data/spatial_norm.pickle", "rb"))
deconv_ms = pickle.load(open(RESDIR + "deconv_" + BASE + "_sc.pickle", "rb"))
assert list(deconv_ms.keys()) == timepts, list(deconv_ms.keys())
for s in timepts:
    assert list(deconv_ms[s][0].columns) == list(adata_spa[s].obs_names), "spot order differs: " + s
    assert set(deconv_ms[s][0].index) == set(celltypes)

# ================================================================ (a) pies
if "pies" in PARTS:
    rc_simple()
    adata_sc = sc.read_h5ad(D + "data/scRNA_norm.h5ad", backed="r")
    celltype_colors = list(adata_sc.uns[KEY + '_colors'])
    celltype_classes = list(adata_sc.obs[KEY].cat.categories)

    def viz_slice_spots_one(adata, celltype_classes, celltype_colors, legend=True):        # cell 8
        assert set(adata.obs.columns) == set(celltype_classes)
        adata.obs = adata.obs[celltype_classes]
        assert list(adata.obs.columns) == celltype_classes
        fig, ax = plt.subplots(1, 1, figsize=(20, 16))
        for i in range(adata.obs.shape[0]):
            pie_size = 0.008
            cell_name = adata.obs.index[i]
            wedges, _ = ax.pie(adata.obs.loc[cell_name, ].values,
                               center=(adata.obsm['spatial'][i, 0], adata.obsm['spatial'][i, 1]),
                               radius=pie_size, colors=celltype_colors, wedgeprops={"linewidth": 0, "edgecolor": "none"})
        mina = adata.obsm['spatial'].min(axis=0); maxa = adata.obsm['spatial'].max(axis=0)
        ax.set_xlim(mina[0], maxa[0]); ax.set_ylim(mina[1] - 0.06, maxa[1] + 0.06)
        ax.set_title("Tissue Slice Visualization", fontsize=24)
        ax.set_aspect('equal')
        if legend:
            fig.subplots_adjust(right=0.85)
            fig.legend(handles=wedges, labels=celltype_classes, title="CellTypes", loc="center left",
                       bbox_to_anchor=(0.9, 0.5), fontsize=10, title_fontsize=20)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        return fig

    for realidx in timepts:                                                                    # cell 12
        ad = adata_spa[realidx].copy()
        ad.obs = deconv_ms[realidx][0].T
        fig = viz_slice_spots_one(ad, celltype_classes, celltype_colors, legend=True)
        base = figdir + "viz_slices_deconv_output_dataset_11_algo_SpaDecoder_realslice_" + realidx + "_individuals" + SUF
        fig.savefig(base + ".pdf", dpi=1200, bbox_inches='tight'); fig.savefig(base + ".png", dpi=400, bbox_inches='tight')
        plt.close(fig); print("saved", base, flush=True)

# ================================================================ (b) proportion maps
if "props" in PARTS:
    rc_simple()
    for entry in timepts:                                                                      # cell 13
        adata_tmp = adata_spa[entry].copy()
        adata_tmp.obs = deconv_ms[entry][0].T
        vmin, vmax = adata_tmp.obs.min().min(), adata_tmp.obs.max().max()
        print(f"{entry}: vmin {vmin:.4f} vmax {vmax:.4f}", flush=True)
        for entry2 in ['Stroma', 'T_DN', 'T_DP', 'T_SP', 'cTEC', 'mTEC']:
            embed_save(lambda save: sc.pl.embedding(adata_tmp, basis='spatial', legend_loc=None, frameon=False, color=entry2,
                                                    vmin=vmin, vmax=vmax, size=20, cmap=MANAGUA_R, show=False, save=save),
                       '_slice_' + entry + '_celltype_' + entry2 + '_slice_prop')
            embed_save(lambda save: sc.pl.embedding(adata_tmp, basis='spatial', legend_loc=None, frameon=False, color=entry2,
                                                    vmin=vmin, vmax=vmax, size=20, cmap=MANAGUA_R, colorbar_loc=None, title='',
                                                    show=False, save=save),
                       '_slice_' + entry + '_celltype_' + entry2 + '_slice_prop_no_legend')

# ================================================================ (c) cTEC / mTEC regions
if "regions" in PARTS:
    rc_5dh()
    rows = []
    for celltype_curr in ['cTEC', 'mTEC']:                                                     # cell 22
        for entry in timepts:
            adata_tmp = adata_spa[entry].copy()
            adata_tmp.obs = deconv_ms[entry][0].T
            xy = adata_tmp.obsm['spatial']
            labels, regions, thr = segment_tumor_regions(xy[:, 0], xy[:, 1], adata_tmp.obs[celltype_curr],
                                                         threshold="otsu", k_graph=8, min_size=2, smooth_k=0)
            nreg = len(np.unique(labels[labels > 0]))
            rows.append(dict(section=entry, celltype=celltype_curr, otsu_threshold=thr, n_regions=nreg,
                             n_spots_in_regions=int((labels > 0).sum()), n_spots=len(labels)))
            for variant in ['with', 'no']:
                plt.figure(figsize=(6, 6))
                bg = labels == -1
                plt.scatter(xy[:, 0][bg], xy[:, 1][bg], s=10, c="#dddddd", alpha=0.5)
                for rid in np.unique(labels[labels > 0]):
                    sel = labels == rid
                    plt.scatter(xy[:, 0][sel], xy[:, 1][sel], s=12, label=f"Region {rid}")
                plt.gca().set_aspect('equal', 'box')
                if variant == 'with':
                    plt.title(celltype_curr + " regions (connected components above threshold)")
                else:
                    plt.axis('off')
                base = figdir + 'GT_timept_' + entry + '_celltype_' + celltype_curr + '_' + variant + '_title_legend' + SUF
                for ext in EXTS:
                    plt.savefig(base + '.' + ext, format=ext, dpi=1200 if ext == 'pdf' else 400, bbox_inches='tight')
                plt.close('all')
    tab = pd.DataFrame(rows); print(tab.to_string(), flush=True)
    tab.to_csv(figdir + "cTEC_mTEC_regions_summary" + SUF + ".csv", index=False)

# ================================================================ (f) location prediction
if "location" in PARTS:
    import torch
    rc_5dh()
    adata_scrna = sc.read(D + "data/scRNA_norm.h5ad")
    print("loading res1 (single-cell weights) ...", flush=True)
    cellwts = pickle.load(open(RESDIR + "res1_" + BASE + "_sc.pickle", "rb"))
    ctype_order = list(deconv_ms['16thpcw'][0].index)                                          # cell 12
    output_dict = {}
    for realslice in cellwts.keys():
        output_dict[realslice] = {}
        cw = torch.from_numpy(np.asarray(cellwts[realslice][0]))
        assert cw.shape[0] == adata_scrna.shape[0] and cw.shape[2] == adata_spa[realslice].shape[0], (realslice, cw.shape)
        dc = torch.from_numpy(np.array(deconv_ms[realslice][0].loc[ctype_order, ]))
        output_dict[realslice][0] = (cw * dc.unsqueeze(0)).sum(dim=1)
        cellwts[realslice] = None
    del cellwts
    cell_to_spot_val, cell_to_spot_idx = {}, {}                                                # cell 13
    for realslice in timepts:
        cell_to_spot_val[realslice] = output_dict[realslice][0].numpy().max(axis=1)
        cell_to_spot_idx[realslice] = output_dict[realslice][0].numpy().argmax(axis=1)
    cell_to_spot_max_wt_slice = np.stack([cell_to_spot_val[r] for r in timepts]).argmax(axis=0)
    spacoord_scrna = pd.DataFrame(index=adata_scrna.obs.index, columns=['x', 'y', 'z'])       # cell 14
    xs, ys, zs = [], [], []
    for entry in range(adata_scrna.shape[0]):
        slicename = timepts[cell_to_spot_max_wt_slice[entry]]
        sptnum = cell_to_spot_idx[slicename][entry]
        xs.append(adata_spa[slicename].obsm['spatial'][sptnum, 0]); ys.append(adata_spa[slicename].obsm['spatial'][sptnum, 1])
        zs.append(slicename)
    spacoord_scrna['x'], spacoord_scrna['y'], spacoord_scrna['z'] = xs, ys, zs
    for entry in spacoord_scrna.columns:
        adata_scrna.obs[entry] = spacoord_scrna[entry].copy()
    out = adata_scrna.obs[[KEY, 'x', 'y', 'z']].copy()
    out.to_csv(figdir + "predicted_location_scrna" + SUF + ".csv")
    print("cells per predicted section:", out['z'].value_counts().reindex(timepts).to_dict(), flush=True)
    print(pd.crosstab(out[KEY], out['z']).reindex(columns=timepts).to_string(), flush=True)
    anno = KEY
    for entry in timepts:                                                                      # cell 17
        tmp = adata_scrna[adata_scrna.obs['z'] == entry].copy()
        tmp.obsm['tmp_embed'] = np.array(tmp.obs[['x', 'y']]).astype(float)
        embed_save(lambda save: sc.pl.embedding(tmp, 'tmp_embed', color=anno, size=50, frameon=False,
                                                title='Predicted Spatiotemporal Location:' + entry, show=False, save=save),
                   '_' + entry + '_with_legend_title_scrna_on_spatial')
        embed_save(lambda save: sc.pl.embedding(tmp, 'tmp_embed', color=anno, size=50, frameon=False, title='',
                                                legend_loc=None, show=False, save=save),
                   '_' + entry + '_no_legend_title_scrna_on_spatial')

# ================================================================ (d, e) SCI
if "sci" in PARTS:
    ld = lambda n: pickle.load(open(SCI + n + ".pickle", "rb"))
    rc_simple()
    global_sci = pd.DataFrame(np.array(ld('global_sci')), index=celltypes, columns=celltypes)              # cell 4
    global_sci_sig_celltypes_both = pd.DataFrame(np.array(ld('global_sci_sig_celltypes_both')), index=celltypes, columns=celltypes)
    sig_mask = global_sci_sig_celltypes_both > 0                                                           # cell 6
    plot_data_sig = global_sci.where(sig_mask, np.nan)
    plot_data_nonsig = global_sci.where(~sig_mask, np.nan) * 0
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(plot_data_sig, cmap='bwr', center=0, cbar=True, mask=plot_data_sig.isna())
    sns.heatmap(plot_data_nonsig, cmap=sns.color_palette(["lightgray"]), cbar=False, mask=plot_data_nonsig.isna())
    ax.set_xlabel("Central Celltype", fontsize=32)
    ax.set_ylabel("Neihgboring Celltypes", fontsize=32)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=24)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=24)
    plt.tight_layout()
    for ext in EXTS:
        plt.savefig(figdir + 'heatmap_global_sci_interactions' + SUF + '.' + ext, format=ext,
                    dpi=1200 if ext == 'pdf' else 400, bbox_inches='tight')
    plt.close('all')
    global_sci.to_csv(SCI + "global_sci.csv"); global_sci_sig_celltypes_both.to_csv(SCI + "global_sci_sig_celltypes_both.csv")
    pd.DataFrame(np.array(ld('global_sci_pvals_both')), index=celltypes, columns=celltypes).to_csv(SCI + "global_sci_pvals_both.csv")

    # cells 14-19: local SCI on the aligned stack (alignment cached)
    adata_tmp_dict = {}
    for entry in timepts:
        adata_tmp_dict[entry] = adata_spa[entry].copy()
        adata_tmp_dict[entry].obs['batch'] = str(entry)
    adata_concat = anndata.concat(adata_tmp_dict)
    adata_concat.obs['batch'] = adata_concat.obs['batch'].astype('category')
    ALIGN = SCI + "alignment_affine_ref16thpcw.pickle"
    if os.path.exists(ALIGN):
        seq_warp = pickle.load(open(ALIGN, "rb"))
    else:
        from moscot.problems.space import AlignmentProblem
        ap = AlignmentProblem(adata=adata_concat)
        ap = ap.prepare(batch_key="batch", policy="sequential")
        ap = ap.solve()
        ap.align(reference='16thpcw', mode='affine', key_added="seq_warp")
        seq_warp = np.asarray(adata_concat.obsm['seq_warp'])
        pickle.dump(seq_warp, open(ALIGN, "wb"))
    adata_concat.obsm['seq_warp'] = seq_warp

    def add_to_adata(tensor, adata, celltypes, prefix):                                                     # cell 10
        arr = np.array(tensor)
        arr_2d = arr.reshape(arr.shape[0], -1)
        col_labels = [prefix + e + '_' + e2 for e in celltypes for e2 in celltypes]
        arr_2d = pd.DataFrame(arr_2d, columns=col_labels)
        new = pd.DataFrame({c: list(arr_2d[c].values) for c in col_labels}, index=adata.obs.index)
        adata.obs = pd.concat([adata.obs, new], axis=1)
        return adata

    for n, pre in [('local_sci', 'local_sci_'), ('local_sci_pvals', 'local_sci_pvals_'), ('local_sci_pvals_both', 'local_sci_pvals_both_'),
                   ('local_sci_sig_celltypes', 'local_sci_sig_celltypes_'), ('local_sci_sig_celltypes_both', 'local_sci_sig_celltypes_both_')]:
        adata_concat = add_to_adata(ld(n), adata_concat, celltypes, pre)
    nsig = {}
    for entry in celltypes:                                                                                # cell 19
        for entry2 in celltypes:
            sub = adata_concat[adata_concat.obs['local_sci_sig_celltypes_both_' + entry + '_' + entry2] == 1.0]
            nsig[(entry, entry2)] = sub.shape[0]

            def f(save, entry=entry, entry2=entry2, sub=sub):
                ax = sc.pl.embedding(adata_concat, 'seq_warp', show=False, size=50)
                if sub.shape[0] > 0:
                    sc.pl.embedding(sub, 'seq_warp', size=50, color='local_sci_' + entry + '_' + entry2, cmap='bwr', vcenter=0,
                                    ax=ax, save=save, show=False)
                else:                     # no significant spot: background only, same file name
                    ax.set_title('local_sci_' + entry + '_' + entry2)
                    plt.savefig(figdir + 'seq_warp' + save, dpi=400, bbox_inches='tight')
            embed_save(f, '_local_sci_' + entry + '_' + entry2)
    pd.Series(nsig).unstack().loc[celltypes, celltypes].to_csv(SCI + "local_sci_n_significant_spots.csv")
    print("local SCI plots done", flush=True)
print("done", flush=True)
