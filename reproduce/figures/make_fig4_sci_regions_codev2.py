#!/usr/bin/env python
"""Figure 4 region / marker / 3D SCI figures for dataset 12 Xenium (2 real sections, sim 0) with the NEW SpaDecoder
(code_v2: lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, variabletranscr, moscot, K=20,
single-cell fit). Same computations and plot calls as the original notebooks; only the SpaDecoder input changes.

--part regions  (figures_4_expr_and_location.ipynb cells 0-1, 18, 30-32, 37-40, 84-87, 93-94, 97-98, 100, 104-107,
                 147-152; figures_4_misc.ipynb cells 0-34)
  * tumour region type per section (Tumor regions: deconv Tumor proportion, segment_tumor_regions(thr 0.2, k 8,
    min 2, smooth 4); each region spot = InvTumor if l2_InvTumor >= l2_DCIS else DCIS, l2 = scRNA cell-to-spot weights
    summed per level-2 type)                 -> spatial_slice_<s>_tumor_region_type{_with_legend,}_codev2
  * myoepithelial region type per section (Myoepithelial regions, Myo_KRT15+ if l2_Myoepi_KRT15+ >= l2_Myoepi_ACTA2+
    else Myo_ACTA2+)                         -> spatial_myoep_in_slice_<s>_{with,no}_legend_codev2
  * marker heatmap over the tumour x myoep region classes (scRNA Wilcoxon DE markers of DCIS / InvTumor /
    Myoepi_ACTA2+ / Myoepi_KRT15+, log2FC >= 1, p < 0.05; MEASURED Xenium expression of each spot; region classes from
    SpaDecoder; matrixplot standard_scale='var')
                                             -> matrixplot__final_subfig_in_4_codev2
--part sci      (figures_4_colocation_part2.ipynb cells 0-16; figures_4_expr_and_location.ipynb cells 130-135)
  needs ../fig4a_main_realslices/sci_codev2/*.pickle from make_fig4_sci_compute_codev2.py
  * global 3D SCI heatmap (significant two-sided pairs coloured, others grey) -> heatmap_global_sci_interactions_codev2
  * local 3D SCI of Tumor with every cell type on the aligned stack (significant spots)
                                             -> seq_warp_local_sci_Tumor_<celltype>_codev2
  * local 3D SCI Tumor-Myoepithelial in DCIS regions and in InvTumor regions
                                             -> seq_warp_coloc_deconv_prop_Tumor_region_classify_{DCIS,InvTumor}_region_label_
                                                local_sci_sig_celltypes_both_Tumor_Myoepithelial_region_filtered_codev2
Every plot is written as one png and one pdf in ../fig4a_main_realslices/ (nothing existing is overwritten).
The two stacks are aligned once (moscot sequential, affine, reference '1', as cells 104 / colocation cell 12, which use
the same input) and cached in sci_codev2/alignment_affine_ref1.pickle.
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
import os, sys, json, pickle, argparse, warnings
import numpy as np, pandas as pd, torch, anndata, scanpy as sc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")

ap_ = argparse.ArgumentParser(); ap_.add_argument("--part", choices=["regions", "sci", "all"], default="all")
A = ap_.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig4a_main_realslices/"
SCI = figdir + "sci_codev2/"; os.makedirs(SCI, exist_ok=True)
D = DATA_ROOT + "dataset12_xenium/"
O = D + "results/simulations/v2_numaugment_test/out/"
P = ("multislice_variabletranscr_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr"
     "_gtalign_False_augment_True_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_sc")
celltypes = ['BCells', 'DCs', 'Endothelial', 'Macrophages', 'Mast', 'Myoepithelial',
             'Perivascular-Like', 'Stromal', 'TCells', 'Tumor']
EXTS = ["pdf", "png"]


def rc_expr_and_location():          # figures_4_expr_and_location.ipynb cells 0-1 (Arial is not installed -> default font)
    matplotlib.rcdefaults()
    plt.rcParams['figure.figsize'] = (8, 8)
    sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams["figure.figsize"] = [8, 8]
    plt.rcParams["figure.autolayout"] = True
    sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
    plt.rcParams['pdf.fonttype'] = 42
    sc.settings.figdir = figdir


def rc_simple():                     # figures_4_colocation_part2.ipynb / figures_4_misc.ipynb cell 0
    matplotlib.rcdefaults()
    plt.rcParams['figure.figsize'] = (8, 8)
    sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150)
    plt.rcParams['pdf.fonttype'] = 42
    sc.settings.figdir = figdir


def segment_tumor_regions(x, y, values, threshold=0.1, k_graph=6, radius=None, min_size=1, smooth_k=0, T2=1.8):
    """verbatim from figures_4_expr_and_location.ipynb cell 32 (fixed-threshold branch)"""
    x = np.asarray(x).ravel(); y = np.asarray(y).ravel(); v = np.asarray(values).ravel()
    assert x.shape == y.shape == v.shape
    N = x.size
    pts = np.c_[x, y]
    nbrs = NearestNeighbors(n_neighbors=min(k_graph + 1, max(2, N)), algorithm="auto").fit(pts)
    dists, idxs = nbrs.kneighbors(pts)
    if smooth_k and smooth_k > 0:
        k_use = min(smooth_k + 1, idxs.shape[1])
        v = np.mean(v[idxs[:, :k_use]], axis=1)
    thr = float(threshold)
    active = v >= thr
    if radius is None:
        base = np.median(dists[:, 2]) if dists.shape[1] > 2 else np.median(dists[:, 1])
        radius = T2 * base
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
adata_spa = pickle.load(open(figdir + "multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2_norm1knolog.pickle", "rb"))
deconv_raw = pickle.load(open(O + "deconv_" + P + ".pickle", "rb"))
deconv_ms = {int(k): v for k, v in deconv_raw.items()}                      # original used int keys 0, 1
cellwts_raw = pickle.load(open(O + "res1_" + P + "_bulkctypes.pickle", "rb"))
cellwts = {int(k): v for k, v in cellwts_raw.items()}
for e in [0, 1]:
    assert list(map(str, deconv_ms[e][0].columns)) == list(map(str, adata_spa['linear_0'][0][e].obs.index))

# cell 18: cell-to-spot weights (cells x spots)
ctype_order = list(deconv_ms[0][0].index)
output_dict = {}
for realslice in cellwts.keys():
    output_dict[realslice] = {}
    cw = torch.from_numpy(cellwts[realslice][0])
    dc = torch.from_numpy(np.array(deconv_ms[realslice][0].loc[ctype_order, ]))
    output_dict[realslice][0] = (cw * dc.unsqueeze(0)).sum(dim=1)

# ---------------------------------------------------------------- alignment (cells 104 / colocation 12), cached
ALIGN = SCI + "alignment_affine_ref1.pickle"
if os.path.exists(ALIGN):
    seq_warp = pickle.load(open(ALIGN, "rb"))
else:
    from moscot.problems.space import AlignmentProblem
    adata_tmp_dict = {}
    for entry in [0, 1]:
        adata_tmp_dict[entry] = adata_spa['linear_0'][0][entry].copy()
        adata_tmp_dict[entry].obs['batch'] = str(entry)
    adata_concat_al = anndata.concat(adata_tmp_dict)
    adata_concat_al.obs['batch'] = adata_concat_al.obs['batch'].astype('category')
    ap = AlignmentProblem(adata=adata_concat_al)
    ap = ap.prepare(batch_key="batch", policy="sequential")
    ap = ap.solve()
    ap.align(reference=str(1), mode='affine', key_added="seq_warp")
    seq_warp = np.asarray(adata_concat_al.obsm['seq_warp'])
    pickle.dump(seq_warp, open(ALIGN, "wb"))
print("alignment ready", seq_warp.shape, flush=True)


def build_regions():
    """adata_dict (per section) and adata_concat (stacked, seq_warp) with all region columns, as the notebook"""
    adata_scrna = sc.read(D + "data/scrna_ref_norm1knolog.h5ad")
    # cells 37-38
    adata_scrna.obs['celltype'] = adata_scrna.obs['celltype'].astype('category')
    tmp_df = pd.get_dummies(adata_scrna.obs['celltype']).astype(int)
    for entry in tmp_df.columns:
        adata_scrna.obs['celltype_' + entry] = tmp_df[entry]
    col_to_extract = [c for c in adata_scrna.obs.columns if 'celltype_' in c]
    # cell 40
    adata_dict = {}
    for entry in [0, 1]:
        adata_dict[entry] = adata_spa['linear_0'][0][entry].copy()
        deconv_all = np.array(adata_scrna.obs[col_to_extract].astype(int)).T @ np.array(output_dict[entry][0])
        adata_dict[entry].obs = pd.DataFrame(deconv_all.T, columns=['_'.join(e2.split('_')[1:]) for e2 in col_to_extract],
                                             index=adata_dict[entry].obs.index)
    # cells 84, 86, 87
    ct_reanno = {'Invasive_Tumor': 'InvTumor', 'Macrophages_1': 'Macrophages', 'Macrophages_2': 'Macrophages',
                 'CD4+_T_Cells': 'CD4+_T_Cell', 'Stromal': 'Stromal', 'DCIS_2': 'DCIS', 'DCIS_1': 'DCIS',
                 'CD8+_T_Cells': 'CD8+_T_Cell', 'B_Cells': 'BCells', 'Prolif_Invasive_Tumor': 'InvTumor',
                 'Myoepi_ACTA2+': 'Myoepi_ACTA2+', 'Myoepi_KRT15+': 'Myoepi_KRT15+', 'Endothelial': 'Endothelial',
                 'Perivascular-Like': 'Perivascular-Like', 'IRF7+_DCs': 'DCs', 'LAMP3+_DCs': 'DCs', 'Mast_Cells': 'Mast'}
    adata_scrna.obs['Anno_l2'] = [ct_reanno[e] for e in adata_scrna.obs['celltype'].values]
    adata_scrna.obs = pd.get_dummies(adata_scrna.obs, columns=['Anno_l2'])
    col_to_extract = [c for c in adata_scrna.obs.columns if 'Anno_l2_' in c]
    for entry in [0, 1]:
        deconv_all = np.array(adata_scrna.obs[col_to_extract].astype(int)).T @ np.array(output_dict[entry][0])
        tmp = pd.DataFrame(deconv_all.T, columns=['_'.join(e2.split('_')[1:]) for e2 in col_to_extract])
        for c in tmp.columns:
            adata_dict[entry].obs[c] = list(tmp[c].values)
    # cell 93
    for entry in [0, 1]:
        dp = deconv_ms[entry][0].T.copy()
        for c in dp.columns:
            adata_dict[entry].obs['deconv_prop_' + c] = list(dp[c].values)
    # cell 94
    for ct in ['Tumor', 'Myoepithelial', 'TCells']:
        for entry in [0, 1]:
            ad = adata_dict[entry]
            labels, _, _ = segment_tumor_regions(ad.obsm['spatial'][:, 0], ad.obsm['spatial'][:, 1], ad.obs['deconv_prop_' + ct],
                                                 threshold=0.2, k_graph=8, min_size=2, smooth_k=4)
            adata_dict[entry].obs['deconv_prop_' + ct + '_region_label'] = labels
    # cell 97: tumour region type
    for entry in [0, 1]:
        o = adata_dict[entry].obs
        k = 'deconv_prop_Tumor_region_classify'
        o[k] = ['NA'] * o.shape[0]
        o.loc[o['deconv_prop_Tumor_region_label'] == -1, k] = '-1'
        o.loc[(o[k] != '-1') & (o['l2_InvTumor'] >= o['l2_DCIS']), k] = 'InvTumor'
        o.loc[(o[k] != '-1') & (o['l2_DCIS'] > o['l2_InvTumor']), k] = 'DCIS'
    # cell 147: myoep region type
    for entry in [0, 1]:
        o = adata_dict[entry].obs
        k = 'deconv_prop_Myoepithelial_region_classify'
        o[k] = ['NA'] * o.shape[0]
        o.loc[o['deconv_prop_Myoepithelial_region_label'] == -1, k] = '-1'
        o.loc[(o[k] != '-1') & (o['l2_Myoepi_KRT15+'] >= o['l2_Myoepi_ACTA2+']), k] = 'Myo_KRT15+'
        o.loc[(o[k] != '-1') & (o['l2_Myoepi_ACTA2+'] > o['l2_Myoepi_KRT15+']), k] = 'Myo_ACTA2+'
    for entry in [0, 1]:
        print(f"section {entry}: tumour", adata_dict[entry].obs['deconv_prop_Tumor_region_classify'].value_counts().to_dict(),
              "| myoep", adata_dict[entry].obs['deconv_prop_Myoepithelial_region_classify'].value_counts().to_dict(), flush=True)
    return adata_dict


def one_hot(adata_dict):
    """cells 100 and 152 (dummies; missing classes -> all-zero column)"""
    for entry in [0, 1]:
        o = adata_dict[entry].obs
        o['deconv_prop_Myoepithelial_region_classify_cat'] = o['deconv_prop_Myoepithelial_region_classify'].copy()
        o = pd.get_dummies(o, columns=['deconv_prop_Tumor_region_classify', 'deconv_prop_Myoepithelial_region_classify'])
        for c in ['deconv_prop_Tumor_region_classify_-1', 'deconv_prop_Tumor_region_classify_DCIS',
                  'deconv_prop_Tumor_region_classify_InvTumor', 'deconv_prop_Myoepithelial_region_classify_Myo_KRT15+',
                  'deconv_prop_Myoepithelial_region_classify_Myo_ACTA2+']:
            o[c] = o[c].astype(float) if c in o.columns else 0.0
        adata_dict[entry].obs = o
    # cells 105, 107: stacked obs, DCIS / InvTumor regions on the aligned coordinates
    adata_concat = anndata.concat({e: anndata.AnnData(obs=adata_dict[e].obs.copy()) for e in [0, 1]})
    adata_concat.obsm['seq_warp'] = seq_warp
    for c in ['deconv_prop_Tumor_region_classify_DCIS', 'deconv_prop_Tumor_region_classify_InvTumor']:
        labels, _, _ = segment_tumor_regions(seq_warp[:, 0], seq_warp[:, 1], adata_concat.obs[c],
                                             threshold=0.01, k_graph=8, min_size=2, smooth_k=0)
        adata_concat.obs[c + '_region_label'] = labels
    return adata_concat


def embed_save(plot_fn, name):
    """call plot_fn(save=...) once per extension (scanpy's own save: dpi_save 400, bbox tight)"""
    for ext in EXTS:
        plot_fn(save=name + "_codev2." + ext)
        plt.close('all')


# ================================================================ PART: regions
if A.part in ("regions", "all"):
    rc_expr_and_location()
    adata_dict = build_regions()
    # cell 98: tumour region type per section
    for entry in [0, 1]:
        ad = adata_dict[entry].copy()
        ad.obs['deconv_prop_Tumor_region_classify'] = ad.obs['deconv_prop_Tumor_region_classify'].astype('category')
        cats = list(ad.obs['deconv_prop_Tumor_region_classify'].cat.categories)
        assert cats == ['-1', 'DCIS', 'InvTumor'], cats
        ad.uns['deconv_prop_Tumor_region_classify_colors'] = ['lightgray', 'magenta', '#FFDB58']
        embed_save(lambda save: sc.pl.embedding(ad, basis='spatial', color='deconv_prop_Tumor_region_classify', frameon=False,
                                                title='Tumor Region Type', show=False, save=save),
                   '_slice_' + str(entry) + '_tumor_region_type_with_legend')
        embed_save(lambda save: sc.pl.embedding(ad, basis='spatial', color='deconv_prop_Tumor_region_classify', frameon=False,
                                                title='Tumor Region Type', legend_loc=None, show=False, save=save),
                   '_slice_' + str(entry) + '_tumor_region_type')
    # cells 148, 150: myoep region type per section
    rc_expr_and_location()
    plt.rcParams['figure.figsize'] = (8, 8); sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150); plt.rcParams['pdf.fonttype'] = 42
    for entry in [0, 1]:
        ad = adata_dict[entry].copy()
        ad.obs['deconv_prop_Myoepithelial_region_classify'] = ad.obs['deconv_prop_Myoepithelial_region_classify'].astype('category')
        cats = list(ad.obs['deconv_prop_Myoepithelial_region_classify'].cat.categories)
        assert cats == ['-1', 'Myo_ACTA2+', 'Myo_KRT15+'], cats
        ad.uns['deconv_prop_Myoepithelial_region_classify_colors'] = ['lightgray', '#ff7f0e', '#279e68']
        embed_save(lambda save: sc.pl.embedding(ad, 'spatial', color='deconv_prop_Myoepithelial_region_classify', title='Myoep_classify',
                                                frameon=False, show=False, save=save),
                   '_myoep_in_slice_' + str(entry) + '_with_legend')
        embed_save(lambda save: sc.pl.embedding(ad, 'spatial', color='deconv_prop_Myoepithelial_region_classify', title='Myoep_classify',
                                                frameon=False, legend_loc=None, show=False, save=save),
                   '_myoep_in_slice_' + str(entry) + '_no_legend')

    # ---- marker heatmap (figures_4_misc.ipynb cells 3-34)
    rc_simple()
    adata_scrna = sc.read(D + "data/scrna_ref_norm1knolog.h5ad")
    ct_reanno = {'Invasive_Tumor': 'InvTumor', 'Macrophages_1': 'Macrophages', 'Macrophages_2': 'Macrophages',
                 'CD4+_T_Cells': 'CD4+_T_Cell', 'Stromal': 'Stromal', 'DCIS_2': 'DCIS', 'DCIS_1': 'DCIS',
                 'CD8+_T_Cells': 'CD8+_T_Cell', 'B_Cells': 'BCells', 'Prolif_Invasive_Tumor': 'InvTumor',
                 'Myoepi_ACTA2+': 'Myoepi_ACTA2+', 'Myoepi_KRT15+': 'Myoepi_KRT15+', 'Endothelial': 'Endothelial',
                 'Perivascular-Like': 'Perivascular-Like', 'IRF7+_DCs': 'DCs', 'LAMP3+_DCs': 'DCs', 'Mast_Cells': 'Mast'}
    adata_scrna.obs['Anno_l2'] = [ct_reanno[e] for e in adata_scrna.obs['celltype'].values]
    adata_scrna_de = adata_scrna.copy(); sc.pp.log1p(adata_scrna_de)
    sc.tl.rank_genes_groups(adata_scrna_de, groupby='Anno_l2', groups=['DCIS', 'InvTumor', 'Myoepi_ACTA2+', 'Myoepi_KRT15+'], method="wilcoxon")
    sc.tl.filter_rank_genes_groups(adata_scrna_de, key_added='rank_genes_groups_filtered', min_fold_change=1.0)
    all_genes = sc.get.rank_genes_groups_df(adata_scrna_de, group=None, key='rank_genes_groups_filtered', pval_cutoff=0.05, log2fc_min=1.0)
    all_genes = all_genes[~all_genes['names'].isna()]
    to_plot = list(set(all_genes['names']))
    Xg = adata_scrna_de[:, to_plot].X
    obs = pd.DataFrame(Xg.toarray() if hasattr(Xg, 'toarray') else np.asarray(Xg), columns=to_plot, index=adata_scrna_de.obs['Anno_l2'])
    average_obs = obs.groupby(level=0).mean()
    # the original group order came from list(set(...)) (hash order); use the published order
    orig = json.load(open(HERE + "fig4_marker_groups_published.json"))
    to_plot_dict = {g: [] for g in orig.keys()}
    assert set(all_genes['group']) == set(orig.keys())
    for g in to_plot:
        groups = list(all_genes[all_genes['names'] == g]['group'].values)
        if len(groups) == 1:
            to_plot_dict[groups[0]].append(g)
        else:
            to_plot_dict[average_obs.loc[groups, g].idxmax()].append(g)
    for k in to_plot_dict:
        to_plot_dict[k] = list(average_obs.loc[k, to_plot_dict[k]].sort_values(ascending=False).index)
    same = all(to_plot_dict[k] == orig[k] for k in orig)
    print("marker genes identical to the published heatmap:", same, {k: len(v) for k, v in to_plot_dict.items()}, flush=True)
    # MEASURED spatial expression of the marker genes (the sections' own Xenium counts, as stored in the spot pickle)
    genes = sorted({g for v in to_plot_dict.values() for g in v})
    meas = {e: adata_spa['linear_0'][0][e][:, genes].X for e in [0, 1]}
    meas = {e: (m.toarray() if hasattr(m, 'toarray') else np.asarray(m)) for e, m in meas.items()}
    adata_dict_oh = build_regions()
    adata_concat = one_hot(adata_dict_oh)
    adata_concat2 = anndata.AnnData(X=np.vstack([meas[0], meas[1]]), obs=adata_concat.obs.copy())
    adata_concat2.var_names = genes
    o = adata_concat2.obs
    tmp_tumor = list(o[['deconv_prop_Tumor_region_classify_-1', 'deconv_prop_Tumor_region_classify_DCIS',
                        'deconv_prop_Tumor_region_classify_InvTumor']].astype(int).idxmax(axis=1).values)
    o['Tumor_Class_DE'] = [e.split('_')[-1] for e in tmp_tumor]
    o['Myoep_Class_DE'] = 0.5
    tmp_myo = list(o[['deconv_prop_Myoepithelial_region_classify_Myo_KRT15+', 'deconv_prop_Myoepithelial_region_classify_Myo_ACTA2+',
                      'Myoep_Class_DE']].idxmax(axis=1).values)
    o['Myoep_Class_DE'] = [e.split('_')[-1] for e in tmp_myo]
    o['Tumor_myoep_for_DE'] = o['Tumor_Class_DE'].astype(str) + '_' + o['Myoep_Class_DE'].astype(str)
    print("region classes:", o['Tumor_myoep_for_DE'].value_counts().to_dict(), flush=True)
    adata_concat2 = adata_concat2[adata_concat2.obs['Tumor_myoep_for_DE'] != '-1_DE'].copy()
    adata_concat2.obs['Tumor_myoep_for_DE'] = adata_concat2.obs['Tumor_myoep_for_DE'].astype('category')
    categories_order = ['DCIS_DE', 'DCIS_KRT15+', 'DCIS_ACTA2+', '-1_ACTA2+', 'InvTumor_ACTA2+',
                        'InvTumor_DE', 'InvTumor_KRT15+', '-1_KRT15+']
    present = list(adata_concat2.obs['Tumor_myoep_for_DE'].cat.categories)
    missing = [c for c in categories_order if c not in present]
    if missing:
        print("region classes with no spots (dropped from the heatmap):", missing, flush=True)
    order = [c for c in categories_order if c in present]
    for ext in EXTS:
        sc.pl.matrixplot(adata_concat2, to_plot_dict, categories_order=order, var_group_rotation=0, show=False,
                         save='_final_subfig_in_4_codev2.' + ext, groupby="Tumor_myoep_for_DE", standard_scale='var')
        plt.close('all')
    pickle.dump(adata_concat.obs, open(SCI + "region_obs_concat.pickle", "wb"))
    print("regions part done", flush=True)

# ================================================================ PART: sci
if A.part in ("sci", "all"):
    ld = lambda n: pickle.load(open(SCI + n + ".pickle", "rb"))
    # colocation_part2 cells 3-6: global SCI heatmap
    rc_simple()
    global_sci = pd.DataFrame(np.array(ld('global_sci')), index=celltypes, columns=celltypes)
    global_sci_sig_celltypes_both = pd.DataFrame(np.array(ld('global_sci_sig_celltypes_both')), index=celltypes, columns=celltypes)
    sig_mask = global_sci_sig_celltypes_both > 0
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
        plt.savefig(figdir + 'heatmap_global_sci_interactions_codev2.' + ext, format=ext, dpi=1200 if ext == 'pdf' else 400,
                    bbox_inches='tight', transparent=False)
    plt.close('all')
    global_sci.to_csv(SCI + "global_sci.csv"); global_sci_sig_celltypes_both.to_csv(SCI + "global_sci_sig_celltypes_both.csv")
    pd.DataFrame(np.array(ld('global_sci_pvals_both')), index=celltypes, columns=celltypes).to_csv(SCI + "global_sci_pvals_both.csv")

    # colocation_part2 cells 9-16: local SCI on the aligned stack
    adata_tmp_dict = {}
    for entry in [0, 1]:
        adata_tmp_dict[entry] = adata_spa['linear_0'][0][entry].copy()
        adata_tmp_dict[entry].obs['batch'] = str(entry)
    adata_concat = anndata.concat(adata_tmp_dict)
    adata_concat.obs['batch'] = adata_concat.obs['batch'].astype('category')
    adata_concat.obsm['seq_warp'] = seq_warp

    def add_to_adata(tensor, adata, celltypes, prefix):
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

    for entry in celltypes:
        def f(save, entry=entry):
            ax = sc.pl.embedding(adata_concat, 'seq_warp', show=False, size=50)
            sc.pl.embedding(adata_concat[adata_concat.obs['local_sci_sig_celltypes_both_' + 'Tumor' + '_' + entry] == 1.0], 'seq_warp',
                            size=50, color='local_sci_' + 'Tumor' + '_' + entry, cmap='bwr', vcenter=0,
                            ax=ax, save=save, frameon=False, show=False)
        embed_save(f, '_local_sci_Tumor_' + entry)

    # expr_and_location cells 130-135: Tumor-Myoepithelial local SCI inside DCIS / InvTumor regions
    region_obs = pickle.load(open(SCI + "region_obs_concat.pickle", "rb"))
    coloc = adata_concat
    for c in region_obs.columns:
        if c not in coloc.obs.columns:
            coloc.obs[c] = list(region_obs[c].values)
    rc_expr_and_location()
    plt.rcParams['figure.figsize'] = (8, 8); sc.set_figure_params(scanpy=True, dpi_save=400, dpi=150); plt.rcParams['pdf.fonttype'] = 42
    to_plot = 'local_sci_Tumor_Myoepithelial'
    sig_field = 'local_sci_sig_celltypes_both_Tumor_Myoepithelial'
    for region_label, title, extra in [('deconv_prop_Tumor_region_classify_DCIS_region_label', 'DCIS Tumor Myoep', dict(legend_loc=None)),
                                       ('deconv_prop_Tumor_region_classify_InvTumor_region_label', 'InvTumor Tumor Myoep', {})]:
        plt.rcParams['figure.figsize'] = (9, 8)
        sel = (coloc.obs[region_label] != -1) & (coloc.obs[sig_field] == 1.0)
        print(f"{title}: {int(sel.sum())} region spots with significant Tumor-Myoep local SCI "
              f"(of {int((coloc.obs[region_label] != -1).sum())} region spots)", flush=True)

        def f(save, region_label=region_label, title=title, extra=extra, sel=sel):
            ax = sc.pl.embedding(coloc, 'seq_warp', show=False, size=200)
            sc.pl.embedding(coloc[sel], 'seq_warp', size=200, color=to_plot, cmap='bwr', vcenter=0, title=title, frameon=False,
                            ax=ax, save=save, show=False, **extra)
        embed_save(f, '_coloc_' + region_label + '_' + sig_field + '_region_filtered')
    print("sci part done", flush=True)
