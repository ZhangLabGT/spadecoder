# scCube-based replacement for the make_spot() step of simulations_tissue.py.
# The replicate-slice noise mechanism (cell_swap_for_allsims_tissue_final) is
# reused unmodified from simulations_tissue.py - scCube only replaces how the
# "replicate 0" / baseline spot layer is generated.

from .simulations_tissue import cell_swap_for_allsims_tissue_final
from .importing_modules import *

from scCube.sccube import scCube


def make_spot_sccube(generate_sc_data, generate_sc_meta_slice, n_cell=10,
                      platform='Visium', gene_type='whole',
                      spatial_key='spatial', spot_key='spot_number',
                      spa_celltype_key='Cell_type'):
    """
    scCube-based drop-in replacement for make_spot(): bins one 2-D z-layer's
    already-generated single cells into Visium-platform pseudo-spots and returns
    (adata_sc, adata_spot) with the same field contract make_spot() produced -
    adata_sc.obs[spot_key]/[spa_celltype_key], adata_spot.X / .obs / .obsm[spatial_key] -
    so cell_swap_for_allsims_tissue_final can consume it unmodified.

    generate_sc_meta_slice must have columns: 'Cell' (matching generate_sc_data's
    columns), spa_celltype_key, and 'point_x'/'point_y' (from generate_pattern_random).
    """

    model = scCube()

    layer_cells = list(generate_sc_meta_slice['Cell'])
    layer_data = generate_sc_data[layer_cells]

    st_data, st_meta, st_index = model.generate_spot_data_random(
        generate_sc_data=layer_data,
        generate_sc_meta=generate_sc_meta_slice,
        platform=platform,
        gene_type=gene_type,
        n_cell=n_cell)

    st_index = st_index.set_index('Cell', drop=False)
    st_index['spot'] = st_index['spot'].astype(str)

    # cell-level AnnData: one row per cell, with its assigned spot + cell type
    adata_sc = anndata.AnnData(X=np.array(layer_data.T.loc[st_index.index]))
    adata_sc.obs.index = st_index.index.astype(str)
    adata_sc.var.index = layer_data.index.astype(str)
    adata_sc.obs[spot_key] = st_index['spot'].values
    adata_sc.obs[spa_celltype_key] = pd.Categorical(st_index[spa_celltype_key].values)
    adata_sc.obsm[spatial_key] = np.array(st_index[['point_x', 'point_y']])

    spot_ids = list(pd.unique(st_index['spot']))

    # raw weighted cell-type counts per spot - same convention
    # cell_swap_for_allsims_tissue_final uses for entry0=1.. (not normalized
    # proportions), so ground truth is on consistent units across all replicates.
    one_hot = pd.get_dummies(st_index[spa_celltype_key], dtype=float)
    one_hot.index = st_index.index
    spot_membership = pd.get_dummies(st_index['spot'], dtype=float)[spot_ids]
    spot_ct = one_hot.T @ spot_membership  # celltype x spot

    spot_coords = st_index.groupby('spot')[['spot_x', 'spot_y']].first().loc[spot_ids]

    adata_spot = anndata.AnnData(X=np.array(st_data[spot_ids].T))
    adata_spot.obs = spot_ct.T
    adata_spot.obs.index = adata_spot.obs.index.astype(str)
    adata_spot.var.index = st_data.index.astype(str)
    adata_spot.obsm[spatial_key] = np.array(spot_coords)

    return adata_sc, adata_spot


def sim_multiple_slices_allsims_tissue_forbatch_nowarp_sccube(
        generate_sc_data, generate_sc_meta_3d,
        spa_celltype_key='Cell_type', n_cell=10,
        save_sim_slices='warped_spots_simulated.pickle', wts=None,
        num_tissueslices=10, spot_base_key='spot_number',
        spatial_base_key='spatial', nswaps_nbd=5, n_neigh=10,
        platform='Visium', gene_type='whole', slice_col='slice'):
    """
    scCube-based counterpart to sim_multiple_slices_allsims_tissue_forbatch_nowarp:
    'slice_idx' is a 2-D z-layer (generate_sc_meta_3d[slice_col]) from a single
    synthetic 3-D tissue volume rather than a real tissue slice. entry0=0 is built
    via make_spot_sccube(); entry0=1..num_tissueslices are built via the unmodified
    cell_swap_for_allsims_tissue_final(), exactly as in the original pipeline.
    """

    adata_orig = {}
    adata_spot_swap = {}

    seed_par = 23
    types_of_sims_curr = 'linear_0'

    adata_orig[types_of_sims_curr] = {}
    adata_spot_swap[types_of_sims_curr] = {}
    for entry0 in range(num_tissueslices + 1):
        adata_spot_swap[types_of_sims_curr][entry0] = {}
        adata_orig[types_of_sims_curr][entry0] = {}

    slice_ids = sorted(generate_sc_meta_3d[slice_col].unique())

    ######## MAKE SPOTS (via scCube Visium binning) #########
    for slice_idx in slice_ids:
        generate_sc_meta_slice = generate_sc_meta_3d[generate_sc_meta_3d[slice_col] == slice_idx].copy()
        (adata_orig[types_of_sims_curr][0][slice_idx],
         adata_spot_swap[types_of_sims_curr][0][slice_idx]) = make_spot_sccube(
            generate_sc_data, generate_sc_meta_slice,
            n_cell=n_cell, platform=platform, gene_type=gene_type,
            spatial_key=spatial_base_key, spot_key=spot_base_key,
            spa_celltype_key=spa_celltype_key)

    ######### SWAP TO GENERATE MULTIPLE REPLICATE SLICES ##############
    pct_spots_changed = []
    pct_cells_swapped = []
    for slice_idx in slice_ids:
        for entry0 in range(num_tissueslices):
            seed_par += 1
            (adata_orig[types_of_sims_curr][entry0 + 1][slice_idx],
             adata_spot_swap[types_of_sims_curr][entry0 + 1][slice_idx],
             pct_cells_swapped_tmp, pct_spots_changed_tmp) = cell_swap_for_allsims_tissue_final(
                adata_orig[types_of_sims_curr][entry0][slice_idx],
                adata_spot_swap[types_of_sims_curr][entry0][slice_idx],
                nswaps_nbd=nswaps_nbd,
                spatial_key=spatial_base_key,
                n_neigh=n_neigh,
                spot_key=spot_base_key,
                spa_celltype_key=spa_celltype_key,
                swap_seed=seed_par,
                wts=wts)
            pct_cells_swapped.extend(pct_cells_swapped_tmp)
            pct_spots_changed.append(pct_spots_changed_tmp)

    with open(save_sim_slices, 'wb') as handle:
        pickle.dump(adata_spot_swap, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return pct_cells_swapped, pct_spots_changed
