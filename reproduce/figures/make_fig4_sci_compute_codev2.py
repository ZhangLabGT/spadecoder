#!/usr/bin/env python
"""Figure 4 global and local 3D SCI (spatial cross-correlation) for dataset 12 Xenium (2 real sections, sim 0) with the
NEW SpaDecoder (code_v2: lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, variabletranscr,
moscot, K=20, single-cell fit).

Same computation as figures_4_spatially_variable_prop.py (SCI part only; the Moran's I part is not needed for the
figures and each test seeds its own torch generator, so skipping it does not change the SCI results):
  * 3D coordinates: (x, y, slice * 5); stack of the 2 sections; moscot AlignmentProblem(policy='sequential'),
    align(reference=<slice>, key_added='seq_warp') once per reference slice; Delaunay neighbours on seq_warp_3d
    (squidpy, generic); global connectivity assembled exactly as the original (rows = all spots, column block = the
    reference slice's spots)
  * sci_permutation(seed 0, nsim 1000, batch_sz 5, sig 0.05) and local_sci_permutation(seed 0, nsim 1000, batch_sz 1)
    from spadecoder/code/post_processing.py (unchanged; identical in code_v2)
Outputs in ../fig4a_main_realslices/sci_codev2/ (same file names as the original, nothing existing is overwritten):
  global_sci{,_pvals,_pvals_both,_sig_celltypes,_sig_celltypes_both}.pickle,
  local_sci{,_pvals,_pvals_both,_sig_celltypes,_sig_celltypes_both}.pickle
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
import sys, os, time
package_path = _REPO_PARENT
if package_path not in sys.path:
    sys.path.append(package_path)
from spadecoder.code import *            # noqa: F401,F403  (moscot, squidpy, anndata, torch, sci_permutation, ...)
from spadecoder.code.post_processing import sci_permutation, local_sci_permutation, device

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
figdir = FIGS_ROOT + "fig4a_main_realslices/"
OUT = figdir + "sci_codev2/"; os.makedirs(OUT, exist_ok=True)
print("torch device:", device, flush=True)

N, nneigh, nbdswaps, suffix = 50, 10, 2, '_norm1knolog'
celltypes = ['BCells', 'DCs', 'Endothelial', 'Macrophages', 'Mast', 'Myoepithelial',
             'Perivascular-Like', 'Stromal', 'TCells', 'Tumor']
seed, nsim, batch_sz, sig_thresh = 0, 1000, 5, 0.05

adata_spa_path = figdir + '/multi_slice_simulated_' + 'sptsz_' + str(N) + '_nneigh_' + str(nneigh) + '_nbdswaps_' + str(nbdswaps) + suffix + '.pickle'
with open(adata_spa_path, 'rb') as handle:
    adata_spa = pickle.load(handle)
RES = (DATA_ROOT + "dataset12_xenium/results/simulations/v2_numaugment_test/out/deconv_multislice_variabletranscr"
       "_sptsz_50_nneigh_10_nbdswaps_2_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False"
       "_augment_True_kernel3d_bw_slices_8_num_augment_20_nspatialneigh_10_realalign_moscot_sc.pickle")
with open(RES, 'rb') as handle:
    deconv_ms = pickle.load(handle)                       # keys '0', '1' (the original result had int keys 0, 1)

######## ADD 3D COORDINATES (as original) ########
spadict = {}
for slice in [0, 1]:
    curr_spa = adata_spa['linear_0'][0][slice].obsm['spatial']
    new_column = np.full((curr_spa.shape[0],), slice * 5)
    adata_spa['linear_0'][0][slice].obsm['spatial3d'] = np.column_stack((curr_spa, new_column))
    spadict[str(slice)] = adata_spa['linear_0'][0][slice].copy()
    tmp_df = deconv_ms[str(slice)][0].T.loc[spadict[str(slice)].obs.index, :]
    spadict[str(slice)].obs = tmp_df.copy()
    spadict[str(slice)].obs['batch'] = str(slice)

slice_start = {}
curr_slice_start = 0
for slice in range(2):
    slice_start[str(slice)] = curr_slice_start
    curr_slice_start = curr_slice_start + spadict[str(slice)].shape[0]
slice_start['2'] = curr_slice_start

slice_stacks = {}
slice_stacks['0'] = anndata.concat([spadict['0'], spadict['1']])
slice_stacks['0'].obs['batch'] = slice_stacks['0'].obs['batch'].astype('category')
slice_stacks['1'] = slice_stacks['0'].copy()
slice_indices = {'0': [0, slice_start['2']], '1': [0, slice_start['2']]}

######## ALIGN SLICES, COMPUTE NEIGHBOURS (as original) ########
global_neigh_conn = np.zeros((slice_start['2'], slice_start['2']))
for entry in slice_stacks:
    ap = AlignmentProblem(adata=slice_stacks[entry])
    ap = ap.prepare(batch_key="batch", policy="sequential")
    ap = ap.solve()
    ap.align(reference=str(entry), key_added="seq_warp")
    slice_stacks[entry].obsm['seq_warp_3d'] = np.column_stack((slice_stacks[entry].obsm['seq_warp'], slice_stacks[entry].obsm['spatial3d'][:, 2]))
    sq.gr.spatial_neighbors(slice_stacks[entry], coord_type="generic", spatial_key="seq_warp_3d", delaunay=True)
    spa_conn_curr = slice_stacks[entry].obsp['spatial_connectivities'].toarray()
    start_index = list(slice_stacks[entry].obs['batch'].values).index(entry)
    if str(int(entry) + 1) in list(slice_stacks[entry].obs['batch'].values):
        end_index = list(slice_stacks[entry].obs['batch'].values).index(str(int(entry) + 1))
    else:
        end_index = slice_stacks[entry].shape[0]
    global_neigh_conn[slice_indices[entry][0]:slice_indices[entry][1], slice_start[entry]:slice_start[str(int(entry) + 1)]] = spa_conn_curr[:, start_index:end_index]

for entry in slice_stacks:
    slice_stacks[entry] = slice_stacks[entry][slice_stacks[entry].obs['batch'] == entry]
concatenated_adata = anndata.concat(slice_stacks)
concatenated_adata.obsp['spatial_connectivities'] = global_neigh_conn
print("stack:", concatenated_adata.shape, "edges:", int(global_neigh_conn.sum()), flush=True)

######## GLOBAL SCI ########
t0 = time.time()
sci, sci_pvals, sci_pvals_both, sci_sig_celltypes, sci_sig_celltypes_both = sci_permutation(
    concatenated_adata, celltypes, seed=seed, nsim=nsim, batch_sz=batch_sz, sig_thresh=sig_thresh)
print(f"global SCI done in {time.time() - t0:.0f}s", flush=True)
for name, obj in [('global_sci', sci), ('global_sci_pvals', sci_pvals), ('global_sci_pvals_both', sci_pvals_both),
                  ('global_sci_sig_celltypes', sci_sig_celltypes), ('global_sci_sig_celltypes_both', sci_sig_celltypes_both)]:
    with open(OUT + name + '.pickle', 'wb') as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)

######## LOCAL SCI ########
batch_sz = 1
t0 = time.time()
local_sci, local_sci_sig_celltypes, local_sci_sig_celltypes_both, local_sci_pvals, local_sci_pvals_both = local_sci_permutation(
    concatenated_adata, celltypes, seed=seed, nsim=nsim, batch_sz=batch_sz, sig_thresh=sig_thresh)
print(f"local SCI done in {time.time() - t0:.0f}s", flush=True)
for name, obj in [('local_sci', local_sci), ('local_sci_pvals', local_sci_pvals), ('local_sci_pvals_both', local_sci_pvals_both),
                  ('local_sci_sig_celltypes', local_sci_sig_celltypes), ('local_sci_sig_celltypes_both', local_sci_sig_celltypes_both)]:
    with open(OUT + name + '.pickle', 'wb') as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
print("done", OUT, flush=True)
