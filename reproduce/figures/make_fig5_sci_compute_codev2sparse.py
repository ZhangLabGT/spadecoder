#!/usr/bin/env python
"""Figure 5 global and local 3D SCI (spatial cross-correlation) for the thymus Visium data
(dataset11_thymus_curated_TECsubsets, sections 16-19 pcw) with the NEW SpaDecoder run with code_v2_sparse
(lambda 0, 500 iterations, single-cell start = log(cluster props); multislice, variabletranscr, moscot, K=20,
gpu_batch 128, single-cell fit; results/simulations/slice_warps_v2_sparse/).

Same computation as figures_5_spatially_variable_prop.py (SCI part only; the Moran's I part is not used by the figures
and each test seeds its own torch generator, so skipping it does not change the SCI results; the per-stack
sq.pl.spatial_scatter alignment plots are skipped because they would overwrite ../fig5_main/_samples_*_align.pdf):
  * 3D coordinates: (x, y, slice index * 5); per section a stack of itself and its neighbouring sections;
    moscot AlignmentProblem(policy='sequential'), align(reference=<section>, key_added='seq_warp');
    Delaunay neighbours on seq_warp_3d (squidpy, generic); global connectivity assembled exactly as the original
  * sci_permutation(seed 0, nsim 1000, batch_sz 5, sig 0.05) and local_sci_permutation(seed 0, nsim 1000, batch_sz 1)
    from spadecoder/code/post_processing.py (unchanged)
Outputs in ../fig5_main/sci_codev2sparse/ (same file names as the original, nothing existing is overwritten):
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
figdir = FIGS_ROOT + "fig5_main/"
OUT = figdir + "sci_codev2sparse/"; os.makedirs(OUT, exist_ok=True)
print("torch device:", device, flush=True)

dataset_full = 'dataset11_thymus_curated_TECsubsets'
celltypes = ['B', 'Myeloid', 'RBC', 'Schwann', 'Stroma', 'T_DN', 'T_DP', 'T_SP',
             'cTEC', 'mTEC', 'mTEC-mimetic', 'mcTEC']
seed, nsim, batch_sz, sig_thresh = 0, 1000, 5, 0.05

adata_spa_path = DATA_ROOT + '' + dataset_full + '/data/spatial_norm.pickle'
with open(adata_spa_path, 'rb') as handle:
    adata_spa = pickle.load(handle)
RES = (DATA_ROOT + '' + dataset_full + '/results/simulations/slice_warps_v2_sparse/deconv_multislice_variabletranscr'
       '_partesting_parlambda_0.0_parbw_0.01_nbdtype_variabletranscr_gtalign_False_augment_True_kernel3d_bw_slices_8'
       '_num_augment_20_anno_cell_type_level_0_episubmoscot_sc.pickle')
with open(RES, 'rb') as handle:
    deconv_ms = pickle.load(handle)
all_algos = {'SpaDecoder': deconv_ms}

######## ADD 3D COORDINATES (as original) ########
spadict = {}
slice_start = {}
cnt = 0
curr_slice_start = 0
for slice in all_algos['SpaDecoder'].keys():
    curr_spa = adata_spa[slice].obsm['spatial']
    new_column = np.full((curr_spa.shape[0],), cnt * 5)
    adata_spa[slice].obsm['spatial3d'] = np.column_stack((curr_spa, new_column))
    spadict[slice] = adata_spa[slice].copy()
    tmp_df = all_algos['SpaDecoder'][slice][0].T.loc[spadict[slice].obs.index, :]
    spadict[slice].obs = tmp_df.copy()
    spadict[slice].obs['batch'] = slice
    slice_start[str(slice)] = curr_slice_start
    curr_slice_start = curr_slice_start + spadict[str(slice)].shape[0]
    cnt = cnt + 1
final_end_index = curr_slice_start

slice_stacks, slices_in_stack, slice_indices = {}, {}, {}
slice_names = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
assert list(all_algos['SpaDecoder'].keys()) == slice_names, list(all_algos['SpaDecoder'].keys())
for slice in slice_names:
    if slice == '16thpcw':
        slices_in_stack[slice] = ['16thpcw', '17thpcw']
    elif slice == '19thpcw':
        slices_in_stack[slice] = ['18thpcw', '19thpcw']
    else:
        slice_idx = slice_names.index(slice)
        slices_in_stack[slice] = [slice_names[slice_idx - 1], slice, slice_names[slice_idx + 1]]
    start_idx = slice_start[str(slices_in_stack[str(slice)][0])]
    tmp_end_idx = slice_names.index(slices_in_stack[str(slice)][-1]) + 1
    end_idx = slice_start[slice_names[tmp_end_idx]] if tmp_end_idx < len(slice_names) else final_end_index
    slice_indices[str(slice)] = [start_idx, end_idx]
    tmp_adata = anndata.concat([spadict[str(e)].copy() for e in slices_in_stack[str(slice)]])
    tmp_adata.obs['batch'] = tmp_adata.obs['batch'].astype('category')
    slice_stacks[str(slice)] = tmp_adata.copy()
print(final_end_index, flush=True)

######## ALIGN SLICES, COMPUTE NEIGHBOURS (as original) ########
global_neigh_conn = np.zeros((final_end_index, final_end_index))
for entry in slice_stacks:
    ap = AlignmentProblem(adata=slice_stacks[entry])
    ap = ap.prepare(batch_key="batch", policy="sequential")
    ap = ap.solve()
    ap.align(reference=str(entry), key_added="seq_warp")
    slice_stacks[entry].obsm['seq_warp_3d'] = np.column_stack((slice_stacks[entry].obsm['seq_warp'], slice_stacks[entry].obsm['spatial3d'][:, 2]))
    sq.gr.spatial_neighbors(slice_stacks[entry], coord_type="generic", spatial_key="seq_warp_3d", delaunay=True)
    spa_conn_curr = slice_stacks[entry].obsp['spatial_connectivities'].toarray()
    start_index = list(slice_stacks[entry].obs['batch'].values).index(entry)
    if (slice_names.index(entry) + 1) < len(slice_names):
        end_index = list(slice_stacks[entry].obs['batch'].values).index(slice_names[slice_names.index(entry) + 1])
    else:
        end_index = slice_stacks[entry].shape[0]
    global_neigh_conn[slice_indices[entry][0]:slice_indices[entry][1], slice_start[entry]:(slice_start[entry] + spadict[entry].shape[0])] = spa_conn_curr[:, start_index:end_index]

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
