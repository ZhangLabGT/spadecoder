# spadecoder/code_v2 — new method settings (+ the code_fast speed-ups)

`code_v2` = `code_fast` (speed-ups that leave results unchanged, see `code_fast/CHANGES.md`) **plus three method changes
that do change results**. `spadecoder/code` (original) and `spadecoder/code_fast` are unchanged.
Runner: `dataset1_merfish_moffitt2018/code/run_dataset_spadecoder_nogtalign_V2.py` (outputs to `slice_warps_v2/`).

## Method changes (decided 2026-12-03)

| Setting | code / code_fast | code_v2 default | Switch (original value) |
|---|---|---|---|
| λ, L2 penalty on the logits V | 0.1 (runner) | **0** | runner `--lambda_ 0.1` |
| Stopping | stop when \|Δcost\| < 1e-4 (often far before 500) | **no early stopping: always `max_iter_adam` = 500 iterations** | `early_stop=True` / runner `--early_stop 1` |
| Single-cell starting point | cluster proportions used directly as logits (≈ uniform after softmax) | **log(cluster proportions)**, clamped at 1e-6, so the single-cell fit starts at the cluster result | `sc_log_init=False` / runner `--sc_log_init 0` |

Not changed: the cluster-fit starting point (reference cell-type proportions `ct_props` as logits), learning rate
0.01, the cost function, the neighbourhood kernel, alignment, imputation and 3D weights.
NNLS and log-reference cluster starts were tested and **not** adopted.

`batch_sz` (=2) remains the stopping group when `early_stop=True`; with early stopping off every spot runs the full
500 iterations, so `gpu_batch` (runner default 128) only changes speed.

## Evidence (scCube held-out 10-slice z-stacks; sccube_pipeline/spadecoder_settings_tests/)

Tabula Muris single-slice, RMSE cluster / single-cell: original ≈ 0.12 / 0.15; λ=0 + log start, early stop
0.070 / 0.043; λ=0 + log start, 500 iterations **0.047 / 0.027**.
Multi-slice, old → new: Haviv cluster 0.091 → 0.036, single-cell 0.110 → 0.030; Moffitt cluster 0.128 → 0.049,
single-cell 0.140 → 0.022.

## Checks of this code

- With `early_stop=True` (and λ=0.1, `sc_log_init=False` in the runner) `code_v2` gives results identical to
  `code_fast` (CPU unit test, cluster and sc).
- With early stopping off, `gpu_batch=36` vs `gpu_batch=2`: max proportion difference 3e-8 (float rounding).
- Not yet run end-to-end on real data with code_v2.

## 2026-12-18: skip negligible real adjacent slices (sparse_ops)

- New `real_adjacent_3d_weight(num_augment, kernel3d_bw_slices, n_slices, curr_pos)` / `keep_real_adjacent(...)`:
  normalised 3D weight of a real adjacent slice in the runner stack [prev real, K imputed, target, K imputed, next real].
- `get_variabletranscr_bw_sparse(..., num_augment=None, kernel3d_bw_slices=8, adj_min_3dwt=1e-4)`: when `num_augment`
  is given, the between-slice LSTA kernel and its permutation test are skipped for a target whose real adjacent
  slices have 3D weight < 1e-4 (bw3d 8: skipped from K>=7 for middle slices, K>=8 for edge slices; bw3d 16: K>=14 / 15).
  Default `num_augment=None` keeps the old behaviour (all adjacent kernels computed).
- `spadecoder_v2_sims/run_realslices_sparse.py` uses it (`--adj_min_3dwt`, default 1e-4, 0 = keep all) and drops
  those slices from the stack. At K=20 their weight is ~2e-25.
- 2026-12-18 (later): made the default. Identity check at K=20, bw3d 8: d3 and d4 single-cell / cluster predictions are
  bit-identical to the "no adjacent slices" arm and match pre-change code_v2_sparse (and d4 `v2_sparse_default`) to
  float rounding (metrics |diff| <= 3e-7, mean RMSE identical to 6 decimals). The stack rule
  `if pay != t and wj < ADJ_MIN_3DWT: continue` was added to every standard-stack runner (spadecoder_v2_sims/run_sim_sparse*.py,
  run_realslices_sparse*.py, run_thymus_thinning.py, run_heldout_genes.py, run_refrob.py, run_haviv_fixed_sim.py,
  spadecoder_timing/scripts/run_timed.py); run_realslices_sparse.py also skips the kernels. Not changed:
  run_realslices_sparse_noadjLSTA.py (ablation of both arms). Existing outputs are not recomputed.

## 2026-12-22: function defaults = paper values (reviewer Q6)

`spadecoder_slice_wrapper_ms`: `kernel3d_bw_slices` 100 -> 8, `gt_align` True -> False (moscot), `n_spatial_neigh` 15 -> 10,
`batch_sz` 500 -> 2 (`par_lambda` 0.0, `max_iter_adam` 500, `par_lr_adam` 0.01, `bandwidth` 0.01, `min_wt` 1e-4,
`early_stop` False, `sc_log_init` True were already the paper values). Multi-slice call without `kernel_wt_list` now raises
(the fallback is a fixed Gaussian kernel, not the paper's LSTA kernel); single-slice call without it warns.
`processing_for_model.impute_slices`: `num_mid` (K) 4 -> 20. `sparse_ops.get_variabletranscr_bw_sparse` defaults were
already the paper values (`num_augment=None` keeps all adjacent kernels; pass K to skip negligible ones).
All existing runners pass these arguments explicitly (audited), so no existing result changes; `batch_sz` only sets the
early-stopping group / default GPU batch (speed only when `early_stop=False`).

## 2026-12-22: `run_spadecoder()` (pipeline.py) and README parameter table (reviewer Q6)

`pipeline.run_spadecoder(slice_list, adata_scrna, cell_type_key, ...)` runs the full default pipeline in one call
(shared genes -> moscot alignment of neighbouring sections -> LSTA kernels -> K=20 imputation -> 3D-weighted stack with
the 1e-4 neighbouring-section cut-off -> cluster fit -> single-cell fit); `align_sections()` runs the alignment in this
process or in another environment (`align_python`). Input precision is kept (float32 vs float64 changes the LSTA
permutation test). Check: on d3 (12 sections, K=20) with the cached alignment and imputed slices, cluster and
single-cell proportions are bit-identical to spadecoder_v2_sims/run_realslices_sparse.py (v2_sparse_adjskip_test).
README: code_v2_sparse section, quick start and a table of every default (= value used in the paper).
