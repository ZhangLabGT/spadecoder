# Reproducing the SpaDecoder results of the revised manuscript

This folder has the scripts behind the SpaDecoder results of the revised manuscript and the reviewer replies:

* `run/`: SpaDecoder fits.
* `analysis/`: evaluations and summaries.
* `figures/`: one script per figure or panel group.

Every script uses the SpaDecoder package in `../code/` (the revised implementation, formerly `code_v2_sparse`).

Scope:

* **SpaDecoder only.** Baseline methods (Tangram, cell2location, CARD, RCTD, TACCO, ...) are not re-run here. Their outputs are read from result files. The figure scripts expect those files at the paths listed below.
* **One implementation.** Some published panels were first fitted with the dense `code_v2` package (column *origin* below). `code/` gives the same fits with sparse kernels and alignment of neighbouring sections only. Spot-level predictions agree to ~1e-4, and the summary metrics agree to the printed precision. On d3 and d4, the default real-section run matches the earlier sparse run bit for bit. The dense package is not included.

## Setup

```bash
git clone https://github.com/macrinalobo/spadecoder        # the folder must be called "spadecoder"
export SPADECODER_DATA=/path/to/data      # dataset folders (see "Data layout"); default: <parent of repo>/spadecoder_data
export SPADECODER_FIGS=/path/to/figures   # figure output root;  default: $SPADECODER_DATA/files_for_manuscript
export SPADECODER_ENVS=/path/to/conda/envs  # folder holding the conda envs below; default: parent of the running env
```

Each script puts the folder that contains the repository on `sys.path`, so `import spadecoder.code` works without installing anything.

| Conda env | Used for |
|---|---|
| `spadecoder` | All fits, evaluations and figures (PyTorch, scanpy, moscot 0.4.2) |
| `spadecoder_jaxgpu` | moscot alignment on GPU. The runners start `code/align_pairs.py` in this env as a subprocess. A JAX-GPU and PyTorch cuDNN conflict stops both from running in one process. Without it, moscot runs on CPU in `spadecoder`. |

The 2026 runs used float64 inputs and a fixed seed where the script has a `--seed` option. The imputation noise (N(0, 0.1)) is unseeded in the scripts that have no seed option. Re-running those changes predictions at about the 1e-4 level.

## Data layout

`$SPADECODER_DATA` holds one folder per dataset, with the same names as in the paper's data release:

| Short name | Folder | Contents used |
|---|---|---|
| Moffitt sims / d3 | `dataset1_merfish_moffitt2018/` | `data/`, simulated spots and slices `results/simulations/pickles*/`, d3 real-section cache `results/simulations/v2_numaugment_test/pickles/` |
| Choi sims | `dataset2_merfish_retina_2022/` | `data/`, `results/simulations/pickles*/` |
| Haviv sims | `dataset9_xenuim/` | `data/`, `results/simulations/pickles*/` |
| d4 (Janesick) | `dataset12_xenium/` | `data/`, `results/simulations/v2_numaugment_test/pickles/`, `pickles_depthmatched/` |
| Thymus | `dataset11_thymus_curated_TECsubsets/` | Visium 16–19 pcw sections, reference, `cma_v2` annotation |
| CosMx | `dataset25_cosmx_lung_pentimalli/` | sections 4–34, Kim 2020 reference |
| scCube | `sccube_pipeline/`, `dataset13_*` | scCube stacks (lamda 0.75) |
| Timing | `spadecoder_timing/` | `results/runs/*.csv` (from `run/run_timed.py`) |

Each SpaDecoder fit writes `deconv_*`, `metrics_*` and kernel pickles to `<dataset>/results/simulations/<out>/`. The figure scripts read them from there.

**Warning:** on a copy of the published results, re-running with the default `--out` overwrites the published outputs. To compare instead, pass a new `--out`.

## Manifest

The table below lists, for each panel group:

* **Run:** the fits it needs.
* **Analysis / figure:** the scripts to run after the fits.
* **Inputs:** the result folders the figure reads.
* **Origin:** the implementation that made the published fits. *dense* = code_v2 (the same algorithm; re-run with the sparse command given).

`<ds>` is one of `moffitt`, `choi` or `haviv`. `<DS>` is the matching dataset folder.

### Main figures

| Panel | Run (`run/`) | Analysis / figure | Inputs | Origin |
|---|---|---|---|---|
| Fig 2a, 2b; Supp 8a, 8b (Nswap bars) | `run_sim_sparse.py --dataset <ds> --gt_align 0 --nswaps 2 5 10 20 --out $SPADECODER_DATA/<DS>/results/simulations/slice_warps_v2/` and `run_sim_sparse_singleslice.py --dataset <ds> --kernels variable --nswaps 2 5 10 20 --out <same>` | `figures/make_fig2_nswap_bars_codev2.py` | `slice_warps_v2`; TACCO from `slice_warps/` | dense |
| Fig 3b, 3c, 3e, 3f, 3g (d3, 12 real sections) | `run_realslices_sparse.py --dataset d3 --out v2_numaugment_test/out` | `figures/make_fig3b_codev2.py`, `make_fig3c_pies_codev2.py`, `make_fig3e_spatial_props_codev2.py`, `make_fig3e_violin_codev2.py`, `make_fig3f_composition_codev2.py`, `make_fig3g_expr_codev2.py` | `v2_numaugment_test/out` | dense |
| Fig 4 (d4 Xenium: proportions, 3D SCI, regions) | `run_realslices_sparse.py --dataset d4 --out v2_numaugment_test/out` | `figures/make_fig4_celltype_prop_codev2.py`; then `make_fig4_sci_compute_codev2.py` (SCI); then `make_fig4_sci_regions_codev2.py` | `v2_numaugment_test/out` | dense |
| Fig 5 (thymus, incl. 5h cell mapping) | `run_dataset_spadecoder_V2_sparse.py` | `figures/make_fig5_codev2sparse.py`; then `make_fig5_sci_compute_codev2sparse.py` | thymus `slice_warps_v2_sparse` | sparse |

### Supplementary figures

| Panel | Run (`run/`) | Analysis / figure | Inputs | Origin |
|---|---|---|---|---|
| Supp 2, 5b, 9b, 10b, 10c (imputation ablation, fixed vs variable kernel, spot size, kernel bandwidth, K × BW3D) | `run_sim_sparse_kernels.py --dataset <ds> [--nswaps .. --bw3d .. --num_augment ..]`, `run_sim_sparse.py --gt_align 0 --nswaps 2 --sptsz <N>` for N in 10 25 50 75 100, `run_realslices_sparse.py --dataset d3/d4 --bandwidth <bw> --out v2_sparse_bandwidth`, `... --num_augment <K> --bw3d <b> --out v2_sparse_augment` | `figures/make_figs_hyperparams_codev2sparse.py`, `make_fig_supp9b_singleslice_codev2sparse.py` | `slice_warps_v2_sparse{,_kernels}`, `v2_sparse_bandwidth`, `v2_sparse_augment`, `v2_sparse_default` | sparse (+ dense baseline curve from `slice_warps_v2`) |
| Supp 4 (kernel neighbour counts, Geary) | uses the kernel pickles written by the Fig 2 runs | `figures/make_figs4_kernel_weights_codev2.py` | kernel pickles in `slice_warps_v2` | dense |
| Supp 4, new panels (effective neighbourhood; reviewer comment on 6a–d) | none (cached kernels and plans) | `analysis/compute_effective_neighbours.py [--only-real]`; then `figures/make_fig_effective_neighbours{,_real}.py` | kernel / moscot pickles | sparse |
| Supp 5a (kernel weight histograms) | as Supp 4 | `figures/make_figs5a_kernel_weight_hist_codev2.py` | kernel pickles | dense |
| Supp 5d (correct dominant type, fixed neighbours) | `run_haviv_fixed_sim.py --fixed_nn 10` (and 20, 30) | `figures/make_figs5d_correct_dom_codev2.py` | `slice_warps_v2` (variable), `slice_warps_v2_sparse` (fixed) | dense + sparse |
| Supp 5, single vs multi-slice (cell-type recovery, dominant-type maps, rare / scattered cells) | Fig 2 + Fig 3/4 runs | `figures/make_celltype_recovery_fig.py`, `make_correct_dom_single_vs_multi.py`, `test_rare_scattered_vs_regular.py`, `test_heterogeneity_and_neighbours.py`, `weight_split_rare_scattered.py` | `slice_warps_v2`, `v2_numaugment_test/{out,pickles}` | dense |
| Supp 5, controls (spot-only, partner null) | `run_spotonly_real.py`, `run_partner_null_real.py` | `analysis/analyze_spotonly.py`, `analyze_partner_null.py`; `figures/make_spotonly_bars.py`, `make_scattered_and_crossslice_fig.py` | `spotonly_real`, `partner_null_real`, `v2_sparse_default` | sparse |
| Supp 6 (single-cell vs cluster level) | Fig 2 runs (both levels are saved) | `figures/make_fig_supp6_cluster_vs_sc_codev2.py`; table: `compare_spadecoder_variants_vs_baselines.py` | `slice_warps_v2`, d25 `v2_sparse_default` | dense |
| Supp 8d (moscot vs ground-truth alignment) | `run_sim_sparse.py --dataset <ds> --gt_align 1` (and `--gt_align 0`) | `figures/make_figs8d_gtalign_codev2sparse.py`, `make_figs8d_gtalign_singleslice_codev2sparse.py` | `slice_warps_v2_sparse`, `slice_warps_v2` | sparse |
| Runtime / memory (supp_timing) | `run_sweep.sh` (calls `run_timed.py --impl sparse`) | `figures/make_figs_timing.py` | `spadecoder_timing/results/runs/*.csv` | sparse |

### Reviewer-reply analyses

| Analysis | Run (`run/`) | Analysis / figure | Origin |
|---|---|---|---|
| Visium-depth-matched spots (d3, d4) | `make_depthmatched_spots_d3.py`, `make_depthmatched_spots.py`; then `run_realslices_sparse_depthmatched.py --dataset d3/d4` | `figures/summarize_depthmatched_d3_d4.py`, `make_fig3b_depthmatched_d3_d4.py` | sparse |
| OT-alignment perturbation | `run_ot_perturbation.py --dataset <ds> --nswaps <n>`, `run_ot_perturbation_real.py --dataset d3/d4` (`run_ot_perturbation_d4.py` = d4-only original), helpers `ot_perturb.py`, `ot_perturb_real.py` | `analysis/summarize_ot_perturbation.py` | sparse |
| Reference robustness | `make_refrob_references.py`; then `run_refrob.py --tool spadecoder --dataset d3/d4 --conds ...` | `analysis/eval_refrob.py` | sparse |
| Held-out genes (d3, d4, thymus) | `run_heldout_genes.py --dataset <d> --fold 0..4` | `analysis/eval_heldout_genes.py` | sparse |
| Thymus molecule thinning | `run_thymus_thinning.py --seed <s>` | `analysis/eval_thymus_thinning.py` | sparse |
| Held-out section (d3) | `heldout_section_d3_prepare.py` | `analysis/heldout_section_d3_score.py` | sparse |
| Held-out age (thymus) | `heldout_age_thymus.py` | (in-script) | sparse |
| Thymus compartment enrichment | Fig 5 run | `figures/thymus_compartment_enrichment.py`, `deconv_compartment_cma.py`, `plot_mapped_cells_cma.py` | sparse |
| CosMx (dataset25) | `run_spadecoder_sparse.py` | `figures/compare_spadecoder_variants_vs_baselines.py` | sparse |
| Adjacent-slice LSTA ablation (`noadjLSTA`) | `run_realslices_sparse_noadjLSTA.py --dataset d3/d4` | (in-script comparison) | sparse |

## Known gaps

These results are **not** fully reproducible from this folder:

1. **scCube benchmark.** `run_spadecoder_sccube_swap2_V2.py` and `run_spadecoder_sccube_train50.py` are included, but the published runs used the dense / first-preprint packages.
   * The imports now point to `code/`, and that combination has not been re-run.
   * `run_spadecoder_sccube_train50.py` defaults to `--lambdas 0.1` (the first-preprint value). Pass `--lambdas 0.0` for the revised setting.
   * Use the lamda 0.75 scCube data.
2. **Panels still made only by the first-preprint notebooks** (λ = 0.1 outputs): Supp 3 / 8c, 5c, 8e, 9a, 10a, 11, and the Fig 4 / Fig 5 colocalisation and Moran's I notebook panels. They have no script here.
3. **Dense versus sparse timing comparison.** `run_timed.py --impl v2` needs the dense package and refuses to run. The published dense times come from the earlier package.
4. **Baselines.** Baseline outputs are read from files and not re-run. `run_refrob.py` keeps its baseline options (`--tool tangram`, ...), but only `--tool spadecoder` is covered here. The thymus thinning baselines (`run_thinning_tools.py`) are not included.
5. **Data.** The input data and cached pseudo-spots, imputed slices and alignments (`pickles*/`) are distributed separately. `run_realslices_sparse.py` and the reviewer-reply runners read cached inputs from `v2_numaugment_test/pickles/`.

## Changes from the original scripts

* Hard-coded paths were replaced by `SPADECODER_DATA` / `SPADECODER_FIGS` / `SPADECODER_ENVS`.
* `spadecoder.code_v2_sparse` / `spadecoder.code_v2` imports now point to `spadecoder.code`. The alignment subprocess runs `code/align_pairs.py`.
* `run_timed.py`: `--impl` defaults to `sparse`, and `--impl v2` refuses to run.

Nothing else was changed: settings, seeds and output names are those of the runs behind the manuscript.
