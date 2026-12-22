### Spatiotemporal cell type deconvolution leveraging tissue structure

SpaDecoder is a a spatial spot deconvolution method leveraging individual single cell reference profiles, as opposed to cell-type aggregated, and 3D spatial tissue structure with the help of an adaptive 3D weighted spatial Gaussian kernel which enables information sharing across transcriptionally similar spatially proximal spots. We predict cell-type proportions by optimizating a matrix factorization based loss function. In order to adapt to both homogeneous as well as heterogeneous tissue environments, we develop a permutation based localized weighted spatial autocorrelation metric which when applied to each spot efficiently selects the neighborhood within which to pool transcriptomic and spatial information to improve deconvolution predictions. We probabilistically align adjacent tissue slices in 3D and infer intermediate slice expression to augment our 3D spatial tissue slice stack. Utilizing a learnable parameter, we model the batch effect between the reference scRNA-seq and the spatial dataset. We define several metrics and perform downstream analyses to distill SpaDecoder cell type proportions and scRNA-seq-spatial maps into interpretable biological findings. Our preprint can be accessed at [bioarxiv](https://www.biorxiv.org/content/10.64898/2026.02.10.705204v1)
An overview of SpaDecoder and downstream analyses is shown in the figure below. 

![Overview of SpaDecoder](images/fig1.png)


SpaDecoder uses:  
1. python==3.12.3
2. scanpy==1.10.1 
3. squidpy==1.2.2
4. scipy==1.13.1
5. numpy==1.26.4
6. pandas==2.2.2
7. scikit-learn==1.5.0
8. moscot==0.4.2
9. matplotlib==3.9.0
10. seaborn==0.13.2
11. torch==2.3.1+cu121 - Make sure the torch version installed is compatible with your GPU 

Installation instructions: We advise setting up a new conda environment with the aforementioned packages. Installation time is a few minutes on a normal desktop computer. 

This repo is organized as follows: 
1. code/ - SpaDecoder (revised version, used for all results of the revised manuscript; function defaults equal the values used in the paper, see below)
    a) __init__.py - package initialization
    b) importing_modules.py - imported modules used in package 
    c) spadecoder.py - main code for SpaDecoder 
    d) pipeline.py - `run_spadecoder()`, the full pipeline in one call 
    e) processing_for_model.py - auxiliary processing code 
    f) sparse_ops.py - sparse neighbour-list LSTA kernels 
    g) align_pairs.py - moscot alignment of neighbouring sections 
    h) post_processing.py - code for downstream metrics 
    i) evaluations.py - functions for performance evaluation 
    j) simulations_tissue.py - code to simulate spots and slice stacks 
    k) CHANGES.md - changes with respect to the first preprint version 
2. applications/datasets - contains processing code as well as run scripts for spadecoder and other baselines 
3. applications/downstream_analyses - contains code for generating each figure in the manuscript.  


### Quick start
```python
import sys; sys.path.insert(0, '<path containing this repository folder>')
from spadecoder.code import run_spadecoder

# slices: list of AnnData, one per tissue section in z order (normalised expression in .X, coordinates in .obsm['spatial'])
# ref: single-cell reference AnnData with the same normalisation, cell type labels in ref.obs['cell_type']
out = run_spadecoder(slices, ref, cell_type_key='cell_type', slice_order=['s1', 's2', 's3'])
out['sc']['s2']        # cell types x spots proportions of section s2 (single-cell-level fit)
out['cluster']['s2']   # cluster-level fit
```
`run_spadecoder()` runs alignment (moscot, neighbouring sections), LSTA kernels, slice imputation, the 3D-weighted stack, the cluster-level fit and the single-cell-level fit, with every setting at the value used in the paper. A single section runs single-slice SpaDecoder. If moscot/JAX should run in a separate environment (e.g. a CUDA-enabled JAX that conflicts with the installed torch), pass `align_python='<that env>/bin/python'`.

### Parameters: code defaults = values used in the paper
All defaults below are the values used for every result in the paper; the run scripts in applications/ set the same values explicitly.

| Setting | Argument (function) | Default |
|---|---|---|
| Imputed slices per side, K | `num_augment` (`run_spadecoder`), `num_mid` (`impute_slices`) | 20 |
| 3D bandwidth, BW3D | `kernel3d_bw_slices` (`run_spadecoder`, `spadecoder_slice_wrapper_ms`) | 8 (Gaussian over slice position, sigma = 2) |
| Neighbouring-section cut-off | `adj_min_3dwt` (`run_spadecoder`, `get_variabletranscr_bw_sparse`) | 1e-4: a real neighbouring section whose normalised 3D weight is below this is dropped together with its cross-section LSTA kernel (at K = 20 its weight is ~2e-25) |
| Regularisation, λ | `par_lambda` | 0 |
| Optimisation | `max_iter_adam`, `par_lr_adam`, `early_stop` | 500 Adam iterations, learning rate 0.01, no early stopping |
| Single-cell initialisation | `sc_log_init` | True: single-cell fit starts from log(cluster-level proportions) |
| Alignment | `gt_align` | False: moscot alignment (True uses ground-truth correspondence, simulations only) |
| LSTA kernel bandwidth | `bandwidth` / `fixed_bw` | 0.01 (coordinates scaled to [0, 1]) |
| LSTA neighbourhood sizes tested | `var_nspaneigh` | 1-29 |
| LSTA permutation test | `nsim` (p-value cut-off fixed) | 1000 permutations, p < 0.05 |
| Minimum kernel weight | `min_wt` | 1e-4 |
| Spots per optimisation group | `batch_sz` | 2 (only used for early stopping) |
| Spots optimised together on the GPU | `gpu_batch` | 128 (speed only) |
| Spatial neighbours of the fixed fallback kernel | `n_spatial_neigh` | 10 (only used if no LSTA kernel is passed) |

`spadecoder_slice_wrapper_ms` fits one target section given its stack, LSTA kernels and 3D weights; in multi-slice mode it raises an error if no kernels are passed (its fallback is a fixed Gaussian kernel, not the paper's LSTA kernel). Use `run_spadecoder()` unless you need to build the stack yourself.

The first preprint version of code/ is available in the git history (commit c2010f4); its function defaults were development values, and the settings of the first preprint (including λ = 0.1) were set in its run scripts. CHANGES.md lists the changes since then.


### Example Run
example/ contains example code used in Figure 5:  
1. example/data contains the normalized scRNAseq and Visium ST counts and expected output - please download from https://gtvault-my.sharepoint.com/:f:/g/personal/mlobo6_gatech_edu/IgCP2HjXqpQ9Q5e6Av7__llbAbNsV6R1jy2oAgi8dF8nGbk?e=MScJLW
2. example/code/run_dataset_spadecoder.py contains code for running SpaDecoder on this data.

The runtime from start to finish (including preprocessing) is approximately 35 minutes for all 4 ST Visium slices on a single A40 GPU.

#### Citation 
If you find SpaDecoder helpful, kindly cite 
```
Spatiotemporal cell type deconvolution leveraging tissue structure
Macrina Maria Lobo, Ziqi Zhang, Xiuwei Zhang
bioRxiv 2026.02.10.705204; doi: https://doi.org/10.64898/2026.02.10.705204
```

#### Contact 
Other datasets used in the paper can be requested and GitHub issues are welcomed. For any additional questions feel free to contact Macrina Lobo (mlobo6 at gatech.edu)
