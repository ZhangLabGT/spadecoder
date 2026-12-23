from .importing_modules import *
import warnings
from .processing_for_model import *
from .post_processing import *
from .sparse_ops import SparseKernel

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

####################   use other tools to align adjacent slices #############
def solve_alignment(adata_sp, reference=None, policy='star'):
    # star aligns to reference
    # sequential aligns to the next 

    ap = AlignmentProblem(adata=adata_sp)
    ap = ap.prepare(batch_key="batch", policy=policy,reference=reference)
    ap = ap.solve()
    
    return ap
############################################################################





def compute_cost_function_ms(V, res1, alpha, tissue_expr, Bf, tissue_kernel, lambda_, adj_wt_,
                             ct_props_prior=None, per_spot=False, cost_offset=None):
    """Same cost as code/spadecoder.py.
    [#5] The 0/1 neighbourhood mask that code/ multiplies into the prediction is dropped: term1 already weights each
    entry by tissue_kernel (>= 0, 0 exactly where the mask is 0), so cost and gradients are unchanged. The prediction
    is broadcast instead of expanded, so neither the mask nor the masked slices x genes x neighbours x spots copy is
    created.
    per_spot=True returns the per-spot cost (spots,) instead of its mean.
    cost_offset (spots,): constant added per spot (no gradient). Used for merged imputed slices [#2] so that the cost
    value - and therefore the early-stopping rule - matches the unmerged cost."""
    res1_softmax = torch.nn.functional.softmax(res1, dim=0)                       # cells x ctypes x spots
    tmp_prod1 = torch.matmul(Bf, res1_softmax.view(res1_softmax.shape[0], -1))   # genes x (ctypes*spots)
    tmp_prod1 = tmp_prod1.view(Bf.shape[0], res1_softmax.shape[1], res1_softmax.shape[2])
    bv_prod = (tmp_prod1 * torch.nn.functional.softmax(V, dim=0).unsqueeze(0)).sum(dim=1)   # genes x spots
    pred = torch.clamp(alpha, min=1e-4) * bv_prod.unsqueeze(0).unsqueeze(2)              # 1 x genes x 1 x spots
    term1 = 0.5 * (adj_wt_ * (tissue_kernel * ((tissue_expr - pred).pow(2).mean(dim=1))).sum(dim=1)).sum(dim=0)
    l2_term = 0.5 * lambda_ * (V.pow(2).mean(dim=0))
    cost = term1 + l2_term
    if cost_offset is not None:
        cost = cost + cost_offset
    return cost if per_spot else cost.mean()


def _gather_neighbours(X, W, cols=None):
    """[#4] Vectorised version of the per-spot loop in code/spadecoder.py (same output, same neighbour order).
    X genes x n_adj, W n_adj x n_spots (kernel) -> expr genes x max_neigh x n_spots, kern max_neigh x n_spots.
    Neighbour j of spot s is the j-th nonzero row of W[:, s] (ascending row index); padding is 0.
    [sparse] W may be a SparseKernel (already in that order); cols = target spots to gather (None = all)."""
    if isinstance(W, SparseKernel):
        idx, val = (W.idx, W.val) if cols is None else (W.idx[:, cols], W.val[:, cols])
        valid = val != 0
        expr = torch.where(valid.unsqueeze(0), X[:, idx], torch.zeros((), dtype=X.dtype, device=X.device))
        return expr, val
    if cols is not None:
        W = W[:, cols]
    mask = W != 0
    cnt = mask.sum(dim=0)
    max_neigh = int(cnt.max().item())
    rank = torch.cumsum(mask.to(torch.int64), dim=0) - 1
    rows, cols_ = mask.nonzero(as_tuple=True)
    pos = rank[rows, cols_]
    idx = torch.zeros((max_neigh, W.shape[1]), dtype=torch.long, device=W.device)
    kern = torch.zeros((max_neigh, W.shape[1]), dtype=W.dtype, device=W.device)
    idx[pos, cols_] = rows
    kern[pos, cols_] = W[rows, cols_]
    valid = torch.arange(max_neigh, device=W.device).unsqueeze(1) < cnt.unsqueeze(0)
    expr = torch.where(valid.unsqueeze(0), X[:, idx], torch.zeros((), dtype=X.dtype, device=X.device))
    return expr, kern


def _stack_gathered(X1_list, w_list, cols):
    """[sparse] tissue_expr / tissue_kernel for the spots in cols only (code_v2 built them for all spots at once).
    Width = max number of neighbours over ALL spots (as code_v2), dtype of the first slice's kernel (as code_v2)."""
    gathered = [_gather_neighbours(X, W, cols) for X, W in zip(X1_list, w_list)]
    numgenes, n = X1_list[0].shape[0], gathered[0][1].shape[1]
    width = max(_max_neigh(W) for W in w_list)
    tissue_expr = torch.zeros((len(gathered), numgenes, width, n), dtype=gathered[0][0].dtype, device=gathered[0][0].device)
    tissue_kernel = torch.zeros((len(gathered), width, n), dtype=gathered[0][1].dtype, device=gathered[0][1].device)
    for i, (e, k) in enumerate(gathered):
        tissue_expr[i, :, :e.shape[1], :] = e
        tissue_kernel[i, :k.shape[0], :] = k
    return tissue_expr, tissue_kernel


def _max_neigh(W):
    if isinstance(W, SparseKernel):
        return int((W.val != 0).sum(dim=0).max().item())
    return int((W != 0).sum(dim=0).max().item())


def run_adam_softmax_optimization_ms(Bf, X1_list, w_list, ct_identity, adj_wt_, res1_init, V_init,
                                     lambda_, eta1_, max_iter_adam=500, par_lr_adam=1e-2, batch_sz=500,
                                     cell_mode='sc', ct_props_prior=None, gpu_batch=None, cost_offset=None,
                                     early_stop=False):
    """Same optimisation as code/spadecoder.py.
    batch_sz  : convergence unit, as before - spots are fitted in groups of batch_sz and a group stops when the mean
                cost of the group changes by < 1e-4 between iterations.
    gpu_batch : [#1] number of spots optimised together on the GPU (a multiple of batch_sz). Every spot has its own
                parameters and cost, each group keeps its own stopping rule (a stopped group is frozen at the values
                it had when it stopped), and the gradient of each spot is the same as when its group is fitted alone,
                so gpu_batch only changes speed (up to float rounding). None = batch_sz = the original behaviour."""
    numspots = w_list[0].shape[1]
    numgenes = X1_list[0].shape[0]

    ######################## [sparse] neighbours are gathered per GPU batch (below) #####
    # max_neigh is fixed over all spots so every batch has the padded width code_v2 used (same summation)
    ######################## tensorization ends ####################

    stop_group = batch_sz
    if gpu_batch is None:
        gpu_batch = batch_sz
    gpu_batch = max(stop_group, (int(gpu_batch) // stop_group) * stop_group)

    V_batch_list, alpha_batch_list, res1_batch_list = [], [], []
    for start in range(0, numspots, gpu_batch):
        end = min(start + gpu_batch, numspots)
        bs = end - start
        V_batch = V_init[:, start:end].clone().requires_grad_(True).to(device)
        alpha_batch = torch.ones(1, 1, 1, bs, requires_grad=True, device=device)
        expr_batch, kern_batch = _stack_gathered(X1_list, w_list, torch.arange(start, end, device=device))
        ct_props_prior_batch = ct_props_prior[:, start:end]
        off_batch = None if cost_offset is None else cost_offset[start:end]
        if cell_mode == 'sc':
            res1_batch = res1_init[:, :, start:end].clone().requires_grad_(True).to(device)
            params = [V_batch, res1_batch, alpha_batch]
        elif cell_mode == 'cluster':
            res1_batch = res1_init[:, :, start:end].clone().to(device)
            params = [V_batch, alpha_batch]
        else:
            print(cell_mode + " cell mode not found")
            sys.exit()
        optimizer = torch.optim.Adam(params, lr=par_lr_adam)

        grp = torch.arange(bs, device=device) // stop_group               # group of each spot
        ngrp = int(grp[-1].item()) + 1
        gsize = torch.bincount(grp, minlength=ngrp).to(torch.float32)
        active = torch.ones(ngrp, dtype=torch.bool, device=device)
        prev_cost = torch.full((ngrp,), float("inf"), device=device)
        keep = [p.detach().clone() for p in params]                       # values of stopped groups

        for iteration in range(max_iter_adam):
            optimizer.zero_grad()
            cost_spot = compute_cost_function_ms(V_batch, res1_batch, alpha_batch, expr_batch, Bf, kern_batch,
                                                 lambda_, adj_wt_=adj_wt_, ct_props_prior=ct_props_prior_batch,
                                                 per_spot=True, cost_offset=off_batch)
            cost_grp = torch.zeros(ngrp, dtype=cost_spot.dtype, device=device).index_add_(0, grp, cost_spot) / gsize
            cost_grp[active].sum().backward()
            optimizer.step()
            with torch.no_grad():
                stopped_spots = ~active[grp]
                if stopped_spots.any():                                   # undo the step for stopped groups
                    for p, k in zip(params, keep):
                        p[..., stopped_spots] = k[..., stopped_spots]
                c = cost_grp.detach()
                if early_stop and iteration >= 2:
                    newly = active & (torch.abs(prev_cost - c) < 1e-4)
                    if newly.any():
                        ns = newly[grp]
                        for p, k in zip(params, keep):
                            k[..., ns] = p[..., ns]
                        active &= ~newly
                prev_cost = c.clone()
            if not active.any():
                break

        V_batch_list.append(torch.nn.functional.softmax(V_batch, dim=0).detach())
        alpha_batch_list.extend(alpha_batch.reshape(-1).detach().cpu().numpy().tolist())
        res1_batch_list.append(torch.nn.functional.softmax(res1_batch, dim=0).detach())

    V_full = torch.cat(V_batch_list, dim=1)
    res1_full = torch.cat(res1_batch_list, dim=2)
    del res1_batch_list
    return V_full.detach().cpu().numpy(), res1_full.detach().cpu().numpy(), alpha_batch_list



def spadecoder_slice_wrapper_ms(adata_ip, # this is a list 
                                curr_slice_idx, 
                                Bsc, ct_identity,
                                spa_key1='spatial',
                                min_wt=0.0001,
                                renorm=True,
                                bandwidth=0.01,
                                recompute=True,par_lambda=0.0, 
                                par_eta1=10.0,
                                max_iter_adam=500,
                                n_spatial_neigh=10,nn_only=True,
                                weight_spatial=1.0,
                                adj_wt=None,
                                ct_props=None,
                                par_lr_adam=0.01,
                                adata_bulk_init=None, 
                                kernel3d_bw_slices=8, # keep_top_align=1,# ap=None,
                                # res1_init = None, alpha_init = None,
                                gt_align=False,
                                Palign_ip = None, # this is alignment distance NOT alignment probability 
                                kernel_ip = None,
                                adj_wts = None,
                                kernel_wt_list = None,
                                batch_sz=2,
                                cell_mode='sc',
                                gpu_batch=None,
                                early_stop=False,
                                sc_log_init=True):

    # gt_align: If true, ground truth alignment is used. If False, alignment is computed using moscot
    # ensure same genes in ST, scRNA
    # Bsc: gene X cell matrix from reference 
    # ct_identity: cell X cell-type binary matrix 
    
    ##### genes, cells same  #####################
    genes_to_use = list(set(adata_ip[0].var.index).intersection(set(Bsc.index)))
    for entry in range(1,len(adata_ip)):
        genes_to_use = set(adata_ip[entry].var.index).intersection(genes_to_use)
    genes_to_use = list(genes_to_use)
    genes_to_use.sort()

    for entry in range(len(adata_ip)):
        adata_ip[entry] = adata_ip[entry][:,genes_to_use].copy()
    
    Bsc = Bsc.loc[genes_to_use,:].copy()
   
    # add zeros if cell-types not present
    # cell-types restricted by what's in reference
    all_ctypes = list(ct_identity.columns) # .union(set(adata_st1.obs.columns).union(set(adata_st2.obs.columns))))

    for entry0 in range(len(adata_ip)):
        if  set(adata_ip[entry0].obs.columns) != set(all_ctypes):
            # add extra columns with 0s
            for entry in all_ctypes:
                if entry not in set(adata_ip[entry0].obs.columns):
                    obs =  sc.get.obs_df(adata_ip[entry0],keys=list(adata_ip[entry0].obs.columns))
                    obs[entry] = 0.0
                    adata_ip[entry0].obs = obs
    #######################################################################################

    num_curr_slices = len(adata_ip)
    # Defaults (2026-12-22) = the values used in the paper: par_lambda 0, kernel3d_bw_slices 8, gt_align False (moscot),
    # n_spatial_neigh 10, batch_sz 2, 500 iterations, log init. The paper's kernels are the LSTA (variabletranscr) kernels
    # from sparse_ops.get_variabletranscr_bw_sparse, passed in kernel_wt_list; without them this function would fall back
    # to a fixed Gaussian kernel, which is not the paper's model.
    if kernel_wt_list is None:
        if num_curr_slices > 1:
            raise ValueError('kernel_wt_list is required for multi-slice fits: build the LSTA kernels with '
                             'sparse_ops.get_variabletranscr_bw_sparse (the paper\'s model); the built-in fallback is a '
                             'fixed Gaussian kernel.')
        warnings.warn('kernel_wt_list not given: using a fixed Gaussian spatial kernel, not the LSTA (variabletranscr) '
                      'kernel used in the paper (sparse_ops.get_variabletranscr_bw_sparse).')

    ###############################  calculate 3D weights ###########################################
    if adj_wts is None:
        if num_curr_slices > 1: # many slices 
            two_sig = int(kernel3d_bw_slices/2) # make sure the maximum number of important slices are covered in 2-sigma
            sigma = two_sig/2.0
            
            
            adj_wts = []
            for slice_idx in range(num_curr_slices):
                dist_from_curr = abs(slice_idx-curr_slice_idx)
                slice_wt = gaussian_kernel_for3d(dist_from_curr, sigma)
                #print(sigma, dist_from_curr, slice_idx,curr_slice_idx,slice_wt)
                adj_wts.append(slice_wt)
            adj_wts = np.array(adj_wts)/np.sum(adj_wts) # previously max
            # renormalize so max is at current slice
        else:
            adj_wts = np.array([1.0])
    
    # print(adj_wts)
    # print(kernel_wt_list)

    adj_wts =  torch.tensor(adj_wts, dtype=torch.float32,requires_grad=False, device=device).unsqueeze(1)
    # print(adj_wts)
    ############### end 3D weight calculation #######################


    ####################################  2D weights #################################################
    if kernel_wt_list is None:
        kernel_wt_list = []
        for entry in range(num_curr_slices):
            if entry == curr_slice_idx:
                if kernel_ip is None:
                    kernel_wt1 = get_gauss_kernel_wt(adata_ip[curr_slice_idx],spa_key1,min_wt=min_wt,bandwidth=bandwidth,
                                                                recompute=recompute,n_spatial_neigh=n_spatial_neigh,
                                                                nn_only=nn_only,weight_spatial=weight_spatial) 
                    
                    # for abaltion only 
                    # kernel_wt1 = np.zeros((adata_ip[curr_slice_idx].shape[0],adata_ip[curr_slice_idx].shape[0]))
                    # np.fill_diagonal(kernel_wt1, weight_spatial) 

                   
                else:
                    kernel_wt1 = kernel_ip.copy()
                # print((kernel_wt1 > 0).astype(int).sum(axis=0)) # check number of neighbors 
            else:
                if gt_align: # GT alignment, fill with 1's on diagonal
                    
                    ## TEST!!! - nbd of neighboring slice
                    # kernel_wt1 = get_gauss_kernel_wt(adata_ip[entry],spa_key1,min_wt=min_wt,bandwidth=bandwidth,
                    #                                         recompute=recompute,n_spatial_neigh=n_spatial_neigh,
                    #                                         nn_only=nn_only,weight_spatial=weight_spatial) 
                    ## ORIGINAL!!
                    kernel_wt1 = np.zeros((adata_ip[entry].shape[0],adata_ip[curr_slice_idx].shape[0]))
                    
                    
                    # print(adata_ip[entry].shape[0],adata_ip[curr_slice_idx].shape[0])
                    # np.fill_diagonal(kernel_wt1,0.75)
                    np.fill_diagonal(kernel_wt1,1.0)
                else:
                    # run PASTE To align everything with "curr_slice_idx"
                    Palign_dis = Palign_ip[(str(entry),str(curr_slice_idx))] # this is of dim aligned slice x currslice 
                    
                    
                    # added for test
                    kernel_wt1 = get_gauss_kernel_wt_neighslice(Palign_dis, min_wt=min_wt,bandwidth=bandwidth,
                                                                recompute=recompute,n_spatial_neigh=n_spatial_neigh,
                                                                nn_only=nn_only,weight_spatial=weight_spatial)
                    

                    
                    ## MODIFIED 
                    # kernel_wt1 = keep_top_n_per_column(Palign, keep_top=keep_top)
                    # print(kernel_wt1.shape)

            # print(entry, kernel_wt1)
            kernel_wt_list.append(torch.tensor(kernel_wt1,dtype=torch.float32,requires_grad=False).to(device))
    # print(kernel_wt_list)
    ###################################### 2D weights end ######################################

    #### make into tensors #######################
    numspots = adata_ip[curr_slice_idx].shape[0]

    Bscrna = torch.tensor(np.array(Bsc), dtype=torch.float32,requires_grad=False).to(device)
    ct_identity = torch.tensor(np.array(ct_identity), dtype=torch.float32,requires_grad=False).to(device) # cells x ctypes 
    ct_identity = ct_identity.unsqueeze(2).expand(-1, -1, numspots) # cells x ctypes x numspots 
    X1_list = [torch.tensor(entry.X.T, dtype=torch.float32,requires_grad=False).to(device) for entry in adata_ip]
    ##############################################################
    
    n_celltypes = len(all_ctypes)
    n_spots_st1 = X1_list[curr_slice_idx].shape[1]
    
    # ref cells/clusters x query spots/cells matrix
    # cell_wts_df = pd.DataFrame(np.zeros((Bscrna.shape[1],n_spots_st1)),index=range(Bscrna.shape[1]),columns=range(n_spots_st1))

    ############### get initializtion of cell-type props - V_init #######################
    if adata_bulk_init is  None:
        if ct_props is None:
                V_init = torch.rand((n_celltypes, n_spots_st1), dtype=torch.float32, device=device)
                V_init /= V_init.sum(dim=0, keepdim=True)
                # print("ctprops  None, ")
                # print(V_init.shape)
        else:
                V_init = torch.tensor(ct_props[all_ctypes].values, dtype=torch.float32, device=device).reshape(-1,1).repeat(1,n_spots_st1) #.repeat(1, n_spots_st1)
                # print("ctprops not None, ")
                # print( V_init.shape)
    else:
        V_init = torch.tensor(adata_bulk_init.loc[all_ctypes,:].values,dtype=torch.float32,requires_grad=False,device=device)
        if sc_log_init:
            # [v2] adata_bulk_init holds PROPORTIONS (softmax output of the cluster fit). V is a logit, so start from
            # log(proportions): softmax(V_init) then equals the cluster result. code/ used the proportions directly as
            # logits, which after softmax is almost uniform.
            V_init = torch.log(torch.clamp(V_init, min=1e-6))
        # print("adata_bulk_init not None, ")
        # print(V_init.shape)
    # ctypes x spots 
    ct_props_prior = torch.tensor(ct_props[all_ctypes].values, dtype=torch.float32, device=device).reshape(-1,1).repeat(1,n_spots_st1)
    ################ V_initialization ends ########################
    
    
    ############## initialize residual #####################
    # initlaize same as ct-identity so close to softmax is close to ctype 
    # res1_init = torch.log(ct_identity) # this gets to infiniy but with the softmax, it's fine
    # [sparse] log of the (cells x ctypes) matrix, expanded as a view: only each GPU batch is materialised
    res1_init = torch.log(ct_identity[:, :, :1]).expand(-1, -1, numspots)   # Shape: (cells , celltypes x numspots)
    #########################################################
    

    ############## [#2] constant for merged imputed slices #####################
    # A merged slice (see merge_imputed_slices) carries layers['merge_sq'] = weighted mean of x^2 over the slices it
    # replaces; X is their weighted mean. sum_i w_i (x_i - q)^2 = W (xbar - q)^2 + W (mean(x^2) - xbar^2), so adding
    # 0.5 * W * mean_genes(merge_sq - xbar^2) per spot gives exactly the unmerged cost value.
    cost_offset = None
    for entry in range(num_curr_slices):
        if 'merge_sq' in adata_ip[entry].layers:
            xb = np.asarray(adata_ip[entry].X, dtype=np.float64)
            sq = np.asarray(adata_ip[entry].layers['merge_sq'], dtype=np.float64)
            off = 0.5 * float(adj_wts[entry, 0]) * (sq - xb ** 2).mean(axis=1)           # per spot
            cost_offset = off if cost_offset is None else cost_offset + off
    if cost_offset is not None:
        cost_offset = torch.tensor(cost_offset, dtype=torch.float32, device=device)
    #########################################################

    deconv_op, res1_full, alpha_full = run_adam_softmax_optimization_ms(Bscrna, X1_list, # curr_slice_idx,
                                                 kernel_wt_list, ct_identity, adj_wts,
                                                 res1_init=res1_init,
                                                 V_init=V_init,
                                                 lambda_=par_lambda,
                                                 eta1_=par_eta1,
                                                 max_iter_adam=max_iter_adam,
                                                 par_lr_adam=par_lr_adam, batch_sz=batch_sz,cell_mode=cell_mode, gpu_batch=gpu_batch, cost_offset=cost_offset, early_stop=early_stop,
                                                 ct_props_prior=ct_props_prior)
    
    
    deconv_op = pd.DataFrame(deconv_op, index=all_ctypes, columns=adata_ip[curr_slice_idx].obs.index)    
    return deconv_op, res1_full, alpha_full # , cell_wts # , res1_1, alpha, debug_vars1



def merge_imputed_slices(adata_tgt, X_list, wts):
    """[#2] Replace imputed slices (kernel = identity, i.e. each spot matched only to itself) by one slice.
    X_list: spots x genes arrays, wts: their (normalised) 3D weights. Returns (AnnData, W): X = weighted mean,
    layers['merge_sq'] = weighted mean of X^2 (for the cost constant), W = sum of weights (the merged slice's weight).
    sum_i w_i (x_i - q)^2 = W (xbar - q)^2 + const, so the fit is unchanged."""
    wts = np.asarray(wts, dtype=np.float64)
    W = wts.sum()
    acc = np.zeros(X_list[0].shape, dtype=np.float64); acc2 = np.zeros_like(acc)
    for w, X in zip(wts, X_list):
        X = np.asarray(X, dtype=np.float64)
        acc += w * X; acc2 += w * X * X
    ad = anndata.AnnData(X=(acc / W).astype(np.float32), obs=adata_tgt.obs.copy(), var=adata_tgt.var.copy())
    for key in adata_tgt.obsm.keys():
        ad.obsm[key] = adata_tgt.obsm[key].copy()
    ad.layers['merge_sq'] = acc2 / W
    return ad, W


def keep_top_n_per_column(matrix, keep_top):
    # Create a copy to avoid modifying the original matrix
    result = np.zeros_like(matrix)
    # Process each column individually
    for col in range(matrix.shape[1]):
        col_values = matrix[:, col]
        # If n is less than the number of rows, find the top n indices
        if keep_top < len(col_values):
            # argpartition puts the top n values in the last n positions (unsorted)
            top_n_indices = np.argpartition(col_values, -keep_top)[-keep_top:]
        else:
            # If n exceeds or equals the number of rows, keep all values
            top_n_indices = np.arange(len(col_values))
        # Retain only the top n values in the result
        result[top_n_indices, col] = matrix[top_n_indices, col]

        col_sum = result[:, col].sum()
        if col_sum != 0:
            result[:, col] /= col_sum
    return result