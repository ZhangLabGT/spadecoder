"""code_v2_sparse: memory/speed rewrite of the neighbourhood kernel + permutation test (same results as code_v2).

code_v2 (get_vartranscrbw_spatial_nbd + permutation_test_local_geary_fixedbw) holds dense
(n_src x n_tgt x n_neigh) kernels and permuted distance matrices, although each target spot j only ever uses
its (up to 30) nearest source spots in expression space. Here the kernel is kept as a neighbour list:

    nbr[m, j]  = index of the m-th nearest source spot of target j (by expression distance Dsq)   (M x n_tgt)
    w[m, j, k] = kernel weight of that spot for neighbourhood size neigh_arr[k]                    (M x n_tgt x K)

with M = max(neigh_arr) (+1 on the same slice, which includes the spot itself). Every quantity of code_v2 is
computed from these entries only:
  * kernel weights: exp(-Dspa^2 / (0.5 * bw * median(Dspa))), entries < min_wt -> 0, column-normalised
    (same slice: / sum, other slice: / (sum + 1e-6)) - exactly the code_v2 formula restricted to its nonzeros.
  * observed Geary C[j, k] = sum_m w[m, j, k] * Dsq[nbr[m, j], j].
  * permutations: the SAME random numbers (torch.rand from a seed-0 generator, drawn in chunks of batch_sz, as
    code/ and code_v2), perm = argsort(rand). code_v2 uses Dsq_perm[i, j] = Dsq[perm[i], j]; on the same slice it
    then moves the value of the diagonal to the first row whose permuted distance is 0 and sets the diagonal to 0.
    Here the permuted value is only looked up at the neighbour rows i = nbr[m, j], with the same two corrections
    (i == j -> 0; i == first zero row of column j -> Dsq[perm[j], j]).
  * p-values, the choice of the largest significant neighbourhood (incl. code_v2's quirk that a p-value exactly
    equal to the cutoff marks the spot significant but selects the LAST neighbourhood size), zeroing of
    non-significant spots and the same-slice "empty column -> 1 on the diagonal" rule.
Memory: O(n_src * n_tgt) for the two distance matrices (instead of O(n_src * n_tgt * 29) plus permutation copies);
permutation work O(nsim * n_tgt * 30) instead of O(nsim * n_src * n_tgt * 29).
Only difference: float summation order (sums over <= 30 entries instead of n_src mostly-zero entries), and
the order of exactly tied expression distances at the neighbourhood boundary (code_v2's argsort is not stable).
"""
import numpy as np
import pandas as pd
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SparseKernel:
    """Column-wise neighbour list of an n_src x n_tgt kernel: column j has nonzeros W[idx[:, j], j] = val[:, j]
    (padding: val == 0). Rows are stored in ascending source index with the zero entries last, which is the order
    in which code_v2's _gather_neighbours visits the nonzeros of a dense column."""

    def __init__(self, idx, val, n_src):
        self.idx, self.val, self.n_src = idx, val, int(n_src)

    @property
    def shape(self):
        return (self.n_src, self.idx.shape[1])

    @classmethod
    def identity(cls, n, dtype=torch.float32, dev=device):
        return cls(torch.arange(n, device=dev).unsqueeze(0), torch.ones((1, n), dtype=dtype, device=dev), n)

    @classmethod
    def from_entries(cls, idx, val, n_src):
        """idx/val: (M, n_tgt) unordered, zeros allowed -> canonical order (ascending index, zeros last)."""
        key = torch.where(val != 0, idx, idx + n_src)                 # zeros sort after every real row
        order = torch.argsort(key, dim=0)
        idx, val = torch.gather(idx, 0, order), torch.gather(val, 0, order)
        keep = int((val != 0).sum(dim=0).max().item()) if val.numel() else 0
        return cls(idx[:max(keep, 1)].contiguous(), val[:max(keep, 1)].contiguous(), n_src)

    def to(self, dev=None, dtype=None):
        return SparseKernel(self.idx.to(dev or self.idx.device),
                            self.val.to(device=dev or self.val.device, dtype=dtype or self.val.dtype), self.n_src)

    def to_dense(self):
        W = torch.zeros(self.shape, dtype=self.val.dtype, device=self.val.device)
        cols = torch.arange(self.idx.shape[1], device=self.idx.device).expand_as(self.idx)
        W[self.idx[self.val != 0], cols[self.val != 0]] = self.val[self.val != 0]
        return W

    def numpy(self):
        return {"idx": self.idx.cpu().numpy(), "val": self.val.cpu().numpy(), "n_src": self.n_src}

    @classmethod
    def from_numpy(cls, d, dev=device):
        return cls(torch.from_numpy(d["idx"]).to(dev), torch.from_numpy(d["val"]).to(dev), d["n_src"])


def _topk_neighbours(Xsrc, Xtgt, M, chunk=2048):
    """Dsq = squared expression distance (n_src x n_tgt, < 1e-10 -> 0, as code_v2) and the M nearest source rows
    of every target column, ascending distance; exact ties ordered by source index (stable)."""
    Dsq = torch.cdist(Xsrc, Xtgt, p=2).pow(2)
    Dsq.masked_fill_(Dsq < 1e-10, 0.0)
    n_tgt = Dsq.shape[1]
    nbr = torch.empty((M, n_tgt), dtype=torch.long, device=Dsq.device)
    for s in range(0, n_tgt, chunk):
        blk = Dsq[:, s:s + chunk]
        # candidates: the M smallest plus everything tied with the M-th value, then a stable sort among them
        kth = torch.topk(blk, M, dim=0, largest=False).values[-1]                    # M-th smallest per column
        cand = blk <= kth.unsqueeze(0)
        if int(cand.sum(dim=0).max().item()) == M:                                    # no ties at the boundary
            v, i = torch.topk(blk, M, dim=0, largest=False, sorted=True)
            nbr[:, s:s + chunk] = _stable_by_value_then_index(v, i)                   # exact ties: ascending index
        else:
            nbr[:, s:s + chunk] = torch.sort(blk, dim=0, stable=True).indices[:M]
    return Dsq, nbr


def _stable_by_value_then_index(v, i):
    """Order rows of (v, i) by value, ties by index (column-wise)."""
    o = torch.argsort(i, dim=0)                       # first by index
    v2, i2 = torch.gather(v, 0, o), torch.gather(i, 0, o)
    o2 = torch.argsort(v2, dim=0, stable=True)        # then stably by value
    return torch.gather(i2, 0, o2)


def get_vartranscrbw_spatial_nbd_sparse(Xarr1, Xarr2, spacoord1, spacoord2, var_nspaneigh, fixed_bw, min_wt,
                                        nsim=1000, pval_cutoff=0.05, Dspa=None, method='moscot', gt_align=False,
                                        batch_sz=2, perm_chunk=64, seed=0):
    """Sparse version of code_v2 get_vartranscrbw_spatial_nbd. Returns (SparseKernel, best_localC, best_neigh,
    best_pvals) - the last three as in code_v2 (numpy, per target spot)."""
    is_same_slice = torch.equal(Xarr1, Xarr2)
    n_tgt, n_src = Xarr2.shape[0], Xarr1.shape[0]
    neigh_arr = torch.tensor(np.minimum(var_nspaneigh, n_src - 1), device=device)
    K = neigh_arr.shape[0]
    sizes = neigh_arr + 1 if is_same_slice else neigh_arr                         # neighbours used per size
    M = int(sizes.max().item())

    Dsq, nbr = _topk_neighbours(Xarr1.to(device), Xarr2.to(device), M)           # (n_src, n_tgt), (M, n_tgt)

    # spatial / alignment distance -> kernel bandwidth (median over the FULL matrix, as code_v2)
    if Dspa is None:
        Dspa = torch.cdist(spacoord1.to(device), spacoord2.to(device), p=2)
        Dspa.masked_fill_(Dspa < 1e-7, 0.0)
        Dspa /= Dspa.max()
    else:
        Dspa = Dspa.to(device)
    tmp_med = torch.median(Dspa)
    cols = torch.arange(n_tgt, device=device).unsqueeze(0).expand(M, n_tgt)
    Dspa_n = Dspa[nbr, cols]                                                     # (M, n_tgt)
    del Dspa
    if gt_align:
        kbw = Dspa_n.clone()
    elif (not is_same_slice) and method == 'slat':
        kbw = torch.exp(-Dspa_n.pow(2))
    else:
        mdis = 0.5 * fixed_bw * tmp_med
        kbw = torch.exp(-Dspa_n.pow(2) / mdis)

    # weights per neighbourhood size: rank m < sizes[k]; < min_wt -> 0; column-normalise
    rank_ok = (torch.arange(M, device=device).unsqueeze(1) < sizes.unsqueeze(0))   # (M, K)
    w = kbw.unsqueeze(-1) * rank_ok.unsqueeze(1)                                    # (M, n_tgt, K)
    w = w.masked_fill(w < min_wt, 0.0)
    if is_same_slice:
        w = w / w.sum(dim=0, keepdim=True)
    else:
        w = w / (w.sum(dim=0, keepdim=True) + 0.000001)

    # observed Geary C
    Dsq_n = Dsq[nbr, cols]                                                          # (M, n_tgt)
    obs_C = torch.einsum('mjk,mj->jk', w, Dsq_n.to(w.dtype))                         # (n_tgt, K)

    # permutation test - same random numbers as code_v2
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    counts = torch.zeros_like(obs_C)
    if is_same_slice:
        zr, zc = (Dsq == 0).nonzero(as_tuple=True)                                  # zero entries (incl. diagonal)
        diag_pos = (nbr == cols)                                                    # neighbour row is the target
    jj = torch.arange(n_tgt, device=device)
    chunk_draws = list(range(0, nsim, batch_sz))
    for g in range(0, len(chunk_draws), max(1, perm_chunk // batch_sz)):
        draws = chunk_draws[g:g + max(1, perm_chunk // batch_sz)]
        rand_vals = torch.cat([torch.rand((min(s + batch_sz, nsim) - s, n_src), generator=gen, device=device)
                               for s in draws], dim=0)
        perm = rand_vals.argsort(dim=1)                                            # (B, n_src)
        B = perm.shape[0]
        pn = perm[:, nbr]                                                          # (B, M, n_tgt) permuted rows
        vals = Dsq[pn, cols.unsqueeze(0).expand(B, M, n_tgt)]                      # Dsq[perm[i], j]
        if is_same_slice:
            # first row i whose permuted distance is 0: min over zero entries (r, j) of perm^-1[r]
            pinv = torch.empty_like(perm)
            pinv.scatter_(1, perm, torch.arange(n_src, device=device).unsqueeze(0).expand(B, n_src))
            izero = torch.full((B, n_tgt), n_src, dtype=torch.long, device=device)
            izero.scatter_reduce_(1, zc.unsqueeze(0).expand(B, -1), pinv[:, zr], reduce='amin')
            diag_val = Dsq[perm[:, jj], jj.unsqueeze(0).expand(B, n_tgt)]          # Dsq[perm[j], j]  (B, n_tgt)
            is_izero = (nbr.unsqueeze(0) == izero.unsqueeze(1))                    # (B, M, n_tgt)
            vals = torch.where(is_izero, diag_val.unsqueeze(1), vals)
            vals = vals.masked_fill(diag_pos.unsqueeze(0), 0.0)
        C_perm = torch.einsum('mjk,bmj->bjk', w, vals.to(w.dtype))                     # (B, n_tgt, K)
        counts += (C_perm <= obs_C.unsqueeze(0)).float().sum(dim=0)
    del Dsq
    pvals = counts / nsim
    obs_C[pvals > pval_cutoff] = 1e20

    # largest significant neighbourhood (code_v2 logic, incl. index -1 -> last size)
    col_idx = torch.arange(K, device=device).unsqueeze(0).expand(n_tgt, K)
    best_nn_idx = col_idx.masked_fill(~(pvals < pval_cutoff), -1).max(dim=1).values
    sig_any = (pvals <= pval_cutoff).any(dim=1)
    best_k = torch.where(best_nn_idx < 0, best_nn_idx + K, best_nn_idx)
    wk = w[:, jj, best_k]                                                          # (M, n_tgt)
    wk[:, ~sig_any] = 0.0
    best_localC = obs_C[jj, best_nn_idx]
    best_pvals = pvals[jj, best_nn_idx]
    best_neigh = neigh_arr[best_nn_idx].clone()
    best_neigh[~sig_any] = 0
    if is_same_slice:                                                              # empty column -> self weight 1
        zero_cols = wk.sum(dim=0) == 0
        if zero_cols.any():
            self_row = diag_pos.float().argmax(dim=0)                              # self is always among the M
            has_self = diag_pos.any(dim=0)
            fix = zero_cols & has_self
            wk[self_row[fix], jj[fix]] = 1.0
            assert bool((zero_cols & ~has_self).sum() == 0), "self not among neighbours"
    ker = SparseKernel.from_entries(nbr, wk, n_src)
    return ker, best_localC.cpu().numpy(), best_neigh.cpu().numpy(), best_pvals.cpu().numpy()


ADJ_MIN_3DWT = 1e-4   # real adjacent slices with a normalised 3D weight below this are dropped (with their LSTA kernel)


def real_adjacent_3d_weight(num_augment, kernel3d_bw_slices, n_slices, curr_pos):
    """Normalised 3D weight of a real adjacent slice in the stack of the slice at position curr_pos, for the runner
    stack [prev real, K imputed, target, K imputed, next real] with Gaussian weights on position index,
    sigma = int(kernel3d_bw_slices / 2) / 2. Weights are symmetric, so the prev and next real slices get the same
    value. Returns 0.0 when the target has no neighbouring slice."""
    has_prev, has_next = curr_pos > 0, curr_pos < n_slices - 1
    if not (has_prev or has_next):
        return 0.0
    K = int(num_augment)
    sigma = int(kernel3d_bw_slices / 2) / 2.0
    n = 1 + (K + 1) * int(has_prev) + (K + 1) * int(has_next)
    sidx = K + 1 if has_prev else 0
    w = np.exp(-0.5 * ((np.arange(n) - sidx) / sigma) ** 2)
    w = w / w.sum()
    return float(w[0] if has_prev else w[-1])


def keep_real_adjacent(num_augment, kernel3d_bw_slices, n_slices, curr_pos, adj_min_3dwt=ADJ_MIN_3DWT):
    """True if the real adjacent slices of the slice at curr_pos carry enough 3D weight to be used
    (weight >= adj_min_3dwt). kernel3d_bw_slices may be a list: the largest bandwidth (largest weight) decides."""
    b3 = max(kernel3d_bw_slices) if np.ndim(kernel3d_bw_slices) else kernel3d_bw_slices
    return real_adjacent_3d_weight(num_augment, b3, n_slices, curr_pos) >= adj_min_3dwt


def get_variabletranscr_bw_sparse(slice_order, slice_list, var_nspaneigh_transcr, mode, fixed_bw=0.01,
                                  Palign_dis=None, min_wt=0.0001, method='moscot', gt_align=False, batch_sz=2,
                                  nsim=1000, num_augment=None, kernel3d_bw_slices=8, adj_min_3dwt=ADJ_MIN_3DWT):
    """Same loop as code_v2 get_variabletranscr_bw (each slice with itself; in multislice mode also with the slice
    above / below as source), returning SparseKernel objects.
    num_augment=None (default): all adjacent kernels are computed, as before. If num_augment is given, the adjacent
    LSTA kernel (and its permutation test) for target slice t is skipped when the real adjacent slice's 3D weight in
    t's stack is < adj_min_3dwt (see keep_real_adjacent); the key is then absent from kernel_all."""
    kernel_all, geary_metric = {}, {}
    for currslice in range(len(slice_order)):
        currslice_idx = slice_order[currslice]
        adata = slice_list[currslice]
        Xarr = torch.tensor(adata.X).to(device)
        spacoord = torch.tensor(adata.obsm['spatial'])
        k, c, nb, pv = get_vartranscrbw_spatial_nbd_sparse(Xarr, Xarr, spacoord, spacoord, var_nspaneigh_transcr,
                                                           fixed_bw, min_wt, nsim=nsim, batch_sz=batch_sz)
        key = str(currslice_idx) + '_' + str(currslice_idx)
        kernel_all[key] = k
        geary_metric[key] = pd.DataFrame({'gearyc': c, 'neigh': nb, 'is_sig': pv}, index=list(range(adata.shape[0])))
        if mode == 'multislice' and (num_augment is None or
                                     keep_real_adjacent(num_augment, kernel3d_bw_slices, len(slice_order), currslice,
                                                        adj_min_3dwt)):
            for other_slice_idx in range(len(slice_order)):
                if other_slice_idx not in [currslice - 1, currslice + 1]:
                    continue
                other_slice = slice_order[other_slice_idx]
                adata_other = slice_list[other_slice_idx]
                Xo = torch.tensor(adata_other.X).to(device)
                so = torch.tensor(adata_other.obsm['spatial'])
                Dspa = torch.from_numpy(Palign_dis[(str(other_slice), str(currslice_idx))])
                k, c, nb, pv = get_vartranscrbw_spatial_nbd_sparse(Xo, Xarr, so, spacoord, var_nspaneigh_transcr,
                                                                   fixed_bw, min_wt, nsim=nsim, Dspa=Dspa,
                                                                   method=method, gt_align=gt_align,
                                                                   batch_sz=2)       # code_v2: default batch_sz here
                key = str(other_slice) + '_' + str(currslice_idx)
                kernel_all[key] = k
                geary_metric[key] = pd.DataFrame({'gearyc': c, 'neigh': nb, 'is_sig': pv},
                                                 index=list(range(adata.shape[0])))
    return kernel_all, geary_metric
