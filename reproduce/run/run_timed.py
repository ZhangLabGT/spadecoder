#!/usr/bin/env python
"""SpaDecoder timing run: ONE setting, every pipeline stage timed separately (wall clock, after
torch.cuda.synchronize), peak GPU memory per stage, and what else was running on the GPU during each stage.

Pipeline = thymus Visium multi-slice V2 run (dataset11, code_v2 settings: lambda 0, 500 iterations, log-init,
variabletranscr kernel, moscot, K imputed slices merged into one slice per side [code_fast #2]).
  --impl v2      dense code_v2 (dense kernels, all S(S-1) moscot pairs) - NOT available in this repository (the
                 dense-vs-sparse timings were run with the earlier code_v2 package); kept for reference, refuses to run
  --impl sparse  spadecoder.code (neighbour-list kernels, neighbouring moscot pairs only)
The moscot alignment runs in a subprocess in the CUDA-JAX env (spadecoder_jaxgpu) for both impls
(--align_env cpu: the spadecoder env, JAX on CPU - only for the one CPU-vs-GPU alignment comparison).

Data (--n_spots 0 = the 4 real sections unchanged, used to verify against the finished V2 thymus run):
  slice s = thymus section s mod 4 (16,17,18,19 pcw); n_spots below the section size -> random subset;
  above -> copies of the section tiled side by side (expression x (1 + 1% noise) so copies are not exact
  duplicates), then a random subset; coordinates rescaled to [0,1] as the runner does. Gene panel (1141) and the
  scRNA reference (34,798 cells, 12 types) are fixed.
Stages (rows of the CSV): load_scrna, load_spatial, reference, [data_construction - not SpaDecoder], alignment
(solve time inside the subprocess) + alignment_overhead (JAX start-up, data transfer), kernel, imputation,
stack_build, fit_cluster[target], fit_sc[target], save.
A stage that runs out of GPU memory is recorded as OOM and the run stops there.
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
import os, sys, time, json, pickle, argparse, subprocess, threading, tempfile, functools, traceback
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--impl", choices=["v2", "sparse"], default="sparse")
ap.add_argument("--n_spots", type=int, default=1000, help="spots per slice; 0 = real sections unchanged")
ap.add_argument("--n_slices", type=int, default=4)
ap.add_argument("--num_augment", type=int, default=20)
ap.add_argument("--nsim", type=int, default=1000)
ap.add_argument("--gpu_batch", type=int, default=128)
ap.add_argument("--fit_targets", default="all", help="'all' or comma list of target slice indices to fit")
ap.add_argument("--align_env", default="jaxgpu", choices=["jaxgpu", "cpu"])
ap.add_argument("--tag", default="")
ap.add_argument("--out_csv", required=True)
ap.add_argument("--save_dir", default="", help="if set, save deconv/kernel/alignment for verification")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stop_after", default="", help="e.g. kernel: stop after that stage (permutation sweep)")
a = ap.parse_args()

ROOT = DATA_ROOT
D = ROOT + "dataset11_thymus_curated_TECsubsets/"
ENVS = ENVS_ROOT
KEY = "cell_type_level_0_episub"
sys.path.insert(0, ROOT)
import torch
if a.impl == "v2":
    raise SystemExit("--impl v2 needs the dense code_v2 package, which is not part of this repository; use --impl sparse")
    import spadecoder.code as S
    import spadecoder.code.processing_for_model as PM
    ADJ_MIN_3DWT = 1e-4   # same rule as code_v2_sparse.sparse_ops.ADJ_MIN_3DWT
else:
    import spadecoder.code as S
    from spadecoder.code.sparse_ops import ADJ_MIN_3DWT
    import spadecoder.code.processing_for_model as PM
    from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
import scanpy as sc
dev = S.device
PHYS_GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
RUN_ID = f"{a.impl}_spots{a.n_spots}_slices{a.n_slices}_K{a.num_augment}_nsim{a.nsim}{a.tag}"
MYPIDS = {os.getpid()}


# ------------------------------------------------------------------ GPU sampler (what else is running)
class GpuSampler(threading.Thread):
    """Every `every` s: GPU utilisation, used memory, and the compute processes on the GPU (pid, user, MiB)."""
    def __init__(self, every=3.0):
        super().__init__(daemon=True); self.every = every; self.reset(); self.stop_flag = False
        self.uuid = subprocess.run(["nvidia-smi", "-i", PHYS_GPU, "--query-gpu=uuid", "--format=csv,noheader"],
                                   capture_output=True, text=True).stdout.strip()

    def reset(self):
        self.util, self.mem, self.others, self.mine = [], [], {}, 0

    def run(self):
        while not self.stop_flag:
            try:
                q = subprocess.run(["nvidia-smi", "-i", PHYS_GPU, "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
                u, m = [float(x) for x in q.strip().split(",")]
                apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                       "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
                mine = 0
                for line in apps.strip().splitlines():
                    g, pid, mem = [x.strip() for x in line.split(",")]
                    if g != self.uuid:
                        continue
                    pid, mem = int(pid), float(mem)
                    if pid in MYPIDS:
                        mine += mem; continue
                    if pid not in self.others:
                        try:
                            user = subprocess.run(["ps", "-o", "user=,comm=", "-p", str(pid)], capture_output=True,
                                                  text=True).stdout.strip() or "?"
                        except Exception:
                            user = "?"
                        self.others[pid] = [user, mem]
                    self.others[pid][1] = max(self.others[pid][1], mem)
                self.util.append(u); self.mem.append(m); self.mine = max(self.mine, mine)
            except Exception:
                pass
            time.sleep(self.every)

    def summary(self):
        return dict(gpu_util_mean=float(np.mean(self.util)) if self.util else np.nan,
                    gpu_util_max=float(np.max(self.util)) if self.util else np.nan,
                    gpu_mem_used_max_MiB=float(np.max(self.mem)) if self.mem else np.nan,
                    this_run_gpu_MiB_max=self.mine,
                    other_procs=";".join(f"{pid}:{u}:{int(m)}MiB" for pid, (u, m) in sorted(self.others.items())),
                    n_other_procs=len(self.others))


sampler = GpuSampler(); sampler.start()
rows = []


def record(stage, seconds, status="ok", extra=None):
    torch.cuda.synchronize()
    r = dict(run_id=RUN_ID, impl=a.impl, n_spots=a.n_spots, n_slices=a.n_slices, num_augment=a.num_augment,
             nsim=a.nsim, gpu_batch=a.gpu_batch, stage=stage, seconds=round(seconds, 3), status=status,
             peak_torch_alloc_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3),
             peak_torch_reserved_GB=round(torch.cuda.max_memory_reserved() / 1e9, 3),
             gpu=PHYS_GPU, host=os.uname().nodename, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    r.update(sampler.summary())
    if extra:
        r.update(extra)
    rows.append(r)
    pd.DataFrame(rows).to_csv(a.out_csv, index=False)          # rewritten after every stage (partial runs kept)
    print(f"[{RUN_ID}] {stage:<22} {status:<4} {seconds:9.2f}s  peak {r['peak_torch_alloc_GB']:.2f} GB  "
          f"other procs on GPU: {r['n_other_procs']} (util mean {r['gpu_util_mean']:.0f}%)", flush=True)


class Stage:
    def __init__(self, name, extra=None):
        self.name, self.extra = name, extra or {}

    def __enter__(self):
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        sampler.reset(); self.t = time.time(); return self

    def __exit__(self, et, ev, tb):
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        sec = time.time() - self.t
        if et is None:
            record(self.name, sec, "ok", self.extra); return False
        oom = isinstance(ev, torch.cuda.OutOfMemoryError) or "out of memory" in str(ev).lower() \
            or "RESOURCE_EXHAUSTED" in str(ev)
        record(self.name, sec, "OOM" if oom else "ERROR", dict(self.extra, error=str(ev)[:300]))
        traceback.print_exception(et, ev, tb)
        sampler.stop_flag = True
        sys.exit(3 if oom else 4)


# ------------------------------------------------------------------ preprocessing
with Stage("load_scrna"):
    adata_scrna = sc.read(D + "data/scRNA_norm.h5ad")
with Stage("load_spatial"):
    spa = pickle.load(open(D + "data/spatial_norm.pickle", "rb"))
with Stage("reference"):
    Bbulk, ct_identity_sc = PM.get_ref_for_spatialloc(adata_scrna, KEY)
    ct_props = PM.get_ct_props_in_ref(adata_scrna, Bbulk, ct_key=KEY)
    ct_identity_bulk = pd.DataFrame(np.diag(np.ones(ct_props.shape[0])), index=list(ct_props.index),
                                    columns=list(ct_props.index)).loc[Bbulk.columns, Bbulk.columns]
    adata_sc_df = adata_scrna.to_df().T

SECTIONS = ['16thpcw', '17thpcw', '18thpcw', '19thpcw']
rng = np.random.default_rng(a.seed)


def runner_prep(ad):
    """as run_dataset_spadecoder_V2.py: coordinates to [0,1] if outside, dense X"""
    xy = ad.obsm['spatial']
    if xy.max() > 1.0 or xy.min() < 0.0:
        ad.obsm['spatial'] = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0))
    if sp_issparse(ad.X):
        ad.X = ad.X.toarray()
    return ad


from scipy.sparse import issparse as sp_issparse
import anndata
with Stage("data_construction"):
    slice_list = []
    for s in range(a.n_slices):
        base = spa[SECTIONS[s % 4]]
        Xb = base.X.toarray() if sp_issparse(base.X) else np.asarray(base.X)
        xyb = np.asarray(base.obsm['spatial'], dtype=np.float64)
        nb = Xb.shape[0]
        if a.n_spots == 0:
            ad = base.copy()
        else:
            n_tiles = int(np.ceil(a.n_spots / nb)); ncol = int(np.ceil(np.sqrt(n_tiles)))
            Xs, xys = [], []
            span = xyb.max(0) - xyb.min(0)
            for t in range(n_tiles):
                Xt = Xb if t == 0 else np.clip(Xb * (1 + 0.01 * rng.standard_normal(Xb.shape)), 0, None)
                Xs.append(Xt.astype(np.float32))
                xys.append(xyb + np.array([(t % ncol) * span[0] * 1.05, (t // ncol) * span[1] * 1.05]))
            Xa, xya = np.vstack(Xs), np.vstack(xys)
            keep = np.sort(rng.choice(Xa.shape[0], a.n_spots, replace=False))
            ad = anndata.AnnData(X=Xa[keep], var=base.var[[]].copy())
            ad.obs_names = [f"s{s}_spot{i}" for i in range(a.n_spots)]
            ad.obsm['spatial'] = xya[keep]
        slice_list.append(runner_prep(ad))
    slice_order = [str(i) for i in range(a.n_slices)] if a.n_spots else SECTIONS[:a.n_slices]
    n_per_slice = [x.shape[0] for x in slice_list]
print("spots per slice:", n_per_slice, flush=True)

# ------------------------------------------------------------------ alignment (subprocess, CUDA JAX)
torch.cuda.empty_cache()
with tempfile.TemporaryDirectory(dir=DATA_ROOT + "spadecoder_timing/tmp") as td:
    pin, pout = td + "/in.pickle", td + "/out.pickle"
    t0 = time.time()
    with open(pin, "wb") as h:
        pickle.dump({"slice_order": slice_order, "slice_list": slice_list, "fixnans": a.n_spots != 0,
                     "all_pairs": a.impl == "v2"}, h, protocol=pickle.HIGHEST_PROTOCOL)
    py = ENVS + ("spadecoder_jaxgpu" if a.align_env == "jaxgpu" else "spadecoder") + "/bin/python"
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest")  # no TF32
    if a.align_env == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""; env["JAX_PLATFORMS"] = "cpu"
    sampler.reset(); torch.cuda.reset_peak_memory_stats()
    proc = subprocess.Popen([py, REPO_CODE + "align_pairs.py", pin, pout], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    MYPIDS.add(proc.pid)
    log = proc.communicate()[0]
    wall = time.time() - t0
    if proc.returncode != 0 or not os.path.exists(pout):
        oom = "RESOURCE_EXHAUSTED" in log or "out of memory" in log.lower()
        record("alignment", wall, "OOM" if oom else "ERROR", dict(error=log[-300:]))
        print(log[-3000:]); sys.exit(3 if oom else 4)
    res = pickle.load(open(pout, "rb"))
    n_pairs = len(res["Palign_dis"])
    record("alignment", res["seconds"], extra=dict(n_pairs=n_pairs, jax_devices=res["jax_devices"]))
    record("alignment_overhead", wall - res["seconds"], extra=dict(n_pairs=n_pairs))
    Palign_dis, Palign_orig = res["Palign_dis"], res["Palign_orig"]
    del res

# ------------------------------------------------------------------ kernel (incl. permutation test)
neigh = list(range(1, 30))
with Stage("kernel"):
    if a.impl == "v2":
        # code_v2 has no nsim argument on this path: set the default of the inner function (1000 in code_v2)
        PM.get_vartranscrbw_spatial_nbd = functools.partial(PM.get_vartranscrbw_spatial_nbd.func
                                                            if isinstance(PM.get_vartranscrbw_spatial_nbd, functools.partial)
                                                            else PM.get_vartranscrbw_spatial_nbd, nsim=a.nsim)
        kernel_all, geary = PM.get_variabletranscr_bw(slice_order, slice_list, neigh, 'multislice', fixed_bw=0.01,
                                                      Palign_dis=Palign_dis, min_wt=0.0001, method='moscot', batch_sz=2)
    else:
        kernel_all, geary = get_variabletranscr_bw_sparse(slice_order, slice_list, neigh, 'multislice', fixed_bw=0.01,
                                                          Palign_dis=Palign_dis, min_wt=0.0001, method='moscot',
                                                          batch_sz=2, nsim=a.nsim)

if a.stop_after == "kernel":
    sampler.stop_flag = True; print(f"[{RUN_ID}] DONE (stopped after kernel)", flush=True); sys.exit(0)

# ------------------------------------------------------------------ imputation
with Stage("imputation"):
    extra_slices = PM.impute_slices(Palign_orig, slice_list, slice_order, num_mid=a.num_augment, chunk_size=500)

# ------------------------------------------------------------------ slice stack (merged imputed slices)
with Stage("stack_build"):
    sigma = int(8 / 2) / 2.0                                           # kernel3d_bw_slices = 8
    stacks = {}
    eye = {}
    for t in range(a.n_slices):
        tgt = slice_order[t]; seq = []
        if t != 0:
            src = slice_order[t - 1]
            seq.append(('real', t - 1, src + '_' + tgt)); seq += [('imp', (src, tgt, str(i)), None) for i in range(a.num_augment)]
        seq.append(('real', t, tgt + '_' + tgt))
        if t != a.n_slices - 1:
            src = slice_order[t + 1]
            seq += [('imp', (src, tgt, str(i)), None) for i in reversed(range(a.num_augment))]
            seq.append(('real', t + 1, src + '_' + tgt))
        sidx = 0 if t == 0 else (len(seq) - 1 if t == a.n_slices - 1 else int(len(seq) / 2))
        w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
        n_t = slice_list[t].shape[0]
        if n_t not in eye:
            eye[n_t] = torch.eye(n_t).to(dev) if a.impl == "v2" else SparseKernel.identity(n_t)
        ads, kers, wts, imp_X, imp_w = [], [], [], [], []
        for (kind, pay, kkey), wj in zip(seq, w):
            if kind == 'real':
                if pay != t and wj < ADJ_MIN_3DWT:
                    continue   # real adjacent slice with negligible 3D weight (< 1e-4): dropped (code_v2_sparse default, 2026-12-18)
                if pay == t:
                    sidx_new = len(ads)
                ads.append(slice_list[pay]); wts.append(wj)
                kers.append(torch.from_numpy(kernel_all[kkey]).to(dev) if a.impl == "v2" else kernel_all[kkey].to(dev))
            else:
                imp_X.append(extra_slices[pay]); imp_w.append(wj)
        if imp_X:
            ad_m, Wm = S.merge_imputed_slices(slice_list[t], imp_X, imp_w)
            ads.append(ad_m); kers.append(eye[n_t]); wts.append(Wm)
        stacks[t] = (ads, kers, torch.tensor(np.array(wts)), sidx_new)
    del extra_slices

# ------------------------------------------------------------------ fits
targets = range(a.n_slices) if a.fit_targets == "all" else [int(x) for x in a.fit_targets.split(",")]
common = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500,
              n_spatial_neigh=10, nn_only=True, par_lr_adam=0.01, ct_props=ct_props, kernel3d_bw_slices=8,
              gt_align=False)
deconv_cl, deconv_sc = {}, {}
for t in targets:
    ads, kers, wts, sidx = stacks[t]
    with Stage("fit_cluster", dict(target=t, n_stack=len(ads))):
        deconv_cl[slice_order[t]], _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, Bbulk, ct_identity_bulk,
                                                                        adj_wts=wts, kernel_wt_list=kers,
                                                                        cell_mode='cluster', **common)
    with Stage("fit_sc", dict(target=t, n_stack=len(ads))):
        deconv_sc[slice_order[t]], res1, _ = S.spadecoder_slice_wrapper_ms(list(ads), sidx, adata_sc_df, ct_identity_sc,
                                                                           adata_bulk_init=deconv_cl[slice_order[t]],
                                                                           adj_wts=wts, kernel_wt_list=kers,
                                                                           cell_mode='sc', **common)
        del res1

# ------------------------------------------------------------------ save
with Stage("save"):
    out = a.save_dir or (ROOT + "spadecoder_timing/tmp")
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/deconv_{RUN_ID}.pickle", "wb") as h:
        pickle.dump({"sc": deconv_sc, "cluster": deconv_cl}, h, protocol=pickle.HIGHEST_PROTOCOL)
    if a.save_dir:
        kd = {k: (v if a.impl == "v2" else v.numpy()) for k, v in kernel_all.items()}
        with open(f"{out}/kernel_align_{RUN_ID}.pickle", "wb") as h:
            pickle.dump({"kernel": kd, "geary": geary, "Palign_dis": Palign_dis, "Palign_orig": Palign_orig}, h,
                        protocol=pickle.HIGHEST_PROTOCOL)
    else:
        os.remove(f"{out}/deconv_{RUN_ID}.pickle")
sampler.stop_flag = True
print(f"[{RUN_ID}] DONE", flush=True)
