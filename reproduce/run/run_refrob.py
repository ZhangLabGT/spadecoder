#!/usr/bin/env python
"""Deconvolution of the d3 / d4 real slices with the perturbed references of make_refrob_references.py. Spots, settings and
inputs are those of the paper runs; ONLY the reference changes.
  spadecoder  run_realslices_sparse.py settings (code_v2_sparse, multislice, lambda 0, 500 Adam, bw 0.01, K 20, kernel3d 8, cached
              moscot alignment + imputed slices, which do not depend on the reference)          [env spadecoder, GPU]
  tangramsc / tangram   map_cells_to_space defaults, mode cells / clusters, normalised reference  [env cell2location, GPU]
  cell2location  raw reference counts -> RegressionModel().train() defaults; spots x100 -> int; Cell2location().train() default
              epochs on d4, 3000 on d3 (--epochs 3000, as manuscript Fig. 3: cell2location_dec2025_fig3_3k). --stage sig: signatures; --stage fit --slices ..: one file per slice
  tacco       tc.tl.annotate defaults, raw reference counts, spots x100 -> int                      [env spadecoder, CPU]
  card        runCARD_heldout.R, raw reference counts, spots x100 -> int                          [env card_r, CPU]
Output: ref_robustness/<ds>/<tool>/<cond>.pickle {slice: proportions, types x spots, columns sum to 1} (protocol 4)
Usage: python run_refrob.py --tool tacco --dataset d3 --conds full depth50_s0 ..."""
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
import os, sys, time, pickle, argparse, subprocess, tempfile
ap = argparse.ArgumentParser()
ap.add_argument("--tool", required=True, choices=["spadecoder", "tangramsc", "tangram", "cell2location", "tacco", "card"])
ap.add_argument("--dataset", required=True, choices=["d3", "d4"])
ap.add_argument("--conds", nargs="+", required=True)
ap.add_argument("--slices", nargs="+", default=None)
ap.add_argument("--stage", default="both", choices=["sig", "fit", "both"])
ap.add_argument("--epochs", type=int, default=None, help="Cell2location spatial-model max_epochs (default: package default 30000)")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--gpu_batch", type=int, default=128)
ap.add_argument("--out", default=None)
a = ap.parse_args()
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import anndata, scanpy as sc
from scipy.sparse import issparse, csr_matrix
ROOT = DATA_ROOT
BASE = ROOT + f"spadecoder_v2_sims/ref_robustness/{a.dataset}/"
OUT = (a.out or BASE + a.tool) + "/"; os.makedirs(OUT, exist_ok=True)
d, SUF = {"d3": ("dataset1_merfish_moffitt2018", "_normnolog_nov2024_1k"), "d4": ("dataset12_xenium", "_norm1knolog")}[a.dataset]
PK = ROOT + d + "/results/simulations/v2_numaugment_test/pickles/"
T0 = time.time(); log = lambda *x: print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)
dense = lambda x: x.toarray() if issparse(x) else np.asarray(x)
L0 = pickle.load(open(PK + "multi_slice_simulated_sptsz_50_nneigh_10_nbdswaps_2" + SUF + ".pickle", "rb"))["linear_0"][0]
keys = sorted(L0, key=int); ORDER = [str(k) for k in keys]; SL = [L0[k] for k in keys]
SEL = a.slices or ORDER


def dump(o, f):
    tmp = f + f".tmp{os.getpid()}"; pickle.dump(o, open(tmp, "wb"), protocol=4); os.replace(tmp, f)


def prop(df, ad):                                        # spots x types -> types x spots, normalised; plain str labels
    p = pd.DataFrame(np.asarray(df, dtype=float), index=[str(x) for x in df.index], columns=[str(c) for c in df.columns])
    return p.div(p.sum(axis=1), axis=0).T.reindex(columns=list(ad.obs_names))


def counts_spot(ad, genes):
    o = anndata.AnnData(X=csr_matrix((dense(ad.X) * 100).astype(int).astype(np.float32)), obs=pd.DataFrame(index=list(ad.obs_names)),
                        var=pd.DataFrame(index=list(ad.var_names)))
    o.obsm['spatial'] = np.asarray(ad.obsm['spatial'])[:, :2]
    return o[:, genes].copy()


if a.tool == "spadecoder":
    sys.path.insert(0, ROOT)
    import torch
    import spadecoder.code as S, spadecoder.code.processing_for_model as PM
    from spadecoder.code.sparse_ops import ADJ_MIN_3DWT
    from spadecoder.code.sparse_ops import get_variabletranscr_bw_sparse, SparseKernel
    K, dev = 20, S.device; sigma = int(8 / 2) / 2.0
    Pal = pickle.load(open(PK + "moscot_align_sptsz_50_nneigh_10_nbdswaps_2" + SUF + ".pickle", "rb"))
    extra = pickle.load(open(PK + "impute_path_sptsz_50_nneigh_10_nbdswaps_2_parbw_0.01" + SUF + "_moscot_multislice_variabletranscr_numaugment_20.pickle", "rb"))
    KER, _ = get_variabletranscr_bw_sparse(ORDER, SL, list(range(1, 30)), 'multislice', fixed_bw=0.01, Palign_dis=Pal, min_wt=0.0001,
                                           method='moscot', gt_align=False, batch_sz=2, nsim=1000)
    log("kernels done")
for cond in a.conds:
    f = OUT + cond + ".pickle"
    if os.path.exists(f):
        continue
    ref = sc.read(BASE + "refs/" + cond + ".h5ad"); genes = [g for g in ref.var_names]; res = {}
    assert set(genes) == set(SL[0].var_names)
    if a.tool in ("cell2location", "tacco", "card"):
        REF = anndata.AnnData(X=csr_matrix(dense(ref.layers['counts'])), obs=pd.DataFrame({'ct': ref.obs.ct.astype(str).values}, index=list(ref.obs_names)),
                              var=pd.DataFrame(index=genes))
    if a.tool == "spadecoder":
        pf = f + ".partial"; st = pickle.load(open(pf, "rb")) if os.path.exists(pf) else {'sc': {}, 'cluster': {}}
        B, Isc = PM.get_ref_for_spatialloc(ref, 'ct'); cp = PM.get_ct_props_in_ref(ref, B, ct_key='ct')
        Ib = pd.DataFrame(np.eye(len(cp)), index=list(cp.index), columns=list(cp.index)).loc[B.columns, B.columns]
        R = ref.to_df().T
        cm = dict(min_wt=0.0001, renorm=True, bandwidth=0.01, par_lambda=0.0, gpu_batch=a.gpu_batch, max_iter_adam=500, n_spatial_neigh=10,
                  nn_only=True, par_lr_adam=0.01, ct_props=cp, kernel3d_bw_slices=8, gt_align=False, batch_sz=2)
        n = len(ORDER)
        for t, tgt in enumerate(ORDER):
            if tgt in st['sc'] or tgt not in SEL:
                continue
            seq = []
            if t != 0:
                s = ORDER[t - 1]; seq.append(('real', t - 1, s + '_' + tgt)); seq += [('imp', (s, tgt, str(i)), None) for i in range(K)]
            seq.append(('real', t, tgt + '_' + tgt))
            if t != n - 1:
                s = ORDER[t + 1]; seq += [('imp', (s, tgt, str(i)), None) for i in reversed(range(K))]; seq.append(('real', t + 1, s + '_' + tgt))
            sidx = 0 if t == 0 else (len(seq) - 1 if t == n - 1 else int(len(seq) / 2))
            w = np.array([PM.gaussian_kernel_for3d(abs(j - sidx), sigma) for j in range(len(seq))]); w = w / w.sum()
            ads, kers, wts, iX, iw = [], [], [], [], []
            for (kind, pay, kk), wj in zip(seq, w):
                if kind == 'real':
                    if pay != t and wj < ADJ_MIN_3DWT:
                        continue   # real adjacent slice with negligible 3D weight (< 1e-4): dropped (code_v2_sparse default, 2026-12-18)
                    if pay == t:
                        sn = len(ads)
                    ads.append(SL[pay]); wts.append(wj); kers.append(KER[kk].to(dev))
                else:
                    iX.append(extra[pay]); iw.append(wj)
            am, Wm = S.merge_imputed_slices(SL[t], iX, iw); ads.append(am); kers.append(SparseKernel.identity(SL[t].shape[0])); wts.append(Wm)
            wts = torch.tensor(np.array(wts))
            dc, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sn, B, Ib, adj_wts=wts, kernel_wt_list=kers, cell_mode='cluster', **cm)
            ds, _, _ = S.spadecoder_slice_wrapper_ms(list(ads), sn, R, Isc, adata_bulk_init=dc, adj_wts=wts, kernel_wt_list=kers, cell_mode='sc', **cm)
            for k, v in (('sc', ds), ('cluster', dc)):
                v = v.copy(); v.columns = list(SL[t].obs_names); st[k][tgt] = prop(v.T, SL[t])
            log(cond, tgt, "done"); dump(st, pf)
        if set(st['sc']) == set(ORDER):
            dump(st['sc'], f); dump(st['cluster'], OUT + cond + "_clusterfit.pkl"); os.remove(pf)
        continue
    elif a.tool in ("tangram", "tangramsc"):
        import tangram as tg
        for s, ad in zip(ORDER, SL):
            A = anndata.AnnData(X=dense(ref.X).astype(np.float32), obs=pd.DataFrame({'ct': ref.obs.ct.astype(str).values}, index=list(ref.obs_names)), var=pd.DataFrame(index=genes))
            P = anndata.AnnData(X=dense(ad[:, genes].X).astype(np.float32), obs=pd.DataFrame(index=list(ad.obs_names)), var=pd.DataFrame(index=genes))
            tg.pp_adatas(A, P); dv = "cpu" if a.cpu else "cuda:0"
            if a.tool == "tangramsc":
                m = tg.map_cells_to_space(A, P, mode='cells', verbose=False, device=dv)
            else:
                m = tg.map_cells_to_space(A, P, mode='clusters', cluster_label='ct', verbose=False, device=dv)
            res[s] = prop(pd.DataFrame(dense(m.X), index=m.obs['ct'].astype(str).values, columns=list(ad.obs_names)).groupby(level=0).sum().T, ad)
            log(cond, s, "done")
    elif a.tool == "tacco":
        import tacco as tc
        for s, ad in zip(ORDER, SL):
            sp = counts_spot(ad, genes); tc.tl.annotate(sp, REF.copy(), annotation_key='ct', result_key='r'); res[s] = prop(sp.obsm['r'], ad)
        log(cond, "done")
    elif a.tool == "card":
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            pd.DataFrame(dense(REF.X), index=REF.obs_names, columns=genes).to_csv(td + "/scrnaseq_raw.csv")
            pd.DataFrame({'celltype': REF.obs.ct.values}, index=REF.obs_names).to_csv(td + "/scrnaseq_metadata.csv")
            for s, ad in zip(ORDER, SL):
                sp = counts_spot(ad, genes)
                pd.DataFrame(dense(sp.X), index=sp.obs_names, columns=genes).to_csv(td + f"/spot_{s}_counts.csv")
                pd.DataFrame(sp.obsm['spatial'], index=sp.obs_names, columns=['x', 'y']).to_csv(td + f"/spot_{s}_spatialloc.csv")
            r = subprocess.run([ROOT + "../../miniconda3/envs/card_r/bin/Rscript", ROOT + "spadecoder_v2_sims/runCARD_heldout.R", td] + ORDER, capture_output=True, text=True)
            if r.returncode:
                print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(4)
            for s, ad in zip(ORDER, SL):
                p = pd.read_csv(td + f"/spot_{s}_deconvCARD.csv", index_col=0); p.index = p.index.astype(str); res[s] = prop(p, ad)
                if res[s].isna().any().any():
                    log(cond, s, "spots without estimate", int(res[s].isna().any().sum()))
        log(cond, "done")
    else:
        import torch; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
        import cell2location, scvi
        from cell2location.models import RegressionModel, Cell2location
        scvi.settings.seed = 0; kw = dict(accelerator="cpu") if a.cpu else {}
        sf = OUT + cond + "_signatures.csv"
        if a.stage in ("sig", "both") and not os.path.exists(sf):
            r = REF.copy(); RegressionModel.setup_anndata(adata=r, labels_key='ct'); mod = RegressionModel(r); mod.train(**kw); r = mod.export_posterior(r)
            fn = r.uns['mod']['factor_names']; cols = [f'means_per_cluster_mu_fg_{i}' for i in fn]
            sg = (r.varm['means_per_cluster_mu_fg'] if 'means_per_cluster_mu_fg' in r.varm else r.var)[cols].copy(); sg.columns = fn; sg.to_csv(sf + ".tmp"); os.replace(sf + ".tmp", sf)
            log(cond, "signatures done")
        if a.stage == "sig":
            continue
        sg = pd.read_csv(sf, index_col=0)
        for s, ad in zip(ORDER, SL):
            fs = OUT + f"{cond}__slice{s}.pkl"
            if s not in SEL or os.path.exists(fs):
                continue
            it = np.intersect1d(genes, sg.index); sp = counts_spot(ad, list(it)); Cell2location.setup_anndata(sp); t1 = time.time()
            m = Cell2location(sp, cell_state_df=sg.loc[it]); m.train(**({'max_epochs': a.epochs} if a.epochs else {}), **kw)
            sp = m.export_posterior(sp, sample_kwargs=dict({'batch_size': m.adata.n_obs}, **kw))
            p = sp.obsm['means_cell_abundance_w_sf'].copy(); p.columns = [c.replace('meanscell_abundance_w_sf_', '') for c in p.columns]
            dump(prop(p, ad), fs); log(cond, s, f"done, fit {time.time() - t1:.0f}s")
        parts = {s: OUT + f"{cond}__slice{s}.pkl" for s in ORDER}
        if not all(os.path.exists(p) for p in parts.values()):
            continue
        res = {s: pickle.load(open(p, "rb")) for s, p in parts.items()}
    dump(res, f); log("saved", f)
