#!/usr/bin/env python
"""SpaDecoder runtime / memory figures (code_v2_sparse timing study, datasets/spadecoder_timing/results/).
One run per setting, GPU 2 (A6000, shared), K=20 / 1000 spots / 4 sections / nsim 1000 unless varied.
Fit memory = max torch.cuda.max_memory_reserved over stages; alignment memory = nvidia-smi this-run GPU MiB (alignment).
Plots (png + pdf each) -> ../supp_timing/
  timing_stages_default        stage times, 1000 spots x 4 sections
  timing_stages_thymus         stage times, thymus real data (4 Visium sections)
  timing_vs_spots              stage times vs spots per section (log-log)
  memory_vs_spots              peak GPU memory vs spots per section
  timing_vs_sections           stage times vs number of sections
  memory_vs_sections           peak GPU memory vs number of sections
  timing_vs_K                  stage times vs imputed slices per side K
  kernel_vs_nsim               LSTA kernel stage time vs permutations
  timing_dense_vs_sparse       thymus: dense code_v2 vs sparse, per stage (verification runs)"""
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
import os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
R = DATA_ROOT + "spadecoder_timing/results/"
OUT = FIGS_ROOT + "supp_timing/"
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
INK, MUTED, GRID = '#222222', '#666666', '#E3E3E3'
STAGES = [('fit_sc', 'Single-cell fit', '#1F4E8C'), ('fit_cluster', 'Cluster fit', '#7FA7D9'),
          ('align', 'Alignment', '#E0A33A'), ('imp_stack', 'Imputation + stack build', '#2E8B6E'),
          ('kernel', 'LSTA kernel', '#B5446E'), ('load', 'Loading + setup', '#8C8C8C')]
SC = {k: c for k, _, c in STAGES}; SL = {k: l for k, l, _ in STAGES}


def summarise(d):
    d = d[d.status == 'ok'] if 'status' in d else d
    s = d.groupby('stage').seconds.sum()
    g = lambda *k: float(sum(s.get(x, 0.0) for x in k))
    out = dict(fit_sc=g('fit_sc'), fit_cluster=g('fit_cluster'), align=g('alignment', 'alignment_overhead'),
               imp_stack=g('imputation', 'stack_build'), kernel=g('kernel'),
               load=g('load_scrna', 'load_spatial', 'reference', 'data_construction', 'save'))
    out['total'] = float(s.sum())
    out['mem_fit'] = float(d.peak_torch_reserved_GB.max())
    out['mem_align'] = float(d.loc[d.stage == 'alignment', 'this_run_gpu_MiB_max'].max()) / 1024
    r = d.iloc[0]
    out.update(spots=int(r.n_spots), slices=int(r.n_slices), K=int(r.num_augment), nsim=int(r.nsim))
    return out


T = pd.DataFrame([dict(summarise(pd.read_csv(f)), file=os.path.basename(f)) for f in sorted(glob.glob(R + 'runs/*.csv'))])
T.to_csv(OUT + 'timing_summary.csv', index=False)
full = T[T.fit_sc > 0]
syn = full[full.spots > 0]
sel = lambda **kw: syn[np.logical_and.reduce([syn[k] == v for k, v in kw.items()])]


def save(fig, name):
    for ext, dpi in [('png', 400), ('pdf', 1200)]:
        fig.savefig(OUT + name + '.' + ext, dpi=dpi, bbox_inches='tight')
    plt.close(fig); print('saved', name)


def fmt_s(v):
    return f'{v:,.0f} s' if v >= 10 else (f'{v:.1f} s' if v >= 1 else f'{v:.2f} s')


def stage_bars(row, title, name):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    keys = [k for k, _, _ in STAGES]; vals = np.array([row[k] for k in keys]); y = np.arange(len(keys))[::-1]
    ax.barh(y, vals, color=[SC[k] for k in keys], height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v * 1.15, yi, f'{fmt_s(v)}  ({100 * v / row["total"]:.2g}%)', va='center', fontsize=10.5, color=INK)
    ax.set_xscale('log'); ax.set_xlim(0.05, row['total'] * 12)
    ax.set_yticks(y); ax.set_yticklabels([SL[k] for k in keys]); ax.tick_params(axis='y', length=0)
    ax.xaxis.grid(True, color=GRID, which='major'); ax.set_axisbelow(True)
    ax.set_xlabel('Time (s, log scale)')
    ax.set_title(f'{title}\ntotal {row["total"]:,.0f} s ({row["total"] / 60:.1f} min), peak GPU memory {row["mem_fit"]:.1f} GB',
                 loc='left', fontsize=12, color=INK)
    save(fig, name)


def stage_lines(df, x, xlabel, title, name, logx=False, xticks=None):
    df = df.sort_values(x)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(df[x], df['total'], color=INK, linewidth=2.2, marker='o', markersize=7, label='Total')
    for k, l, c in STAGES[:5]:
        ax.plot(df[x], df[k], color=c, linewidth=2, marker='o', markersize=6, label=l)
    ax.set_yscale('log')
    if logx: ax.set_xscale('log')
    if xticks is not None:
        ax.set_xticks(xticks); ax.set_xticklabels([f'{v:,}' for v in xticks]); ax.minorticks_off()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.grid(True, color=GRID, which='major'); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel); ax.set_ylabel('Time (s, log scale)')
    last = df.iloc[-1]
    ax.annotate(f'{last["total"]:,.0f} s\n({last["total"] / 60:.1f} min)', (last[x], last['total']), xytext=(8, 0),
                textcoords='offset points', va='center', fontsize=10, color=INK)
    ax.set_title(title, loc='left', fontsize=12, color=INK)
    ax.legend(loc='upper left', bbox_to_anchor=(1.12, 1), frameon=False, fontsize=10.5)
    save(fig, name)


def memory_lines(df, x, xlabel, title, name, logx=False, xticks=None):
    df = df.sort_values(x)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for col, lab, c in [('mem_fit', 'Fit (peak reserved)', '#1F4E8C'), ('mem_align', 'Alignment', '#E0A33A')]:
        ax.plot(df[x], df[col], color=c, linewidth=2.2, marker='o', markersize=7, label=lab)
        for xi, v in zip(df[x], df[col]):
            ax.annotate(f'{v:.1f}', (xi, v), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=9.5, color=INK)
    if logx: ax.set_xscale('log')
    if xticks is not None:
        ax.set_xticks(xticks); ax.set_xticklabels([f'{v:,}' for v in xticks]); ax.minorticks_off()
    ax.set_ylim(0, df[['mem_fit', 'mem_align']].values.max() * 1.18)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel); ax.set_ylabel('Peak GPU memory (GB)')
    ax.set_title(title, loc='left', fontsize=12, color=INK); ax.legend(frameon=False, fontsize=10.5)
    save(fig, name)


stage_bars(sel(spots=1000, slices=4, K=20, nsim=1000).iloc[0], 'Default: 1,000 spots × 4 sections, K = 20', 'timing_stages_default')
stage_bars(full[full.spots == 0].iloc[0], 'Thymus (4 Visium sections, 1,162–1,757 spots), K = 20', 'timing_stages_thymus')
sp = sel(slices=4, K=20, nsim=1000); spt = sorted(sp.spots)
stage_lines(sp, 'spots', 'Spots per section (log scale)', 'Runtime vs spots per section (4 sections, K = 20)', 'timing_vs_spots', logx=True, xticks=spt)
memory_lines(sp, 'spots', 'Spots per section (log scale)', 'Peak GPU memory vs spots per section (4 sections, K = 20)', 'memory_vs_spots', logx=True, xticks=spt)
sl = sel(spots=1000, K=20, nsim=1000)
stage_lines(sl, 'slices', 'Number of sections', 'Runtime vs number of sections (1,000 spots, K = 20)', 'timing_vs_sections', xticks=sorted(sl.slices))
memory_lines(sl, 'slices', 'Number of sections', 'Peak GPU memory vs number of sections (1,000 spots, K = 20)', 'memory_vs_sections', xticks=sorted(sl.slices))
kk = sel(spots=1000, slices=4, nsim=1000)
stage_lines(kk, 'K', 'Imputed slices per side (K)', 'Runtime vs K (1,000 spots × 4 sections)', 'timing_vs_K', xticks=sorted(kk.K))

ns = T[(T.spots == 1000) & (T.slices == 4) & (T.K == 20)].sort_values('nsim')
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(ns.nsim, ns.kernel, color=SC['kernel'], linewidth=2.2, marker='o', markersize=7)
for xi, v in zip(ns.nsim, ns.kernel):
    ax.annotate(f'{v:.2f} s', (xi, v), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=10, color=INK)
ax.set_xscale('log'); ax.set_xticks(list(ns.nsim)); ax.set_xticklabels([f'{v:,}' for v in ns.nsim]); ax.minorticks_off()
ax.set_ylim(0, ns.kernel.max() * 1.35); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_xlabel('LSTA permutations (nsim, log scale)'); ax.set_ylabel('Kernel stage time (s)')
ax.set_title('LSTA kernel time vs permutations (1,000 spots × 4 sections)', loc='left', fontsize=12, color=INK)
save(fig, 'kernel_vs_nsim')

V = {lab: summarise(pd.read_csv(R + f'verify/timing_verify_{f}_real.csv')) for lab, f in [('Sparse (adjacent pairs)', 'sparse'), ('Dense code_v2 (all pairs)', 'v2')]}
keys = [k for k, _, _ in STAGES]; y = np.arange(len(keys))[::-1]
fig, ax = plt.subplots(figsize=(8, 4.4))
for off, (lab, c) in zip([0.18, -0.18], [('Sparse (adjacent pairs)', '#1F4E8C'), ('Dense code_v2 (all pairs)', '#A6A6A6')]):
    vals = np.array([max(V[lab][k], 0) for k in keys])
    ax.barh(y + off, np.maximum(vals, 1e-3), height=0.34, color=c,
            label=f'{lab}: total {V[lab]["total"]:,.0f} s, peak {V[lab]["mem_fit"]:.1f} GB')
    for yi, v in zip(y + off, vals):
        ax.text(max(v, 1e-3) * 1.15, yi, fmt_s(v) if v > 0 else '<0.01 s', va='center', fontsize=9.5, color=INK)
ax.set_xscale('log'); ax.set_xlim(0.05, 6000)
ax.set_yticks(y); ax.set_yticklabels([SL[k] for k in keys]); ax.tick_params(axis='y', length=0)
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel('Time (s, log scale)')
ax.set_title('Thymus (4 sections): sparse vs dense implementation', loc='left', fontsize=12, color=INK)
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), frameon=False, fontsize=10)
save(fig, 'timing_dense_vs_sparse')
