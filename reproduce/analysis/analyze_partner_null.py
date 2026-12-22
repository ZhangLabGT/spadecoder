#!/usr/bin/env python
"""Multi-slice gain split into 'more weight on the spot itself' (self control) and 'adjacent slice information' (multi vs self / shuffled)."""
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
import os
H = _os.path.join(_REPO, 'reproduce', 'figures') + '/'
exec(open(H+'make_correct_dom_single_vs_multi.py').read().split("\nrows = []")[0].replace('os.path.abspath(__file__)',"'"+H+"x'"))
from scipy.spatial import cKDTree
rng=np.random.default_rng(0)
for name,ds,suf,_ in REALS:
    truth,res=load(ds,suf,True); b=D+ds+'/results/simulations/'
    PL=one(b+f'v2_numaugment_test/pickles/moscot_alignorig_{B}{suf}.pickle')
    R={'single':res['SpaDecoder-SingleSlice'],'multi':res['SpaDecoder']}
    if 'xenium' in ds: R['multi']=one(b+'v2_sparse_default/deconv_multislice_variabletranscr_*bw_slices_8_num_augment_20_nspatialneigh_10_*_sc.pickle')
    ks=sorted([k[0] for k in truth],key=int)
    for m in ('self','shuffled'):
        f=b+f'partner_null/{m}.pickle'
        if os.path.exists(f):
            z=pickle.load(open(f,'rb'))
            if all(k in z for k in ks): R[m]={k:{0:z[k]} for k in ks}
    ty=sorted(R['single'][ks[0]][0].index); T={}
    for k in ks: g=truth[(k,0)].obs.reindex(columns=ty,fill_value=0.).astype(float).values; T[k]=g/g.sum(1,keepdims=True)
    g=np.concatenate([T[k] for k in ks]); sec=np.concatenate([np.full(len(T[k]),i) for i,k in enumerate(ks)]); G=[];P=[]
    for i,k in enumerate(ks):
        xy=np.asarray(truth[(k,0)].obsm['spatial'])[:,:2]; G.append(T[k][cKDTree(xy).query(xy,k=9)[1][:,1:]].mean(1))
        ps=[(lambda p:(p/p.sum(0)).T@T[ks[q]])(np.asarray(PL[(ks[q],k)],float)) for q in (i-1,i+1) if 0<=q<len(ks)]; P.append(np.mean(ps,0))
    G,P=np.concatenate(G),np.concatenate(P)
    Z={m:np.concatenate([(lambda z:(z/z.sum()).T.values)(R[m][k][0].loc[ty]) for k in ks]) for m in R}
    e={m:np.sqrt(((Z[m]-g)**2).sum(1)) for m in Z}; s=e['single']
    print('\n=====',name,{m:round(v.mean()/np.sqrt(len(ty)),5) for m,v in e.items()})
    for m in Z:
        if m=='single': continue
        print(f'{m}: RMSE drop vs single {100*(1-e[m].mean()/s.mean()):.2f}%  per-section',[round(100*(1-e[m][sec==i].mean()/s[sec==i].mean()),1) for i in range(len(ks))])
    nulls=[m for m in ('self','shuffled') if m in Z]
    for m in nulls:
        d=e[m]-e['multi']; bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
        print(f'multi better than {m}: {100*d.mean()/s.mean():.2f}% of single RMSE, CI',np.round(100*np.percentile(bs,[2.5,97.5])/s.mean(),2),'spots better',round(100*(d>0).mean(),1),'% sections',sum(d[sec==i].mean()>0 for i in range(len(ks))),'/',len(ks))
    print(pd.DataFrame([[t]+[np.corrcoef(Z[m][:,j],g[:,j])[0,1] for m in Z] for j,t in enumerate(ty)],columns=['corr']+list(Z)).round(3).to_string(index=False))
    hin=np.sqrt(((G-g)**2).sum(1)); hx=np.sqrt(((P-g)**2).sum(1)); hi=hin>np.quantile(hin,.6)
    for lab,u in [('in-plane agrees, adjacent closer',~hi&(hx<hin)),('in-plane agrees, adjacent farther',~hi&(hx>=hin)),('in-plane misleads, adjacent closer',hi&(hx<hin)),('in-plane misleads, adjacent farther',hi&(hx>=hin))]:
        print(f'{lab}: n={u.sum()}',{m:round(100*(1-e[m][u].mean()/s[u].mean()),1) for m in Z if m!='single'})
