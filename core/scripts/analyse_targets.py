"""Change target coordinates at identical IPN training positions.

Use --cache-root to reconstruct scalar moments from the original cache.
The default analysis only needs the archived moments and Gram products.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_ipn import DATA, BASE, Fit, unpack

SEED = 20261225
CONDITIONS = ["midpoint","previous","following","chord"]


def extract(root, meta, gram, ix, out):
    rows = pd.read_csv(root/"results/frozen_natural.csv").set_index("id")
    positions = meta.iloc[ix].copy()
    positions["slot"] = np.arange(len(positions))
    moments = np.zeros((len(ix),4,6))
    for v, part in positions.groupby(positions.gap.map(rows.video)):
        with np.load(root/"cache/tracks"/(v+".npz"),allow_pickle=False) as d:
            G,P,H = [d[k] for k in ("G","P","H")]
        with np.load(root/"cache/natural+short"/(v+".npz"),allow_pickle=False) as flow:
            for key, block in part.groupby("gap"):
                m = rows.loc[key]
                x=(P if m.left=="P" else H)[m.a]
                y=(P if m.right=="P" else H)[m.b]
                fw,bw=flow[key]
                k=block.k.to_numpy()
                t=m.a+k
                u=k[:,None]/(m.L+1)
                C=(1-u)*x+u*y
                D=(1-u)*fw[k-1]+u*bw[k-1]-C
                z=C-C.mean(1,keepdims=True)
                g=D.mean(1,keepdims=True)+z*((z.conj()*D).mean(1)/(abs(z)**2).mean(1))[:,None]
                r=D-g
                def stats(target):
                    tmp=target-C
                    return np.stack([np.real((a.conj()*b).mean(1)) for a,b in
                           ((tmp,tmp),(g,g),(r,r),(tmp,g),(tmp,r),(g,r))],axis=1)
                np.testing.assert_allclose(gram[block.index].mean(1),stats(G[t]),atol=1e-8,rtol=1.e-10)
                for j,Y in enumerate([.5*(G[t-1]+G[t+1]),G[t-1],G[t+1],C]):
                    moments[block.slot.to_numpy(),j]=stats(Y)
    assert np.isfinite(moments).all()
    np.savez_compressed(out/"ipn_label_intervention.npz",moments=moments,rows=ix)


def experiment(out,root):
    d,gram,X,_=unpack()
    ix=np.flatnonzero((d.split=="train31") & (d.tag=="other"))
    if root is not None:
        extract(root,d,gram,ix,out)
        return
    with np.load(DATA/"ipn_label_intervention.npz",allow_pickle=False) as archive:
        alt=archive["moments"]
        assert np.array_equal(ix,archive["rows"])
    fit=Fit(d,gram,X)
    base=fit.mean.copy()
    j=np.flatnonzero((d.split=="val6")&(d.tag!="unavailable"))
    groups=d.group.to_numpy()[j]
    tag=d.tag.to_numpy()[j]
    mask=tag=="other"
    meta=pd.read_csv(DATA/"factorial.csv.gz",usecols=["a","b","frame","condition","L"])
    meta=meta[meta.condition=="original"]
    u=(meta.frame-meta.a)/(meta.L+1)
    ref=np.stack([np.ones(len(u)),np.log1p(meta.L)/4,4*u*(1-u)],axis=1)
    def macro(err,m):
        included=np.unique(groups[m])
        return np.mean([err[m & (groups==s)].mean() for s in included])
    draws=[]
    rng=np.random.default_rng(SEED)
    for rep in range(20):
        perm=rng.permutation(len(ix))
        for share in (0,.25,.50,.75,1.):
            if share in (0,1) and rep:
                continue
            p=perm[:round(len(ix)*share)]
            for k,mode in enumerate(CONDITIONS):
                fit.mean[ix]=base[ix]
                fit.mean[ix[p]]=alt[p,k]
                M=fit.train(ix)
                ag,ar=np.clip(X[j] @ M,0,1).T
                e=fit.evaluate(j,ag,ar)
                g,r=np.clip(ref @ M,0,1).mean(0)
                draws.append(dict(draw=rep,replace=share,mode=mode,n_changed=len(p),
                                  other=macro(e,mask),pattern=macro(e,~mask),
                                  all_known=macro(e,np.ones(len(e),bool)),g=g,r=r))
    f=pd.DataFrame(draws)
    f.to_csv(out/"replacement_draws.csv",index=False)
    results=f.groupby(["mode","replace"])[["n_changed","other","pattern","all_known","g","r"]].mean()
    results["sd"]=f.groupby(["mode","replace"]).other.std(ddof=0)
    results["draws"]=f.groupby(["mode","replace"]).size()
    results.to_csv(out/"replacement_means.csv")
    print(results.loc[(slice(None),[0.,1.]),:].round(5).to_string())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache-root",type=Path)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    a=cli.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    experiment(a.out,a.cache_root)
