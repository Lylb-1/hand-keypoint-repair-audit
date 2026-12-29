"""Independent pass on the matched DexYCB clips with source-specific IPN fits.

The same frozen neural network and anchors are used. Only the six coefficients
of the downstream repair are refitted, never against a DexYCB target.
"""
import argparse,csv,gzip,json,time
from pathlib import Path
import numpy as np
import cv2
from replay_paired_tracker import load_model,query,run_block,tasks
from replay_flow import project,BASE,DATA
from analyse_ipn import Fit,unpack
from model_controls import grid_gain

KEYS=["subject","sequence","camera","pool","a","b","frame","kind","condition","L","side"]
FIELDS=KEYS+["chord","time","AA","FF","constA","constF","nativeAA","nativeAF","nativeFA","nativeFF",
             "nativeConstA","nativeConstF","query_error"]
DIMS={"pilot":2306,"A":1146,"B":4656,"natural":166}


def coefficients():
    d,gram,X,_=unpack()
    with np.load(DATA/"ipn_ct3_inner_products.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["row"],d.row)
        source=Fit(d,z["gram"],X)
    known=(d.split=="train31")&(d.tag!="unavailable")
    subset=(d.split=="train31")&(d.tag=="other")
    assert known.sum()==11878 and subset.sum()==3281
    own=np.stack([source.train(np.flatnonzero(m)) for m in [known,subset]])
    saved=json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    dis=np.stack([saved[k] for k in ("M_all_known_11878","M_clean_3281")])
    return dis,own,grid_gain(dis),grid_gain(own)


def score(net,device,frames,gt,w,regime,coeff):
    a,b=w["a"],w["b"]
    x,y=np.array(w["x"]),np.array(w["y"])
    L=b-a-1
    clip=np.stack([frames[t]["original" if t in (a,b) else regime] for t in range(a,b+1)])
    U,V,_,peak=query(net,clip,x,y,device)
    k=np.asarray(w["scored"])-a
    u=k/(L+1)
    z=u[:,None,None]
    ref=np.stack([gt[t] for t in w["scored"]])
    C=(1-z)*x+z*y
    W=(1-z)*U[k]+z*V[k]
    G,_=project(C,W-C);R=W-C-G
    X=np.column_stack([np.ones(len(k)),np.full(len(k),np.log1p(L)/4),4*u*(1-u)])
    dis,own,flat0,flat1=coeff
    estimates=[C,W]
    for mats,fixed,order in [(dis,flat0,[(0,0),(1,1)]),
                             (own,flat1,[(0,0),(0,1),(1,0),(1,1)])]:
        gains=np.clip(X@mats,0,1)
        for i,j in order:
            estimates.append(C+gains[i,:,0,None,None]*G+gains[j,:,1,None,None]*R)
        estimates.extend([C+g*G+r*R for g,r in fixed])
    err=np.linalg.norm(np.stack(estimates)-ref,axis=3).mean(axis=2)
    assert err.shape==(12,len(k))
    return [[*e,peak] for e in err.T]


def main(args):
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    args.parts.mkdir(exist_ok=True,parents=True)
    mats=coefficients()
    print("Matched matrices",mats[1],flush=True)
    net=load_model(args)
    files=[]
    start=time.monotonic()
    for pool in DIMS:
        jobs=tasks(pool)
        assert sum(len(m["windows"]) for m in jobs)==DIMS[pool]
        for j,item in enumerate(jobs):
            dst=args.parts/f"second_{pool}_{j:04d}.csv"
            files.append(dst)
            if not dst.is_file():
                temp=dst.with_suffix(".tmp")
                with temp.open("w",encoding="utf8",newline="") as f:
                    run_block(net,args,mats,pool,item,csv.writer(f,lineterminator="\n"),
                              scorer=score,fields=FIELDS,requested=("original","patch"))
                temp.replace(dst)
            print(f"{pool} {j+1}/{len(jobs)}, {time.monotonic()-start:.1f} s",flush=True)
    with gzip.GzipFile(str(args.out/"ct3_refit.csv.gz"),"wb",mtime=0) as f:
        f.write((",".join(FIELDS)+"\n").encode())
        for p in files:f.write(p.read_bytes())


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    for name in ("dex","export","ho","checkpoint"):
        c.add_argument("--"+name,type=Path,required=True)
    c.add_argument("--device",default="cuda")
    c.add_argument("--parts",type=Path,default=BASE/"rebuilt"/"second_pass_parts")
    c.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(c.parse_args())
