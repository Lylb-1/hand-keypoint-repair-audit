"""Classical temporal baselines given a budget of up to five outside frames per side.

The smoothers share the same admissible outside observations and are
pinned to the two original detector endpoints. No interior detections are used.
"""
from pathlib import Path
import argparse,json,gzip,re
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline,PchipInterpolator
from functools import lru_cache
from replay_flow import DATA,BASE,PALM
from replay_limits import source
from prepare_reference_scales import get_gt
from replay_vera import anchors

BAND=5
LAM=(.01,.1,1.,10.,100.,1000.,10000.,100000.)


@lru_cache(maxsize=None)
def smoother(grid,stop,weight):
    # Constant-velocity model with independent innovations in the second
    # difference of position and a diffuse initial state. Conditional mean
    # in batch form, with observation variance / process variance = weight.
    index=np.array(grid)-grid[0]
    horizon=int(index[-1]+1)
    D=np.diff(np.eye(horizon),n=2,axis=0)
    R=np.eye(horizon)[index]
    anchors=[grid.index(0),grid.index(stop)]
    B=R[anchors]
    H=R.T@R+weight*D.T@D
    # Eliminate the two equality constraints before the solve.
    fixed=index[anchors]
    active=np.setdiff1d(np.arange(horizon),fixed)
    A=np.zeros((horizon,len(index)))
    A[fixed]=np.eye(len(grid))[anchors]
    A[active]=np.linalg.solve(H[np.ix_(active,active)],(R.T-H@A)[active])
    np.testing.assert_allclose(B@A,np.eye(len(grid))[anchors],atol=1e-9)
    return A[1-grid[0]:stop-grid[0]]


def predict(t,p,stop):
    x=np.arange(1,stop)
    points=np.asarray(p,float).reshape(len(t),42)
    estimators=[CubicSpline(t,points,axis=0)(x),PchipInterpolator(t,points,axis=0)(x)]
    for w in LAM:estimators.append(smoother(tuple(t),stop,w)@points)
    return np.stack(estimators).reshape(len(estimators),len(x),21,2)


def check():
    rng=np.random.default_rng(193)
    for L in (1,2,5,10,25,50):
        u=np.arange(1,L+1)[:,None,None]/(L+1)
        x,y=rng.normal(size=(2,21,2))
        all_pred=predict([0,L+1],[x,y],L+1)
        expected=(1-u)*x+u*y
        np.testing.assert_allclose(all_pred,np.broadcast_to(expected,all_pred.shape),atol=4e-8,rtol=1.e-7)
        # A linear position sequence must be reproduced by each method.
        t=[-5,-2,0,L+1,L+2,L+6]
        obs=[x+(y-x)*j/(L+1) for j in t]
        np.testing.assert_allclose(predict(t,obs,L+1),np.broadcast_to(expected,all_pred.shape),atol=4e-8)
    print("Two-point and constant-velocity checks passed")


def context(av,a,b,gt,k):
    x,s=av[a];y,side=av[b]
    assert s==side
    before=[t for t in range(a-BAND,a) if t in av and av[t][1]==s]
    after=[t for t in range(b+1,b+BAND+1) if t in av and av[t][1]==s]
    if not (before and after):return None
    ts=before+[a,b]+after
    methods=predict([int(t-a) for t in ts],[av[t][0] for t in ts],int(b-a))
    idx=np.array(k)-1
    p=methods[:,idx]
    u=np.array(k)[:,None,None]/(b-a)
    chord=(1-u)*x+u*y
    targets=np.array(gt,float)
    vals=np.linalg.norm(np.concatenate((chord[None],p))-targets[None],axis=-1).mean(-1).T
    assert np.isfinite(vals).all()
    cols=["chord","cubic","pchip"]+["smoother"+str(j) for j in range(len(LAM))]
    return pd.DataFrame(vals,columns=cols).assign(n_before=len(before),n_after=len(after))


def zxy(a):return np.stack([a.real,a.imag],axis=-1)


def ipn(args):
    w=pd.read_csv(args.cache/"results/frozen_natural.csv")
    frames=pd.read_csv(DATA/"ipn_frames.csv.gz")
    groups={i:g for i,g in frames.groupby("gap")}
    rows=[]
    for video,part in w.groupby("video"):
        with np.load(args.cache/"cache/tracks"/(video+".npz"),allow_pickle=False) as a:
            P,H=[(zxy(a[label]),a[label+"n"],a[label+"s"]) for label in ("P","H")]
            Y=zxy(a["G"])
        av=anchors(P,H)
        for row in part.itertuples():
            if row.id not in groups:continue
            frag=groups[row.id]
            if not (row.a in av and row.b in av):
                raise ValueError("Frozen anchor rule mismatch, "+row.id)
            k=frag.k.to_numpy()
            d=context(av,row.a,row.b,Y[row.a+k],k)
            if d is not None:rows.append(d.assign(row=frag.row.to_numpy()))
    q=pd.concat(rows)
    assert q.row.is_unique
    q.to_csv(args.out/"context_ipn.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print("IPN matched scores:",len(q),flush=True)


def camera(args,m,pilot):
    sub,seq,cam=(m[k] for k in ("subject","sequence","camera"))
    if pilot:
        file,=args.initial.glob("*-subject-"+sub+"__"+seq+"__cam"+cam+".npz")
        ids=None
    else:
        file=args.fixed/("paritylab__"+seq+"____cam"+cam+".npz")
        table=(args.export/seq/cam/"camera/frames.jsonl").read_text(encoding="utf8").splitlines()
        ids=[int(Path(json.loads(l)["source_locator"]["member"]).stem.split("_")[-1]) for l in table]
    with np.load(file,allow_pickle=False) as z:
        def get(k):
            s=z[k+"_lbl"][:,0]
            # Side equality is invariant to the global side-code reversal.
            return z[k][:,0].astype(float),z[k+"n"],np.select([s=="Left",s=="Right"],[1,-1],default=0)
        P,H=get("P"),get("H")
    if ids is None:ids=list(range(len(P[0])))
    assert len(ids)==len(P[0])==len(set(ids))
    return {ids[k]:v for k,v in anchors(P,H).items()}


def dex(args):
    rows=[]
    for m in source():
        if m["subject"].startswith("HG"):continue
        ws=[w for w in m["windows"] if w["kind"]=="synth"]
        if not ws:continue
        code=ws[0]["pools"]
        assert all(w["pools"]==code for w in ws)
        m={**m,"windows":ws}
        gt=get_gt(args,m)
        av=camera(args,m,code=="pilot")
        for w in ws:
            a,b=w["a"],w["b"]
            for t,name in ((a,"x"),(b,"y")):np.testing.assert_allclose(av[t][0],w[name],rtol=0,atol=1e-8)
            k=[t-a for t in w["scored"]]
            d=context(av,a,b,[gt[t] for t in w["scored"]],k)
            if d is not None:
                rows.append(d.assign(a=a,b=b,frame=w["scored"],subject=m["subject"],sequence=m["sequence"],
                                     camera=m["camera"],pool=code))
    z=pd.concat(rows)
    z.to_csv(args.out/"context_dex.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print(z.groupby("pool").size())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["cache","initial","fixed","export","dex"]:p.add_argument("--"+key,type=Path)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    p.add_argument("--scope",default="both",choices=["ipn","dex","check","both"])
    a=p.parse_args();check()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.scope in ("both","ipn"):ipn(a)
    if a.scope in ("both","dex"):dex(a)
