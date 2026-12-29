"""Clip-only CoTracker3 on every IPN natural gap with a scoreable position.

This optional stage uses a local, authorized copy of the aligned IPN Hand
videos and frozen detector windows. It exports neither video nor joint arrays.
Use a clean parts directory after changes to the code or checkpoint.
"""
import argparse, hashlib, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from replay_flow import BASE, DATA, PALM, project
from replay_paired_tracker import load_model, query
from replay_vera import decode


def xy(v):
    return np.stack((v.real,v.imag),axis=-1)


def run_video(args, net, v, win, index, checksum):
    assert re.fullmatch(r"[\w#-]+",v)
    avi=args.videos/(v+".avi")
    with avi.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    assert digest.lower()==checksum.lower(), v
    with np.load(args.cache/"cache"/"tracks"/(v+".npz"),allow_pickle=False) as z:
        P,H,G,N=(z[k] for k in ("P","H","G","Gn"))
    mask=np.zeros(len(N),dtype=bool)
    for w in win.itertuples():mask[w.a:w.b+1]=True
    # The source videos are resampled from frame zero in the frozen alignment.
    frames=dict(decode(args.ffmpeg,avi,mask,keep_rgb=True))
    rows=[]; grams=[]; peaks=[]; radii=[]; vis=[]
    for w in win.itertuples():
        x=xy((P if w.left=="P" else H)[w.a])
        y=xy((P if w.right=="P" else H)[w.b])
        clip=np.stack([frames[i] for i in range(w.a,w.b+1)])
        assert len(clip)==w.L+2
        U,V,seen,peak=query(net,clip,x,y,args.device)
        k=np.flatnonzero(N[w.a+1:w.b]==1)+1
        inds=index[w.id].sort_values("k")
        np.testing.assert_array_equal(k,inds.k)
        u=k[:,None,None]/(w.L+1)
        C=(1-u)*x+u*y
        W=(1-u)*U[k]+u*V[k]
        H0,_=project(C,W-C)
        R=W-C-H0
        tgt=xy(G[w.a+k]);T=tgt-C
        r=tgt[:,PALM]-tgt[:,PALM].mean(axis=1,keepdims=True)
        radius=np.sqrt((r**2).sum(axis=-1).mean(axis=1))
        dot=lambda p,q: (p*q).sum(axis=-1)
        gram=np.stack([dot(a,b) for a,b in ((T,T),(H0,H0),(R,R),(T,H0),(T,R),(H0,R))],axis=2)
        assert np.isfinite(gram).all()
        rows.extend(inds.row);grams.append(gram);peaks.extend([peak]*len(k))
        radii.extend(radius);vis.extend(seen[k])
    return dict(row=np.array(rows,int),gram=np.concatenate(grams),peak=np.array(peaks),
                radius=np.array(radii),visibility=np.array(vis))


def main(args):
    args.parts.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    frozen=pd.read_csv(args.cache/"results/frozen_natural.csv")
    pos=pd.read_csv(DATA/"ipn_frames.csv.gz")
    # Keep a data frame even when a single position is scored in a gap.
    sized={key:tab for key,tab in pos.groupby("gap")}
    status=pd.read_csv(args.manifest).set_index("video")
    good=frozen[frozen.id.isin(pos.gap)]
    assert len(good)==pos.gap.nunique()==4645
    videos=sorted(good.video.unique())
    assert len(videos)==143
    model=load_model(args)
    start=time.monotonic();size=0;records=[]
    for j,v in enumerate(videos):
        w=good.loc[good.video==v]
        info=status.loc[v]
        assert info.alignment_status=="aligned" and info.sha256_recheck=="match"
        part=args.parts/f"ipn_{j:03d}.npz"
        if not part.exists():
            result=run_video(args,model,v,w,sized,info.sha256)
            tmp=part.with_suffix(".new.npz")
            np.savez_compressed(tmp,**result)
            tmp.replace(part)
        with np.load(part,allow_pickle=False) as f:
            d={k:f[k] for k in f.files}
        assert set(d["row"])==set(pos[pos.gap.isin(w.id)].row)
        records.append(d);size+=len(w)
        print(f"{j+1}/{len(videos)} videos, {size} clips, {time.monotonic()-start:.1f} s",flush=True)
        if args.first and j+1>=args.first:return
    z={k:np.concatenate([a[k] for a in records]) for k in records[0]}
    idx=np.argsort(z["row"])
    z={k:a[idx] for k,a in z.items()}
    np.testing.assert_array_equal(z["row"],pos.row.to_numpy())
    assert z["gram"].shape==(15538,21,6)
    with np.load(DATA/"ipn_inner_products.npz",allow_pickle=False) as dis:
        np.testing.assert_allclose(z["gram"][:,:,0],dis["gram"][:,:,0],atol=2e-9,rtol=1e-11)
    print("Max anchor discrepancy",z["peak"].max(),"Min palm radius",z["radius"].min())
    assert z["peak"].max()<.001
    np.savez_compressed(args.out/"ipn_ct3_inner_products.npz",**z)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    for key in ("videos","cache","manifest","checkpoint"):
        c.add_argument("--"+key,type=Path,required=True)
    c.add_argument("--ffmpeg",default="ffmpeg")
    c.add_argument("--device",default="cuda")
    c.add_argument("--first",type=int)
    c.add_argument("--parts",type=Path,default=BASE/"rebuilt"/"ipn_tracker_parts")
    c.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(c.parse_args())
