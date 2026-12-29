"""Controls on the original DIS fields. No reference is used to change a field.

For each ordered pair, evaluate original fields, sign reversal and twenty
independent circular translations. Translation is implemented by modular
indices at all four corners of the bilinear sampler. The mapping is a
permutation of the pixels and so preserves the entire vector histogram.
"""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse, json, gzip, csv, time
import numpy as np
import cv2
from replay_limits import source
from replay_flow import BASE, DATA, project, grey, advect
from replay_external import read_images

N=20
SEED=20261225


def advance(pos,field,rng):
    h,w=field.shape[:2]
    # The first two columns are the unshifted and direction-reversed fields.
    shift=rng.integers([0,0],[w,h],size=(N,2))
    dx,dy=np.vstack([np.zeros((2,2),int),shift]).T[:,:,None]
    x=pos[...,0].clip(0,w-1.001);y=pos[...,1].clip(0,h-1.001)
    i=x.astype(int);j=y.astype(int)
    a,b=(x-i)[...,None],(y-j)[...,None]
    def sample(k,l):return field[(j+dy+l)%h,(i+dx+k)%w]
    change=((sample(0,0)*(1-a)+sample(1,0)*a)*(1-b)+
            (sample(0,1)*(1-a)+sample(1,1)*a)*b)
    change[:,1]*=-1
    return pos+change


def dense(seq,images,windows,sign):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,seq,int(sign<0)]))
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    events=defaultdict(list);result={}
    for iw,w in enumerate(windows):
        i,j=(w["a"],w["b"]) if sign==1 else (w["b"],w["a"])
        q=np.asarray(w["x" if sign==1 else "y"])
        result[iw,i]=np.broadcast_to(q,(N+2,21,2))
        for t in range(i,j-sign,sign):events[t].append(iw)
    for t in sorted(events,reverse=sign<0):
        ids=events[t]
        field=dis.calc(images[t],images[t+sign],None)
        src=np.stack([result[i,t] for i in ids])
        new=advance(src,field,rng)
        if t==min(events):
            np.testing.assert_allclose(new[:,0],advect(src[:,0],field),atol=1e-9)
            np.testing.assert_allclose(new[:,1],advect(src[:,1],-field),atol=1e-9)
        for k,i in enumerate(ids):result[i,t+sign]=new[k]
    return result


def run(j,item,args,mat):
    dest=args.parts/f"negative_{j:03d}.csv"
    if dest.is_file():return dest
    ws=item["windows"]
    need={t for w in ws for t in range(w["a"],w["b"]+1)}
    score={t for w in ws for t in w["scored"]}
    im={};gts={}
    for t,rgb,gt in read_images(args,item,need,score):
        im[t]=grey(rgb)
        if t in score:gts[t]=gt
    U,V=[dense(j,im,ws,sgn) for sgn in (1,-1)]
    rows=[]
    for iw,w in enumerate(ws):
        ts=w["scored"];L=len(ts)
        u=np.arange(1,L+1)/(L+1)
        X=np.column_stack((np.ones(L),np.full(L,np.log1p(L)/4),4*u*(1-u)))
        gains=np.clip(X@mat,0,1)
        z=u[:,None,None,None]
        c=(1-z)*np.array(w["x"])+z*np.array(w["y"])
        ref=np.stack([gts[t] for t in ts])[:,None]
        flow=(1-z)*np.stack([U[iw,t] for t in ts])+z*np.stack([V[iw,t] for t in ts])
        disp=flow-c
        G=project(np.broadcast_to(c,disp.shape).reshape(-1,21,2),disp.reshape(-1,21,2))[0].reshape(disp.shape)
        R=disp-G
        options=[np.broadcast_to(c,disp.shape),flow]
        for m in gains:options.append(c+G*m[:,0,None,None,None]+R*m[:,1,None,None,None])
        err=np.linalg.norm(np.stack(options)-ref,axis=-1).mean(axis=-1)
        for h,t in enumerate(ts):
            k=(item["subject"],item["sequence"],item["camera"],w["a"],w["b"],t)
            rows.append((*k,*err[:,h,0],*err[1:,h,1],*err[1:,h,2:].mean(axis=-1),*(err[3,h,2:]-err[2,h,2:])))
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:csv.writer(f,lineterminator="\n").writerows(rows)
    tmp.replace(dest)
    return dest


def main(args):
    cv2.setNumThreads(1);args.parts.mkdir(exist_ok=True,parents=True);args.out.mkdir(parents=True,exist_ok=True)
    ms=json.loads((DATA/"model_matrices.json").read_text())
    mat=np.stack([ms["M_all_known_11878"],ms["M_clean_3281"]])
    jobs=[k for k in source() if k["windows"][0]["pools"]=="pilot"]
    assert len(jobs)==49
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        files=[]
        for f in ex.map(lambda b:run(*b,args,mat),enumerate(jobs)):
            files.append(f);print(len(files),"/",len(jobs),flush=True)
    fields=["subject","sequence","camera","a","b","frame","chord","flow","AA","FF",
            "reversed_flow","reversed_A","reversed_F","shift_flow","shift_A","shift_F"]+[f"delta{i}" for i in range(N)]
    with gzip.GzipFile(str(args.out/"negative.csv.gz"),"wb",mtime=0) as f:
        f.write((",".join(fields)+"\n").encode())
        for p in files:f.write(p.read_bytes())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dex",required=True,type=Path)
    cli.add_argument("--jobs",default=3,type=int)
    cli.add_argument("--parts",type=Path,default=BASE/"rebuilt/negative_parts")
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(cli.parse_args())
