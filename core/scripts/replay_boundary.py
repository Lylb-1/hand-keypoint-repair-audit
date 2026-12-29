"""Optional raw-data DIS replay for the exact Euclidean loss and model controls."""
from pathlib import Path
import argparse, csv, gzip
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from replay_flow import BASE,grey,intervention,trace,project
from replay_external import read_images
from replay_limits import source
from model_controls import frozen,grid_gain,displacement_stats

ID=["subject","sequence","camera","pool","a","b","frame","kind","condition","L"]
STATS=[k+"_"+n for k in ("g","r") for n in ("mass","mid","align","direct")]


def get_rows(args,item,mats,grid):
    windows=item["windows"]
    wanted={t for w in windows for t in range(w["a"],w["b"]+1)}
    active={t for w in windows for t in w["scored"]}
    stress={t for w in windows if w["kind"]=="synth" for t in range(w["a"]+1,w["b"])}
    frames,target={},{}
    for t,im,gt in read_images(args,item,wanted,active):
        frames[t]=[grey(im)]
        if t in stress:
            frames[t].append(intervention(im,gt))
        if t in active:
            target[t]=gt
    for c,regime in enumerate(["original","patch"]):
        ws=[w for w in windows if c==0 or w["kind"]=="synth"]
        if not ws:
            continue
        f,b=trace(frames,ws,c,1),trace(frames,ws,c,-1)
        for i,w in enumerate(ws):
            ts=w["scored"]
            L=w["b"]-w["a"]-1
            u=(np.asarray(ts)-w["a"])/(L+1)
            z=u[:,None,None]
            C=(1-z)*np.array(w["x"])+z*np.array(w["y"])
            fwd,rev=[np.stack([path[i,t] for t in ts]) for path in (f,b)]
            D=(1-z)*fwd+z*rev-C
            G,_=project(C,D)
            R=D-G
            T=np.stack([target[t] for t in ts])-C
            X=np.column_stack([np.ones(len(u)),np.full(len(u),np.log1p(L)/4),4*u*(1-u)])
            gains={k:np.clip(X @ m,0,1) for k,m in mats.items()}
            stats=displacement_stats(G,R,T,gains)
            def error(a,r):
                return np.linalg.norm(np.asarray(a).reshape(-1,1,1)*G+
                                      np.asarray(r).reshape(-1,1,1)*R-T,axis=2).mean(1)
            for key,q in gains.items():
                stats[key]=error(*q.T)
            for k,name in enumerate("AF"):
                stats["fixed_"+name]=error(*grid[k])
            stats["fb_distance"]=np.linalg.norm(fwd-rev,axis=2).mean(1)
            stats["g_delta"]=gains["full_F"][:,0]-gains["full_A"][:,0]
            stats["r_delta"]=gains["full_F"][:,1]-gains["full_A"][:,1]
            for k,t in enumerate(ts):
                ids=(item["subject"],item["sequence"],item["camera"],w["pools"],w["a"],
                     w["b"],t,w["kind"],regime,L)
                yield (*ids,*[v[k] for v in stats.values()])


def main(args):
    cv2.setNumThreads(1)
    mats=frozen()
    grid=grid_gain(np.stack([mats["full_"+s] for s in "AF"]))
    print("Fixed matrices, rows for A and F:",grid,flush=True)
    args.parts.mkdir(exist_ok=True,parents=True)
    args.out.mkdir(exist_ok=True,parents=True)
    todo=list(enumerate(source()))
    def one(job):
        i,item=job
        dst=args.parts/f"boundary{i:04d}.csv"
        if dst.exists():
            return dst
        tmp=dst.with_suffix(".tmp")
        with tmp.open("w",newline="",encoding="utf8") as f:
            csv.writer(f,lineterminator="\n").writerows(get_rows(args,item,mats,grid))
        tmp.replace(dst)
        return dst
    print(len(todo),"source blocks")
    cols=ID+STATS+list(mats)+["fixed_A","fixed_F","fb_distance","g_delta","r_delta"]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        with gzip.GzipFile(str(args.out/"boundary.csv.gz"),"wb",mtime=0,compresslevel=6) as f:
            f.write((",".join(cols)+"\n").encode())
            for j,path in enumerate(pool.map(one,todo),1):
                f.write(path.read_bytes())
                if not j%20 or j==len(todo):
                    print(j,"/",len(todo),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    for key in ("dex","export","ho"):
        arg.add_argument("--"+key,type=Path,required=True)
    arg.add_argument("--parts",type=Path,default=BASE/"rebuilt"/"boundary_parts")
    arg.add_argument("--out",type=Path,default=BASE/"rebuilt")
    arg.add_argument("--jobs",type=int,default=2)
    main(arg.parse_args())
