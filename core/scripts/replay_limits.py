"""Recompute radial caps and minimax compromises. No fitting or gate learning.

The pilot and fixed cameras test matched patch stress. HO-3D and pooled
DexYCB real dropouts use only the original frames. A small panel of
limits illustrates a relative safety guarantee, not hyperparameter search.
"""
from pathlib import Path
import argparse, csv, gzip, json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from replay_flow import BASE, DATA, intervention, grey, project, trace
from replay_external import read_images

BUDGETS = (5,10,20)


def predict(chord, flow, F, L, u):
    G, _ = project(chord, flow-chord)
    R = flow-chord-G
    X = np.column_stack([np.ones(len(u)), np.full(len(u),np.log1p(L)/4),4*u*(1-u)])
    ag,ar = np.clip(X @ F,0,1).T
    U = ag[:,None,None]*G+ar[:,None,None]*R
    move = np.linalg.norm(U,axis=2).mean(axis=1)
    result = [chord, chord+U]
    for B in BUDGETS:
        scale = np.minimum(1., B/np.maximum(move,1e-15))
        adjusted = scale[:,None,None]*U
        assert np.max(np.linalg.norm(adjusted,axis=2).mean(axis=1)) <= B+1e-10
        result.append(chord+adjusted)
    # The comparator is the better of the chord and the full proposal.
    # Halfway is minimax for unrestricted references. Limit its movement
    # to 10 px to impose the original bound relative to the chord as well.
    for scale in (np.full_like(move,0.5),np.minimum(0.5,10./np.maximum(move,1e-15))):
        q=chord+scale[:,None,None]*U
        result.append(q)
        left=np.linalg.norm(q-chord,axis=2).mean(axis=1)
        right=np.linalg.norm(q-result[1],axis=2).mean(axis=1)
        np.testing.assert_allclose(left+right,move,rtol=0,atol=1.e-9)
    return np.stack(result), move


def source():
    with gzip.open(DATA/"anchor_windows.json.gz","rt") as f:
        pilot=json.load(f)
    grouped=defaultdict(list)
    for w in pilot:
        w.update(kind="synth",pools="pilot",scored=list(range(w["a"]+1,w["b"])))
        grouped[w["subject"],w["sequence"],w["camera"]].append(w)
    for (sub,seq,cam),windows in sorted(grouped.items()):
        yield dict(subject=sub,sequence=seq,camera=cam,windows=windows)
    with gzip.open(DATA/"external_windows.json.gz","rt") as f:
        items=json.load(f)
    for item in items:
        use=[]
        for w in item["windows"]:
            pools=w["pools"].split(",")
            if not set(pools).intersection({"A","B","HO"}):
                continue
            if w["kind"]=="synth" and (item["subject"].startswith("HG")
                                       or int(item["subject"])>6):
                continue
            w["x"],w["y"]=[item["anchors"][str(w[k])] for k in ("a","b")]
            w["pools"]=next(s for s in pools if s in ("A","B","HO"))
            use.append(w)
        if not use:
            continue
        # Split very distant natural HO-3D windows before loading frames.
        if item["subject"].startswith("HG"):
            for w in use:
                yield {**item,"windows":[w]}
        else:
            yield {**item,"windows":use}


def get_rows(args,item,F):
    windows=item["windows"]
    wanted={t for w in windows for t in range(w["a"],w["b"]+1)}
    active={t for w in windows for t in w["scored"]}
    stress={t for w in windows if w["kind"]=="synth" for t in w["scored"]}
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
            W=(1-z)*np.stack([f[i,t] for t in ts])+z*np.stack([b[i,t] for t in ts])
            P,motion=predict(C,W,F,L,u)
            Y=np.stack([target[t] for t in ts])
            errors=np.linalg.norm(P-Y,axis=-1).mean(axis=-1)
            assert np.all(errors[2:5] <= errors[0]+np.array(BUDGETS)[:,None]+1e-9)
            better=np.minimum(errors[0],errors[1])
            assert np.all(errors[5]-better <= motion/2+1.e-9)
            assert np.all(errors[6]-better <= np.maximum(motion/2,motion-10.)+1.e-9)
            assert np.all(errors[6]-errors[0] <= 10.+1.e-9)
            for k,t in enumerate(ts):
                yield (item["subject"],item["sequence"],item["camera"],w["pools"],w["a"],
                       w["b"],t,w["kind"],regime,w["side_match"],motion[k],*errors[:,k])


def main(args):
    cv2.setNumThreads(1)
    F=np.array(json.loads((DATA/"model_matrices.json").read_text())["M_clean_3281"])
    args.parts.mkdir(exist_ok=True,parents=True)
    args.out.mkdir(exist_ok=True,parents=True)
    todo=list(enumerate(source()))
    def one(job):
        i,item=job
        dst=args.parts/f"limit{i:04d}.csv"
        if dst.exists():
            return dst
        tmp=dst.with_suffix(".tmp")
        with tmp.open("w",newline="",encoding="utf8") as f:
            csv.writer(f,lineterminator="\n").writerows(get_rows(args,item,F))
        tmp.replace(dst)
        return dst
    print(len(todo),"source blocks")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        with gzip.GzipFile(str(args.out/"bounded.csv.gz"),"wb",mtime=0,compresslevel=6) as f:
            f.write(b"subject,sequence,camera,pool,a,b,frame,kind,condition,side,move,chord,FF,B5,B10,B20,midpoint,midpoint10\n")
            for j,path in enumerate(pool.map(one,todo),1):
                f.write(path.read_bytes())
                if not j%20 or j==len(todo):
                    print(j,"/",len(todo),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    for key in ("dex","export","ho"):
        arg.add_argument("--"+key,type=Path,required=True)
    arg.add_argument("--parts",type=Path,default=BASE/"rebuilt"/"compromise_parts")
    arg.add_argument("--out",type=Path,default=BASE/"rebuilt")
    arg.add_argument("--jobs",type=int,default=2)
    main(arg.parse_args())
