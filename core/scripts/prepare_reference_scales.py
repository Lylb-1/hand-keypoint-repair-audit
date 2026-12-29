"""Recover palm scales and adjacent-position signatures from authorized labels.

Coordinates are read locally. Output stores only a reference scale and tag
for each scored source frame. No prediction uses a reference scale.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,gzip,json,zipfile,re
from pathlib import Path
import numpy as np
import pandas as pd
from replay_external import hand_2d
from replay_flow import DATA,BASE,PALM
from replay_vera import read_vera,spans,load_track,anchors,eligible
from replay_limits import source


def radius(x):
    q=x[PALM]
    return float(np.sqrt(np.mean(np.sum((q-q.mean(axis=0))**2,axis=1))))


def tag(series,t):
    if not all(i in series for i in [t-1,t,t+1]):return "unavailable"
    x,y,z=[series[t+k] for k in [-1,0,1]]
    if min(np.linalg.norm(y-w,axis=1).max() for w in (x,z))<=1e-4:return "copy"
    if np.linalg.norm(2*y-x-z,axis=1).max()<=1e-4:return "linear"
    return "other"


def get_gt(args,m):
    sub,seq,cam=[m[k] for k in ("subject","sequence","camera")]
    assert all(re.fullmatch(r"[0-9A-Za-z_-]+",s) for s in (sub,seq,cam))
    active={t for w in m["windows"] for t in w["scored"]}
    requested={x+k for x in active for k in [-1,0,1]}
    if sub.startswith("HG"):
        d=args.ho/seq/"meta"
        result={i:hand_2d(d/f"{i:04d}.pkl") for i in requested if (d/f"{i:04d}.pkl").exists()}
    elif int(sub)<7:
        d=args.export/seq/cam
        ids=[int(Path(json.loads(s)["source_locator"]["member"]).stem.split("_")[-1])
             for s in (d/"camera/frames.jsonl").read_text(encoding="utf8").splitlines()]
        with zipfile.ZipFile(d/"annotation/keypoints/keypoints.pt") as z:
            root=next(f for f in z.namelist() if f.endswith("data.pkl"))[:-8]
            assert z.read(root+"byteorder")==b"little"
            uv=np.frombuffer(z.read(root+"data/0"),"<f4").reshape(len(ids),2,21,2)
            valid=np.frombuffer(z.read(root+"data/1"),np.bool_).reshape(len(ids),2,21)
            which=int(valid[:,:,0].mean(0).argmax())
            result={t:uv[j,which].astype(float) for j,t in enumerate(ids)
                    if t in requested and valid[j,which].all()}
    else:
        folder,=args.dex.glob("*-subject-"+sub+"/"+seq+"/"+cam)
        files={int(p.stem.split("_")[-1]):p for p in folder.glob("labels_*.npz")}
        result={}
        for i in requested.intersection(files):
            with np.load(files[i],allow_pickle=False) as z:
                result[i]=z["joint_2d"][0].astype(float)
    result={k:y for k,y in result.items() if np.isfinite(y).all() and (y!=-1).all()}
    assert active.issubset(result)
    return result


def reference(args,m):
    s=get_gt(args,m)
    current=sorted({t for w in m["windows"] for t in w["scored"]})
    return [(m["subject"],m["sequence"],m["camera"],t,radius(s[t]),tag(s,t)) for t in current]


def vera(args):
    videos=read_vera(args.vera)
    with (args.root/"IPN_HandS_annotations/frame_counts.csv").open(encoding="utf-8-sig") as f:
        lengths={k["video"]:int(k["frames_ipnhands"]) for k in csv.DictReader(f) if k["set"]=="test"}
    meta=[];runs=[]
    for j,(v,rs) in enumerate(sorted(videos.items()),1):
        complete={t:p for t,p,s,_,_ in rs if np.isfinite(p).all()}
        sides={t:s for t,p,s,_,_ in rs if t in complete}
        for t,y in sorted(complete.items()):
            sig=tag(complete,t) if sides.get(t-1)==sides[t]==sides.get(t+1) else "unavailable"
            meta.append((j,t+1,radius(y),sig))
        P,H=(load_track(args.root,v,k,lengths[v]) for k in ("P","H"))
        a=anchors(P,H)
        for l,r in spans((P[1]==0)&(H[1]==0)):
            edge=l==0 or r==lengths[v]
            state=("edge" if edge else "length" if r-l>50 else
                   "invalid" if l-1 not in a or r not in a else "side" if not eligible(a,l-1,r)
                   else "scored" if any(t in complete for t in range(l,r)) else "missing")
            runs.append((j,l+1,r,r-l,state,sum(t in complete for t in range(l,r))))
    frame=pd.DataFrame(meta,columns=["video","frame","radius","vera_tag"])
    assert len(frame)==8901
    frame.to_csv(args.out/"vera_scale.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    ledger=pd.DataFrame(runs,columns=["video","first","last","L","decision","n_complete"])
    eligible_rows=ledger[ledger.decision=="scored"]
    assert len(eligible_rows)==49 and eligible_rows.n_complete.sum()==56
    ledger.to_csv(args.out/"vera_runs.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print("VERA",frame.vera_tag.value_counts().to_dict(),ledger.decision.value_counts().to_dict())


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(DATA/"external_windows.json.gz","rt") as f:items=json.load(f)
    items+=[m for m in source() if m["windows"][0]["pools"]=="pilot"]
    entries=[]
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for i,row in enumerate(ex.map(lambda m:reference(args,m),items),1):
            entries.extend(row)
            if i%50==0:print(i,"/",len(items),flush=True)
    d=pd.DataFrame(entries,columns=["subject","sequence","camera","frame","radius","ref_tag"])
    d=d.drop_duplicates()
    assert d.radius.min()>0 and not d.duplicated(["subject","sequence","camera","frame"]).any()
    d.to_csv(args.out/"external_scale.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print("External",len(d),d.ref_tag.value_counts().to_dict(),d.radius.min())
    vera(args)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["dex","export","ho","root","vera"]:p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(p.parse_args())
