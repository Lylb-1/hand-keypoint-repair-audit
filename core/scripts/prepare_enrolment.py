"""Reconstruct source eligibility and camera choice from local detector streams.

Use only with the original licensed material and detector caches. This step
does not read any repair errors or refit any predictor. It validates each
scored interval and every endpoint coordinate in the locked input lists.
"""
import argparse, gzip, json, zipfile, re
from itertools import groupby
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import yaml
from replay_flow import DATA,BASE,PALM
from replay_external import hand_2d,NumericAnnotation
from replay_vera import spans,anchors

LENGTHS=(2,3,5,8,10,15,20,25)
CAMS=("836212060125","839512060362","840412060917","841412060263",
      "932122060857","932122060861","932122061900","932122062010")
GZIP={"method":"gzip","mtime":0}


def get_uv(d):
    # Tensor storage in the released ParityLab keypoint export.
    with zipfile.ZipFile(d/"annotation/keypoints/keypoints.pt") as arc:
        root=next(p for p in arc.namelist() if p.endswith("data.pkl"))[:-8]
        assert arc.read(root+"byteorder")==b"little"
        pts=np.frombuffer(arc.read(root+"data/0"),"<f4").reshape(-1,2,21,2)
        ok=np.frombuffer(arc.read(root+"data/1"),np.bool_).reshape(-1,2,21)
    slot=ok[:,:,0].mean(0).argmax()
    z=pts[:,slot].astype(float)
    z[~ok[:,slot].all(1)]=-1
    return z,slot


def get_labels(files):
    def one(f):
        with np.load(f,allow_pickle=False) as z:return z["joint_2d"][0]
    return np.stack([one(p) for p in files]).astype(float)


def valid(x):return np.isfinite(x).all((1,2))&(x!=-1).all((1,2))


def rank(x):
    p=x[:,PALM]
    live=valid(x)&((p>=0)&(p<np.array([640,480]))).all((1,2))
    r=np.sqrt(((p-p.mean(axis=1,keepdims=True))**2).sum(2).mean(1))
    med=float(np.median(r[live])) if live.any() else 0.
    return dict(sampled=len(p),in_bounds=int(live.sum()),median=med,score=med*live.mean())


def score_camera(args,w):
    scores=[]
    sub,seq=w.subject,w.sequence
    if w.source=="initial":
        folder,=args.dex.glob("*-subject-"+sub+"/"+seq)
        for d in sorted(folder.iterdir()):
            if not d.is_dir() or not d.name.isdigit():continue
            fs=sorted(d.glob("labels_*.npz"))
            if len(fs)<10 or len(list(d.glob("color_*.jpg")))!=len(fs):continue
            scores.append((d.name,rank(get_labels(fs[::10]))))
    else:
        for cam in CAMS:
            val,_=get_uv(args.export/seq/cam)
            scores.append((cam,rank(val)))
    ch=max(scores,key=lambda entry:entry[1]["score"])[0]
    return [dict(source=w.source,subject=sub,sequence=seq,camera=cam,
       selected=(cam==w.camera),best=(cam==ch),**v) for cam,v in scores]


def detector_file(args,w):
    if w.source=="initial":
        f,=args.initial.glob("*-subject-"+w.subject+"__"+w.sequence+"__cam"+w.camera+".npz")
        return f
    if w.source=="ho":return args.ho_cache/(w.sequence+".npz")
    if w.source=="paritylab":return args.fixed/("paritylab__"+w.sequence+"____cam"+w.camera+".npz")
    f,=args.fixed.glob("local_official__*-subject-"+w.subject+"__"+w.sequence+"__cam"+w.camera+".npz")
    return f


def get_stream(args,w):
    sub,seq,cam=w.subject,w.sequence,w.camera
    f=detector_file(args,w)
    with np.load(f,allow_pickle=False) as z:
        sets=[(z[k][:,0].astype(float),z[k+"n"],z[k+"_lbl"][:,0]) for k in ["P","H"]]
        if w.source=="ho":ids=z["ids"].astype(int)
    is_ho=w.source=="ho"
    if is_ho:
        coords=np.full((len(ids),21,2),np.nan)
        for j,t in enumerate(ids):
            record=args.ho/seq/"meta"/f"{t:04d}.pkl"
            if record.is_file():coords[j]=hand_2d(record)
        ref=None
    elif w.source=="paritylab":
        d=args.export/seq/cam
        coords,slot=get_uv(d)
        ref=json.loads((d/"metainfo.json").read_text(encoding="utf8"))["hand_slots"][slot].capitalize()
        ids=np.asarray([int(Path(json.loads(s)["source_locator"]["member"]).stem.split("_")[-1])
               for s in (d/"camera/frames.jsonl").read_text(encoding="utf8").splitlines()])
    else:
        d,=args.dex.glob("*-subject-"+sub+"/"+seq)
        files=sorted((d/cam).glob("labels_*.npz"))
        ids=np.asarray([int(f.stem.split("_")[-1]) for f in files])
        coords=get_labels(files)
        ref=(yaml.safe_load((d/"meta.yml").read_text(encoding="utf8")).get("mano_sides") or ["right"])[0].capitalize()
    ok=valid(coords)
    assert len(ok)==len(ids)==len(sets[0][1])==len(sets[1][1]) and (np.diff(ids)>0).all()
    votes=[]
    for pos,n,side in sets[:1] if is_ho else sets:
        use=ok&(n==1)&(np.linalg.norm(pos[:,0]-coords[:,0],axis=1)<25)
        votes+=list(side[use])
    if is_ho:ref="Right" if votes.count("Right")>=votes.count("Left") else "Left"
    assert ref in ("Right","Left")
    target=1 if ref=="Right" else -1
    def outputs(pos,n,side):
        sign=np.select([side=="Right",side=="Left"],[1,-1],default=0)
        return pos,n,(sign if is_ho else -sign)
    av=anchors(*[outputs(*block) for block in sets])
    none=(sets[0][1]==0)&(sets[1][1]==0)
    return ids,ok,av,none,target,len(votes),votes.count(ref)


def eligible_spans(ok,selected,av,target):
    # Cursor moves from the proposed start, not the shifted accepted start.
    for l,r in spans(ok[selected]):
        start=int(selected[l]);end=int(selected[r-1])
        for L in LENGTHS:
            j=start
            while j+L+1<=end:
                for a in range(j,j+4):
                    b=a+L+1
                    if (b<=end and a in av and b in av and av[a][1]==av[b][1]==target):
                        yield a,b
                        j+=L+2
                        break
                else:j+=2


def replay(args,w):
    ids,ok,av,empty,target,nvotes,matches=get_stream(args,w)
    meta=dict(source=w.source,subject=w.subject,sequence=w.sequence,camera=w.camera,pools=w.pools)
    runs=[];cases=[]
    def add(kind,a,b,t):
        cases.append(dict(**meta,kind=kind,a=int(ids[a]),b=int(ids[b]),scored=ids[t].tolist(),
                         x=av[a][0],y=av[b][0]))
    segments=np.split(np.arange(len(ids)),np.where(np.diff(ids)!=1)[0]+1)
    used=excluded=0
    for n,seg in enumerate(segments):
        if w.source!="initial" and len(seg)<12:
            excluded+=len(seg)
            continue
        used+=1
        i0=int(seg[0])
        for l,r in spans(empty[seg]):
            a,b=i0+l-1,i0+r
            interior=seg[l:r]
            t=interior[ok[interior]]
            decision=("edge" if l==0 or r==len(seg) else
                      "length" if r-l>50 else
                      "anchor" if a not in av or b not in av else
                      "pair_side" if av[a][1]!=av[b][1] else
                      "evaluation_side" if av[a][1]!=target else
                      "no_target" if not len(t) else "scored")
            runs.append(dict(**meta,segment=n,first=int(ids[interior[0]]),last=int(ids[interior[-1]]),
                         L=len(interior),decision=decision,complete=len(t)))
            if decision=="scored":add("natural",a,b,t)
        for a,b in eligible_spans(ok,seg,av,target):add("synth",a,b,np.arange(a+1,b))
    stats=dict(**meta,frames=len(ids),valid=int(ok.sum()),n_votes=nvotes,n_matches=matches,
            segments=len(segments),kept_segments=used,excluded_frames=excluded,
            natural=sum(v["kind"]=="natural" for v in cases),masked=sum(v["kind"]=="synth" for v in cases))
    return runs,cases,stats


def locked_cases():
    with gzip.open(DATA/"anchor_windows.json.gz","rt") as f:pilot=json.load(f)
    for w in pilot:
        yield dict(**w,pools="pilot",kind="synth",scored=list(range(w["a"]+1,w["b"])))
    with gzip.open(DATA/"external_windows.json.gz","rt") as f:external=json.load(f)
    for item in external:
        for w in item["windows"]:
            yield dict(**w,subject=item["subject"],sequence=item["sequence"],camera=item["camera"],
                   x=item["anchors"][str(w["a"])],y=item["anchors"][str(w["b"])])


def cases_match(cases):
    def key(v):return tuple(v[k] for k in ["pools","subject","sequence","camera","kind","a","b"])
    check={key(v):v for v in locked_cases()}
    original=len(check)
    for v in cases:
        if v["kind"]=="natural" and v["pools"]=="pilot":continue
        c=check.pop(key(v))
        assert v["scored"]==c["scored"] and c["side_match"]==1
        for q in ("x","y"):
            np.testing.assert_allclose(v[q],c[q],atol=1e-7,rtol=0)
    assert not check,list(check)[:4]
    print("Verified endpoints and target indices for",original,"intervals",flush=True)


def audit_ipn(args):
    # Only group codes and gap indices are retained.
    df=pd.read_csv(args.ipn/"results/natural_audit.csv")
    subjects={v:j+1 for j,v in enumerate(sorted(df.subject.unique()))}
    videos={v:j+1 for j,v in enumerate(sorted(df.video.unique()))}
    df["participant"]=df.subject.map(subjects)
    df["recording"]=df.video.map(videos)
    for video,g in df.groupby("video"):
        with np.load(args.ipn/"cache/tracks"/(video+".npz"),allow_pickle=False) as z:
            p,h,y=(z[k] for k in ("Pn","Hn","Gn"))
            def get(k):
                x=z[k];return np.stack([x.real,x.imag],axis=-1),z[k+"n"],z[k+"s"]
            av=anchors(get("P"),get("H"))
        intervals=list(spans((p==0)&(h==0)))
        assert len(intervals)==len(g)
        for (l,r),w in zip(intervals,g.sort_values("a").itertuples()):
            assert l==w.a+1 and r==w.b and r-l==w.L
            assert (int((y[l:r]==1).sum()),int((y[l:r]==0).sum()),int((y[l:r]>1).sum()))==(w.G0,w.GT0,w.GT2plus)
            state=("edge" if not l or r==len(y) else "over50" if r-l>50 else
                 "unclear_anchors" if l-1 not in av or r not in av else
                 "side_change" if av[l-1][1]!=av[r][1] else "ok")
            assert state==w.decision,(w.id,state,w.decision)
    return df[["id","participant","recording","split","a","b","L","decision","GT0","G0","GT2plus"]].copy()


def main(args):
    args.out.mkdir(exist_ok=True,parents=True)
    table=pd.read_csv(DATA/"cohort_index.csv",dtype=str)
    assert len(table)==538
    for key in ("subject","sequence","camera"):
        assert table[key].str.fullmatch(r"[A-Za-z0-9_-]+").all()
    ho={}
    for v in table[table.source=="ho"].itertuples():
        with (args.ho/v.sequence/"meta"/"0000.pkl").open("rb") as f:
            entry=NumericAnnotation(f,encoding="latin1").load()
        ho[v.subject,v.sequence]=tuple(np.round(np.asarray(entry["handBeta"],float).ravel(),2))
    codes=sorted(set(ho.values()))
    assert len(codes)==10 and all(subject==f"HG{codes.index(beta)+1:02d}" for (subject,_),beta in ho.items())
    initial=table[table.pools.str.contains("pilot|rule")]
    all_ranks=[];runs=[];cases=[];meta=[]
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        for result in workers.map(lambda v:score_camera(args,v),initial.itertuples()):
            all_ranks.extend(result)
        ranking=pd.DataFrame(all_ranks)
        ranking.to_csv(args.out/"camera_scores.csv.gz",index=False,compression=GZIP)
        print("Cameras",len(ranking),"discrepant labels",sum(ranking.selected!=ranking.best),flush=True)
        for i,(r,h,s) in enumerate(workers.map(lambda v:replay(args,v),table.itertuples())):
            runs.extend(r);cases.extend(h);meta.append(s)
            if i%60==59:print("Streams",i+1,"/",len(table),flush=True)
    m=pd.DataFrame(meta)
    m.to_csv(args.out/"enrolment.csv",index=False)
    pd.DataFrame(runs).to_csv(args.out/"run_index.csv.gz",index=False,compression=GZIP)
    print(m.groupby("source")[["n_votes","n_matches","natural","masked","excluded_frames"]].sum().to_string())
    cases_match(cases)
    assert (ranking.best==ranking.selected).all()
    ledger=audit_ipn(args)
    ledger.to_csv(args.out/"ipn_runs.csv.gz",index=False,compression=GZIP)
    print("IPN runs",len(ledger),"complete",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ["dex","export","ho","initial","fixed","ho-cache","ipn"]:
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(cli.parse_args())
