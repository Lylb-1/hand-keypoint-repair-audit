"""Clip-limited CoTracker3 on exactly the windows used by the DIS experiment.

Inputs are restricted to one gap and its endpoints. Use your own local
installation of the official CoTracker3 library and its licensed weights.
No checkpoints, images or proprietary code are redistributed here.
"""
import argparse, csv, functools, gzip, hashlib, json, time
from pathlib import Path
import cv2
import numpy as np
from replay_flow import BASE,DATA,project,patch_bgr,jpeg_bgr
from replay_limits import source
from replay_external import read_images

CK_SHA="2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"
FIELDS=["subject","sequence","camera","pool","a","b","frame","kind","condition","L",
        "side","chord","time","AA","AF","FA","FF","drift","drift_A","drift_F",
        "mean_visibility","max_query_residual","distance_fb","B10"]


def load_model(args):
    import torch
    from cotracker.predictor import CoTrackerPredictor
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=CK_SHA:
        raise ValueError("Use the specified public scaled_offline.pth checkpoint")
    torch.set_num_threads(2)
    torch.manual_seed(2625)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    net=CoTrackerPredictor(checkpoint=None,offline=True,window_len=60)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    net.model.load_state_dict(state.get("model",state),strict=True)
    # Bound only the size of feature-extraction batches. The attention model
    # sees the full clip in a single call. Clip length is at most 52.
    net.model.forward=functools.partial(net.model.forward,fmaps_chunk_size=8)
    return net.eval().to(args.device)


def query(net,images,x,y,device):
    import torch
    with torch.inference_mode():
        video=torch.from_numpy(images).permute(0,3,1,2).unsqueeze(0).to(device,dtype=torch.float32)
        def one(clip,p,reverse):
            q=torch.zeros((1,21,3),device=device)
            q[0,:,1:]=torch.as_tensor(p,device=device,dtype=torch.float32)
            pos,vis=net(clip,queries=q)
            assert pos.shape==(1,len(images),21,2)
            if reverse:
                pos=pos.flip(1)
                vis=vis.flip(1)
            return pos[0].cpu().numpy().astype(float),vis[0].cpu().numpy()
        U,v1=one(video,x,False)
        V,v2=one(video.flip(1),y,True)
        peak=max(abs(U[0]-x).max(),abs(V[-1]-y).max())
        assert peak<1.e-3 and np.isfinite(U).all() and np.isfinite(V).all()
        return U,V,(v1.mean(1)+v2.mean(1))/2,peak


def score(net,device,frames,gt,w,regime,mats):
    a,b=w["a"],w["b"]
    x,y=np.array(w["x"]),np.array(w["y"])
    L=b-a-1
    images=np.stack([frames[t]["original" if t in (a,b) else regime] for t in range(a,b+1)])
    U,V,vis,peak=query(net,images,x,y,device)
    k=np.asarray(w["scored"])-a
    u=k/(L+1)
    z=u[:,None,None]
    ref=np.stack([gt[t] for t in w["scored"]])
    C=(1-z)*x+z*y
    W=(1-z)*U[k]+z*V[k]
    alt=.5*(U[k]+z*(y-U[-1])+V[k]+(1-z)*(x-V[0]))
    X=np.column_stack([np.ones(len(k)),np.full(len(k),np.log1p(L)/4),4*u*(1-u)])
    gains=np.clip(X @ mats,0,1)
    def repair(method):
        G,_=project(C,method-C)
        R=method-C-G
        return [C+gains[i,:,0,None,None]*G+gains[j,:,1,None,None]*R
                for i,j in ((0,0),(0,1),(1,0),(1,1))]
    AA,AF,FA,FF=repair(W)
    drA,_,_,drF=repair(alt)
    dist=np.linalg.norm(FF-C,axis=2).mean(1)
    B10=C+np.minimum(1.,10./np.maximum(dist,1.e-15))[:,None,None]*(FF-C)
    errors=np.linalg.norm(np.stack([C,W,AA,AF,FA,FF,alt,drA,drF,B10])-ref,axis=3).mean(2)
    separation=np.linalg.norm(U[k]-V[k],axis=2).mean(1)
    assert np.all(errors[-1]<=errors[0]+10+1.e-8)
    return [[*errors[:-1,i],vis[j],peak,separation[i],errors[-1,i]] for i,j in enumerate(k)]


def tasks(pool):
    blocks=[]
    for m in source():
        if pool=="pilot":win=[w for w in m["windows"] if w["pools"]=="pilot"]
        elif pool=="natural":win=[w for w in m["windows"] if w["kind"]=="natural"]
        else:win=[w for w in m["windows"] if w["kind"]=="synth" and w["pools"]==pool]
        if win:blocks.append({**m,"windows":win})
    return blocks


def run_block(net,args,mats,pool,item,writer,scorer=score,fields=FIELDS,requested=None):
    ws=item["windows"]
    wanted={t for w in ws for t in range(w["a"],w["b"]+1)}
    active={t for w in ws for t in w["scored"]}
    stress={t for w in ws if w["kind"]=="synth" for t in range(w["a"]+1,w["b"])}
    frames,targets={},{}
    for t,im,gt in read_images(args,item,wanted,active):
        assert im.shape==(480,640,3)
        frames[t]={"original":cv2.cvtColor(im,cv2.COLOR_BGR2RGB)}
        if t in stress:
            frames[t]["patch"]=cv2.cvtColor(patch_bgr(im,gt),cv2.COLOR_BGR2RGB)
            if pool=="pilot":
                frames[t]["jpeg"]=cv2.cvtColor(jpeg_bgr(im),cv2.COLOR_BGR2RGB)
        if t in active:targets[t]=gt
    conditions={"pilot":["original","patch","jpeg"],"natural":["original"],
                "A":["original","patch"],"B":["original","patch"]}[pool]
    for w in ws:
        a,b=w["a"],w["b"]
        for regime in conditions:
            if requested is not None and regime not in requested:continue
            values=scorer(net,args.device,frames,targets,w,regime,mats)
            for t,v in zip(w["scored"],values):
                row=(item["subject"],item["sequence"],item["camera"],w["pools"],a,b,t,
                     w["kind"],regime,b-a-1,w["side_match"],*v)
                assert len(row)==len(fields)
                writer.writerow(row)


def main(args):
    import torch
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    args.parts.mkdir(exist_ok=True,parents=True)
    saved=json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    mats=np.stack([saved["M_all_known_11878"],saved["M_clean_3281"]])
    net=load_model(args)
    print("CoTracker3",net.interp_shape,torch.__version__,args.device,flush=True)
    for pool in args.pool:
        t0=time.monotonic()
        jobs=tasks(pool)
        total=sum(len(m["windows"]) for m in jobs)
        expected={"pilot":2306,"natural":166,"A":1146,"B":4656}[pool]
        assert total==expected
        print(f"{pool}: {len(jobs)} blocks / {total} windows",flush=True)
        n=0
        files=[]
        for j,item in enumerate(jobs):
            dst=args.parts/f"{pool}_{j:04d}.csv"
            files.append(dst)
            if not dst.is_file():
                tmp=dst.with_suffix(".tmp")
                with tmp.open("w",encoding="utf8",newline="") as f:
                    run_block(net,args,mats,pool,item,csv.writer(f,lineterminator="\n"))
                tmp.replace(dst)
            n+=len(item["windows"])
            mb=torch.cuda.max_memory_allocated()/1.e6 if args.device.startswith("cuda") else 0
            print(f"{pool}: {j+1}/{len(jobs)} blocks, {n} windows, {time.monotonic()-t0:.1f} s, {mb:.0f} MB peak",flush=True)
        target=args.out/f"paired_ct3_{pool}.csv.gz"
        with gzip.GzipFile(str(target),"wb",mtime=0) as f:
            f.write((",".join(FIELDS)+"\n").encode())
            for p in files:f.write(p.read_bytes())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("dex","export","ho","checkpoint"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--pool",nargs="+",default=["pilot","natural","A","B"],choices=["pilot","natural","A","B"])
    cli.add_argument("--parts",type=Path,default=BASE/"rebuilt"/"paired_parts")
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(cli.parse_args())
