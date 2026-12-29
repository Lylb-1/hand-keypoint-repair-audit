"""Select the three median cases and construct de-identified plotting coordinates.

This optional step uses the same local cache as prepare_ipn.py. No photographs
are required. Only relative plot coordinates and derived errors are exported.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import json
from analyse_ipn import BASE, DATA


def main(args):
    scores = pd.read_csv(args.scores)
    chosen = scores[(scores.split == "val6") & scores.L.between(6,14)]
    windows = pd.read_csv(args.cache/"results/frozen_natural.csv").set_index("id")
    M = np.array(json.loads((DATA/"model_matrices.json").read_text())["M_clean_3281"])
    full_fit = np.array(json.loads((DATA/"model_matrices.json").read_text())["M_all_known_11878"])
    rows, plots, summary, repairs = [], [], [], []
    for name in ("copy","linear","other"):
        t = chosen[chosen.tag == name]
        md = t.chord.median()
        # The two inherited even-sized examples are the shorter of the two
        # tied central cases. Recover that choice without inspecting F.
        dev=abs(t.chord-md)
        ties=t[dev<=dev.min()+1.e-9].sort_values(["L","k","row"])
        sel=ties.iloc[0]
        assert abs(sel.chord-md)<=dev.min()+1.e-9
        w = windows.loc[sel.gap]
        with np.load(args.cache/"cache/tracks"/(w.video+".npz"),allow_pickle=False) as d:
            x,y = d[w.left][w.a],d[w.right][w.b]
            gt = d["G"][w.a+1:w.b]
        with np.load(args.cache/"cache/natural+short"/(w.video+".npz"),allow_pickle=False) as f:
            fw,bw = f[sel.gap]
        u = (np.arange(1,w.L+1)/(w.L+1))[:,None]
        X = np.column_stack((np.ones(w.L),np.full(w.L,np.log1p(w.L)/4),4*u*(1-u)))
        C = (1-u)*x+u*y
        W = (1-u)*fw+u*bw
        z = C-C.mean(1,keepdims=True)
        D = W-C
        G = D.mean(1,keepdims=True)+z*((z.conj()*D).mean(1)/(abs(z)**2).mean(1))[:,None]
        R = D-G
        alpha = np.clip(X @ M,0,1)
        P = C+alpha[:,0:1]*G+alpha[:,1:2]*R
        sub = scores[scores.gap == sel.gap].sort_values("k")
        np.testing.assert_allclose(abs(P-gt).mean(1)[sub.k-1],sub.FF,atol=1e-7)
        np.testing.assert_allclose(abs(C-gt).mean(1)[sub.k-1],sub.chord,atol=1e-7)
        summary.append(dict(case=name,window=sel.gap,L=w.L,k=sel.k,n_eligible=len(t),
                            pool_median=md,chord=sel.chord,FF=sel.FF))
        for q in sub.itertuples():
            plots.append(dict(case=name,k=q.k,tag=q.tag,chord=q.chord,FF=q.FF))
        j = int(sel.k)-1
        # Preserve the same translation and isotropic scale for all skeletons
        # within one case. Preserve handedness and image orientation.
        bundle = {"chord":C[j],"model":P[j],"reference":gt[j]}
        tmp = np.concatenate(list(bundle.values()))
        center = (tmp.real.min()+tmp.real.max())/2+1j*(tmp.imag.min()+tmp.imag.max())/2
        full = max(np.ptp(tmp.real),np.ptp(tmp.imag))
        for label,points in bundle.items():
            for pos,p in enumerate((points-center)/full):
                rows.append(dict(case=name,display=label,joint=pos,x=round(p.real,4),y=round(p.imag,4)))
        if name=="linear":
            af = np.clip(X @ full_fit,0,1)
            A = C+af[:,0:1]*G+af[:,1:2]*R
            np.testing.assert_allclose(abs(A-gt).mean(1)[sub.k-1],sub.AA,atol=1e-7)
            np.testing.assert_allclose(abs(W-gt).mean(1)[sub.k-1],sub.flow,atol=1e-7)
            for tag,arr in [('chord',C),('flow',W),('full',A),('model',P)]:
                repairs.append(dict(case=name,display=tag,k=j+1,L=w.L,error_px=float(np.abs(arr[j]-gt[j]).mean())))
            a = np.stack([x, C[j], W[j], C[j]+G[j], P[j], y])
            # No reference coordinates in this strip. The image scale is
            # fixed across the seven states and their positions are preserved.
            center=(a.real.min()+a.real.max())/2+1j*(a.imag.min()+a.imag.max())/2
            for label,pts in zip(["left","chord","flow","global","model","right","full"],[*a,A[j]]):
                for idx,p in enumerate(pts-center):
                    rows.append(dict(case="pipeline",display=label,joint=idx,
                                     x=round(p.real,4),y=round(p.imag,4)))
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(repairs).to_csv(args.out/"case_repairs.csv",index=False)
    pd.DataFrame(summary).to_csv(args.out/"case_index.csv",index=False)
    pd.DataFrame(rows).to_csv(args.out/"case_geometry.csv",index=False)
    pd.DataFrame(plots).to_csv(args.out/"case_trajectory.csv",index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("cache",type=Path)
    cli.add_argument("--scores",type=Path,default=BASE/"results/ipn_scores.csv.gz")
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(cli.parse_args())
