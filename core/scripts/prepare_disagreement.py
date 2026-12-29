"""Extract directional separation from the same unmodified IPN DIS traces."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"data"


def main(source,out):
    d=pd.read_csv(DATA/"ipn_frames.csv.gz")
    ids=set(d.row)
    windows=pd.read_csv(source/"results/frozen_natural.csv")
    windows["start_row"]=windows.L.cumsum()-windows.L
    rows=[]
    for video,block in windows.groupby("video",sort=False):
        with np.load(source/"cache/natural+short"/(video+".npz"),allow_pickle=False) as z:
            for w in block.itertuples():
                u,v=z[w.id]
                assert u.shape==v.shape==(w.L,21)
                fb=np.abs(u-v).mean(1)
                for j,x in enumerate(fb):
                    if w.start_row+j in ids:rows.append((w.start_row+j,w.id,j+1,x))
    sep=pd.DataFrame(rows,columns=["row","gap","k","fb_distance"]).sort_values("row")
    assert len(sep)==len(d)==15538 and len(d.merge(sep,validate="1:1"))==len(d)
    assert sep.fb_distance.ge(0).all() and np.isfinite(sep.fb_distance).all()
    out.mkdir(parents=True,exist_ok=True)
    sep[["row","fb_distance"]].to_csv(out/"ipn_disagreement.csv.gz",index=False,
                                       compression={"method":"gzip","mtime":0})
    print("Paired entries",len(sep))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    a=p.parse_args()
    main(a.source,a.out)
