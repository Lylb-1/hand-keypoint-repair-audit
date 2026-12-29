"""Optional preprocessing of locally stored corrected CoTracker3 records.

ONLY load the published structure of a trusted local numeric experiment cache.
All ordinary analyses use the precomputed inner products, not pickle.
"""
from pathlib import Path
import argparse
import pickle
import numpy as np
import pandas as pd


class NumericReader(pickle.Unpickler):
    def find_class(self, module, name):
        return {("numpy.core.multiarray","scalar"):np.core.multiarray.scalar,
                ("numpy.core.numeric","_frombuffer"):np.core.numeric._frombuffer,
                ("numpy","dtype"):np.dtype}[module,name]


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("records", type=Path)
    arg.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"rebuilt")
    args = arg.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with args.records.open("rb") as stream:
        windows = NumericReader(stream).load()
    data = []
    grams = []
    for w in windows:
        a, b = int(w["a"]), int(w["b"])
        T = w["_gt"]-w["_lin"]
        all_q = []
        for suffix in ("", "_ct"):
            g, r = w["_gm"+suffix], w["_lm"+suffix]
            q = np.stack([(x*y).sum(-1) for x,y in
                          ((T,T),(g,g),(r,r),(T,g),(T,r),(g,r))], -1)
            all_q.append(q)
        Q = np.stack(all_q, axis=1)
        for j in np.flatnonzero(w["_ok"]):
            grams.append(Q[j])
            data.append(dict(subject=int(w["subject"]), seq_id=w["seq_id"], cam=w["cam"],
                             a=a,b=b,L=b-a-1,k=j+1,kind=w["kind"],gt_frame=a+1+j,
                             side=int(w["gt_side_sign"]==w["side"])))
    gram = np.asarray(grams)
    meta = pd.DataFrame(data)
    assert np.isfinite(gram).all() and len(meta)==12007
    print(meta.groupby("kind").size(), gram.shape)
    meta.to_csv(args.out/"tracker_index.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    np.savez_compressed(args.out/"tracker_inner_products.npz",gram=gram)


if __name__=="__main__":
    main()
