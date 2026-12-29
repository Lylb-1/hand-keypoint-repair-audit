"""Optional local preprocessing of the IPN detector/flow cache.

No video and no reference coordinates are exported. The arrays are inner
products of per-joint residuals and the entries needed for audit and grouping.
See README for the input schema. Use 'analyse_ipn.py' on the supplied arrays
to reproduce fitting without accessing any private cache.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("cache_root", type=Path)
    cli.add_argument("--dest", type=Path, default=BASE/"rebuilt")
    args = cli.parse_args()
    root, out = args.cache_root, args.dest
    out.mkdir(exist_ok=True, parents=True)
    windows = pd.read_csv(root/"results/frozen_natural.csv")
    audits = pd.read_csv(root/"results/frame_audit.csv.gz")
    audit = audits.loc[(audits.ref_n == 1) & (audits.kind == "natural")]
    audit = audit.set_index(["id", "frame1"], verify_integrity=True)
    subs = {k: i+1 for i, k in enumerate(sorted(windows.subject.unique()))}
    vids = {k: i+1 for i, k in enumerate(sorted(windows.video.unique()))}
    ns = pd.read_csv(root/"results/natural_audit.csv")
    totals = ns.groupby("decision").agg(windows=("id", "size"),
                                        positions=("L", "sum"), single=("G0", "sum"))
    totals.to_csv(out/"ipn_entry.csv")
    ix = 0
    windows["start_row"] = windows.L.cumsum()-windows.L
    stats, records = [], []
    for v, frag in windows.groupby("video", sort=False):
        with np.load(root/"cache/tracks"/(v+".npz"), allow_pickle=False) as d:
            P, H, Y, S, N = (d[k] for k in ("P", "H", "G", "Gs", "Gn"))
        with np.load(root/"cache/natural+short"/(v+".npz"), allow_pickle=False) as data:
            for w in frag.itertuples():
                x = (P if w.left == "P" else H)[w.a]
                y = (P if w.right == "P" else H)[w.b]
                F, B = data[w.id]
                u = np.arange(1, w.L+1)[:, None]/(w.L + 1)
                C = (1-u)*x+u*y
                D = (1-u)*F+u*B-C
                z = C-C.mean(axis=1, keepdims=True)
                var = (abs(z)**2).mean(axis=1)
                assert var.min() > 1.e-10
                G = D.mean(axis=1, keepdims=True) + z*((z.conj()*D).mean(axis=1)/var)[:, None]
                R = D-G
                T = Y[w.a+1:w.b]-C
                prod = np.stack([abs(T)**2, abs(G)**2, abs(R)**2, (T.conj()*G).real,
                                 (T.conj()*R).real, (G.conj()*R).real], axis=2)
                for j, t in enumerate(range(w.a+1, w.b)):
                    if N[t] != 1:
                        continue
                    z0 = audit.loc[(w.id, t+1)]
                    valid = S[t-1] == S[t] == S[t+1] and S[t] != 0
                    second = abs(2*Y[t]-Y[t-1]-Y[t+1]).max() if valid else np.nan
                    copy = min(abs(Y[t]-Y[t-1]).max(), abs(Y[t]-Y[t+1]).max()) if valid else np.nan
                    tag = ("unavailable" if not valid else "copy" if copy <= 1e-4
                           else "linear" if second <= 1e-4 else "other")
                    assert tag == z0.ref_class and valid == bool(z0.three)
                    assert int(w.side == S[t]) == z0.side_match
                    stats.append(prod[j])
                    records.append(dict(row=w.start_row+j, group=subs[w.subject], video=vids[v],
                                        split=w.split, gap=w.id, L=w.L, k=j+1, tag=tag,
                                        side=int(z0.side_match), copy_px=copy, second_px=second))
                    ix += 1
    meta = pd.DataFrame(records)
    order = np.argsort(meta.row.to_numpy())
    meta = meta.iloc[order].reset_index(drop=True)
    values = np.stack(stats)[order]
    assert ix == 15538 and np.isfinite(values).all() and meta.row.is_unique
    assert len(meta.video.unique()) == 143
    meta.to_csv(out/"ipn_frames.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    np.savez_compressed(out/"ipn_inner_products.npz", gram=values)
    print(totals, meta.groupby(["split", "tag"]).size(), values.shape, sep="\n")


if __name__ == "__main__":
    main()
