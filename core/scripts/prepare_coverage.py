"""Optional: export detector counts on evaluated cameras without any pose arrays.

The four arguments refer to per-camera MediaPipe output caches and ParityLab
metadata. No images or benchmark annotations are read or copied here.
"""
from pathlib import Path
import argparse,gzip,json,re
import numpy as np
import pandas as pd
from analyse_flow import DATA,BASE,KEYS


def counts(args,row,pilot):
    sub,seq,cam=row["subject"],row["sequence"],row["camera"]
    assert all(re.fullmatch(r"[0-9A-Za-z_-]+",s) for s in [sub,seq,cam])
    if pilot:
        path,=args.initial.glob(f"*-subject-{sub}__{seq}__cam{cam}.npz")
        ids=None
    elif sub.startswith("HG"):
        path=args.ho/(seq+".npz")
        with np.load(path,allow_pickle=False) as z:
            ids=z["ids"].astype(int)
    elif int(sub)<7:
        path=args.fixed/f"paritylab__{seq}____cam{cam}.npz"
        table=(args.export/seq/cam/"camera"/"frames.jsonl").read_text(encoding="utf8").splitlines()
        ids=[int(Path(json.loads(l)["source_locator"]["member"]).stem.split("_")[-1]) for l in table]
    else:
        path,=args.fixed.glob(f"local_official__*-subject-{sub}__{seq}__cam{cam}.npz")
        ids=None
    with np.load(path,allow_pickle=False) as a:
        if ids is None:
            ids=np.arange(len(a["Pn"]))
        Pn,Hn=a["Pn"],a["Hn"]
        assert len(ids)==len(set(ids))==len(Pn)==len(Hn)
        # Retain raw counts. Every count above 1 is ambiguous at an anchor.
        assert np.all((0<=Pn)&(0<=Hn))
        return pd.DataFrame({"frame":ids,"P":Pn,"H":Hn}).assign(
            subject=sub,sequence=seq,camera=cam,stream="pilot" if pilot else "external")


def main(args):
    rows=[]
    for name,flag in [("anchor_windows",True),("external_windows",False)]:
        with gzip.open(DATA/(name+".json.gz"),"rt") as f:items=json.load(f)
        items={(x["subject"],x["sequence"],x["camera"]):x for x in items}
        for key in sorted(items):
            rows.append(counts(args,items[key],flag))
    all_rows=pd.concat(rows,ignore_index=True)
    print(all_rows.groupby("stream").size())
    args.out.mkdir(exist_ok=True,parents=True)
    all_rows.to_csv(args.out/"detector_counts.csv.gz",index=False,compression=dict(method="gzip",mtime=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("initial","fixed","ho","export"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(cli.parse_args())
