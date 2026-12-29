"""Supply the paired unit means required to verify the primary numerical claims.

Replace original codes with consecutive, within-sample labels. Coordinates,
video names, times, camera serial numbers and identifier keys are not exported.
"""
import argparse
from pathlib import Path
import pandas as pd

BASE=Path(__file__).resolve().parents[1]


def pseudonyms(s,prefix):
    index={v:prefix+str(i+1).zfill(2) for i,v in enumerate(sorted(set(s)))}
    return s.map(index)


def prepare(out):
    positions=pd.read_csv(out/"ipn_scores.csv.gz")
    pool=positions[(positions.split=="val6")&positions.L.between(6,14)]
    underlying=pd.read_csv(BASE/"data"/"case_index.csv").set_index("case")
    ties=[]
    for tag in ("copy","linear","other"):
        f=pool[pool.tag==tag]
        center=f.chord.median()
        gap=(f.chord-center).abs()
        z=f[gap<=gap.min()+1.e-9].sort_values(["L","k","row"])
        assert len(z)==(1 if tag=="copy" else 2)
        for j,p in enumerate(z.itertuples()):
            if j==0:
                chosen=underlying.loc[tag]
                assert (p.L,p.k)==(chosen.L,chosen.k)
                assert abs(chosen.chord-p.chord)<1.e-8 and abs(chosen.FF-p.FF)<1.e-8
            ties.append(dict(target=tag,eligible=len(f),pool_median=center,shown=int(j==0),
                          L=p.L,k=p.k,chord=p.chord,FF=p.FF))
    pd.DataFrame(ties).to_csv(out/"case_selection.csv",index=False)
    raw=pd.read_csv(out/"ipn_people.csv")
    ipn=[]
    for split,x in raw[raw.target.isin(["other","pattern","known"])].groupby("split"):
        x=x[["split","target","group","chord","flow","AA","FF","success_AA","success_FF"]].copy()
        x["group"]=pseudonyms(x.group,"P" if split=="val6" else "C")
        x["delta"]=x.FF-x.AA
        ipn.append(x.sort_values(["group","target"]))
    y=pd.concat(ipn,ignore_index=True)
    assert len(y)==3*37 and not y.duplicated(["group","target"]).any()
    y.to_csv(out/"audit_ipn_units.csv",index=False)
    src=pd.read_csv(out/"paired_units.csv",dtype={"id":str})
    parts=[]
    for pool,unit,prefix in [("controlled","sequence","S"),("6A","subject","D"),("6B","subject","D")]:
        h=src[(src.pool==pool)&(src.unit==unit)&(src.kind=="synth")].copy()
        h["group"]=pseudonyms(h.id,prefix)
        cols=["pool","unit","group","condition","chord","flow","time","AA_dis","FF_dis",
              "AA_ct","FF_ct","ct_whole","ct_local","dis_whole","dis_local"]
        parts.append(h[cols].sort_values(["group","condition"]))
    y=pd.concat(parts,ignore_index=True)
    assert len(y)==3*49+2*6*2 and not y.duplicated(["pool","group","condition"]).any()
    y.to_csv(out/"audit_motion_units.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    prepare(cli.parse_args().out)
