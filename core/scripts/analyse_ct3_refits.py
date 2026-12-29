"""Matched offline CoTracker3 rerun with IPN-trained source-specific coefficients.

The first and second pass must return the same four control columns. Each
inner join is checked against both inputs. Natural gaps have no patch arm.
All intervals use a paired unit difference, never a row-level standard error.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse_flow import DATA, BASE, KEYS, intervals
from analyse_paired_tracker import DTYPE, EXPERIMENTS

K=KEYS+["pool","kind","condition","L","side"]
R=KEYS[:3]+["frame"]
CHECK=["chord","time","AA","FF"]
EST=["constA","constF","nativeAA","nativeAF","nativeFA","nativeFF","nativeConstA","nativeConstF"]
RAW=["chord","time","AA","FF","constA","constF","nativeAA","nativeFF","nativeConstA","nativeConstF"]
TERMS=["frozen","native","fixed_frozen","fixed_native","whole","local","native_minus_frozen",
       "timing_frozen","timing_native","native_F_minus_frozen_F","native_F_minus_direct",
       "native_F_minus_chord","native_A_minus_frozen_A","scaled_native","scaled_frozen",
       "success_native","success_frozen"]


def control(rows,old,scale):
    assert not rows.duplicated(K).any() and not old.duplicated(K).any()
    assert np.isfinite(rows[CHECK+EST+["query_error"]].to_numpy()).all()
    assert rows[CHECK+EST].min().min()>=0
    assert (rows.L==rows.b-rows.a-1).all() and rows.side.eq(1).all()
    assert rows.query_error.max()<.001
    y=rows.merge(old[K+CHECK],on=K,suffixes=("","_check"),validate="1:1")
    assert len(y)==len(rows)==len(old)
    peaks={}
    for name in CHECK:
        peaks["max_difference_"+name]=abs(y[name]-y[name+"_check"]).max()
        np.testing.assert_allclose(y[name],y[name+"_check"],rtol=0,atol=1.e-6)
    y=y.merge(scale[R+["radius"]],on=R,how="left",validate="m:1")
    assert len(y)==len(rows) and y.radius.gt(0).all()
    y["frozen"]=y.FF-y.AA
    y["native"]=y.nativeFF-y.nativeAA
    y["fixed_frozen"]=y.constF-y.constA
    y["fixed_native"]=y.nativeConstF-y.nativeConstA
    y["whole"]=.5*(y.nativeFA-y.nativeAA+y.nativeFF-y.nativeAF)
    y["local"]=.5*(y.nativeAF-y.nativeAA+y.nativeFF-y.nativeFA)
    np.testing.assert_allclose(y.whole+y.local,y.native,rtol=0,atol=1e-10)
    y["native_minus_frozen"]=y.native-y.frozen
    y["timing_frozen"]=y.frozen-y.fixed_frozen
    y["timing_native"]=y.native-y.fixed_native
    y["native_F_minus_frozen_F"]=y.nativeFF-y.FF
    y["native_A_minus_frozen_A"]=y.nativeAA-y.AA
    y["native_F_minus_direct"]=y.nativeFF-y.time
    y["native_F_minus_chord"]=y.nativeFF-y.chord
    y["scaled_native"]=100*y.native/y.radius
    y["scaled_frozen"]=100*y.frozen/y.radius
    y["success_native"]=100*((y.nativeFF<=10).astype(float)-(y.nativeAA<=10).astype(float))
    y["success_frozen"]=100*((y.FF<=10).astype(float)-(y.AA<=10).astype(float))
    return y,peaks


def results(f,pool,unit,out):
    synth=f.kind.iloc[0]=="synth"
    assert f.kind.nunique()==1
    coef=f.groupby([unit,"condition"])[RAW+TERMS].mean()
    o=coef.xs("original",level=1)
    base=f[f.condition=="original"]
    header=dict(pool=pool,unit=unit,positions=len(base),windows=len(base[KEYS[:5]].drop_duplicates()))
    if synth:
        h=f[f.condition=="patch"]
        common=[x for x in K if x!="condition"]
        assert len(h)==len(base)==len(h.merge(base,on=common,validate="1:1"))
    for arm,g in f.groupby("condition"):
        a=coef.xs(arm,level=1)
        assert o.index.equals(a.index)
        for method in RAW:
            v=g[method]
            out["means"].append(dict(**header,regime=arm,n=len(a),method=method,
              mean=a[method].mean(),pct_radius=(100*v/g.radius).groupby(g[unit]).mean().mean(),
              success=(100*(v<=10)).groupby(g[unit]).mean().mean()))
        for k in TERMS:
            out["contrasts"].append(dict(**header,regime=arm,term=k,**intervals(a[k])))
    if not synth:return
    shift=coef.xs("patch",level=1)-o
    np.testing.assert_allclose(shift.chord,0.,atol=1.e-8)
    for k in TERMS:
        out["contrasts"].append(dict(**header,regime="shift",term=k,**intervals(shift[k])))
    by=f.groupby([unit,"L","condition"])[TERMS].mean()
    s=by.xs("patch",level=2)-by.xs("original",level=2)
    for k in ["native","frozen","whole","fixed_native","fixed_frozen","timing_native",
              "timing_frozen","native_minus_frozen"]:
        for L,v in s.groupby(level=1):
            out["length"].append(dict(pool=pool,unit=unit,L=L,term=k,**intervals(v[k])))
        common=s[k].unstack("L")[[2,25]].dropna()
        assert len(common)>0
        out["extremes"].append(dict(pool=pool,unit=unit,term=k,short=common[2].mean(),
           long=common[25].mean(),**intervals(common[2]-common[25])))


def main(outdir):
    out={k:[] for k in ("means","contrasts","replication","length","extremes")}
    lookup=pd.read_csv(DATA/"external_scale.csv.gz",dtype=DTYPE)
    new=pd.read_csv(DATA/"ct3_refit.csv.gz",dtype=DTYPE)
    assert len(new)==106310 and not new.duplicated(K).any()
    seen=0
    for name,(unit,nwin,npos,_) in EXPERIMENTS.items():
        old=pd.read_csv(DATA/f"paired_ct3_{name}.csv.gz",dtype=DTYPE).query("condition!='jpeg'")
        rows=new[new.kind=="natural"] if name=="natural" else new[(new.kind=="synth")&(new.pool==name)]
        assert len(rows)==npos*(1 if name=="natural" else 2)
        assert len(rows[KEYS[:5]].drop_duplicates())==nwin
        y,peaks=control(rows,old,lookup)
        seen+=len(y)
        out["replication"].append(dict(cohort=name,rows=len(y),windows=nwin,positions=npos,
            max_query_error=rows.query_error.max(),**peaks))
        if name=="natural":
            for p,f in y.groupby("pool"):
                results(f,"10"+p if p!="HO" else "HO","subject",out)
        else:
            results(y,"controlled" if name=="pilot" else "6"+name,unit,out)
            if name=="pilot":results(y,"controlled","subject",out)
    assert seen==len(new)
    outdir.mkdir(parents=True,exist_ok=True)
    for k,data in out.items():
        x=pd.DataFrame(data)
        x.to_csv(outdir/f"ct3_refit_{k}.csv",index=False)
        if k=="replication":print(x.to_string(index=False))
        if k in ("contrasts","extremes"):
            if k=="contrasts":x=x[x.regime=="shift"]
            print(k,x[x.term.isin(["native","whole","frozen","fixed_native","fixed_frozen"])][
              ["pool","unit","term","n","effect","lo","hi","tlo","thi","pos"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(ap.parse_args().out)
