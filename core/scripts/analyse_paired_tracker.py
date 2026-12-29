"""Clip-level matched DIS and CoTracker3 comparisons from saved scores.

No tracker inference or GPU is required for analysis. Natural and masked
positions stay distinct even when their interval identifiers coincide.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,KEYS,intervals

DTYPE={"subject":str,"camera":str}
ID=KEYS+["kind","condition"]
PRIMARY=["chord","flow","AA","AF","FA","FF"]
TRACK=["time","AA","AF","FA","FF","drift","drift_A","drift_F","B10"]
EXPERIMENTS={
    "pilot":("sequence",2306,14981,3),
    "A":("subject",1146,7449,2),
    "B":("subject",4656,30083,2),
    "natural":("subject",166,1284,1)
}


def sources(which):
    if which=="pilot":
        h=pd.read_csv(DATA/"factorial.csv.gz",dtype=DTYPE)
        return h.assign(kind="synth",pool="pilot",side=h.side_match)
    f=pd.read_csv(DATA/"external_dex.csv.gz",dtype=DTYPE)
    if which=="natural":
        g=f[(f.kind=="natural")&f.pools.str.contains("A|B")].copy()
        g["pool"]=np.where(g.pools.str.contains("A"),"A","B")
        h=pd.read_csv(DATA/"external_ho.csv.gz",dtype=DTYPE)
        return pd.concat([g,h[h.kind=="natural"].assign(pool="HO")],ignore_index=True)
    mask=f.pools.str.split(",").apply(lambda s:which in s)
    return f[mask&(f.subject.astype(int)<=6)&(f.kind=="synth")&(f.condition!="jpeg")].assign(pool=which)


def joined(which,records=None):
    unit,nwin,nscores,ncond=EXPERIMENTS[which]
    if records is None:
        d=pd.read_csv(DATA/f"paired_ct3_{which}.csv.gz",dtype=DTYPE)
        assert len(d)==nscores*ncond
        assert len(d[KEYS[:5]].drop_duplicates())==nwin
    else:
        d=records.copy()
    assert not d.duplicated(ID).any()
    assert np.isfinite(d[TRACK].to_numpy()).all()
    assert d.max_query_residual.max()<1e-3
    assert d.mean_visibility.between(0,1).all()
    assert d.side.eq(1).all()
    assert (d.L==d.b-d.a-1).all()
    assert d.groupby(KEYS).chord.nunique().eq(1).all()
    f=sources(which)
    c=f[ID+["pool","side"]+PRIMARY]
    if records is None:assert len(c)==len(d)
    out=d.merge(c,on=ID+["pool","side"],suffixes=("_ct","_dis"),validate="1:1")
    assert len(out)==len(d)
    np.testing.assert_allclose(out.chord_dis,out.chord_ct,rtol=0,atol=1e-7)
    out["chord"]=out.chord_dis
    out["ct_minus_dis"]=out.time-out.flow
    out["ct_corrected_minus_dis"]=out.drift-out.flow
    out["ct_corrected_minus_time"]=out.drift-out.time
    out["ct_minus_dis_A"]=out.AA_ct-out.AA_dis
    out["ct_minus_dis_F"]=out.FF_ct-out.FF_dis
    out["ct_limit_minus_F"]=out.B10-out.FF_ct
    out["ct_limit_minus_chord"]=out.B10-out.chord
    assert out.ct_limit_minus_chord.max()<10.+1e-7
    out["ct_corrected_filter"]=out.drift_F-out.drift_A
    for t in ("ct","dis"):
        e,g,r,h=[out[name+"_"+t] for name in ["AA","FA","AF","FF"]]
        out[t+"_filter"]=h-e
        out[t+"_whole"]=.5*(g-e+h-r)
        out[t+"_local"]=.5*(r-e+h-g)
        out[t+"_F_minus_chord"]=h-out.chord
        np.testing.assert_allclose(out[t+"_filter"],out[t+"_whole"]+out[t+"_local"],atol=1e-10)
    out["interaction"]=out.ct_filter-out.dis_filter
    return out


VARIABLES=["ct_minus_dis","ct_corrected_minus_dis","ct_corrected_minus_time",
            "ct_minus_dis_A","ct_minus_dis_F","ct_filter","dis_filter","ct_corrected_filter",
            "ct_whole","ct_local","dis_whole","dis_local","ct_F_minus_chord","dis_F_minus_chord",
            "interaction","ct_limit_minus_F","ct_limit_minus_chord"]
METHODS=["chord","flow","time","AA_dis","FF_dis","AA_ct","FF_ct",
         "drift","drift_A","drift_F","B10"]


def paired(g,unit,pool):
    kind=g.kind.iloc[0]
    agg=g.groupby([unit,"condition"])[METHODS+VARIABLES].mean()
    parts,contrasts,means,curves,extreme,diagnostic=[],[],[],[],[],[]
    z=agg.reset_index().rename(columns={unit:"id"}).assign(pool=pool,kind=kind,unit=unit)
    parts.append(z)
    origin=agg.xs("original",level="condition")
    for condition,sub in g.groupby("condition"):
        d=agg.xs(condition,level="condition")
        assert origin.index.equals(d.index)
        for col in METHODS:
            s=(100*((sub[col]<=10)&(sub.side==1))).groupby(sub[unit]).mean()
            means.append(dict(pool=pool,unit=unit,kind=kind,condition=condition,method=col,n=len(d),
                    positions=len(sub),sequences=sub.sequence.nunique(),windows=len(sub[KEYS[:5]].drop_duplicates()),
                    mean=d[col].mean(),macro_success=s.mean(),pooled_success=100*(sub[col]<=10).mean()))
        for term in VARIABLES:
            contrasts.append(dict(pool=pool,unit=unit,kind=kind,regime=condition,term=term,**intervals(d[term])))
            if condition!="original":
                contrasts.append(dict(pool=pool,unit=unit,kind=kind,regime=condition+"_change",
                                      term=term,**intervals(d[term]-origin[term])))
        diagnostic.append(dict(pool=pool,kind=kind,unit=unit,condition=condition,
                     maximum_query_discrepancy=sub.max_query_residual.max(),
                     positions_through_10=int((sub.ct_limit_minus_chord>10+1e-7).sum()),
                     visible_fraction=sub.groupby(unit).mean_visibility.mean().mean(),
                     bidirectional_separation=sub.groupby(unit).distance_fb.mean().mean()))
    if kind=="synth":
        for L,sub in g.groupby("L"):
            z=sub.groupby([unit,"condition"])[METHODS+VARIABLES].mean()
            a=z.xs("original",level="condition")
            b=z.xs("patch",level="condition")
            for regime,c in [("original",a),("patch",b),("shift",b-a)]:
                for term in ["flow","time","drift","chord","AA_dis","FF_dis","AA_ct","FF_ct",
                             "ct_minus_dis","ct_minus_dis_F","ct_filter","dis_filter","interaction"]:
                    curves.append(dict(pool=pool,unit=unit,L=L,regime=regime,term=term,**intervals(c[term])))
        for term in ("ct_filter","dis_filter","interaction"):
            v=g.groupby([unit,"condition","L"])[term].mean().unstack(["condition","L"])
            common=(v["patch"]-v["original"])[[2,25]].dropna()
            if not len(common):continue
            extreme.append(dict(pool=pool,unit=unit,term=term,short=common[2].mean(),long=common[25].mean(),
                                **intervals(common[2]-common[25])))
    return parts,contrasts,means,curves,extreme,diagnostic


def main(out,inputs):
    data=[[] for _ in range(6)]
    for which in inputs:
        d=joined(which)
        blocks=([("10"+k if k!="HO" else "HO",v) for k,v in d.groupby("pool")] if which=="natural"
                else [("controlled" if which=="pilot" else "6"+which,d)])
        for key,f in blocks:
            units=["sequence","subject"] if which=="pilot" else ["subject"]
            for unit in units:
                for acc,results in zip(data,paired(f,unit,key)):
                    acc.extend(results)
    out.mkdir(exist_ok=True,parents=True)
    for k,results in zip(["units","contrasts","means","length","extremes","diagnostics"],data):
        if not results:continue
        p=pd.concat(results,ignore_index=True) if k=="units" else pd.DataFrame(results)
        p.to_csv(out/f"paired_{k}.csv",index=False)
        if k=="contrasts":
            s=p[((p.pool=="controlled")&(p.unit=="sequence"))|(p.pool!="controlled")]
            print(s.query("(regime=='patch_change' and term in ['ct_filter','dis_filter','interaction']) or "
                          "(regime=='original' and term in ['ct_minus_dis','ct_minus_dis_F'])")[
                ["pool","unit","kind","regime","term","n","effect","lo","hi","pos"]].round(3).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    cli.add_argument("--inputs",nargs="+",default=list(EXPERIMENTS),choices=list(EXPERIMENTS))
    arg=cli.parse_args()
    main(arg.out,arg.inputs)
