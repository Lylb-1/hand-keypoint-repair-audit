"""Sensitivity to target side, reference revisions and selection of intervals."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,KEYS,intervals
from analyse_ipn import summarize


def transfer_data():
    counts=pd.read_csv(DATA/"detector_counts.csv.gz",dtype={"subject":str,"camera":str})
    fkeys=[*KEYS[:3],"frame"]
    wkeys=KEYS[:5]
    for name in ["factorial","external_dex","external_ho"]:
        a=pd.read_csv(DATA/(name+".csv.gz"),dtype={"subject":str,"camera":str})
        initial=name=="factorial"
        c=counts[counts.stream==("pilot" if initial else "external")]
        assert not c.duplicated(fkeys).any()
        if initial:
            a["kind"]="synth"
            a["pools"]="pilot"
        d=a.merge(c,on=fkeys,validate="m:1")
        assert len(a)==len(d)
        assert ((d.kind!="natural") | ((d.P==0)&(d.H==0))).all()
        for field in ("a","b"):
            links=a[wkeys].drop_duplicates()
            q=links.merge(c.rename(columns={"frame":field}),on=KEYS[:3]+[field],validate="m:1")
            assert len(q)==len(links)
            assert ((q.P<=1)&(q.H<=1)&(q.P+q.H>0)).all()
        d=d[d.kind=="synth"].copy()
        assert (d.groupby(wkeys+["condition"]).frame.transform("size")==d.b-d.a-1).all()
        d["delta"]=d.FF-d.AA
        d["vs_flow"]=d.FF-d.flow
        d["empty"]=(d.P==0)&(d.H==0)
        d["multi"]=(d.P>1)|(d.H>1)
        d["has_empty"]=d.groupby(wkeys)["empty"].transform("max")
        d["has_multi"]=d.groupby(wkeys)["multi"].transform("max")
        if initial:
            yield "controlled","sequence",d
        elif name.endswith("ho"):
            yield "HO","subject",d
        else:
            for cam in ("A","B","rule"):
                g=d[d.pools.str.split(",").apply(lambda x:cam in x)]
                yield "6"+cam,"subject",g[g.subject.astype(int)<=6]
                if cam!="rule":
                    yield "10"+cam,"subject",g


def transfer(out):
    records=[]
    for pool,unit,d in transfer_data():
        for name,sel in [("all",d),("no_empty",d[~d.has_empty]),
                         ("no_empty_or_multi",d[~d.has_empty&~d.has_multi]),
                         ("contains_empty",d[d.has_empty])]:
            if not len(sel):continue
            f=sel[sel.condition=="original"]
            m=sel.groupby([unit,"condition"]).delta.mean().unstack()
            m["S"]=m.patch-m.original
            for term in ("original","patch","S"):
                records.append(dict(pool=pool,unit=unit,subset=name,contrast=term,n_positions=len(f),
                            n_empty=int(f["empty"].sum()),windows=len(f[KEYS[:5]].drop_duplicates()),
                            **intervals(m[term])))
    pd.DataFrame(records).to_csv(out/"window_selection.csv",index=False)


def audit(out):
    scores=out/"ipn_scores.csv.gz"
    x=pd.read_csv(scores if scores.exists() else BASE/"results"/"ipn_scores.csv.gz")
    records=[]
    for split,f in x.groupby("split"):
        known=f[f.tag!="unavailable"].copy()
        for key,d in [("all",known),("same_side",known[known.side==1]),("short",known[known.L<=5]),
                     ("medium",known[known.L.between(6,14)]),("long",known[known.L>=15])]:
            means=d.groupby(["group",d.tag.eq("other")]).delta.mean().unstack().dropna()
            records.append(dict(split=split,subset=key,positions=len(d),n_other=int(d.tag.eq("other").sum()),
                         paired_other=means[True].mean(),paired_pattern=means[False].mean(),
                         known=d.groupby("group").delta.mean().mean(),**summarize(means[True]-means[False])))
    pd.DataFrame(records).to_csv(out/"ipn_selection.csv",index=False)


def paired_refs(out):
    s=pd.read_csv(DATA/"vera_scores.csv.gz")
    s=s[(s.n_valid==21)&s.FF_ipn.notna()].copy()
    s["delta_VER"]=s.FF-s.AA
    s["delta_IPN"]=s.FF_ipn-s.AA_ipn
    s["difference"]=s.delta_VER-s.delta_IPN
    s["change_chord"]=s.chord-s.chord_ipn
    s["change_F"]=s.FF-s.FF_ipn
    s["group"]=np.select([s.tag=="other",s.tag.isin(["copy","linear"])],["other","pattern"],default="NA")
    result=[]
    for mode,d in s.groupby("kind"):
        if mode not in ("natural","masked"):continue
        for key,a in [("complete",d),("revised",d[d.label_distance>1.e-4]),
                      ("other",d[d.group=="other"]),("pattern",d[d.group=="pattern"])]:
            u=a.groupby("person")[["delta_VER","delta_IPN","difference","change_chord","change_F"]].mean()
            for metric in u:
                if len(u):
                    result.append(dict(kind=mode,subset=key,n_targets=len(a),metric=metric,
                                       **intervals(u[metric])))
        for metric in ("delta_VER","delta_IPN","difference"):
            y=d[d.group!="NA"].groupby(["person","group"])[metric].mean().unstack().dropna()
            if len(y):
                result.append(dict(kind=mode,subset="interaction",
                       n_targets=len(d[(d.group!="NA")&d.person.isin(y.index)]),
                       metric=metric,**intervals(y.other-y.pattern)))
    pd.DataFrame(result).to_csv(out/"verified_labels.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    root=cli.parse_args().out
    root.mkdir(exist_ok=True,parents=True)
    audit(root)
    paired_refs(root)
    transfer(root)
