"""VERA-Hand test-set summaries, retaining the pairing of both references."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import BASE, DATA, intervals

def main(out):
    src=pd.read_csv(DATA/"vera_scores.csv.gz")
    assert len(src)==10324 and src.video.nunique()==52 and src.person.nunique()==13
    assert not src.duplicated(["video","frame"]).any()
    assert (src.n_valid.between(1,21)).all()
    eligible=src.kind!="unused"
    assert src.loc[eligible,"FF"].notna().all()
    assert src.loc[src.kind=="masked","available"].eq(1).all()
    assert src.loc[src.kind=="natural","both_empty"].eq(1).all()
    assert (src.loc[eligible,"L"]==src.loc[eligible,"b"]-src.loc[eligible,"a"]-1).all()
    assert (src.loc[eligible,"k"]==src.loc[eligible,"frame"]-src.loc[eligible,"a"]).all()
    rows,subjects,slices,diffs,ledger=[],[],[],[],[]
    for scope,mask in (("complete",src.n_valid==21),("partial",src.n_valid<21),
                       ("available",src.n_valid>0)):
        d=src[mask].copy()
        for tag,a in [("all",d),("pattern",d[d.tag.isin(["copy","linear"])]),
                      ("other",d[d.tag=="other"]),("copy",d[d.tag=="copy"]),
                      ("linear",d[d.tag=="linear"]),("unavailable",d[d.tag=="unavailable"])]:
            g=a[a.label_distance.notna()].copy()
            g["same"] = g.label_distance<=1.e-4
            if len(g):
                slices.append(dict(scope=scope,tag=tag,n=len(g),participants=g.person.nunique(),
                                   same=int(g.same.sum()),unchanged=g.same.mean(),
                                   median=g.label_distance.median(),mean=g.label_distance.mean(),
                                   p95=g.label_distance.quantile(.95),
                                   macro=g.groupby("person").label_distance.mean().mean()))
        common=d[d.tag.isin(["other","copy","linear"])&d.label_distance.notna()].copy()
        common["group"]=np.where(common.tag=="other","other","pattern")
        common["different"] = 100*(common.label_distance>1.e-4).astype(float)
        for metric in ["label_distance","different"]:
            unit=common.groupby(["person","group"])[metric].mean().unstack().dropna()
            diffs.append(dict(scope=scope,kind="label_check",metric=metric,
                              **intervals(unit.pattern-unit.other)))
        for kind in ("masked","natural"):
            u=d[d.kind==kind].copy()
            n_candidates=int(d.available.sum() if kind=="masked" else d.both_empty.sum())
            ledger.append(dict(scope=scope,kind=kind,universe=len(d),candidates=n_candidates,
                               eligible=len(u),gaps=len(u[["video","a","b"]].drop_duplicates()),
                               people=u.person.nunique(),videos=u.video.nunique(),
                               side_match=int(u.side_match.sum()),pairs=int(u.FF_ipn.notna().sum())))
            u["d_F"]=u.FF-u.chord
            u["d_A"]=u.AA-u.chord
            u["delta"]=u.FF-u.AA
            u["global_part"]=(u.FA-u.AA+u.FF-u.AF)*.5
            u["local_part"]=u.delta-u.global_part
            for name in ["AA","FF","flow","chord"]:
                u["ok_"+name]=100*((u[name]<=10)&(u.side_match==1))
            cols=["AA","FF","AF","FA","flow","chord","ok_AA","ok_FF","ok_flow","ok_chord",
                  "d_F","d_A","delta","global_part","local_part"]
            means=u.groupby("person")[cols].mean()
            rows.append(dict(scope=scope,kind=kind,slice="all",n=len(u),persons=len(means),
                             **means.mean().to_dict()))
            subjects.append(means.reset_index().assign(scope=scope,kind=kind))
            for metric in ["d_F","d_A","delta","global_part","local_part"]:
                diffs.append(dict(scope=scope,kind=kind,metric=metric,**intervals(means[metric])))
            paired=u[u.FF_ipn.notna()].copy()
            paired["ref_change"]=paired.delta-(paired.FF_ipn-paired.AA_ipn)
            paired["ref_flow"] = paired.d_F-(paired.FF_ipn-paired.chord_ipn)
            for metric in ["ref_change","ref_flow"]:
                diffs.append(dict(scope=scope,kind=kind,metric=metric,
                                  **intervals(paired.groupby("person")[metric].mean())))
            for tag,test in [("other",paired.tag=="other"),("pattern",paired.tag.isin(["copy","linear"])),
                             ("different",paired.label_distance>1.e-4),("paired",paired.L>0)]:
                part=paired[test]
                sm=part.groupby("person")[cols+["AA_ipn","FF_ipn","chord_ipn","ref_change","ref_flow"]].mean()
                rows.append(dict(scope=scope,kind=kind,slice=tag,n=len(part),persons=len(sm),
                                 **sm.mean().to_dict()))
    for name,data in [("means",rows),("eligibility",ledger),("contrasts",diffs),("labels",slices)]:
        pd.DataFrame(data).to_csv(out/f"vera_{name}.csv",index=False)
    pd.concat(subjects).to_csv(out/"vera_people.csv",index=False)
    print(pd.DataFrame(rows).query("slice=='all'")[["scope","kind","n","persons","chord","flow","AA","FF","delta","ok_FF"]].round(4))
    print(pd.DataFrame(diffs).query("scope=='complete'")[["kind","metric","n","effect","tlo","thi","neg"]].round(4))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    dest=cli.parse_args().out
    dest.mkdir(parents=True,exist_ok=True)
    main(dest)
