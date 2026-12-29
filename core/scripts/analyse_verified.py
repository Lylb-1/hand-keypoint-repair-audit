"""Scoring-reference sensitivity on the paired VERA-Hand masked targets.

This is descriptive stratification by the observed coordinate difference.
Only people contributing both target types enter a given interaction.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,intervals


def main(out):
    s=pd.read_csv(DATA/"vera_scores.csv.gz")
    s=s[(s.kind=="masked")&(s.n_valid==21)&s.FF_ipn.notna()].copy()
    assert len(s)==6469 and s.ipn_side_match.eq(1).all()
    assert s.label_distance.notna().all()
    s["IPN"]=s.FF_ipn-s.AA_ipn
    s["VERA"]=s.FF-s.AA
    s["difference"]=s.VERA-s.IPN
    s["absolute"]=s.difference.abs()
    for method in ("AA","FF","chord","flow"):
        assert ((s[method]-s[method+"_ipn"]).abs()<=s.label_distance+1.e-7).all()
    assert (s.absolute<=2*s.label_distance+1.e-7).all()
    s["pattern"]=s.tag.isin(["copy","linear"])
    s["known"]=s.pattern|s.tag.eq("other")
    assert s.known.sum()==6465
    same=s.label_distance<=1.e-4
    assert (~same).sum()==561
    rows=[];support=[]
    for label,df in (("all",s),("coincident",s[same]),("changed",s[~same])):
        z=df[df.known].copy()
        paired=z.groupby("person").pattern.nunique()
        paired=paired[paired==2].index
        h=z[z.person.isin(paired)]
        assert len(h)>0
        total=df.groupby("person")[["IPN","VERA","difference","absolute","label_distance"]].mean()
        meta=dict(subset=label,positions=len(df),classifiable=len(z),
                  participants=df.person.nunique(),nonpatterned=len(z)-z.pattern.sum(),
                  patterned=z.pattern.sum(),paired_people=len(paired),
                  paired_nonpatterned=len(h)-h.pattern.sum(),paired_patterned=h.pattern.sum(),
                  mean_label_distance=total.label_distance.mean(),
                  mean_absolute_change=total.absolute.mean(),
                  maximum_absolute_change=df.absolute.max(),
                  maximum_separation=df.label_distance.max())
        support.append(meta)
        a=h.groupby(["person","pattern"])[["IPN","VERA","difference"]].mean().unstack()
        for key in ("IPN","VERA","difference"):
            u=a[key]
            assert len(u)==len(paired) and u.notna().all().all()
            for term,v in [("mean",total[key]),("nonpatterned",u[False]),("patterned",u[True]),
                           ("interaction",u[False]-u[True])]:
                rows.append(dict(subset=label,metric=key,term=term,**intervals(v)))
    out.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(support)
    assert t.iloc[0].classifiable==t.iloc[1:].classifiable.sum()
    c=pd.DataFrame(rows)
    check=c.pivot(index=["term","subset"],columns="metric",values="effect")
    np.testing.assert_allclose(check.VERA-check.IPN,check.difference,rtol=0,atol=1.e-9)
    t.to_csv(out/"reference_agreement.csv",index=False)
    c.to_csv(out/"reference_interactions.csv",index=False)
    print(t.round(5).to_string(index=False))
    print(c[c.term.eq("interaction")][["subset","metric","n","effect","lo","hi","tlo","thi","neg"]].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(p.parse_args().out)
