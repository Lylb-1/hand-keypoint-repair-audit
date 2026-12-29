"""Natural run denominators and calibration for the cohorts in the article."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from analyse_flow import BASE,DATA,KEYS
from analyse_paired_tracker import DTYPE

CODES={"IPN":(8020,4645,15538),"VERA":(2412,49,56),"pilot":(90,15,24),
       "6A":(208,26,179),"6B":(280,68,349),"10A":(330,34,205),
       "10B":(425,101,641),"HO":(130,31,438)}
STAGES=["edge","length","anchor","pair_side","evaluation_side","no_target"]


def cohorts(d):
    for pool in ("pilot","6A","6B","4A","4B","10A","10B","HO","6rule"):
        if pool in ("pilot","HO"):mask=d.pools==pool
        else:
            view="rule" if pool.endswith("rule") else pool[-1]
            mask=d.pools.str.split(",").apply(lambda x:view in x)
            if pool[0]=="6":mask&=d.source.eq("paritylab")
            if pool[0]=="4":mask&=d.source.eq("local_official")
        yield pool,d.loc[mask].copy()


def selection(d,name):
    assert d.decision.isin(STAGES+["scored"]).all()
    tab=[];counts={};kept=d
    for idx,step in enumerate(["start"]+STAGES):
        previous=len(kept)
        kept=kept[kept.decision!=step]
        counts[step]=previous-len(kept)
        tab.append(dict(pool=name,step=idx,excluded=step,n_runs=len(kept),
            dropped=previous-len(kept),retained_pct=100*len(kept)/len(d),
            target_positions=kept.complete.sum(),positions_in_runs=kept.L.sum()))
    assert kept.complete.gt(0).all() and kept.decision.eq("scored").all()
    if name in CODES:assert (len(d),len(kept),kept.complete.sum())==CODES[name],name
    return tab,dict(pool=name,observed=len(d),**{k:counts[k] for k in STAGES},scored=len(kept),
        scored_pct=100*len(kept)/len(d),positions=kept.complete.sum())


def main(out):
    d=pd.read_csv(DATA/"run_index.csv.gz",dtype=DTYPE)
    assert d.L.eq(d["last"]-d["first"]+1).all()
    i=pd.read_csv(DATA/"ipn_runs.csv.gz")
    assert i.L.eq(i.G0+i.GT0+i.GT2plus).all()
    i["complete"]=i.G0
    i["decision"]=i.decision.replace({"over50":"length","unclear_anchors":"anchor","side_change":"pair_side"})
    i.loc[i.decision=="ok","decision"]=np.where(i.loc[i.decision=="ok","G0"]>0,"scored","no_target")
    h=pd.read_csv(DATA/"ipn_frames.csv.gz")
    check=i[i.decision=="scored"].merge(h.groupby("gap").size().rename("freq"),left_on="id",right_index=True,validate="1:1")
    assert len(check)==h.gap.nunique()==4645 and check.G0.eq(check.freq).all()
    v=pd.read_csv(DATA/"vera_runs.csv.gz").rename(columns={"n_complete":"complete"})
    v["decision"]=v.decision.replace({"invalid":"anchor","side":"pair_side","missing":"no_target"})
    scores=pd.read_csv(DATA/"paired_ct3_natural.csv.gz",dtype=DTYPE)
    sc=scores.groupby(KEYS[:5],as_index=False).size()
    assert len(sc)==166
    rows=[];summary=[]
    for key,a in [("IPN",i),("VERA",v),*list(cohorts(d))]:
        tab,totals=selection(a,key)
        rows.extend(tab);summary.append(totals)
        if key in ["10A","10B","HO"]:
            x=a[a.decision=="scored"].copy()
            x["a"]=x["first"]-1;x["b"]=x["last"]+1
            z=x.merge(sc,on=KEYS[:5],validate="1:1")
            assert len(z)==len(x) and z.complete.eq(z["size"]).all()
    t=pd.DataFrame(summary)
    check=t.set_index("pool")
    for code in ("A","B"):
        k=[x for x in check if not x.endswith("_pct")]
        np.testing.assert_array_equal(check.loc["6"+code,k]+check.loc["4"+code,k],check.loc["10"+code,k])
    out.mkdir(parents=True,exist_ok=True)
    t.to_csv(out/"eligibility_reasons.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"eligibility_funnel.csv",index=False)
    print(t.round(2).to_string(index=False))
    m=pd.read_csv(DATA/"enrolment.csv",dtype=DTYPE)
    camera=pd.read_csv(DATA/"camera_scores.csv.gz",dtype=DTYPE)
    assert (camera.best==camera.selected).all() and camera.selected.sum()==184
    extra=[]
    for name,block in cohorts(m):
        extra.append(dict(pool=name,streams=len(block),participants=block.subject.nunique(),
                masked_support=(block.masked>0).sum(),natural_support=(block.natural>0).sum(),
                **block[["frames","valid","segments","kept_segments","excluded_frames","natural","masked"]].sum().to_dict()))
    pd.DataFrame(extra).to_csv(out/"cohort_support.csv",index=False)
    summaries=[]
    for k,mask in [("initial",m.source.eq("initial")),("extended",m.source.isin(["local_official","paritylab"]))]:
        sub=m[mask]
        cols=sub[["n_votes","n_matches"]].sum()
        assert cols.n_votes=={"initial":4023,"extended":27894}[k]
        assert cols.n_matches*2<cols.n_votes
        summaries.append(dict(pool=k,streams=len(sub),raw_match_pct=100*cols.n_matches/cols.n_votes,
                     **cols.to_dict()))
    pd.DataFrame(summaries).to_csv(out/"side_calibration.csv",index=False)
    print(pd.DataFrame(summaries).round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(p.parse_args().out)
