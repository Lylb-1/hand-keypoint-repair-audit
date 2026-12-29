"""Secondary endpoints, correlated tests, matched views and negative controls.

Tests are a retrospective sensitivity analysis. They were not preregistered.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from analyse_flow import DATA,BASE,KEYS,intervals
from analyse_paired_tracker import joined

DT={"subject":str,"camera":str}
ID=KEYS[:3]+["frame"]
STD=["chord","flow","AA","FF"]


def ci(v):
    v=np.asarray(v,float)
    row=intervals(v)
    if len(v)<2 or np.ptp(v)<1e-13:
        p=1. if np.max(abs(v))<1e-13 else np.nan
    else:
        p=stats.ttest_1samp(v,0.).pvalue
    return dict(**row,t_p=p)


def adjust(p,how):
    x=np.array(p,float)
    assert np.isfinite(x).all()
    order=np.argsort(x)
    n=len(x)
    if how=="holm":
        h=np.minimum(1,np.maximum.accumulate(x[order]*np.arange(n,0,-1)))
    else:
        h=np.minimum(1,np.minimum.accumulate((x[order]*n/np.arange(1,n+1))[::-1])[::-1])
        np.testing.assert_allclose(h,stats.false_discovery_control(x,method="bh")[order],atol=1e-14)
    y=np.empty(n);y[order]=h
    return y


def endpoints(f,methods,unit):
    result={}
    for key in methods:
        a=f[key]
        d=pd.DataFrame(dict(mean=a,failure=100*(a>20),side_error=100*(f.side!=1)))
        for k in [5,10,20]:d["succ"+str(k)]=100*((f.side==1)&(a<=k))
        if "radius" in f:
            d["nme"]=100*a/f.radius
            d["succ_relative"]=100*((f.side==1)&(a<=.1*f.radius))
        z=d.groupby(f[unit]).mean()
        qt=a.groupby(f[unit]).quantile([.25,.50,.75,.95]).unstack()
        z["median"]=qt[.5];z["iqr"]=qt[.75]-qt[.25];z["p95"]=qt[.95]
        result[key]=z
    return result


def tabulate(d,pool,kind,regime,unit,tag,summary,comparisons,methods=STD):
    m=endpoints(d,methods,unit)
    n=len(m["FF"])
    meta=dict(pool=pool,kind=kind,regime=regime,unit=unit,target=tag,positions=len(d))
    if "radius" in d:
        r=d.radius.quantile([.25,.5,.75]).values
        meta.update(radius_q25=r[0],radius_median=r[1],radius_q75=r[2])
    for key,z in m.items():
        s=intervals(z.succ10)
        summary.append(dict(**meta,n=n,method=key,**z.mean().to_dict(),
                    per_position_median=d[key].median(),per_position_p95=d[key].quantile(.95),
                    n_succ10=int(((d.side==1)&(d[key]<=10)).sum()),
                    success_lo=s["lo"],success_hi=s["hi"],success_tlo=s["tlo"],success_thi=s["thi"]))
    delta=m["FF"]-m["AA"]
    diff=d.FF-d.AA
    for name,flags in [("worse10",diff>10),("better10",diff< -10)]:
        delta[name]=(100*flags).groupby(d[unit]).mean()
    alt=delta.copy()
    if "radius" in d:
        alt["nme_vs_chord"]=m["FF"].nme-m["chord"].nme
        alt["nme_vs_flow"]=m["FF"].nme-m["flow"].nme
    for k in alt:
        if k!="side_error":
            comparisons.append(dict(**meta,metric=k,**ci(alt[k])))
    return delta


def ipn(out,summary,comparisons):
    s=pd.read_csv(out/"ipn_scores.csv.gz")
    s=s[s.tag!="unavailable"].copy()
    s["category"]=np.where(s.tag=="other","nonpatterned","patterned")
    s["band"]=np.select([s.L<=5,s.L<=14],["1-5","6-14"],default="15-50")
    duration=[];thresholds=[];tests=[];hist=[]
    for split,d in s.groupby("split"):
        m={};metrics=["mean","succ10","failure"]
        for tag in ["nonpatterned","patterned","all"]:
            f=d if tag=="all" else d[d.category==tag]
            m[tag]=tabulate(f,split,"natural","original","group",tag,summary,comparisons)
            for meth in STD:
                for threshold in range(0,101):
                    prob=(100*((f[meth]<=threshold)&(f.side==1))).groupby(f.group).mean()
                    thresholds.append(dict(pool=split,target=tag,method=meth,pixels=threshold,percent=prob.mean()))
        m["interaction"]=m["nonpatterned"][metrics]-m["patterned"][metrics]
        for tag in ("nonpatterned","patterned","interaction"):
            for term in metrics:
                tests.append(dict(pool=split,target=tag,metric=term,**ci(m[tag][term])))
        rates=(d.tag!="other").groupby(d.video).mean()
        freq,e=np.histogram(rates,np.linspace(0,1,11))
        for a,b,n in zip(e,e[1:],freq):
            hist.append(dict(split=split,low=a,high=b,n=n))
        by_band={}
        for band in ["1-5","6-14","15-50"]:
            f=d[d.band==band]
            sub={}
            for tag,q in f.groupby("category"):
                p=endpoints(q,["AA","FF"],"group")
                sub[tag]=p["FF"]-p["AA"]
            by_band[band]=pd.concat(sub,axis=1).dropna()
        common=sorted(set.intersection(*(set(d1.index) for d1 in by_band.values())))
        for band,q in by_band.items():
            for scope,df in [("within",q),("all_bands",q.loc[common])]:
                for metric in metrics:
                    a=df.nonpatterned[metric];b=df.patterned[metric]
                    duration.append(dict(pool=split,band=band,scope=scope,metric=metric,
                          nonpatterned=a.mean(),patterned=b.mean(),**ci(a-b)))
    tests=pd.DataFrame(tests)
    tests["BH_q"]=tests.groupby("pool").t_p.transform(lambda x:adjust(x,"bh"))
    tests.to_csv(out/"ipn_threshold_tests.csv",index=False)
    pd.DataFrame(duration).to_csv(out/"ipn_bands.csv",index=False)
    pd.DataFrame(thresholds).to_csv(out/"ipn_success_curves.csv",index=False)
    pd.DataFrame(hist).to_csv(out/"ipn_video_pattern_histogram.csv",index=False)
    p=tests.query("pool=='val6' and target=='interaction' and metric=='mean'").iloc[0]
    np.testing.assert_allclose([p.effect,p.tlo,p.thi],[-.822,-1.328,-.316],atol=.00051)
    people=s[s.split=="val6"].groupby(["group","category"]).delta.mean().unstack()
    return people.nonpatterned-people.patterned


def cohort(name):
    if name=="VERA":
        x=pd.read_csv(DATA/"vera_scores.csv.gz")
        x=x[(x.kind!="unused")&(x.n_valid==21)].copy()
        y=pd.read_csv(DATA/"vera_scale.csv.gz")
        z=x.merge(y,on=["video","frame"],how="left",validate="1:1")
        z["ref_tag"]=z.vera_tag;z["condition"]="original"
        z["kind"]=z.kind.replace({"masked":"synth"})
        yield name,"person",z.rename(columns={"side_match":"side"})
        return
    d=pd.read_csv(DATA/(name+".csv.gz"),dtype=DT)
    if name=="factorial":
        d=d.assign(pool="controlled",kind="synth",side=d.side_match)
    d=d[d.condition!="jpeg"].copy()
    u=pd.read_csv(DATA/"external_scale.csv.gz",dtype=DT)
    s=d.merge(u,on=ID,how="left",validate="m:1",suffixes=("","_check"))
    assert len(s)==len(d) and s.ref_tag.notna().all()
    if "radius_check" in s:np.testing.assert_allclose(s.radius,s.radius_check,rtol=1e-10)
    if name=="factorial":
        yield "controlled","sequence",s
    elif name=="external_ho":
        yield "HO","subject",s
    else:
        for sel in ["A","B","rule"]:
            mask=s.pools.str.split(",").apply(lambda k:sel in k)
            yield "6"+sel,"subject",s[mask & (s.subject.astype(int)<=6)]
            if sel!="rule":yield "10"+sel,"subject",s[mask]


def scale(out,summary,comparisons):
    curves=[];patterns=[]
    for src in ["factorial","external_dex","external_ho","VERA"]:
        for pool,unit,c in cohort(src):
            assert c.radius.notna().all() and c.radius.min()>0
            for (kind,condition),d in c.groupby(["kind","condition"]):
                tabulate(d,pool,kind,condition,unit,"all",summary,comparisons)
                if condition=="original":
                    counts=d.ref_tag.value_counts()
                    patterns.append(dict(pool=pool,kind=kind,positions=len(d),n=d[unit].nunique(),
                           **{k:int(counts.get(k,0)) for k in ["copy","linear","other","unavailable"]}))
                d=d.copy()
                if pool!="VERA":d["L"]=d.b-d.a-1
                bands=d.L.astype(int) if kind=="synth" else pd.Series(
                    np.select([d.L<=5,d.L<=14],["1-5","6-14"],default="15-50"),index=d.index)
                for length,g in d.groupby(bands):
                    z=endpoints(g,STD,unit)
                    for base in ["AA","chord"]:
                        for key in ["mean","nme","succ10"]:
                            v=z["FF"][key]-z[base][key]
                            record=dict(pool=pool,kind=kind,condition=condition,band=length,units=len(v),
                                   positions=len(g),metric=key,baseline=base)
                            record["eligible_for_interval"]=int(len(v)>=3 and len(g)>=20)
                            if record["eligible_for_interval"]:record.update(intervals(v))
                            else:record["effect"]=v.mean()
                            curves.append(record)
    pd.DataFrame(patterns).to_csv(out/"position_signatures.csv",index=False)
    pd.DataFrame(curves).to_csv(out/"external_by_length.csv",index=False)


def tests_and_views(out,ipneffect):
    primary={"IPN_interaction":ipneffect}
    paired=[];outcomes=[];blocks=[]
    for code in ("pilot","A","B"):
        d=joined(code)
        unit="sequence" if code=="pilot" else "subject"
        pool="controlled" if code=="pilot" else "6"+code
        if code!="pilot":
            blocks.append(d)
        # Unit-first contrast on the original and perturbed copies of the same positions.
        base=d[d.condition!="jpeg"].groupby([unit,"condition"])[["dis_filter","ct_filter"]].mean()
        shifts=base.xs("patch",level=1)-base.xs("original",level=1)
        if code!="pilot":
            for term in shifts:primary[pool+"_"+term]=shifts[term]
        else:
            v=d[d.condition!="jpeg"].groupby(["subject","sequence","condition"])[["dis_filter","ct_filter"]].mean()
            z=v.xs("patch",level=2)-v.xs("original",level=2)
            for name in z:
                means=z[name].groupby(level=0).mean()
                outcomes.append(dict(term=name,weight="sequence_then_person",**ci(means)))
                a=d.groupby(["subject","condition"])[name].mean().unstack()
                outcomes.append(dict(term=name,weight="position_then_person",**ci(a.patch-a.original)))
        for term,v in {"ct":shifts.ct_filter,"dis":shifts.dis_filter,
                       "ct_minus_dis":shifts.ct_filter-shifts.dis_filter}.items():
            paired.append(dict(sample="all",pool=pool,term=term,positions=len(d[d.condition=="original"]),
                windows=len(d[KEYS[:5]].drop_duplicates()),**ci(v)))
    ids=["subject","sequence","a","b","frame","condition"]
    ix=blocks[0][ids].merge(blocks[1][ids],validate="1:1")
    assert len(ix)==2014
    for code,d in zip(("A","B"),blocks):
        f=d.merge(ix,on=ids,validate="1:1")
        assert f.subject.nunique()==6
        b=f.groupby(["subject","condition"])[["ct_filter","dis_filter"]].mean()
        a=b.xs("patch",level=1)-b.xs("original",level=1)
        for term,v in {"ct":a.ct_filter,"dis":a.dis_filter,
                       "ct_minus_dis":a.ct_filter-a.dis_filter}.items():
            paired.append(dict(sample="same_time",pool="6"+code,term=term,positions=len(f)//2,
                windows=len(f[KEYS[:5]].drop_duplicates()),**ci(v)))
    assert len(primary)==5
    rows=[]
    for key,x in primary.items():
        assert len(x)==6
        half=stats.t.ppf(1-.025/len(primary),5)*x.std(ddof=1)/np.sqrt(6.)
        rows.append(dict(contrast=key,**ci(x),bonf_lo=x.mean()-half,bonf_hi=x.mean()+half))
    tab=pd.DataFrame(rows)
    for k in ["t_p","sign_p"]:tab["holm_"+k]=adjust(tab[k],"holm")
    tab.to_csv(out/"multiplicity.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"matched_camera_times.csv",index=False)
    pd.DataFrame(outcomes).to_csv(out/"participant_weighting.csv",index=False)


def negatives(out):
    x=pd.read_csv(DATA/"negative.csv.gz",dtype=DT)
    y=pd.read_csv(DATA/"factorial.csv.gz",dtype=DT).query("condition=='original'")
    v=x.merge(y,on=KEYS,validate="1:1",suffixes=("","_old"))
    assert len(v)==len(x)==len(y)==14981
    for name in STD:np.testing.assert_allclose(v[name],v[name+"_old"],atol=1e-8,rtol=1e-9)
    z=x.groupby("sequence").mean(numeric_only=True)
    rows=[]
    values=z[["delta"+str(i) for i in range(20)]]
    np.testing.assert_allclose(values.mean(1),z.shift_F-z.shift_A,atol=1e-10)
    for exp,a,b in [("original",z.AA,z.FF),("reversed",z.reversed_A,z.reversed_F),
                    ("shift",z.shift_A,z.shift_F)]:
        for term,data in [("A",a),("F",b),("F_minus_A",b-a),("change",b-a-(z.FF-z.AA))]:
            row=dict(condition=exp,term=term,**ci(data))
            if exp=="shift" and term in ("F_minus_A","change"):
                row["between_draw_sd"]=values.mean().std(ddof=1)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out/"negative_controls.csv",index=False)


def main(out):
    summary=[];comparisons=[]
    first=ipn(out,summary,comparisons)
    tests_and_views(out,first)
    print("Checked paired units, thresholds and shared camera windows",flush=True)
    negatives(out)
    scale(out,summary,comparisons)
    pd.DataFrame(summary).to_csv(out/"error_descriptives.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"endpoint_contrasts.csv",index=False)
    print(len(summary),"summaries and",len(comparisons),"contrasts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(p.parse_args().out)
