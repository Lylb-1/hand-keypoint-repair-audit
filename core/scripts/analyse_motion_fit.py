"""Refit both IPN label pools with alternative motion. Compare classic smoothers.

Masks and folds match the DIS experiment. A frozen row uses the DIS
coefficients for the corresponding fold. A refit uses that source's tracks.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from analyse_ipn import unpack,Fit,compare_models,summarize,BASE,DATA
from analyse_flow import KEYS,intervals
from analyse_outcomes import endpoints,ci
from analyse_paired_tracker import joined

LAM=(.01,.1,1.,10.,100.,1000.,10000.,100000.)


def refit(out):
    d,original,X,_=unpack()
    with np.load(DATA/"ipn_ct3_inner_products.npz",allow_pickle=False) as z:
        grams=z["gram"]
        np.testing.assert_array_equal(z["row"],d.row)
        np.testing.assert_allclose(grams[:,:,0],original[:,:,0],atol=2e-8,rtol=1e-10)
        assert grams.shape==original.shape and np.max(abs(grams[:,:,5].mean(1)))<1e-8
        assert z["peak"].max()<.001
        radii=z["radius"]
    fit=Fit(d,grams,X)
    native,coeff=compare_models(d,fit,check_dis=False)
    base=pd.read_csv(out/"ipn_scores.csv.gz")
    np.testing.assert_array_equal(base.row,d.row)
    np.testing.assert_allclose(native.chord,base.chord,atol=1e-8)
    for s in ("A","F"):
        native["frozen_"+s]=fit.evaluate(np.arange(len(d)),base["g"+s],base["r"+s])
    native["radius"]=radii
    native["DIS"]=base.flow;native["DIS_A"]=base.AA;native["DIS_F"]=base.FF
    native.to_csv(out/"ipn_ct3_scores.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    coeff.to_csv(out/"ipn_ct3_coefficients.csv",index=False)
    keys=["chord","DIS","flow","DIS_A","DIS_F","frozen_A","frozen_F","AA","FF"]
    summaries=[];contrasts=[]
    terms={"ct_direct_minus_dis":("flow","DIS"),"ct_F_minus_dis_F":("FF","DIS_F"),
           "ct_native_filter":("FF","AA"),"ct_frozen_filter":("frozen_F","frozen_A"),
           "dis_filter":("DIS_F","DIS_A"),"ct_F_minus_direct":("FF","flow"),
           "ct_native_minus_frozen_F":("FF","frozen_F")}
    for split,x in native[native.tag!="unavailable"].groupby("split"):
        estimated={}
        for target,t in [("nonpatterned",x[x.tag=="other"]),("patterned",x[x.tag!="other"]),("all",x)]:
            sm=t.groupby("group")[keys].mean()
            for k in keys:
                suc=(100*((t.side==1)&(t[k]<=10))).groupby(t.group).mean().mean()
                summaries.append(dict(split=split,target=target,method=k,positions=len(t),success=suc,
                                  mean=sm[k].mean(),n=len(sm)))
            estimated[target]={term:sm[a]-sm[b] for term,(a,b) in terms.items()}
            estimated[target]["filter_interaction"]=estimated[target]["ct_native_filter"]-estimated[target]["dis_filter"]
        estimated["interaction"]={k:estimated["nonpatterned"][k]-estimated["patterned"][k] for k in estimated["all"]}
        for name,byterm in estimated.items():
            for term,x1 in byterm.items():
                contrasts.append(dict(split=split,target=name,term=term,**ci(x1)))
    pd.DataFrame(summaries).to_csv(out/"ipn_ct3_means.csv",index=False)
    z=pd.DataFrame(contrasts)
    z.to_csv(out/"ipn_ct3_contrasts.csv",index=False)
    print(z.query("term in ['ct_native_filter','ct_frozen_filter','ct_direct_minus_dis']")[
            ["split","target","term","effect","tlo","thi","neg"]].round(3).to_string(index=False))
    return native


def classic(out,native=None):
    ipn=pd.read_csv(DATA/"context_ipn.csv.gz")
    d=pd.read_csv(out/"ipn_scores.csv.gz") if native is None else native
    x=ipn.merge(d,on="row",suffixes=("_check",""),validate="1:1")
    assert len(x)==len(ipn)
    np.testing.assert_allclose(x.chord,x.chord_check,atol=1e-7)
    x=x[x.tag!="unavailable"].copy()
    grid=[]
    tr=x[x.split=="train31"]
    for j,l in enumerate(LAM):
        vals=tr.groupby("group")[f"smoother{j}"].mean()
        grid.append(dict(index=j,ratio=l,mean=vals.mean(),n=len(vals),positions=len(tr)))
    grid=pd.DataFrame(grid);best=int(grid["mean"].argmin())
    grid["used"]=grid.index==best
    grid.to_csv(out/"smoother_grid.csv",index=False)
    a=x[x.split=="val6"].copy()
    if native is not None:
        a["time"]=a.flow;a["flow"]=a.DIS
        a["native_CT_A"]=a.AA;a["native_CT_F"]=a.FF
        a["AA"]=a.DIS_A;a["FF"]=a.DIS_F
    stats=[];contrasts=[]
    def cohort(pool,condition,f,unit):
        f=f.copy()
        f["smooth"]=f[f"smoother{best}"]
        algorithms=["chord","cubic","pchip","smooth","flow","AA","FF"]
        if "time" in f:algorithms+=["time","frozen_A","frozen_F"]
        if "native_CT_A" in f:algorithms+=["native_CT_A","native_CT_F"]
        q=endpoints(f,algorithms,unit)
        nw=f.gap.nunique() if pool=="IPN" else len(f[KEYS[:5]].drop_duplicates())
        hdr=dict(pool=pool,regime=condition,unit=unit,positions=len(f),windows=nw)
        for key,metric in q.items():
            stats.append(dict(**hdr,method=key,units=len(metric),**metric.mean().to_dict()))
            for ref in ["chord","FF","smooth"]:
                if ref==key:continue
                contrasts.append(dict(**hdr,method=key,reference=ref,**intervals(metric["mean"]-q[ref]["mean"])))
    cohort("IPN","original",a,"group")
    df=pd.read_csv(DATA/"context_dex.csv.gz",dtype={"subject":str,"camera":str})
    for name in ["pilot","A","B"]:
        sub=df[df.pool==name]
        matched=joined(name)
        for cond in ("original","patch"):
            h=sub.merge(matched[matched.condition==cond],on=KEYS,suffixes=("_hold",""),validate="1:1")
            assert len(h)==len(sub)
            np.testing.assert_allclose(h.chord_hold,h.chord,rtol=0,atol=1e-7)
            s=h.assign(AA=h.AA_dis,FF=h.FF_dis,frozen_A=h.AA_ct,frozen_F=h.FF_ct)
            cohort("controlled" if name=="pilot" else "6"+name,cond,s,"sequence" if name=="pilot" else "subject")
    summary=pd.DataFrame(stats)
    summary.to_csv(out/"context_summary.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"context_contrasts.csv",index=False)
    print(grid.round(3).to_string(index=False))
    print(summary.query("regime=='original'").pivot(index="method",columns="pool",values="mean").round(3))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    p.add_argument("--no-tracker",action="store_true")
    a=p.parse_args()
    native=None if a.no_tracker else refit(a.out)
    classic(a.out,native)
