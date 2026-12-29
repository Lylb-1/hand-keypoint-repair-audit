"""Check Euclidean-loss identities, duration controls and simpler predictors.

Every row of the diagnostic replay is compared with the independent
main-score pass. Run from the saved numerical data without video or OpenCV.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse_ipn import BASE,DATA,Fit,unpack
from analyse_flow import KEYS,intervals
from model_controls import contrasts,grid_gain


def within_ipn(out):
    df,q,x,_=unpack()
    fit=Fit(df,q,x)
    parts=[]
    for hold in [0,*sorted(df[df.split=="train31"].group.unique())]:
        m=contrasts(fit,df,hold)
        j=np.flatnonzero(((df.split=="val6") if not hold else (df.group==hold))&(df.tag!="unavailable"))
        t=df.iloc[j].copy()
        for key,matrix in m.items():
            t[key]=fit.evaluate(j,*np.clip(x[j] @ matrix,0,1).T)
        for name,ax in zip(["fixed_A","fixed_F"],grid_gain(np.stack([m["full_A"],m["full_F"]]))):
            t[name]=fit.evaluate(j,*ax)
        t["chord"]=fit.evaluate(j,0,0)
        t["flow"]=fit.evaluate(j,1,1)
        parts.append(t)
    pred=pd.concat(parts).sort_index()
    var=list(m)+["fixed_A","fixed_F","chord","flow"]
    rows=[]
    for name,pool in pred.groupby("split"):
        for k,sub in [("other",pool[pool.tag=="other"]),("pattern",pool[pool.tag!="other"]),
                      ("known",pool)]:
            d=sub.groupby("group")[var].mean()
            rows.append(dict(pool=name,kind=k,regime="original",n=len(d),**d.mean().to_dict()))
    return rows,var


def check(f):
    keys=KEYS+["condition"]
    for name in ("pilot","dex","ho"):
        sel=f.pool.isin({"pilot":["pilot"],"dex":["A","B"],"ho":["HO"]}[name])
        data=DATA/("factorial.csv.gz" if name=="pilot" else "external_"+name+".csv.gz")
        cols=["AA","FF","FA","AF","chord","flow"]
        idx=keys+([] if name=="pilot" else ["kind"])
        r=pd.read_csv(data,usecols=idx+cols,dtype={"subject":str,"camera":str})
        merged=f[sel].merge(r,on=idx,validate="1:1")
        assert len(merged)==sel.sum() and len(merged)
        for a,b in [("full_A","AA"),("full_F","FF")]:
            np.testing.assert_allclose(merged[a],merged[b],rtol=0,atol=1e-7)
        gr=(merged.FA-merged.AA+merged.FF-merged.AF)/2
        lo=merged.FF-merged.AA-gr
        np.testing.assert_allclose(gr,merged.g_direct,rtol=0,atol=1e-7)
        np.testing.assert_allclose(lo,merged.r_direct,rtol=0,atol=1e-7)
        yield merged


def combine(out,rows,var):
    df=pd.read_csv(DATA/"boundary.csv.gz",dtype={"subject":str,"camera":str})
    assert len(df)==2*(14981+7449+30083)+205+641+438
    for h in ("g","r"):
        np.testing.assert_allclose(2*(df[h+"_mid"]-df[h+"_align"]),df[h+"_direct"],atol=5e-9)
    df=pd.concat(list(check(df)),ignore_index=True)
    df["delta"]=df.full_F-df.full_A
    df["constant"]=df.fixed_F-df.fixed_A
    df["difference"]=df.delta-df.constant
    df["excess"]=df.FF-df.chord
    criteria,extremes,short,disagreement=[],[],[],[]
    for (p,kind),block in df.groupby(["pool","kind"]):
        name=p if p=="HO" else "controlled" if p=="pilot" else ("10" if kind=="natural" else "6")+p
        unit="sequence" if p=="pilot" else "subject"
        for regime,a in block.groupby("condition"):
            d=a.groupby(unit)[var].mean()
            rows.append(dict(pool=name,kind=kind,regime=regime,n=len(d),**d.mean().to_dict()))
            for comp in ("g","r"):
                part=a.groupby(unit)[[comp+"_"+k for k in ("mass","mid","align","direct")]].mean()
                H,mid,align,phi=part.mean().to_numpy()
                assert abs(phi-2*(mid-align))<2e-8
                criteria.append(dict(pool=name,kind=kind,unit=unit,regime=regime,component=comp,
                            n=len(d),positions=len(a),H=H,mid=mid/H,beta=align/H,phi=phi,
                            min_gain=a[comp+"_delta"].min(),max_gain=a[comp+"_delta"].max()))
            pairs=a.groupby(unit)[["fb_distance","excess"]].mean()
            disagreement.append(dict(pool=name,kind=kind,unit=unit,regime=regime,n=len(d),
                mean_separation=pairs.fb_distance.mean(),mean_excess=pairs.excess.mean(),
                fraction_10=(a.excess>10).mean()))
        if kind!="synth":continue
        for term in ["delta","constant","difference","g_direct","r_direct"]:
            s=block.groupby([unit,"condition","L"])[term].mean().unstack(["condition","L"])
            z=(s["patch"]-s["original"])
            same=z[[2,25]].dropna()
            extremes.append(dict(pool=name,unit=unit,term=term,short=same[2].mean(),long=same[25].mean(),
                                 **intervals(same[2]-same[25])))
            for L in sorted(z.columns):
                short.append(dict(pool=name,unit=unit,L=L,term=term,**intervals(z[L].dropna())))
    for name,items in [("model_ablations",rows),("norm_decomposition",criteria),
                       ("fixed_gain_control",extremes),("fixed_gain_length",short),
                       ("motion_disagreement",disagreement)]:
        pd.DataFrame(items).to_csv(out/(name+".csv"),index=False)
    print(pd.DataFrame(criteria).query("kind=='synth' and component=='g'").round(4).to_string(index=False))
    print(pd.DataFrame(extremes).query("term in ['delta','constant','difference']")[
        ["pool","term","short","long","effect","lo","hi","n","pos"]].round(3).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    root=cli.parse_args().out
    root.mkdir(exist_ok=True,parents=True)
    combine(root,*within_ipn(root))
