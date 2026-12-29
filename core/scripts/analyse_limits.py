"""Verify comparator-relative displacement bounds on natural and masked gaps."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,KEYS,intervals


def ipn(out):
    path=out/"ipn_scores.csv.gz"
    f=pd.read_csv(path if path.exists() else BASE/"results"/"ipn_scores.csv.gz")
    q=np.load(DATA/"ipn_inner_products.npz",allow_pickle=False)["gram"]
    t,eg,er,tg,tr,gr=q.transpose(2,0,1)
    a,b=f.gF.to_numpy()[:,None],f.rF.to_numpy()[:,None]
    ug=a*a*eg+b*b*er+2*a*b*gr
    gain=a*tg+b*tr
    f["move"]=np.sqrt(np.maximum(0.,ug)).mean(1)
    for B in (5,10,20):
        s=np.minimum(B/np.maximum(f.move.to_numpy(),1e-15),1)[:,None]
        f["B"+str(B)]=np.sqrt(np.maximum(0,t+s*s*ug-2*s*gain)).mean(1)
    for name,cap in (("midpoint",np.inf),("midpoint10",10.)):
        s=np.minimum(cap/np.maximum(f.move.to_numpy(),1e-15),.5)[:,None]
        f[name]=np.sqrt(np.maximum(0,t+s*s*ug-2*s*gain)).mean(1)
    return f.rename(columns={"group":"subject","video":"sequence","gap":"a"}).assign(b=0)


def run(out):
    f=pd.read_csv(DATA/"bounded.csv.gz",dtype={"subject":str,"camera":str})
    pilot=pd.read_csv(DATA/"factorial.csv.gz",dtype={"subject":str,"camera":str})
    p=f[f.pool=="pilot"].copy()
    for loc,prev in [(p,pilot),(f[f.pool!="pilot"],pd.concat(
        [pd.read_csv(DATA/f"external_{name}.csv.gz",dtype={"subject":str,"camera":str},
                     usecols=KEYS+["condition","kind","FF","chord"]) for name in ("dex","ho")]))]:
        fields=KEYS+["condition"]+([] if "kind" not in prev else ["kind"])
        check=loc.merge(prev,on=fields,validate="one_to_one")
        assert len(check)==len(loc)
        for var in ("FF","chord"):
            np.testing.assert_allclose(check[var+"_x"],check[var+"_y"],rtol=0,atol=1.e-7)
    views=[("controlled","synth","sequence",p)]
    for cam in ("A","B"):
        views.append(("6"+cam,"synth","subject",f[(f.pool==cam)&(f.kind=="synth")]))
        views.append(("10"+cam,"natural","subject",f[(f.pool==cam)&(f.kind=="natural")]))
    views.append(("HO","natural","subject",f[f.pool=="HO"]))
    natural=ipn(out)
    natural=natural[natural.tag!="unavailable"]
    for split in ["val6","train31"]:
        views.append((split,"natural","subject",
                      natural[natural.split==split].assign(condition="original")))
    rows=[]
    for pool,kind,unit,d in views:
        for regime,h in d.groupby("condition"):
            for variant in ("chord","B5","B10","B20","FF"):
                e=h[variant]
                inc=e-h.chord
                if variant.startswith("B"):
                    b=int(variant[1:])
                    assert (inc<=b+1.e-7).all()
                    assert ((h.FF-e).abs()<=np.maximum(h.move-b,0)+1.e-7).all()
                    count=h.move>b
                else:
                    count=np.zeros(len(h),dtype=bool)
                mean=e.groupby(h[unit]).mean()
                succ=(100*((e<=10)&h.side.eq(1))).groupby(h[unit]).mean()
                win=pd.DataFrame(dict(score=e,excess=inc)).groupby(
                    [h[k] for k in ["subject","sequence","a","b"]]).mean()
                rows.append(dict(pool=pool,kind=kind,unit=unit,regime=regime,
                     method=variant,n_positions=len(h),windows=len(win),error=mean.mean(),
                     macro_success=succ.mean(),clip_pct=100*np.mean(count),
                     max_excess=inc.max(),window_p95=win.score.quantile(.95),
                     exceed_pct=100*(win.excess>10+1.e-8).mean(),
                     **intervals((e-h.FF).groupby(h[unit]).mean())))
    tab=pd.DataFrame(rows)
    tab.to_csv(out/"limit_means.csv",index=False)
    print(tab.query("method in ['B10','FF']")[
        ["pool","regime","method","error","clip_pct","max_excess","window_p95","exceed_pct"]].round(2).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    folder=cli.parse_args().out
    folder.mkdir(exist_ok=True,parents=True)
    run(folder)
