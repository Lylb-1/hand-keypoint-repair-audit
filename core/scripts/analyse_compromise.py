"""Compare a repair with two candidate poses, keeping the original sampling weights.

Each row is scored against the better whole pose at that position. The excess
can be negative. The worst-case excess is over unrestricted reference poses.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,intervals
from analyse_limits import ipn

METHODS=["chord","FF","B10","midpoint","midpoint10"]

def summarize(h,pool,kind,unit,regime):
    h=h.reset_index(drop=True).copy()
    scores=h[METHODS].to_numpy()
    assert np.isfinite(scores).all() and (scores>=0).all()
    d=h.move.to_numpy()
    assert (d>=0).all() and np.isfinite(d).all()
    step=np.column_stack([np.zeros_like(d),d,np.minimum(d,10),d/2.,np.minimum(d/2.,10)])
    # All predictions lie on the segment from chord to FF.
    worst=np.maximum(step,d[:,None]-step)
    best=h[["chord","FF"]].min(axis=1).to_numpy()
    eps=1.e-6
    assert (np.abs(scores-h.chord.to_numpy()[:,None])<=step+eps).all()
    assert (np.abs(scores-h.FF.to_numpy()[:,None])<=d[:,None]-step+eps).all()
    assert (scores-best[:,None]<=worst+eps).all()
    np.testing.assert_allclose(worst[:,3],d/2,atol=1.e-9,rtol=0)
    np.testing.assert_allclose(worst[:,4],np.maximum(d/2,d-10),atol=1.e-9,rtol=0)
    assert (worst[:,4]<=worst[:,2]+eps).all()
    assert (step[:,4]<=10+eps).all()
    for mask,a,b in [(d<=20,3,4),(d>=20,2,4),(d<=10,1,2)]:
        np.testing.assert_allclose(scores[mask,a],scores[mask,b],rtol=0,atol=eps)
    info=dict(pool=pool,kind=kind,regime=regime,unit=unit)
    x=pd.DataFrame(dict(best=best,D=d))
    for j,key in enumerate(METHODS):
        x[key]=scores[:,j]
        x[key+"_bound"]=worst[:,j]
    per=x.groupby(h[unit],sort=True).mean()
    per["positions"]=x.groupby(h[unit],sort=True).size()
    # Coded within each sample, in the same order across matched image conditions.
    per=per.reset_index(drop=True)
    per["member"]=[f"U{j:02d}" for j in range(1,len(per)+1)]
    agg=[]
    for key in METHODS:
        diff=per[key]-per.FF
        agg.append(dict(**info,method=key,positions=len(h),error=per[key].mean(),
                    benchmark=per.best.mean(),excess=(per[key]-per.best).mean(),
                    bound=per[key+"_bound"].mean(),**intervals(diff)))
    return per.assign(**info),agg

def run(out):
    f=pd.read_csv(DATA/"bounded.csv.gz",dtype={"subject":str,"camera":str})
    assert len(f)==106310
    subsets=[("controlled","synth","sequence",f[f.pool=="pilot"])]
    for view in ['A','B']:
        for prefix,kind in [('6','synth'),('10','natural')]:
            subsets.append((prefix+view,kind,"subject",f[(f.pool==view)&(f.kind==kind)]))
    subsets.append(('HO','natural','subject',f[f.pool=="HO"]))
    valid=ipn(out).query("tag!='unavailable'")
    for split in ["val6","train31"]:
        subsets.append((split,'natural','subject',valid[valid.split==split].assign(condition="original")))
    units=[];tot=[]
    for pool,kind,unit,data in subsets:
        for regime,h in data.groupby("condition"):
            t,rows=summarize(h,pool,kind,unit,regime)
            units.append(t);tot.extend(rows)
    r=pd.DataFrame(tot)
    base=pd.read_csv(out/"limit_means.csv")
    z=base.merge(r,on=["pool","kind","unit","regime","method"],validate="one_to_one")
    assert len(z)==33
    np.testing.assert_allclose(z.error_x,z.error_y,rtol=0,atol=1e-9)
    v=pd.concat(units,ignore_index=True)
    assert v.positions.sum()==106310+3550+11878
    v.to_csv(out/"compromise_units.csv",index=False)
    r.to_csv(out/"compromise_summary.csv",index=False)
    print(len(v),'unit means,',len(r),'contrasts,',int(v.positions.sum()),'position-condition records')
    print(r.pivot(index=["pool","regime"],columns="method",values="error").round(3).to_string())

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=BASE/"rebuilt")
    run(cli.parse_args().out)
