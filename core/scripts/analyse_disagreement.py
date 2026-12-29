"""Conditional excess bound and a diagnostic using directional disagreement.

The half-spread serves as a reference-free scale, never as a guaranteed
coverage radius. Use the fitted repair if its move exceeds the forward/backward
separation. Otherwise return the chord. There is no threshold search.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,KEYS,intervals
from analyse_limits import ipn
from analyse_paired_tracker import DTYPE


def datasets(out):
    nat=ipn(out)
    sep=pd.read_csv(DATA/"ipn_disagreement.csv.gz")
    f=nat.merge(sep,on="row",validate="1:1")
    assert len(f)==len(nat)==len(sep)
    with np.load(DATA/"ipn_inner_products.npz",allow_pickle=False) as obj:
        q=obj["gram"]
    np.testing.assert_array_equal(f.row,nat.row)
    f["direct_move"]=np.sqrt(np.maximum(0.,q[:,:,1]+q[:,:,2]+2*q[:,:,5])).mean(1)
    f=f[f.tag!="unavailable"]
    for split,y in f.groupby("split"):
        for method in ("FF","flow"):
            yield split,"natural","original","subject",method,y.assign(
                proposal=y[method],D=y.move if method=="FF" else y.direct_move)
    m=pd.read_csv(DATA/"bounded.csv.gz",dtype=DTYPE)
    k=KEYS+["pool","condition","kind"]
    b=pd.read_csv(DATA/"boundary.csv.gz",usecols=k+["full_F","fb_distance"],dtype=DTYPE)
    y=m.merge(b,on=k,validate="1:1")
    assert len(m)==len(b)==len(y)==106310
    np.testing.assert_allclose(y.full_F,y.FF,atol=1.e-7,rtol=0)
    for (code,kind,arm),g in y.groupby(["pool","kind","condition"]):
        sample="controlled" if code=="pilot" else "HO" if code=="HO" else (
            "6" if kind=="synth" else "10")+code
        unit="sequence" if code=="pilot" else "subject"
        yield sample,kind,arm,unit,"FF",g.assign(proposal=g.FF,D=g.move,L=g.b-g.a-1,k=g.frame-g.a)


def unit_stats(v,unit):
    p,c,H,D=v.proposal,v.chord,v.fb_distance,v.D
    assert np.isfinite(v[["proposal","chord","fb_distance","D"]]).all().all()
    assert (D>=0).all() and (H>=0).all()
    gap=p-c
    # Worst excess at a specified radius. Test with the observed distance as
    # radius and separately wherever the proxy radius actually covers Y.
    assert (gap<=np.minimum(D,2*p-D)+1.e-7).all()
    covered=p<=H/2
    assert (gap[covered]<=np.minimum(D,H-D)[covered]+1.e-7).all()
    accept=D>H
    assert not ((gap>1.e-7)&accept&covered).any()
    chosen=p.where(accept,c)
    sr=v.side==1
    pct=100*accept.astype(float)
    q=accept.groupby(v[unit]).transform("mean")
    mirrored=np.minimum(v.k,v.L+1-v.k)
    qm=accept.groupby([v[unit],v.L,mirrored]).transform("mean")
    z=pd.DataFrame({"accepted_pct":pct,"covered_pct":100*covered.astype(float),
        "chord":c,"proposal":p,"rule":chosen,"random":q*p+(1-q)*c,
        "position_matched":qm*p+(1-qm)*c,
        "success_chord":100*((c<=10)&sr).astype(float),
        "success_proposal":100*((p<=10)&sr).astype(float),
        "success_rule":100*((chosen<=10)&sr).astype(float),
        "success_random":100*(q*((p<=10)&sr)+(1-q)*((c<=10)&sr)),
        "success_position_matched":100*(qm*((p<=10)&sr)+(1-qm)*((c<=10)&sr)),
        "excess10_proposal":100*(p-c>10).astype(float),
        "excess10_rule":100*(chosen-c>10).astype(float),
        "excess10_random":100*q*(p-c>10).astype(float),
        "excess10_position_matched":100*qm*(p-c>10).astype(float)})
    stats=z.groupby(v[unit]).mean()
    # The random control draws exactly the same number of positions within
    # each unit without replacement. Its expected mean requires no simulation.
    np.testing.assert_allclose(stats.random,
        stats.chord+stats.accepted_pct/100*(stats.proposal-stats.chord),atol=1.e-8)
    detail=dict(accepted_rows=int(accept.sum()),matched_exchangeable_rows=int(((qm>0)&(qm<1)).sum()),covered_accepted_rows=int((accept&covered).sum()),
                units_with_acceptance=int((stats.accepted_pct>0).sum()),
                accepted_coverage_pooled_pct=100*covered[accept].mean(),
                accepted_worse_pooled_pct=100*(p[accept]-c[accept]>1.e-7).mean(),
                accepted_better_pooled_pct=100*(p[accept]-c[accept]<-1.e-7).mean())
    return stats,detail


def main(out):
    rows=[];ci=[]
    for sample,kind,arm,unit,method,x in datasets(out):
        stats,detail=unit_stats(x,unit)
        k=dict(pool=sample,kind=kind,regime=arm,unit=unit,method=method,
               positions=len(x),windows=len(x[["subject","sequence","a","b"]].drop_duplicates()))
        rows.append(dict(**k,n=len(stats),**stats.mean().to_dict(),**detail))
        for name in ("","success_","excess10_"):
            for base in ("proposal","chord","random","position_matched"):
                if name+base not in stats:continue
                delta=stats[name+"rule"]-stats[name+base]
                ci.append(dict(**k,term=name+"rule_minus_"+base,**intervals(delta)))
    table=pd.DataFrame(rows)
    table.to_csv(out/"disagreement_summary.csv",index=False)
    pd.DataFrame(ci).to_csv(out/"disagreement_contrasts.csv",index=False)
    print(table[["pool","method","regime","n","positions","chord","proposal","rule","random",
                 "accepted_pct","accepted_coverage_pooled_pct","excess10_proposal","excess10_rule"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(ap.parse_args().out)
