"""Compare CoTracker3-minus-DIS patch shifts within the same six people.

This is exploratory. The same-time set is the exact intersection of both
endpoint times and scored frames, within a participant and video sequence.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import BASE,DATA,KEYS
from analyse_paired_tracker import DTYPE,joined,ID
from analyse_outcomes import ci

COMMON=["subject","sequence","a","b","frame","condition"]


def read_inputs(with_refit):
    refit=None
    if with_refit:
        refit=pd.read_csv(DATA/"ct3_refit.csv.gz",dtype=DTYPE)
        refit=refit[refit.kind.eq("synth")]
    samples={}
    for pool in ("A","B"):
        f=joined(pool)
        if with_refit:
            z=refit[refit.pool.eq(pool)][ID+["nativeAA","nativeFF","AA","FF"]]
            h=f.merge(z,on=ID,validate="1:1")
            assert len(h)==len(f)==len(z)
            np.testing.assert_allclose(h.AA,h.AA_ct,atol=1e-6,rtol=0)
            np.testing.assert_allclose(h.FF,h.FF_ct,atol=1e-6,rtol=0)
            h["own"]=h.nativeFF-h.nativeAA
            f=h
        assert not f.duplicated(COMMON).any()
        samples[pool]=f
    assert set(samples["A"].subject)==set(samples["B"].subject)
    ix=samples["A"][COMMON].merge(samples["B"][COMMON],on=COMMON,validate="1:1")
    assert len(ix)==2014 and len(ix[COMMON[:4]].drop_duplicates())==220
    return samples,ix


def main(out,shared_only=False):
    samples,ix=read_inputs(not shared_only)
    people=sorted(samples["A"].subject.unique())
    labels={v:f"D{i+1:02d}" for i,v in enumerate(people)}
    assert len(people)==6
    rows=[];tests=[]
    methods=[("shared","ct_filter")]+([] if shared_only else [("refit","own")])
    for mode in ("all","same_time"):
        for scheme,term in methods:
            units=[]
            for k,(code,source) in enumerate(samples.items(),1):
                f=source if mode=="all" else source.merge(ix,on=COMMON,validate="1:1")
                a=f[f.condition.eq("original")]
                b=f[f.condition.eq("patch")]
                assert len(a)==len(b)==len(a.merge(b,on=KEYS,validate="1:1"))
                size=a.groupby("subject").size()
                windows=a[KEYS[:5]].drop_duplicates().groupby("subject").size()
                z=f.groupby(["subject","condition"])[["dis_filter",term]].mean()
                diff=z.xs("patch",level=1)-z.xs("original",level=1)
                assert list(diff.index)==people
                d=diff[term]-diff.dis_filter
                units.append(d)
                for who in people:
                    rows.append(dict(sample=mode,scheme=scheme,camera=k,group=labels[who],
                        windows=windows.loc[who],positions=size.loc[who],S_DIS=diff.at[who,"dis_filter"],
                        S_CoTracker3=diff.at[who,term],D=d.loc[who]))
            for kind,values in zip(("camera1","camera2","camera2_minus_1"),
                                   (units[0],units[1],units[1]-units[0])):
                tests.append(dict(sample=mode,scheme=scheme,term=kind,**ci(values)))
    t=pd.DataFrame(rows)
    z=pd.DataFrame(tests)
    m=t[t['sample'].eq('same_time')]
    assert (m.groupby(["scheme","group"])[["windows","positions"]].nunique()==1).all().all()
    out.mkdir(exist_ok=True,parents=True)
    t.to_csv(out/"audit_camera_units.csv",index=False)
    z.to_csv(out/"camera_interactions.csv",index=False)
    print(z[["sample","scheme","term","effect","tlo","thi","pos"]].round(4).to_string(index=False))
    print(t.query("scheme=='shared'").pivot(index="group",columns=["sample","camera"],values="D").round(4).to_string())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=BASE/"rebuilt")
    ap.add_argument("--shared-only",action="store_true",help="Run using only the primary paired scores.")
    args=ap.parse_args()
    main(args.out,args.shared_only)
