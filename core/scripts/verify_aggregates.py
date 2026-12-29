"""Independent checks on the small, coded-unit and aggregate tables.

No video, network, participant crosswalk, frame-level labels or learned
network weights are needed. The data are paired by unit before resampling.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest,t
BASE=Path(__file__).resolve().parents[1]
ATOL=1e-8


def eq(x,y):
    np.testing.assert_allclose(x,y,atol=ATOL,rtol=1e-10)


def one(frame,**conditions):
    subset=frame
    for key,value in conditions.items():subset=subset.loc[subset[key]==value]
    if len(subset)!=1:raise ValueError((conditions,len(subset)))
    return subset.iloc[0]


def ci(v,bootstrap=False):
    v=np.asarray(v,dtype=float)
    n=len(v)
    assert n>1 and np.isfinite(v).all()
    if bootstrap:
        generator=np.random.default_rng(20261225)
        means=generator.choice(v,size=(5000,n),replace=True).mean(axis=1)
        return np.quantile(means,[.025,.975])
    return v.mean()+np.array([-1,1])*v.std(ddof=1)*t.ppf(.975,n-1)/np.sqrt(n)


def holm(p):
    # Direct definition in sorted order. Invert the ordering on return.
    k=len(p);order=np.argsort(p)
    adjusted=np.empty(k)
    for j,id_ in enumerate(order):
        adjusted[id_]=min(1,max((k-a)*p[order[a]] for a in range(j+1)))
    return adjusted


def run(results):
    def read(name):return pd.read_csv(results/(name+".csv"))
    people=read("audit_ipn_units")
    summary=read("ipn_summary")
    primary={}
    for name,n in [("val6",6),("train31",31)]:
        u=people[people.split==name]
        assert u.group.nunique()==n
        eq(u.FF-u.AA,u.delta)
        pivot=u.pivot(index="group",columns="target",values="delta")
        pivot["interaction"]=pivot.other-pivot.pattern
        for tag,v in pivot.items():
            row=one(summary,split=name,target=tag)
            eq(row.effect,v.mean())
            eq([row.lo,row.hi],ci(v))
            assert row.negative==(v<0).sum()
            if tag!="interaction":
                for k in ("chord","flow","AA","FF","success_AA","success_FF"):
                    eq(row[k],u.loc[u.target==tag,k].mean())
        if name=="val6":primary["IPN_interaction"]=pivot.interaction.to_numpy()
        print(name,"interaction",round(pivot.interaction.mean(),6),"n",n)
    motion=read("audit_motion_units")
    effects=read("paired_contrasts")
    for key,n in [("controlled",49),("6A",6),("6B",6)]:
        x=motion[motion.pool==key].copy()
        unit="sequence" if key=="controlled" else "subject"
        assert x.group.nunique()==n and x.unit.eq(unit).all()
        assert not x.duplicated(["group","condition"]).any()
        eq(x.groupby("group").chord.std(ddof=0),0.)
        for m in ("ct","dis"):
            x[m+"_filter"]=x["FF_"+m]-x["AA_"+m]
            eq(x[m+"_filter"],x[m+"_whole"]+x[m+"_local"])
        x["interaction"]=x.ct_filter-x.dis_filter
        ref=x[x.condition=="original"].set_index("group").sort_index()
        for arm in x.condition.unique():
            new=x[x.condition==arm].set_index("group").sort_index()
            assert ref.index.equals(new.index)
            for term in ["dis_filter","ct_filter","interaction","ct_whole","dis_whole","ct_local","dis_local"]:
                for regime,v in [(arm,new[term])]+([] if arm=="original" else [(arm+"_change",new[term]-ref[term])]):
                    row=one(effects,pool=key,unit=unit,term=term,regime=regime)
                    eq(row.effect,v.mean())
                    eq([row.lo,row.hi],ci(v,True))
                    eq([row.tlo,row.thi],ci(v))
                    if regime=="patch_change" and term in ("dis_filter","ct_filter"):
                        print(key,term,round(v.mean(),6),"n",n)
                        if key!="controlled":primary[key+"_"+term]=v.to_numpy()
    tests=read("multiplicity")
    assert set(tests.contrast)==set(primary)
    p=[];sign=[]
    for row in tests.itertuples():
        v=primary[row.contrast]
        assert len(v)==6
        se=v.std(ddof=1)/np.sqrt(6)
        eq(row.effect,v.mean())
        eq([row.bonf_lo,row.bonf_hi],v.mean()+np.array([-1,1])*se*t.ppf(.995,5))
        p.append(2*t.sf(abs(v.mean()/se),5))
        sign.append(binomtest(int((v<0).sum()),np.count_nonzero(v)).pvalue)
    eq(holm(p),tests.holm_t_p)
    eq(holm(sign),tests.holm_sign_p)
    rows=read("eligibility_reasons");funnel=read("eligibility_funnel")
    for r in rows.itertuples():
        tab=funnel[funnel.pool==r.pool].sort_values("step")
        assert len(tab)==7 and (np.diff(tab.n_runs)<=0).all()
        assert int(tab.dropped.sum())+r.scored==r.observed
        eq(tab.retained_pct,100*tab.n_runs/r.observed)
        eq(tab.n_runs.iloc[-1],r.scored)
        eq(tab.target_positions.iloc[-1],r.positions)
    # Fitted coefficient matrices are outside the aggregate-only release.
    for row in read("norm_decomposition").itertuples():
        eq(2*row.H*(row.mid-row.beta),row.phi)
    for row in read("disagreement_summary").itertuples():
        assert 0<=row.covered_accepted_rows<=row.accepted_rows<=row.positions
        assert row.excess10_rule<=row.excess10_proposal+ATOL
    # Family checks on the two threshold tables use an independent BH call.
    from scipy.stats import false_discovery_control
    for split,frame in read("ipn_threshold_tests").groupby("pool"):
        assert len(frame)==9
        eq(false_discovery_control(frame.t_p.to_numpy()),frame.BH_q.to_numpy())
        eq(one(frame,metric="mean",target="interaction").effect,
           one(summary,split=split,target="interaction").effect)
    # Counts and contrasts for the scoring-reference diagnostic.
    labels=read("reference_agreement").set_index("subset")
    for key in ("positions","classifiable","nonpatterned","patterned"):
        eq(labels.at["all",key],labels.at["coincident",key]+labels.at["changed",key])
    assert labels.at["changed","paired_people"]==10
    d=read("reference_interactions")
    z=d.pivot(index=["subset","term"],columns="metric",values="effect")
    eq(z.VERA-z.IPN,z.difference)
    for s,g in d.groupby(["subset","metric"]):
        q=g.set_index("term")
        eq(q.at["nonpatterned","effect"]-q.at["patterned","effect"],q.at["interaction","effect"])
    for row in labels.itertuples():
        assert row.mean_absolute_change <= 2*row.mean_label_distance+ATOL
        assert row.paired_patterned<=row.patterned and row.paired_nonpatterned<=row.nonpatterned
    # Participant labels are paired across the two cameras.
    cam=read("audit_camera_units")
    effects_cam=read("camera_interactions")
    anchors=read("matched_camera_times")
    eq(cam.D,cam.S_CoTracker3-cam.S_DIS)
    for (scheme,sample),x in cam.groupby(["scheme","sample"]):
        assert len(x)==12 and x.group.nunique()==6
        w=x.pivot(index="group",columns="camera",values="D")
        if sample=="same_time":
            eq(x.groupby("camera").windows.sum(),[220,220])
            eq(x.groupby("camera").positions.sum(),[1007,1007])
            assert x.groupby("group").positions.nunique().eq(1).all()
        for key,v in [("camera1",w[1]),("camera2",w[2]),("camera2_minus_1",w[2]-w[1])]:
            u=one(effects_cam,scheme=scheme,sample=sample,term=key)
            eq(v.mean(),u.effect)
            eq(ci(v),[u.tlo,u.thi])
            assert (v>0).sum()==u.pos
            if key!="camera2_minus_1" and scheme=="shared":
                group="6A" if key=="camera1" else "6B"
                eq(one(anchors,pool=group,sample=sample,term="ct_minus_dis").effect,u.effect)
    # Numerical solver sensitivity is evaluated at the same participants.
    diagnostics=read("solver_diagnostics")
    assert diagnostics.n_fits.sum()==128 and diagnostics.max_last_step.max()<=1.e-10
    assert diagnostics.max_increase.max()<1.e-10
    strict=read("solver_contrasts").query("target=='interaction'")
    for row in strict.itertuples():
        k="dis_filter" if row.source=="DIS" else "ct_native_filter"
        eq(row.seven,one(read("ipn_ct3_contrasts"),split=row.split,target="interaction",term=k).effect)
        eq(row.effect-row.seven,row.change)
    cvfile=results/"ct3_refit_contrasts.csv"
    if cvfile.is_file():
        ct=read("ct3_refit_contrasts")
        for k,g in ct.groupby(["pool","unit","regime"]):
            z=g.set_index("term").effect
            eq(z.whole+z.local,z.native)
            eq(z.native-z.frozen,z.native_minus_frozen)
            if k[2]=="shift":
                v=one(effects,pool=k[0],unit=k[1],term="ct_filter",regime="patch_change")
                eq(z.frozen,v.effect)
        rep=read("ct3_refit_replication")
        assert rep.rows.sum()==106310
        assert rep.windows.sum()==8274 and rep.positions.sum()==53797
        # Check both the shared-coefficient and the source-specific comparison.
        for cam_id,code in ((1,"6A"),(2,"6B")):
            for scheme,key in (("refit","native"),("shared","frozen")):
                v=cam[(cam["sample"]=="all")&(cam.scheme==scheme)&(cam.camera==cam_id)]
                u=one(ct,pool=code,unit="subject",regime="shift",term=key)
                eq(v.S_CoTracker3.mean(),u.effect)
                eq(ci(v.S_CoTracker3),[u.tlo,u.thi])
        assert rep.filter(like="max_difference").max().max()<=1.e-6
    rows=read("omission_by_person")
    info=read("omission_summary")
    assert len(info)==10 and len(rows)==60
    for key,a in rows.groupby("contrast"):
        s=one(info,contrast=key)
        assert a.participant.nunique()==len(a)==6
        vals=a.person_value_px.to_numpy()
        omitted=np.array([np.delete(vals,i).mean() for i in range(6)])
        eq(omitted,a.mean_without_person_px)
        eq([vals.mean(),np.median(vals),omitted.min(),omitted.max()],
           [s.effect,s["median"],s.delete_min,s.delete_max])
        assert int(s.pos)==sum(vals>0) and int(s.neg)==sum(vals<0)
    match=read("matched_support")
    eq(match.same_time,match.common_C2-match.common_C1)
    eq(match['all'],match.all_C2-match.all_C1)
    assert match.windows.sum()==220 and match.positions.sum()==1007
    unit_table=read("compromise_units")
    comp=read("compromise_summary")
    baselines=read("limit_means")
    assert len(comp)==55 and unit_table.positions.sum()==121738
    for (pool,regime),a in unit_table.groupby(["pool","regime"]):
        assert a.member.nunique()==len(a)
        eq(a.midpoint_bound,a.D/2)
        eq(a.FF_bound,a.D)
        eq(a.chord_bound,a.D)
        assert (a.midpoint10_bound<=a.B10_bound+ATOL).all()
        for meth in ['chord','FF','B10','midpoint','midpoint10']:
            q=one(comp,pool=pool,regime=regime,method=meth)
            assert q.n==len(a) and q.positions==a.positions.sum()
            eq([q.error,q.benchmark,q.excess,q.bound,q.effect],
               [a[meth].mean(),a.best.mean(),(a[meth]-a.best).mean(),
                a[meth+'_bound'].mean(),(a[meth]-a.FF).mean()])
            eq(ci(a[meth]-a.FF),[q.tlo,q.thi])
            eq(ci(a[meth]-a.FF,True),[q.lo,q.hi])
            assert (a[meth]-a.best <= a[meth+'_bound']+ATOL).all()
            if meth in ['chord','FF','B10']:
                eq(q.error,one(baselines,pool=pool,regime=regime,method=meth).error)
    print("PASS: all 60 omissions and the paired means for both compromise rules.")
    print("PASS: paired summaries, intervals, adjustment, selection and algebra.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=BASE/"results")
    run(parser.parse_args().results)
