"""Rebuild Tables S24 and S28 from access-controlled position records.
Expects ungated_positions_all.csv.gz and gap_motion_measures.csv in --input.
The same position may belong to nested cohorts and eligibility rules.
"""
import pandas as pd, numpy as np, json, argparse
from pathlib import Path
from scipy.stats import t
POOLS=('6A','6B','10A','10B','HO')
GATES=('paper_side_gated','no_eval_side_gate','no_pair_or_eval_side_gate')
def norm(x):
    return str(x).zfill(2) if str(x).isdigit() else str(x)
def agg(src,out):
    out.mkdir(exist_ok=True,parents=True)
    names=dict(subject=str,camera=str,sequence=str)
    d=pd.read_csv(src/'ungated_positions_all.csv.gz',dtype=names)
    m=pd.read_csv(src/'gap_motion_measures.csv',dtype=names)
    key=['sequence','camera','a','b']
    assert not m.duplicated(key).any()
    h=d.merge(m[key+['subject','anchor_speed','local_speed']],on=key,how='left',suffixes=('','_index'),validate='many_to_one')
    assert len(h)==len(d)
    fixed=h.subject.map(norm)
    avail=h.subject_index.notna()
    assert (fixed[avail]==h.loc[avail,'subject_index'].map(norm)).all()
    assert h.loc[fixed!=h.subject,'subject_index'].notna().all()
    report={'label_corrections':int((fixed!=h.subject).sum()),'all_rule_rows':len(h),'index_matched':int(avail.sum())}
    h['unit']=fixed
    assert not h.duplicated(['pool_unit','variant','unit',*key,'frame']).any()
    rows=[];qrows=[];comp=[];motion=[];sizes=[]
    for pool in POOLS:
        for flag in GATES:
            g0=h[(h.pool_unit==pool)&(h.variant==flag)].copy()
            assert len(g0)
            g0['delta']=g0.FF-g0.AA
            for k in ['AA','FF','chord']:g0['success_'+k]=(g0[k]<=10).astype(float)*100
            cols=['chord','AA','FF','delta','success_chord','success_AA','success_FF']
            u=g0.groupby('unit')[cols].mean()
            before=g0.groupby('subject')[cols].mean()
            assert len(u)=={'6A':6,'6B':6,'10A':10,'10B':10,'HO':6}[pool]
            rows.append(dict(pool=pool,variant=flag,n_pos=len(g0),n_units=len(u),**u.mean().to_dict()))
            comp.append(dict(pool=pool,variant=flag,n_positions=len(g0),raw_groups=len(before),correct_groups=len(u),rows_relabelled=int((g0.unit!=g0.subject).sum()),**{k+'_'+c:v[c] for k,v in [('old',before.mean()),('new',u.mean())] for c in cols}))
            if flag!=GATES[1]:continue
            g=g0.dropna(subset=['anchor_speed','local_speed']).copy()
            sizes.append(dict(pool=pool,n_eligible=len(g0),n_anchor=int(g0.anchor_speed.notna().sum()),n_complete=len(g),n_gaps=len(g.drop_duplicates(key))))
            if pool=='HO':g['unit']=g.sequence+'|'+g.camera
            for feature in ('anchor_speed','local_speed'):
                cut=np.quantile(g[feature],[0,.25,.5,.75,1])
                g['quartile']=pd.cut(g[feature],cut,labels=[1,2,3,4],include_lowest=True).astype(int)
                sample=g.groupby(['unit','quartile']).delta.mean().unstack()
                pair=(sample[4]-sample[1]).dropna()
                n=len(pair); assert n>=2
                x=pair.mean();hw=pair.std(ddof=1)/np.sqrt(n)*t.ppf(.975,n-1)
                qrows.append(dict(pool=pool,feature=feature,positions=len(g),lo_speed=cut[1],hi_speed=cut[3],
                        q1=sample[1].mean(),n1=sample[1].count(),q4=sample[4].mean(),n4=sample[4].count(),
                        n_paired=n,change=x,lower=x-hw,upper=x+hw))
                for j,(_,vals) in enumerate(sample.iterrows(),1):
                    motion.append(dict(pool=pool,feature=feature,index_within_row=j,q1=vals[1],q4=vals[4]))
    for nm,lst in [('S24_gate_comparison',rows),('S28_speed_contrasts',qrows),('S28_motion_coverage',sizes),('identifier_check',comp),('S28_unlinked_unit_means',motion)]:
        pd.DataFrame(lst).to_csv(out/(nm+'.csv'),index=False)
    report.update(relaxed_rows=sum(x['n_eligible'] for x in sizes),with_both_speeds=sum(x['n_complete'] for x in sizes),
        anchor_matches=sum(x['n_anchor'] for x in sizes),intervals_containing_zero=int(sum(x['lower']<=0<=x['upper'] for x in qrows)))
    (out/'gate_check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(qrows).round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();agg(a.input,a.out)
