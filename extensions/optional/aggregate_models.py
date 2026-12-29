"""Aggregate IPN predictions for Tables S19, S21 and S29.
Inputs are the authorized numerical score files. Keep the position-level
files outside the distribution. Only cohort-level summaries are written.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
def pooled(g,values):
    return g.groupby('person')[values].mean()
def validate(row,a):
    assert row.n==len(a)
    np.testing.assert_allclose(row['mean'],a.mean(),rtol=1e-8,atol=5.e-8)
    if pd.notna(row.lo):
        width=t.ppf(.975,len(a)-1)*a.sem()
        np.testing.assert_allclose([row.lo,row.hi],[a.mean()-width,a.mean()+width],atol=5.e-8,rtol=1e-8)
        assert row.neg==(a<0).sum() and row.pos==(a>0).sum()
def expanded(path):
    d=pd.read_csv(path/'ipn_generalized_predictions.csv.gz')
    a=pd.read_csv(path/'ipn_generalized_linear_results.csv')
    assert len(d)==15538 and d.row_index.is_unique
    for j,r in a.iterrows():
        sub=d[(d.split==r.split)&(d.tag!='unavailable')].copy()
        if r.stratum.endswith('_side_match'):sub=sub[sub.side.eq(1)]
        sub['class']=np.where(sub.tag=='other','other','pattern')
        cols=[r.model+'_'+i for i in ('A','F')]
        assert np.isfinite(sub[cols]).all().all()
        if r.stratum.startswith('interaction'):
            tab=sub.groupby(['group','class'])[cols].mean()
            contrast=(tab[cols[1]]-tab[cols[0]]).unstack()
            result=contrast.other-contrast.pattern
            a.loc[j,['eA','eF']]=np.nan
        else:
            if r.stratum!='known':sub=sub[sub['class'].eq(r.stratum)]
            tab=sub.groupby('group')[cols].mean()
            a.loc[j,['eA','eF']]=tab.mean().to_numpy()
            result=tab[cols[1]]-tab[cols[0]]
        assert (result<0).sum()==r.neg and len(result)==r.n
        hw=t.ppf(.975,len(result)-1)*result.sem()
        np.testing.assert_allclose([r.effect,r.t_lo,r.t_hi],[result.mean(),result.mean()-hw,result.mean()+hw],atol=1e-8)
    a.model=a.model.replace({'AsymLin16':'Directional8'})
    return a
def aggregate(path,scratch):
    fold='nn_from_scratch' if scratch else 'nn_earlystop'
    frames=pd.read_csv(path/fold/'predictions.csv.gz')
    tab=pd.read_csv(path/fold/'summary.csv')
    if scratch:frames['model']='TCN'
    subset=tab.copy()
    for (family,model),df in frames.groupby(['family','model']):
        if model=='Asub':continue
        values=['eAc','eFc','eAp','eFp','shA','shF']
        p=df.groupby(['person','pos','tag','side'],as_index=False)[values].mean()
        assert p.pos.is_unique
        for suff in ['_all','_side']:
            r=p[p.side.eq(1)].copy() if suff=='_side' else p.copy()
            assert set(r.tag)<=set(['other','copy','linear'])
            r['class']=np.where(r.tag=='other','other','pattern')
            scores=pooled(r,values)
            av=r.groupby(['person','class'])[values].mean()
            def interaction(part):
                tt=(av['eF'+part]-av['eA'+part]).unstack()
                return tt.other-tt.pattern
            ic,ip=interaction('c'),interaction('p')
            vv={'I_clean':ic,'I_pert':ip,'S_like':ip-ic,
                'mean(F-A)_clean' if scratch else 'mean(F-A)':scores.eFc-scores.eAc,
                'shF_minus_shA' if scratch else 'shift_shF_minus_shA':scores.shF-scores.shA}
            for k,v in zip(values[:4],['errA_clean','errF_clean','errA_pert','errF_pert']):
                vv[k if scratch else v]=scores[k]
            sub=tab[tab.scope.eq(family+suff)]
            if not scratch:sub=sub[sub.model.eq(model)]
            assert len(sub)==len(vv)
            for j,entry in sub.iterrows():
                vec=vv[entry.metric]
                validate(entry,vec)
                if pd.isna(entry.lo):subset.loc[j,['neg','pos']]=np.nan
    return subset
if __name__=='__main__':
    from argparse import ArgumentParser
    ag=ArgumentParser()
    ag.add_argument('--input',required=True,type=Path)
    ag.add_argument('--out',required=True,type=Path)
    opt=ag.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    for key,df in [('S19_model_capacity',expanded(opt.input)),('S21_residual',aggregate(opt.input,False)),('S29_natural',aggregate(opt.input,True))]:
        df.to_csv(opt.out/(key+'.csv'),index=False,lineterminator='\n')
        print('Validated',key)
