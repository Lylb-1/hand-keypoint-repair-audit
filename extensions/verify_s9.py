"""Consistency checks for the distributed supplementary summaries.
No raw video, benchmark tracks or position-level files are read.
"""
from pathlib import Path
import csv
from math import isclose,log10
base=Path(__file__).resolve().parent/'summaries'
def read(name):
    with (base/(name+'.csv')).open(encoding='utf8',newline='') as handle:
        return list(csv.DictReader(handle))
def one(x,**f):
    items=[r for r in x if all(r[k]==v for k,v in f.items())]
    assert len(items)==1,(f,len(items))
    return items[0]
def check(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-8),(a,b)
def shift(r):
    clean=float(r['Fo'])-float(r['Ao'])
    patch=float(r['Fp'])-float(r['Ap'])
    check(clean,r.get('delta_orig',r.get('delta0')))
    check(patch,r.get('delta_patch',r.get('delta1')))
    check(patch-clean,r.get('S',r.get('shift')))
def total(table,col):
    return sum(int(r[col])for r in table)
def limits(r,field='mean',l='lo',h='hi'):
    assert float(r[l])<=float(r[field])<=float(r[h])
def run():
    if not __debug__:raise RuntimeError('Keep Python assertions enabled')
    bins=read('FigS3_log_bins')
    d=read('S18_boundaries')
    for r in d:assert total(bins,r['tag'])==int(r['positions'])
    assert total(d,'positions')==15428 and total(read('S18_reference_counts'),'triplets')==472621
    assert total(bins,'midpoint_runs')==6715 and total(bins,'surrogate_spans')==5000
    diff=log10(float(one(d,tag='other')['q'])/float(one(d,tag='linear')['q']))
    assert round(diff,1)==11.3
    g=read('S19_model_capacity')
    for r in g:
        limits(r,'effect','t_lo','t_hi')
        if r['stratum'] in ('other','known','pattern'):check(float(r['eF'])-float(r['eA']),r['effect'])
        if r['stratum']=='interaction_I':
            def value(t):return float(one(g,model=r['model'],split=r['split'],stratum=t)['effect'])
            check(value('other')-value('pattern'),r['effect'])
            if r['split']=='train31':assert int(r['neg'])==30
    f=read('S20_transfer')
    assert [int(r['parameters'])for r in f]==[6,18,18,8,8]
    for r in f:
        shift(r)
        limits(r,'S')
        assert int(r['pos_seq'])==int(r['n_seq'])==49
    assert len([r for r in read('S21_checkpoints') if r['ep_star']=='0'])==8
    z=one(read('S21_epoch_zero_abs_difference'),statistic='mean')
    assert max(float(z[k])for k in ['eAc','eFc'])<.001
    for r in read('S22_patch'):
        check(float(r['F'])-float(r['A'])-float(f[0]['delta_orig']),r['S'])
        limits(r,'S')
    assert len(read('FigS5_length'))==32
    assert all(float(r['agreement_with_pool_rule'])==1 for r in read('S23_calibration'))
    assert one(read('S23_side_vote'),streams='12')['same_mode']=='12'
    rules=read('S24_side_rules')
    assert total(rules,'n_pos')==8247
    relaxed=[]
    for r in rules:
        check(float(r['FF'])-float(r['AA']),r['delta'])
        assert int(r['n_units'])==(10 if r['pool'].startswith('10')else 6)
        if r['variant']!='paper_side_gated' and r['pool']!='HO':
            relaxed.extend([float(r['success_AA']),float(r['success_FF'])])
    assert (round(min(relaxed),2),round(max(relaxed),2))==(2.92,5.61)
    ctx=read('S25_temporal_context')
    assert all(int(r['n_positions'])==11675 for r in ctx)
    assert min((r for r in ctx if r['method'].startswith('smoother')),key=lambda r:float(r['classifiable_train31']))['method']=='smoother5'
    a=read('S21_residual')
    b=read('S26_pool_scores')
    c=read('S29_natural')
    for scope in ['val6_all','val6_side','cv5_all','cv5_side']:
        for metric in ['I_clean','I_pert','S_like']:
            u=one(a,scope=scope,model='Lin',metric=metric)
            v=one(b,scope=scope,comparison='F_minus_A',metric=metric)
            for col in ['mean','lo','hi']:check(u[col],v[col])
        for table,sel in [(a,dict(model='Lin')),(a,dict(model='Net')),(c,{}),(b,dict(comparison='F_minus_A')),(b,dict(comparison='F_minus_Psub'))]:
            def val(metric):
                q=one(table,scope=scope,metric=metric,**sel)
                limits(q)
                return float(q['mean'])
            check(val('I_pert')-val('I_clean'),val('S_like'))
    check(one(b,comparison='F_minus_A',scope='val6_all',metric='I_clean')['mean'],
          one(g,model='Linear6',split='val6',stratum='interaction_I')['effect'])
    for r in read('S26_pool_gains'):
        if r['model']=='Psub':assert r['n_train']==one(read('S26_pool_gains'),split=r['split'],model='F')['n_train']
    p=read('S27_summary')
    for r in p:
        check(float(r['patch'])-float(r['orig']),r['mean'])
        if ' minus ' in r['contrast']:
            j,k=r['contrast'].split(' minus ')
            for col in ['orig','patch','mean']:
                check(float(one(p,contrast=j)[col])-float(one(p,contrast=k)[col]),r[col])
    check(one(p,contrast='F minus A')['mean'],f[0]['S'])
    mc=read('S28_motion_coverage')
    assert total(mc,'n_eligible')==2572 and total(mc,'n_complete')==2383
    st=read('S28_speed_contrasts')
    assert len(st)==10
    for r in st:
        assert int(r['n_paired'])<=min(int(r['n1']),int(r['n4']))
        assert float(r['lower'])<0<float(r['upper'])
        assert r['positions']==one(mc,pool=r['pool'])['n_complete']
        check(float(r['upper'])+float(r['lower']),2*float(r['change']))
    r=read('S29_transfer')[0]
    shift(r)
    assert float(r['delta0'])<float(r['delta1'])<0
    assert int(r['npositive'])==36 and round(float(r['shift']),3)==4.796
    e=read('S30_flow')
    for r in e:
        shift(r)
        check(float(r['raw_inc_F'])-float(r['raw_inc_A']),r['S'])
        assert int(r['n_seq'])==16
        if r['engine'].startswith('RAFT'):assert float(r['S_lo'])<0<float(r['S_hi'])
    print('PASS  S18-S30   Class counts, matched estimates, nested sets and paired changes.')
if __name__=='__main__':run()
