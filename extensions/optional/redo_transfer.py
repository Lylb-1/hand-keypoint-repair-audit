"""Recalculate Table S20 on fixed trajectories and fitted gain matrices.
Usage: python redo_transfer.py --coefficients FILE --cache DIR --out FILE
The de-identified numerical matrices are in highcap_ipn_coefs.npz.
The licensed trajectories and index are separate inputs, not distributed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def estimate(cache, coefficients):
    z=np.load(cache/'dex_init_baseline.npz',allow_pickle=False)
    meta=pd.read_csv(cache/'dex_init_baseline_meta.csv')
    co=np.load(coefficients,allow_pickle=False)
    L=meta['L'].to_numpy()
    u=meta.k.to_numpy()/(L+1)
    v=np.log1p(L)/4.
    assert len(u)==14981 and meta.sequence.nunique()==49
    X=np.column_stack([np.ones(len(u)),v,4*u*(1-u)])
    bases={'lin':X, 'asym':np.column_stack([X,2*u-1]),
           'poly':np.column_stack([np.ones(len(u)),v,v**2,u,u**2,u**3,v*u,v*u**2,v**2*u])}
    def val(k):
        a=z[k]
        return a[...,0]+1j*a[...,1]
    Y=val('Y')
    data={}
    for cond in ('original','patch'):
        C,U,V=(val(name+'_'+cond) for name in 'CUV')
        D=(1-u[:,None])*U+u[:,None]*V-C
        Z=C-C.mean(axis=1,keepdims=True)
        G=D.mean(axis=1,keepdims=True)+Z*((Z.conj()*D).mean(axis=1)/(abs(Z)**2).mean(axis=1))[:,None]
        data[cond]=C,U-C,V-C,G,D-G
    rows=[]
    for k,clipped in [('lin',True),('poly',False),('poly',True),('asym',False),('asym',True)]:
        a={}
        for cond,(c,fw,bw,g,r) in data.items():
            h,j=(fw,bw) if k=='asym' else (g,r)
            for label in ['A','F']:
                beta=co['m'+label+'_'+k]
                assert beta.shape==(bases[k].shape[1],2)
                ab=bases[k]@beta
                if clipped:ab=np.clip(ab,0.,1.)
                err=np.abs(c+ab[:,0,None]*h+ab[:,1,None]*j-Y).mean(1)
                if k=='lin':np.testing.assert_allclose(err,z[label*2+'_'+cond],atol=1e-10,rtol=0)
                a[label+cond[0]]=err
        d=pd.DataFrame(a).groupby(meta.sequence).mean()
        x=d.Fo-d.Ao
        y=d.Fp-d.Ap
        s=y-x
        t=stats.t.ppf(.975,len(s)-1)*s.sem()
        rows.append(dict(model=k,parameters=beta.size,clipped=clipped,n_seq=len(d),**d.mean().to_dict(),
                 delta_orig=x.mean(),delta_patch=y.mean(),S=s.mean(),lo=s.mean()-t,hi=s.mean()+t,
                 pos_seq=(s>0).sum(),wilcoxon_p=stats.wilcoxon(s).pvalue))
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['coefficients','cache','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    estimate(a.cache,a.coefficients).to_csv(a.out,index=False)
