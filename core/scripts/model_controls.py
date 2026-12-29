"""Nested ablations with the same data, design basis and reweighting rule."""
import numpy as np
from analyse_ipn import Fit, unpack

LENGTHS=(2,3,5,8,10,15,20,25)

def grid_gain(pair):
    means=[]
    for L in LENGTHS:
        u=np.arange(1,L+1)/(L+1)
        x=np.column_stack([np.ones(L),np.full(L,np.log1p(L)/4),4*u*(1-u)])
        means.append(np.clip(x @ pair,0,1).mean(axis=1))
    return np.mean(means,axis=0)


def reduce_fit(fit,mask,style):
    # Re-fit all retained parameters, rather than dropping trained columns.
    # A tied gain on G + R needs the energy of the sum; <G,R> is zero.
    x=fit.X[mask]
    t,eg,er,tg,tr,gr=fit.mean[mask].T
    if style=="tied":
        e=(eg+er+2*gr)[:,None]
        h=(tg+tr)[:,None]
    elif style=="global":
        e,h=eg[:,None],tg[:,None]
    else:
        assert style in ("constant","full")
        e=np.column_stack([eg,er])
        h=np.column_stack([tg,tr])
        if style=="constant":
            x=x[:,:1]
    _,ix,n=np.unique(fit.sub[mask],return_inverse=True,return_counts=True)
    base=1/(len(n)*n[ix.ravel()])
    a=np.full_like(e,.5)
    for _ in range(7):
        q=t+(e*a*a-2*h*a).sum(axis=1)
        w=base/np.sqrt(4+np.maximum(0,q))
        m=np.column_stack([np.linalg.solve(x.T @ (x*(w*e[:,j])[:,None])+.015*np.eye(x.shape[1]),
                                           x.T @ (w*h[:,j])) for j in range(e.shape[1])])
        a=x @ m
    out=np.zeros((3,2))
    out[:m.shape[0],:m.shape[1]]=m
    if style=="tied":
        out[:,1]=out[:,0]
    return out


def contrasts(fit,df,held=0):
    train=(df.split=="train31").to_numpy() & (df.group!=held).to_numpy()
    out={}
    for letter,scope in [("A",df.tag!="unavailable"), ("F",df.tag=="other")]:
        mask=train & scope.to_numpy()
        for style in ("full","constant","tied","global"):
            m=reduce_fit(fit,mask,style)
            if style=="full":
                np.testing.assert_allclose(m,fit.train(np.flatnonzero(mask)),rtol=0,atol=2e-12)
            out[style+"_"+letter]=m
    return out


def frozen():
    df,gram,x,_=unpack()
    return contrasts(Fit(df,gram,x),df)


def displacement_stats(g,r,T,gains):
    """Use the actual norm loss. Both paths explicitly retain cross-terms.

    Returns the means over joints and the two path orders. The reported
    contribution for component h equals 2 * (midmass - alignmass).
    """
    e={}
    for a in "AF":
        for b in "AF":
            x,y=gains["full_"+a][:,0],gains["full_"+b][:,1]
            e[a+b]=np.linalg.norm(x[:,None,None]*g+y[:,None,None]*r-T,axis=2)
    out={}
    for k,(tag,h,other) in enumerate([("g",g,r),("r",r,g)]):
        a0=gains["full_A"][:,k,None]
        a1=gains["full_F"][:,k,None]
        mass,centre,align,exact=[],[],[],[]
        for letter in "AF":
            low,high=(("A"+letter,"F"+letter) if k==0 else (letter+"A",letter+"F"))
            den=e[low]+e[high]
            fixed=gains["full_"+letter][:,1-k,None,None]
            frac=np.divide(a1-a0,den,out=np.zeros_like(den),where=den>0)
            de=frac*(h*h).sum(axis=2)
            ah=frac*(h*(T-fixed*other)).sum(axis=2)
            half=de*(a1+a0)/2
            np.testing.assert_allclose(2*(half-ah),e[high]-e[low],atol=2e-9,rtol=1e-10)
            mass.append(de.mean(1))
            centre.append(half.mean(1))
            align.append(ah.mean(1))
            exact.append((e[high]-e[low]).mean(1))
        for name,val in [("mass",mass),("mid",centre),("align",align),("direct",exact)]:
            out[tag+"_"+name]=np.mean(val,axis=0)
    return out
