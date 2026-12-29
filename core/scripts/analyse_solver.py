"""Compare the seven recorded robust updates with a stricter stopping rule.

The extra iterations never replace the reported coefficients. The diagnostic
loss uses unclipped predictions. Errors are evaluated after clipping, using
the same held-out participants and leave-one-participant-out folds as before.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse_ipn import BASE, DATA, Fit, unpack, summarize

TOL=1.e-10
RIDGE=.015


def estimate(fit,ix):
    x=fit.X[ix]
    E=fit.mean[ix,1:3]
    D=fit.mean[ix,3:5]
    y2=fit.mean[ix,0]
    _,g,n=np.unique(fit.sub[ix],return_inverse=True,return_counts=True)
    v=1/n[g.ravel()]/len(n)
    B=np.zeros((3,2)); B[0,:]=.5
    loss=[]
    for step in range(301):
        a=x@B
        error=y2+(a*a*E-2*a*D).sum(1)
        assert error.min()>-1.e-7
        den=np.sqrt(4+np.maximum(0,error))
        obj=2*np.dot(v,den-2)+RIDGE*np.sum(B**2)
        loss.append(obj)
        if step==7:
            seven=B.copy()
            np.testing.assert_allclose(seven,fit.train(ix),rtol=0,atol=2.e-11)
        w=v/den
        grad=2*(x.T@(w[:,None]*(E*a-D))+RIDGE*B)
        if step>7 and change<=TOL:
            assert np.max(abs(grad))<1.e-6
            break
        nxt=np.column_stack([
            np.linalg.solve(x.T@(x*(w*E[:,j])[:,None])+RIDGE*np.eye(3),
                            x.T@(w*D[:,j])) for j in range(2)])
        change=np.max(abs(nxt-B))
        B=nxt
    else:raise RuntimeError("Iteration cap reached")
    assert np.diff(loss).max()<=1.e-10
    return (seven,B),dict(iterations=step,initial=loss[0],seven=loss[7],final=loss[-1],
        loss_reduction=loss[7]-loss[-1],maximum_increase=max(0.,np.diff(loss).max()),
        max_coefficient_change=np.max(abs(seven-B)),last_change=change,gradient=np.max(abs(grad)))


def run(d,gram,x,source):
    fit=Fit(d,gram,x)
    training=d.split.eq("train31").to_numpy()
    known=d.tag.ne("unavailable").to_numpy()
    other=d.tag.eq("other").to_numpy()
    grp=d.group.to_numpy()
    diagnostics=[];results=[]
    for held in [0,*sorted(np.unique(grp[training]))]:
        train=training&(grp!=held)
        ix=np.flatnonzero(known&((~training) if held==0 else (grp==held)))
        phase="val6" if held==0 else "train31"
        y=d.iloc[ix][["group","tag"]].copy()
        y["split"]=phase
        for label,tag in (("A",known),("F",other)):
            co,log=estimate(fit,np.flatnonzero(train&tag))
            for name,b in zip(("seven","strict"),co):
                ab=np.clip(x[ix]@b,0,1)
                y[label+"_"+name]=fit.evaluate(ix,*ab.T)
            diagnostics.append(dict(source=source,fit=label,split=phase,**log))
        results.append(y)
    stats=[]
    for phase,z in pd.concat(results).groupby("split"):
        u={}
        for name in ("seven","strict"):
            diff=z["F_"+name]-z["A_"+name]
            means=diff.groupby([z.group,z.tag.eq("other")]).mean().unstack()
            assert means.notna().all().all()
            u[name]=dict(nonpatterned=means[True],patterned=means[False],
                interaction=means[True]-means[False],all=diff.groupby(z.group).mean())
        for target,v in u["strict"].items():
            a=u["seven"][target]
            stats.append(dict(source=source,split=phase,target=target,seven=a.mean(),
                change=(v-a).mean(),max_unit_change=abs(v-a).max(),**summarize(v)))
    return diagnostics,stats


def main(out):
    d,base,x,_=unpack()
    with np.load(DATA/"ipn_ct3_inner_products.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["row"],d.row)
        point=z["gram"]
    logs=[];contrasts=[]
    for label,source in (("DIS",base),("CoTracker3",point)):
        a,b=run(d,source,x,label)
        logs+=a;contrasts+=b
    diag=pd.DataFrame(logs)
    assert len(diag)==128
    m=diag.groupby(["source","split","fit"],sort=True).agg(
        n_fits=("fit","size"),min_iter=("iterations","min"),max_iter=("iterations","max"),
        loss_initial=("initial","mean"),loss_at_seven=("seven","mean"),loss_at_stop=("final","mean"),
        max_loss_reduction=("loss_reduction","max"),max_increase=("maximum_increase","max"),
        max_coefficient_change=("max_coefficient_change","max"),
        max_last_step=("last_change","max"),max_gradient=("gradient","max")).reset_index()
    c=pd.DataFrame(contrasts)
    out.mkdir(exist_ok=True,parents=True)
    m.to_csv(out/"solver_diagnostics.csv",index=False)
    c.to_csv(out/"solver_contrasts.csv",index=False)
    print(m[["source","split","fit","min_iter","max_iter","max_loss_reduction",
             "max_increase","max_coefficient_change"]].to_string(index=False))
    print(c.query("target=='interaction'")[["source","split","seven","effect","change",
                "lo","hi","negative"]].round(6).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"rebuilt")
    main(p.parse_args().out)
