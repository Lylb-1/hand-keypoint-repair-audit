"""Controlled prior comparison. Re-score saved motion components without training a tracker."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_flow import intervals, DATA, BASE
from analyse_ipn import Fit


def main(out):
    df = pd.read_csv(DATA/"tracker_index.csv.gz",dtype={"seq_id":str,"cam":str})
    gram = np.load(DATA/"tracker_inner_products.npz",allow_pickle=False)["gram"]
    orig = pd.read_csv(DATA/"pilot2_ct3_fixv4_combined_frame_scores.csv.gz",
                       dtype={"seq_id":str,"cam":str})
    orig["a"] = orig.win_id.str.split("_").str[-2].astype(int)
    orig["b"] = orig.win_id.str.split("_").str[-1].astype(int)
    keys = ["subject","seq_id","cam","a","b","kind","gt_frame"]
    wide = orig.pivot(index=keys,values="all21",columns="method").reset_index()
    ref = df.merge(wide,on=keys,how="left",validate="one_to_one",sort=False)
    assert ref.timeflow.notna().all() and ref[keys].equals(df[keys])
    x = df.k.to_numpy()/(df.L.to_numpy()+1)
    X = np.column_stack([np.ones(len(df)), np.log1p(df.L)/4, 4*x*(1-x)])
    original = json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    A,F = (np.array(original[k]) for k in ("M_all_known_11878","M_clean_3281"))
    all_idx = np.arange(len(df))
    scores = df.copy()
    scores["chord"] = ref.linear
    scores["tracker_original_fit"] = ref.ct3_two_comp_loso
    scores["tracker_time"] = ref.ct3_timeflow
    scores["tracker_global"] = ref.ct3_dur_loso
    scores["flow_global"] = ref.duration_loso
    params=[]
    for j,name in enumerate(["flow","tracker"]):
        q = gram[:,j]
        fit = Fit(df.assign(group=df.subject),q,X)
        scores[name] = fit.evaluate(all_idx,1,1)
        np.testing.assert_allclose(scores[name],ref["timeflow" if j==0 else "ct3_track_blend"],
                                   atol=1.e-7,rtol=0)
        for tag,coef in [("A",A),("F",F)]:
            ag,ar = np.clip(X@coef,0,1).T
            scores[name+"_"+tag] = fit.evaluate(all_idx,ag,ar)
        for held in sorted(df.subject.unique()):
            train = np.where((df.subject != held) & (df.kind=="synth"))[0]
            test = np.where(df.subject==held)[0]
            M = fit.train(train)
            params.append(dict(held=held,prior=name,**{f"c{k}":z for k,z in enumerate(M.ravel())}))
            ag, ar = np.clip(X[test] @ M,0,1).T
            scores.loc[test,name+"_matched"] = fit.evaluate(test,ag,ar)
        if j==0:
            np.testing.assert_allclose(scores.flow_F, ref.two3f_clean_ipn, atol=1.e-7,rtol=0)
    results, paired, curves = [],[],[]
    for kind, d in scores.groupby("kind"):
        for name in [s for s in d.columns if s not in df.columns]:
            s = 100*((d[name]<=10)&(d.side==1))
            results.append(dict(kind=kind,method=name,macro=d[name].groupby(d.subject).mean().mean(),
                                sequence=d[name].groupby(d.seq_id).mean().mean(),
                                macro_success=s.groupby(d.subject).mean().mean(),
                                pooled_success=s.mean(),n=len(s),subjects=d.subject.nunique(),
                                sequences=d.seq_id.nunique(),
                                windows=len(d[["seq_id","a","b"]].drop_duplicates())))
            for L, part in d.groupby("L"):
                val = part.groupby("seq_id")[name].mean()
                curves.append(dict(kind=kind,L=L,method=name,n_frames=len(part),**intervals(val)))
        for left,right in [("tracker","flow"),("tracker_F","flow_F"),("tracker_A","flow_A"),
                           ("tracker_F","tracker_A"),("flow_F","flow_A"),
                           ("tracker_matched","flow_matched"),("tracker_original_fit","chord"),
                           ("tracker_original_fit","tracker_global"),("tracker_global","flow_global"),
                           ("tracker_original_fit","tracker"),("tracker","chord"),
                           ("tracker_matched","tracker"),("tracker_matched","chord"),
                           ("flow_matched","flow"),("flow","chord")]:
            z=d[left]-d[right]
            for unit in ["subject","seq_id"]:
                paired.append(dict(kind=kind,first=left,second=right,unit=unit,
                                   **intervals(z.groupby(d[unit]).mean())))
    scores.to_csv(out/"tracker_scores.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    pd.DataFrame(params).to_csv(out/"tracker_refits.csv",index=False)
    summary=pd.DataFrame(results)
    summary.to_csv(out/"tracker_means.csv",index=False)
    pd.DataFrame(curves).to_csv(out/"tracker_curves.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"tracker_contrasts.csv",index=False)
    print(summary.query("kind=='synth'")[["method","macro","sequence","macro_success"]].round(4))
    print(pd.DataFrame(paired).query("kind=='synth' and unit=='seq_id'")[
        ["first","second","effect","lo","hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--out",type=Path,default=BASE/"rebuilt")
    opts=arg.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    main(opts.out)
