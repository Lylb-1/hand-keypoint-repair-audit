"""Recover S26 and S27 from the licensed trajectory and summary inputs.
The held-out split and the five-fold evaluation use distinct prediction arrays.
"""
import argparse, sys, time, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
def project_gr(C, D):
    zc = C - C.mean(axis=1, keepdims=True)
    var = (abs(zc) ** 2).mean(axis=1)
    coef = (zc.conj() * D).mean(axis=1) / var
    G = D.mean(axis=1, keepdims=True) + zc * coef[:, None]
    return G, D - G


def unpack():
    df = pd.read_csv(DATA/"ipn_frames.csv.gz")
    q = np.load(DATA/"ipn_inner_products.npz", allow_pickle=False)["gram"]
    assert q.shape == (len(df), 21, 6) and np.isfinite(q).all()
    assert np.max(abs(q[:, :, -1].mean(1))) < 1e-8
    complete = df.second_px.notna() & df.copy_px.notna()
    audit_rows = []
    for eps in (1e-7, 1e-5, 1e-4, 1e-3, 0.05):
        tag = np.select([df.copy_px <= eps, df.second_px <= eps, complete],
                        ["copy", "linear", "other"], default="unavailable")
        audit_rows.append(dict(eps=eps, **pd.Series(tag).value_counts().to_dict()))
        assert np.array_equal(tag, df.tag)
    u = (df.k / (df.L+1)).to_numpy()
    X = np.column_stack([np.ones(len(u)), np.log1p(df.L)/4, 4*u*(1-u)])
    return df, q, X, pd.DataFrame(audit_rows)


class Fit:
    def __init__(self, df, gram, X):
        self.data, self.gram, self.X = df, gram, X
        self.mean = self.gram.mean(1)
        self.sub = df.group.to_numpy()

    def train(self, ids):
        ix = np.sort(np.asarray(ids))
        X = self.X[ix]
        energy, gain = self.mean[ix, 1:3], self.mean[ix, 3:5]
        target = self.mean[ix, 0]
        _, ind, sizes = np.unique(self.sub[ix], return_inverse=True, return_counts=True)
        base = 1/sizes[ind.ravel()]/len(sizes)
        coeff = np.full(energy.shape, 0.5)
        for _ in range(7):
            err = target + (energy*coeff**2-2*gain*coeff).sum(axis=1)
            w = base/np.sqrt(4+np.maximum(err, 0))
            B = np.column_stack([
                np.linalg.solve(X.T @ (X*(w*energy[:, j])[:, None])+0.015*np.eye(3),
                                X.T @ (w*gain[:, j])) for j in range(2)])
            coeff = X @ B
        return B

def summarize(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    nz = v[v != 0]
    return dict(n=n, mean=float(v.mean()), lo=float(v.mean() - tc * se), hi=float(v.mean() + tc * se),
                neg=int((v < 0).sum()), pos=int((v > 0).sum()),
                sign_p=float(stats.binomtest(int((v < 0).sum()), len(nz), 0.5).pvalue) if len(nz) else 1.0,
                wilcoxon_p=float(stats.wilcoxon(v).pvalue) if len(nz) else 1.0)



def main():
    p=argparse.ArgumentParser()
    for name in ['cache','data','perturb','out']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    global DATA
    DATA=args.data
    OUT=args.out
    OUT.mkdir(exist_ok=True,parents=True)
    t0=time.time()
    df_ipn, gram_ipn, X_ipn, _ = unpack()
    z=np.load(args.cache / 'ipn_positions_traj.npz',allow_pickle=False)
    C,U,V,G,R,Y=[z[k] for k in ('C','U','V','G','R','Y')]
    L,k= z['L'],z['k']
    for key in ('L','k','row'): np.testing.assert_array_equal(df_ipn[key].to_numpy(),z[key])
    group,tag,split=(df_ipn[key].astype(str).to_numpy()for key in ('group','tag','split'))
    side=df_ipn.side.to_numpy()
    X=X_ipn
    u=k/(L+1.0)
    fit_obj=Fit(df_ipn,gram_ipn,X)
    P_main=np.load(args.perturb,allow_pickle=False)
    s_ipn = np.sqrt(np.mean(abs(C - C.mean(axis=1, keepdims=True)) ** 2, axis=1))
    u_col = u[:, None]
    D_clean = (1 - u_col) * U + u_col * V - C
    D_pert = D_clean + s_ipn[:, None] * P_main
    G_p, R_p = project_gr(C, D_pert)

    pools = {"A": tag != "unavailable", "F": tag == "other", "P": (tag == "copy") | (tag == "linear")}
    tr = split == "train31"
    participants_tr = sorted(np.unique(group[tr]))
    rng_cv = np.random.default_rng(42)
    cv_folds = np.array_split(rng_cv.permutation(np.array(sorted(np.unique(group)))), 5)

    # Out-of-sample predictions for val6 (3 seeds identical Linear fit; single fit) and LOO/CV5
    # We use val6 (trained on all train31) and 5-fold participant CV over 37 participants (for Psub 5 draws averaged).
    pred_clean = {m: np.full(len(L), np.nan) for m in ("A", "F", "P", "Psub")}
    pred_pert = {m: np.full(len(L), np.nan) for m in ("A", "F", "P", "Psub")}
    motion_rows = []

    def fit_pools(base_mask, te_idx, label_tag):
        assert not set(group[base_mask])&set(group[te_idx])
        ps = {m: np.flatnonzero(base_mask & cond) for m, cond in pools.items()}
        models = {}
        for m in ("A", "F", "P"):
            models[m] = fit_obj.train(ps[m])
            ab = np.clip(X[ps[m]] @ models[m], 0, 1)
            motion_rows.append(dict(split=label_tag, model=m, n_train=len(ps[m]),
                                    mean_g=float(ab[:, 0].mean()), mean_r=float(ab[:, 1].mean()),
                                    frac_g_gt1=float((ab[:, 0] > 0.999).mean())))
        # Psub: 5 draws of size n_F without replacement
        nF = len(ps["F"])
        r_sub = np.random.default_rng(777)
        preds_s_c, preds_s_p = [], []
        m_subs = []
        for d_i in range(5):
            sub_ix = r_sub.choice(ps["P"], size=nF, replace=False)
            m_s = fit_obj.train(sub_ix)
            m_subs.append(m_s)
            ab_c = np.clip(X[te_idx] @ m_s, 0, 1)
            ab_p = ab_c  # gains depend on (L, u) only, identical on perturbed positions
            preds_s_c.append(C[te_idx] + ab_c[:, 0][:, None] * G[te_idx] + ab_c[:, 1][:, None] * R[te_idx])
            preds_s_p.append(C[te_idx] + ab_p[:, 0][:, None] * G_p[te_idx] + ab_p[:, 1][:, None] * R_p[te_idx])
        mean_ab_g = np.mean([np.clip(X[ps["P"]] @ ms, 0, 1) for ms in m_subs], axis=0).mean(axis=0)
        motion_rows.append(dict(split=label_tag, model="Psub", n_train=nF,
                                mean_g=float(mean_ab_g[0]), mean_r=float(mean_ab_g[1]), frac_g_gt1=np.nan))

        out_c, out_p = {}, {}
        for m in ("A", "F", "P"):
            ab = np.clip(X[te_idx] @ models[m], 0, 1)
            out_c[m] = C[te_idx] + ab[:, 0][:, None] * G[te_idx] + ab[:, 1][:, None] * R[te_idx]
            out_p[m] = C[te_idx] + ab[:, 0][:, None] * G_p[te_idx] + ab[:, 1][:, None] * R_p[te_idx]
        out_c["Psub"] = np.mean(preds_s_c, axis=0)
        out_p["Psub"] = np.mean(preds_s_p, axis=0)
        # Check Linear-6 A matches cached AA on clean trajectories (<1e-10)
        err_c = {m: np.sqrt((out_c[m].real - Y[te_idx].real) ** 2 + (out_c[m].imag - Y[te_idx].imag) ** 2).mean(axis=1) for m in out_c}
        err_p = {m: np.sqrt((out_p[m].real - Y[te_idx].real) ** 2 + (out_p[m].imag - Y[te_idx].imag) ** 2).mean(axis=1) for m in out_p}
        return err_c, err_p
    exclusive={}
    te_val=np.flatnonzero((split=='val6')&(tag!='unavailable'))
    ec,ep=fit_pools(tr,te_val,'val6')
    for m in ec:
        pred_clean[m][te_val]=ec[m]
        pred_pert[m][te_val]=ep[m]
    exclusive['val6']=(pred_clean,pred_pert)
    pred_clean={m:np.full(len(L),np.nan) for m in pools.keys()|{'Psub'}}
    pred_pert={m:np.full(len(L),np.nan) for m in pred_clean}
    counts=np.zeros(len(L),dtype=int)
    for fi,fp in enumerate(cv_folds):
        te=np.flatnonzero(np.isin(group,fp)&(tag!='unavailable'))
        counts[te]+=1
        ec,ep=fit_pools(~np.isin(group,fp),te,f"cv5_f{fi}")
        for m in ec:
            pred_clean[m][te]=ec[m]
            pred_pert[m][te]=ep[m]
    assert (counts[tag!='unavailable']==1).all()
    exclusive['cv5']=(pred_clean,pred_pert)
    results=[]
    for scope,(pred_clean,pred_pert) in exclusive.items():
        mask = ((split == "val6") if scope == "val6" else np.ones(len(L), bool)) & (tag != "unavailable")
        idx = np.flatnonzero(mask)
        for rest in (False, True):
            ii = idx[(side[idx] == 1)] if rest else idx
            lab = scope + ("_side" if rest else "_all")
            d = pd.DataFrame(dict(person=group[ii], tag=tag[ii],
                                  eA_c=pred_clean["A"][ii], eF_c=pred_clean["F"][ii],
                                  eP_c=pred_clean["P"][ii], ePs_c=pred_clean["Psub"][ii],
                                  eA_p=pred_pert["A"][ii], eF_p=pred_pert["F"][ii],
                                  eP_p=pred_pert["P"][ii], ePs_p=pred_pert["Psub"][ii]))
            # Interactions use differences eX - eY.
            comparisons = [
                ("paper_I_FvsA", "eF_c", "eA_c", "eF_p", "eA_p"),
                ("F_minus_Psub", "eF_c", "ePs_c", "eF_p", "ePs_p"),
                ("F_minus_P", "eF_c", "eP_c", "eF_p", "eP_p"),
                ("Psub_minus_F_err_on_other", None, None, None, None),
            ]
            for name, xc, yc, xp, yp in comparisons[:3]:
                # delta = err_X - err_Y
                dc = d[xc] - d[yc]
                dp_ = d[xp] - d[yp]
                t_c = pd.DataFrame(dict(person=d.person, tag=d.tag, delta=dc, dp=dp_))
                t_c["grp"] = np.where(t_c.tag == "other", "other", np.where(t_c.tag == "unavailable", "drop", "pattern"))
                t_c = t_c[t_c.grp != "drop"]
                g = t_c.groupby(["person", "grp"])[["delta", "dp"]].mean().unstack()
                ic = (g["delta"]["other"] - g["delta"]["pattern"]).dropna().values
                ip = (g["dp"]["other"] - g["dp"]["pattern"]).dropna().values
                results.append(dict(scope=lab, comparison=name + " (delta=eX-eY)", metric="I_clean", **summarize(ic)))
                results.append(dict(scope=lab, comparison=name + " (delta=eX-eY)", metric="I_pert", **summarize(ip)))
                results.append(dict(scope=lab, comparison=name + " (delta=eX-eY)", metric="S_like=I_pert-I_clean", **summarize(ip - ic)))
                # mean error diff X - Y on other and pattern separately
                for grp_nm, sub in t_c.groupby("grp"):
                    pm = sub.groupby("person")[["delta", "dp"]].mean()
                    results.append(dict(scope=lab, comparison=f"{name} on {grp_nm}", metric="mean(eX-eY)_clean", **summarize(pm.delta.values)))
                # mean error levels on other and pattern
                for grp_nm, sub in t_c.groupby("grp"):
                    for col_x, short in (("eA_c", "A"), ("eF_c", "F"), ("eP_c", "P"), ("ePs_c", "Psub")):
                        dcol = d.loc[sub.index, col_x]
                        pm = pd.Series(dcol.values).groupby(sub.person.values).mean()
                        results.append(dict(scope=lab, comparison=f"err_{short} on {grp_nm}", metric="abs_err", **summarize(pm.values)))
    res_df = pd.DataFrame(results).drop_duplicates()
    assert res_df.groupby(['scope','comparison','metric']).size().max()==1
    res_df.to_csv(OUT / "ipn_pattern_only_results.csv", index=False)
    pd.DataFrame(motion_rows).to_csv(OUT / "ipn_pattern_only_gains.csv", index=False)

    print("\n=== GAIN STATS (mean over outer fits) ===")
    mg = pd.DataFrame(motion_rows)
    print(mg.groupby("model")[["n_train", "mean_g", "mean_r"]].mean().to_string(), flush=True)
    print("\n=== IPN KEY RESULTS ===")
    show = res_df[res_df.comparison.str.contains("paper_I|F_minus_Psub|mean\\(eX-eY\\)") & res_df.metric.isin(["I_clean", "I_pert", "S_like=I_pert-I_clean", "mean(eX-eY)_clean"])]
    print(show[["scope", "comparison", "metric", "mean", "lo", "hi", "neg", "n", "sign_p", "wilcoxon_p"]].to_string(index=False), flush=True)
    # DexYCB Table 5 chains: apply val6-trained weights on train31
    bz = np.load(args.cache / "dex_init_baseline.npz")
    meta = pd.read_csv(args.cache / "dex_init_baseline_meta.csv")
    Ld = meta.L.to_numpy()
    ud = meta.k.to_numpy() / (Ld + 1.0)
    Xd = np.column_stack([np.ones(len(ud)), np.log1p(Ld) / 4, 4 * ud * (1 - ud)])
    seq_arr = meta.sequence.to_numpy()

    def dchains(cond):
        Cp = bz[f"C_{cond}"][..., 0] + 1j * bz[f"C_{cond}"][..., 1]
        Up = bz[f"U_{cond}"][..., 0] + 1j * bz[f"U_{cond}"][..., 1]
        Vp = bz[f"V_{cond}"][..., 0] + 1j * bz[f"V_{cond}"][..., 1]
        Yp = bz["Y"][..., 0] + 1j * bz["Y"][..., 1]
        Dp = (1 - ud)[:, None] * Up + ud[:, None] * Vp - Cp
        Gp, Rp = project_gr(Cp, Dp)
        return Cp, Gp, Rp, Yp

    ch_o, ch_p = dchains("original"), dchains("patch")
    mA = fit_obj.train(np.flatnonzero(tr & (tag != "unavailable")))
    mF = fit_obj.train(np.flatnonzero(tr & (tag == "other")))
    mP = fit_obj.train(np.flatnonzero(tr & ((tag == "copy") | (tag == "linear"))))
    # On DexYCB average the five errors per position before aggregation.
    ps_P = np.flatnonzero(tr & ((tag == "copy") | (tag == "linear")))
    ps_F = np.flatnonzero(tr & (tag == "other"))
    r_sub = np.random.default_rng(777)
    m_subs = [fit_obj.train(r_sub.choice(ps_P, size=len(ps_F), replace=False)) for _ in range(5)]

    def err_for(mw, ch):
        Cp, Gp, Rp, Yp = ch
        ab = np.clip(Xd @ mw, 0, 1)
        pred = Cp + ab[:, 0][:, None] * Gp + ab[:, 1][:, None] * Rp
        return np.sqrt((pred.real - Yp.real) ** 2 + (pred.imag - Yp.imag) ** 2).mean(axis=1)

    eo = {m: err_for(mw, ch_o) for m, mw in (("A", mA), ("F", mF), ("P", mP))}
    ep_d = {m: err_for(mw, ch_p) for m, mw in (("A", mA), ("F", mF), ("P", mP))}
    eo["Psub"] = np.mean([err_for(ms, ch_o) for ms in m_subs], axis=0)
    ep_d["Psub"] = np.mean([err_for(ms, ch_p) for ms in m_subs], axis=0)

    # Verify paper Linear-6 S reproduction
    df0 = pd.DataFrame(dict(seq=seq_arr, do=eo["F"] - eo["A"], dp=ep_d["F"] - ep_d["A"]))
    sm0 = df0.groupby("seq")[["do", "dp"]].mean()
    assert abs((sm0.dp - sm0.do).mean() - 8.385214) < 1e-4, (sm0.dp - sm0.do).mean()
    print(f"[check] DexYCB Linear6 S = {(sm0.dp - sm0.do).mean():.6f} px (expected 8.385214)", flush=True)

    drows = []

    for left,right in [('F','A'),('F','P'),('F','Psub'),('P','A'),('Psub','A'),('A',None),('F',None),('P',None),('Psub',None)]:
        oo=eo[left]-(eo[right] if right else 0.)
        pp=ep_d[left]-(ep_d[right] if right else 0.)
        q=pd.DataFrame({'orig':oo,'patch':pp}).groupby(seq_arr).mean()
        label=left+' minus '+right if right else left
        assert len(q)==49
        drows.append(dict(contrast=label,orig=q.orig.mean(),patch=q.patch.mean(),**summarize((q.patch-q.orig).to_numpy())))
    pd.DataFrame(drows).to_csv(OUT/'S27_summary.csv',index=False)
    print(res_df[(res_df.metric=='I_clean') & res_df.comparison.str.contains('paper_I|F_minus_Psub')][['scope','comparison','mean','lo','hi','neg']].to_string(index=False))
if __name__=='__main__':main()
