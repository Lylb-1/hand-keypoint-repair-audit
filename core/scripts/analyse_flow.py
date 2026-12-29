"""Paired fixed-anchor analyses, common-weight external replay and sensitivity."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

BASE = Path(__file__).resolve().parents[1]
DATA = BASE/"data"
B = 5000
SEED = 20261225
KEYS = ["subject","sequence","camera","a","b","frame"]
VARIANTS = ["chord","flow","AA","AF","FA","FF","XX"]
DIMS = ["delta","global_part","local_part","interaction","vs_chord","vs_flow","vs_legacy",
        "global_first","global_last","flow_chord","A_chord"]


def contrasts(f):
    f = f.copy()
    f["delta"] = f.FF-f.AA
    f["global_first"] = f.FA-f.AA
    f["global_last"] = f.FF-f.AF
    f["global_part"] = (f.global_first+f.global_last)/2
    f["local_part"] = (f.AF-f.AA+f.FF-f.FA)/2
    f["interaction"] = f.global_last-f.global_first
    f["vs_chord"] = f.FF-f.chord
    f["A_chord"] = f.AA-f.chord
    f["vs_flow"] = f.FF-f.flow
    f["flow_chord"] = f.flow-f.chord
    if "XX" in f:
        f["vs_legacy"] = f.FF-f.XX
    assert np.max(abs(f.delta-f.global_part-f.local_part)) < 1e-9
    return f


def intervals(x):
    x = np.array(x, float)
    n = len(x)
    assert len(x) > 0 and np.isfinite(x).all()
    idx = np.random.default_rng(SEED).integers(0,n,size=(B,n))
    lo,hi = np.quantile(x[idx].mean(1), [.025,.975])
    diff = x.mean()
    if n > 1:
        reduced = (x.sum()-x)/(n-1)
        r = t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
    else:
        r = np.nan
        reduced = np.array([np.nan])
    n_neg, n_pos = int((x<0).sum()), int((x>0).sum())
    sign = binomtest(n_neg, n_neg+n_pos).pvalue if n_neg+n_pos else 1.
    return dict(n=n,effect=diff,lo=lo,hi=hi,tlo=diff-r,thi=diff+r,
                neg=n_neg,pos=n_pos,sign_p=sign,median=np.median(x),
                minimum=x.min(),maximum=x.max(),delete_min=reduced.min(),delete_max=reduced.max())


def estimate(pool, frames, *, unit="subject", kind="synth", weight="positions"):
    fields = [c for c in DIMS if c in frames]
    d = frames
    if weight == "source":
        d = frames.groupby([*KEYS[:3],"frame","condition"],as_index=False)[fields].mean()
    elif weight == "window":
        d = frames.groupby([*KEYS[:5],"condition"],as_index=False)[fields].mean()
    z = d.groupby(["condition",unit])[fields].mean()
    rows = []
    if kind == "synth":
        original = z.loc["original"]
        patch = z.loc["patch"]
        jpeg = z.loc["jpeg"]
        assert original.index.equals(patch.index) and patch.index.equals(jpeg.index)
        cases = dict(original=original, jpeg=jpeg, patch=patch,
                     patch_change=patch-original, jpeg_change=jpeg-original,
                     patch_vs_jpeg=patch-jpeg)
    else:
        cases = {"original":z.loc["original"]}
    for regime, matrix in cases.items():
        for col in fields:
            rows.append(dict(pool=pool,unit=unit,weight=weight,kind=kind,regime=regime,
                             term=col,**intervals(matrix[col])))
    return rows


def method_summary(pool, df, unit, kind):
    rows = []
    for regime, d in df.groupby("condition"):
        for method in [k for k in VARIANTS if k in d]:
            e = d[method]
            side = d["side"] if "side" in d else d["side_match"]
            success = 100*((e<=10)&(side==1))
            win = d.groupby(KEYS[:5])[method].mean()
            base = d.groupby(KEYS[:5]).chord.mean()
            macro = e.groupby(d[unit]).mean()
            rel = ((100*e/d.radius.clip(lower=1e-6)).groupby(d[unit]).mean().mean()
                   if "radius" in d else np.nan)
            rows.append(dict(pool=pool,unit=unit,kind=kind,regime=regime,method=method,
                             n=len(macro),sequences=d.sequence.nunique(), windows=len(win),
                             n_scores=len(d),source_frames=len(d[KEYS[:3]+["frame"]].drop_duplicates()),
                             mean=macro.mean(),success=success.groupby(d[unit]).mean().mean(),
                             pooled_success=success.mean(),normalized=rel,
                             window_p95=win.quantile(.95),bad_window=100*((win-base)>10).mean()))
    return rows


def by_length(pool, f, unit):
    rows = []
    d = f.groupby(["L",unit,"condition"])[["delta","global_part","local_part"]].mean()
    for length in sorted(f.L.unique()):
        df = d.loc[length]
        original, patch = [df.xs(k,level="condition") for k in ("original","patch")]
        delta = patch-original
        extra = {}
        if "gA" in f:
            extra.update(f[f.L==length][["gA","gF","rA","rF"]].mean().to_dict())
        for cond, res in [("original",original),("patch",patch),("shift",delta)]:
            rows.append(dict(pool=pool,unit=unit,L=length,regime=cond,
                             global_part=res.global_part.mean(),local_part=res.local_part.mean(),
                             **extra,**intervals(res.delta)))
    # Contrast extreme durations among the very same contributing units.
    y = f.groupby([unit,"condition","L"]).delta.mean().unstack(["condition","L"])
    y = (y["patch"]-y["original"])[[2,25]].dropna()
    check = dict(pool=pool,unit=unit,short=y[2].mean(),long=y[25].mean(),
                 **intervals(y[2]-y[25]))
    return rows,check


def group_results(pool, f, unit, kind):
    cols = [c for c in VARIANTS+DIMS if c in f]
    data = f.groupby([unit,"condition"])[cols].mean().reset_index().rename(columns={unit:"id"})
    return data.assign(pool=pool,unit=unit,kind=kind)


def analyze_original(out):
    f = contrasts(pd.read_csv(DATA/"factorial.csv.gz"))
    assert not f.duplicated(KEYS+["condition"]).any() and len(f)==44943
    assert f.groupby(KEYS).chord.nunique().eq(1).all()
    assert (f.gF>f.gA).all()
    assert abs(f.change_gr).max() < 1e-8
    for s in "AF":
        rhs = f["g"+s]**2*f.change_g2 + f["r"+s]**2*f.change_r2
        np.testing.assert_allclose(rhs, f["change_"+s+"2"], atol=1.e-8,rtol=1.e-9)
    rows,means,raw = [],[],[]
    for unit in ("sequence","subject"):
        for mode in ("positions","window","source"):
            rows.extend(estimate("controlled",f,unit=unit,weight=mode))
        means.extend(method_summary("controlled",f,unit,"synth"))
        raw.append(group_results("controlled",f,unit,"synth"))
    pd.DataFrame(rows).to_csv(out/"mechanism_contrasts.csv",index=False)
    pd.DataFrame(means).to_csv(out/"mechanism_means.csv",index=False)
    pd.concat(raw).to_csv(out/"mechanism_units.csv",index=False)
    lens,extremes = by_length("controlled",f,"sequence")
    pd.DataFrame(lens).to_csv(out/"mechanism_length.csv",index=False)
    pd.DataFrame([extremes]).to_csv(out/"mechanism_extremes.csv",index=False)
    data = []
    for regime,d in f.groupby("condition"):
        v = 1/d.groupby("sequence").frame.transform("size")
        v = v/v.sum()
        for c in ("g","r"):
            a, b = d[c+"A"],d[c+"F"]
            w = v*(b-a)
            eg = d[c+"_energy"]
            target = d[c+"_alignment"]
            assert (w>=-1e-12).all()
            den = np.sum(w*eg)
            beta = np.sum(w*target)/den
            threshold = np.sum(w*(a+b)*eg*.5)/den
            risk = 2*den*(threshold-beta)
            check = np.sum(v*((b*b-a*a)*eg-2*(b-a)*target))
            assert abs(check-risk)<1e-8
            data.append(dict(regime=regime,component=c,energy=den,beta=beta,midpoint=threshold,
                             risk_diff_px2=risk,
                             rms_A_px=np.sqrt(np.sum(v*d.change_A2)),
                             rms_F_px=np.sqrt(np.sum(v*d.change_F2))))
    pd.DataFrame(data).to_csv(out/"squared_diagnostic.csv",index=False)
    print(pd.DataFrame(rows).query("unit=='sequence' and weight=='positions' and "+
        "regime in ['patch_change','jpeg_change','patch_vs_jpeg'] and "+
        "term in ['delta','global_part','local_part']")[["regime","term","effect","lo","hi","pos"]].round(5))
    print("Common units across lengths", extremes)


def analyze_external(out):
    means, raw, rows, lengths, extremes = [],[],[],[],[]
    for domain in ("dex","ho"):
        data = pd.read_csv(DATA/f"external_{domain}.csv.gz",dtype={"subject":str,"camera":str})
        assert not data.duplicated(KEYS+["kind","condition"]).any()
        assert data.groupby(KEYS+["kind"]).chord.nunique().eq(1).all()
        assert data.side.eq(1).all()
        data["L"] = data.b-data.a-1
        data = contrasts(data)
        if domain == "dex":
            pools = {}
            for camera in ("A","B","rule"):
                mask = data.pools.str.split(",").apply(lambda s: camera in s)
                pools["6"+camera] = mask & data.subject.isin(["01","02","03","04","05","06"])
                if camera != "rule":
                    pools["10"+camera] = mask
        else:
            pools = {"HO":data.pools.eq("HO")}
        for pool,mask in pools.items():
            for kind in ("synth","natural"):
                f = data[mask & data.kind.eq(kind)]
                if not len(f):
                    continue
                print(pool,kind,len(f))
                for unit in (["subject","sequence"] if domain=="dex" else ["subject"]):
                    means.extend(method_summary(pool,f,unit,kind))
                    raw.append(group_results(pool,f,unit,kind))
                    rows.extend(estimate(pool,f,unit=unit,kind=kind))
                if kind == "synth":
                    for weight in ("source","window"):
                        rows.extend(estimate(pool,f,weight=weight))
                    bins, endpoints = by_length(pool,f,"subject")
                    lengths.extend(bins)
                    extremes.append(endpoints)
    pd.DataFrame(rows).to_csv(out/"external_contrasts.csv",index=False)
    pd.DataFrame(means).to_csv(out/"external_means.csv",index=False)
    pd.concat(raw).to_csv(out/"external_units.csv",index=False)
    pd.DataFrame(lengths).to_csv(out/"external_length.csv",index=False)
    pd.DataFrame(extremes).to_csv(out/"external_extremes.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE/"rebuilt")
    p.add_argument("--scope",choices=("mechanism","external","both"),default="both")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.scope in ("mechanism","both"):
        analyze_original(a.out)
    if a.scope in ("external","both"):
        analyze_external(a.out)
