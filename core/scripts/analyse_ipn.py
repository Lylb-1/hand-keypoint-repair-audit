"""Recompute IPN fits, matched training controls and subject-level contrasts."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
SEED = 20261225
TAGS = ["other", "pattern", "known", "copy", "linear"]


def summarize(v):
    v = np.asarray(v, float)
    n = len(v)
    mid = v.mean()
    r = stats.t.ppf(0.975, n-1)*v.std(ddof=1)/np.sqrt(n)
    nonzero = v[v != 0]
    p = stats.binomtest(int((v < 0).sum()), len(nonzero)).pvalue if len(nonzero) else 1.
    loo = (v.sum()-v)/(n-1)
    return dict(n=n, effect=mid, lo=mid-r, hi=mid+r, negative=(v < 0).sum(),
                sign_p=p, median=np.median(v), delete_low=loo.min(), delete_high=loo.max())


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

    def evaluate(self, ix, cg, cr):
        a, b = np.asarray(cg).reshape(-1, 1), np.asarray(cr).reshape(-1, 1)
        t, eg, er, tg, tr, gr = self.gram[ix].transpose(2, 0, 1)
        err2 = t+a*a*eg+b*b*er-2*a*tg-2*b*tr+2*a*b*gr
        assert err2.min() > -1e-7
        return np.sqrt(np.maximum(0, err2)).mean(1)


def compare_models(df, fit, *, check_dis=True):
    train = (df.split == "train31").to_numpy()
    known = (df.tag != "unavailable").to_numpy()
    other = (df.tag == "other").to_numpy()
    groups = df.group.to_numpy()
    saved = json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    draws = []
    output = []
    for held in [0, *sorted(np.unique(groups[train]))]:
        i = train & (groups != held)
        j = np.flatnonzero((~train) if held == 0 else (groups == held))
        mt = [fit.train(np.flatnonzero(mask)) for mask in (i & known, i & other, i)]
        if held == 0 and check_dis:
            for m, key in zip(mt, ("M_all_known_11878", "M_clean_3281", "M_all_legacy_11974")):
                np.testing.assert_allclose(m, saved[key], atol=2e-11, rtol=0)
        for name, co in zip("AFX", mt):
            draws.append(dict(held=held, fit=name,
                              **{f"{k}{c}":co[k, y] for k in range(3) for y, c in enumerate("gr")}))
        a, f, x = [np.clip(fit.X[j] @ m, 0, 1) for m in mt]
        d = df.iloc[j].copy()
        d["chord"] = fit.evaluate(j, 0, 0)
        d["flow"] = fit.evaluate(j, 1, 1)
        d["XX"] = fit.evaluate(j, x[:, 0], x[:, 1])
        for name, mat in (("A", a), ("F", f)):
            d["g"+name] = mat[:, 0]
            d["r"+name] = mat[:, 1]
            for second, right in (("A", a), ("F", f)):
                d[name+second] = fit.evaluate(j, mat[:, 0], right[:, 1])
        d["delta"] = d.FF-d.AA
        d["global_part"] = 0.5*((d.FA-d.AA)+(d.FF-d.AF))
        d["local_part"] = d.delta-d.global_part
        for s in ("AA", "FF", "chord", "flow"):
            d["success_"+s] = 100*((d[s] <= 10) & (d.side == 1))
        output.append(d)
    return pd.concat(output).sort_index(), pd.DataFrame(draws)


def subjects_and_pairs(full, out):
    results, persons, paired, details = [], [], [], []
    for split in ("val6", "train31"):
        d = full[(full.split == split) & (full.tag != "unavailable")].copy()
        masks = dict(other=d.tag == "other", pattern=d.tag != "other", known=d.L > 0,
                     copy=d.tag == "copy", linear=d.tag == "linear")
        group = {}
        for tag, mask in masks.items():
            f = d[mask]
            agg = f.groupby("group")[["chord","flow","XX","AA","AF","FA","FF","delta",
                                     "global_part","local_part","success_AA","success_FF",
                                     "success_chord","success_flow","gA","gF","rA","rF"]].mean()
            group[tag] = agg.delta
            persons.append(agg.reset_index().assign(split=split, target=tag))
            results.append(dict(split=split, target=tag, n_frames=len(f),
                                **agg.mean().to_dict(), **summarize(agg.delta)))
        interaction = group["other"].sub(group["pattern"]).dropna()
        results.append(dict(split=split, target="interaction", **summarize(interaction)))
        persons.append(interaction.rename("delta").reset_index().assign(
            split=split, target="interaction"))
        # An interval is contiguous by construction. Require the two partner
        # positions to be classifiable. Other frames need not be scorable.
        eligible = full[(full.split == split)].copy()
        eligible["complete"] = eligible.groupby("gap").k.transform("size") == eligible.L
        l = eligible[eligible.tag == "other"].copy()
        r = eligible[eligible.tag.isin(["copy","linear"])].copy()
        r["match"] = r.L+1-r.k
        h = l.merge(r, left_on=["gap","k","group"], right_on=["gap","match","group"],
                    suffixes=("_o","_p"), validate="one_to_one")
        h["interaction"] = h.delta_o-h.delta_p
        for tag in ("all","linear","copy","complete"):
            p = (h if tag == "all" else h[h.complete_o] if tag=="complete"
                 else h[h.tag_p == tag])
            seq = p.groupby(["group","gap"])[["delta_o","delta_p","interaction"]].mean()
            pool = seq.groupby(level=0).mean()
            details.append(pool.reset_index().assign(split=split, type=tag))
            paired.append(dict(split=split, match=tag, n_pairs=len(p), windows=len(seq),
                               other=pool.delta_o.mean(), pattern=pool.delta_p.mean(),
                               **summarize(pool.interaction)))
    pd.concat(persons).to_csv(out/"ipn_people.csv", index=False)
    pd.concat(details).to_csv(out/"ipn_mirrored_people.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"ipn_mirrored.csv", index=False)
    return pd.DataFrame(results)


def random_controls(df, fit, scores, out):
    # Recreate the archived uniform/length draws in their original interleaved order.
    train = df[(df.split == "train31") & (df.tag != "unavailable")].copy()
    train["distance"] = np.minimum(train.k, train.L+1-train.k)
    train["flag"] = train.tag == "other"
    val = df[(df.split == "val6") & (df.tag == "other")]
    target = scores.loc[val.index].groupby("group").FF.mean().mean()
    train["all"] = 1
    keys = {"uniform":["all"], "length":["L"],
            "person_position":["group","L","distance"],
            "gap_position":["gap","distance"]}
    plans = {}
    for k, key in keys.items():
        groups = [(block.index.to_numpy(), int(block.flag.sum()))
                  for _, block in train.groupby(key, sort=True) if block.flag.sum()]
        assert sum(n for _, n in groups) == 3281
        plans[k] = groups
    records = []
    for pair, seed in ((("uniform","length"), SEED),
                       (("person_position","gap_position"), SEED+1)):
        rng = np.random.default_rng(seed)
        for draw in range(40):
            for cond in pair:
                ix = np.concatenate([rng.choice(block, size=n, replace=False)
                                     for block, n in plans[cond]])
                assert len(np.unique(ix)) == 3281
                mat = fit.train(ix)
                ag, ar = np.clip(fit.X[val.index] @ mat, 0, 1).T
                e = fit.evaluate(val.index, ag, ar)
                res = pd.Series(e, index=val.index).groupby(val.group).mean().mean()
                records.append(dict(control=cond, draw=draw, error=res, filtered=target,
                                    gap=res-target, n_replaced=(~train.loc[ix, "flag"]).sum()))
    records = pd.DataFrame(records)
    records.to_csv(out/"ipn_draws.csv", index=False)
    rep = records.groupby("control").agg(mean=("error","mean"), sd=("error","std"),
                    best=("error","min"), worst=("error","max"),
                    n_changed=("n_replaced","mean"), gap=("gap","mean"),
                    F_wins=("gap", lambda x:(x>0).sum()))
    rep.to_csv(out/"ipn_controls.csv")
    return rep


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=BASE/"rebuilt")
    args = cli.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    meta, q, X, freq = unpack()
    fit = Fit(meta, q, X)
    scores, params = compare_models(meta, fit)
    params.to_csv(out/"ipn_coefficients.csv", index=False)
    freq.to_csv(out/"ipn_tolerance.csv", index=False)
    scores.to_csv(out/"ipn_scores.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    summary = subjects_and_pairs(scores, out)
    summary.to_csv(out/"ipn_summary.csv", index=False)
    print(summary[["split","target","n","n_frames","effect","lo","hi",
                   "negative","global_part","local_part"]].round(5).to_string(index=False))
    print(random_controls(meta, fit, scores, out).round(6))


if __name__ == "__main__":
    main()
