"""Replay the fixed-anchor DexYCB experiment and the component ablation.

Run only on licensed local data. The inputs in data/ contain detector
estimates, interval identifiers and a side flag. Ground-truth coordinates
and RGB frames stay local. A single directional map is reused exactly for
all queries at the same adjacent image pair within a sequence.
"""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse, csv, gzip, io, json, os
import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
PALM = [0, 5, 9, 13, 17]
REGIMES = ("original", "jpeg", "patch")


def grey(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def jpeg_bgr(im):
    success, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert success
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def recode(im):
    return grey(jpeg_bgr(im))


def patch_bgr(im, gt):
    # Experimental input only. No manipulated frame is exported.
    im = im.copy()
    palm = gt[PALM]
    rad = np.sqrt(np.mean(np.sum((palm - palm.mean(0))**2, axis=1)))
    d = int(np.clip(3 * rad, 45, 115))
    low = d + 2
    cx, cy = [int(np.clip(round(q), low, m - low))
              for q, m in zip(gt.mean(0), (640, 480))]
    dx = int(2.6 * d) + 30
    sx = int(np.clip(cx + dx if cx - dx < low else cx - dx, low, 640-low))
    sy = int(np.clip(cy - 12, low, 480-low))
    src = im[sy-d:sy+d, sx-d:sx+d].copy()
    dst = im[cy-d:cy+d, cx-d:cx+d]
    ramp = np.arange(d * 2)
    edge = np.minimum(ramp, ramp[::-1]).astype(np.float32) + 1
    mask = np.minimum(np.minimum(edge[:, None], edge[None, :]) / 8, 1)[..., None]
    dst[:] = np.clip(mask * src + (1 - mask) * dst.astype(np.float32),
                     0, 255).astype(np.uint8)
    return jpeg_bgr(im)


def intervention(im,gt):
    return grey(patch_bgr(im,gt))


def advect(q, flow):
    h, w = flow.shape[:2]
    x = q[..., 0].clip(0, w - 1.001)
    y = q[..., 1].clip(0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    dx, dy = x-i, y-j

    def at(ii, jj):
        p = flow[jj, ii]
        return p[..., 0] + 1j*p[..., 1]

    z = q[..., 0] + 1j*q[..., 1]
    a = (at(i, j)*(1-dx) + at(i+1, j)*dx) * (1-dy)
    b = (at(i, j+1)*(1-dx) + at(i+1, j+1)*dx) * dy
    new = z + a + b
    return np.stack([new.real, new.imag], axis=-1)


def project(chord, residual):
    z = chord[..., 0] + 1j*chord[..., 1]
    d = residual[..., 0] + 1j*residual[..., 1]
    s = z - z.mean(axis=-1, keepdims=True)
    den = np.mean(abs(s)**2, axis=-1)
    assert den.min() > 1e-10
    coef = np.mean(s.conj()*d, axis=-1) / den
    g = d.mean(axis=-1, keepdims=True) + coef[:, None]*s
    return np.stack([g.real, g.imag], axis=-1), den.min()


def trace(frames, anchors, cond, direction):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # Each window starts at an unaltered endpoint. All subsequent images
    # on that directional chain up to its last interior frame use cond.
    chain = {}
    events = defaultdict(list)
    for i, w in enumerate(anchors):
        lo, hi = ((w["a"], w["b"]) if direction == 1 else (w["b"], w["a"]))
        chain[i, lo] = np.array(w["x"] if direction == 1 else w["y"], float)
        for j in range(lo, hi-direction, direction):
            events[j, 0 if lo == j else cond].append(i)
    for j, src in sorted(events, reverse=direction < 0):
        end = j + direction
        field = dis.calc(frames[j][src], frames[end][cond], None)
        ix = events[j, src]
        res = advect(np.stack([chain[i, j] for i in ix]), field)
        for i, points in zip(ix, res):
            chain[i, end] = points
    return chain


def inner(a, b):
    return (a*b).sum(axis=2).mean(axis=1)


def solve(task):
    raw, identifiers, windows, mat = task
    cv2.setNumThreads(1)
    subj, seq, cam = identifiers
    matches = list(raw.glob("*-subject-" + subj + "/" + seq + "/" + cam))
    if len(matches) != 1:
        raise RuntimeError("Need a unique local DexYCB sequence for " + seq)
    jpgs = sorted(matches[0].glob("color_*.jpg"))
    labels = sorted(matches[0].glob("labels_*.npz"))
    frames, target = {}, {}
    use = {t for w in windows for t in range(w["a"], w["b"]+1)}
    internal = {t for w in windows for t in range(w["a"]+1, w["b"])}
    for t in sorted(use):
        assert jpgs[t].stem.split("_")[-1] == labels[t].stem.split("_")[-1]
        im = cv2.imdecode(np.fromfile(str(jpgs[t]), np.uint8), cv2.IMREAD_COLOR)
        assert im.shape == (480, 640, 3)
        frames[t] = [grey(im)]
        if t in internal:
            with np.load(labels[t], allow_pickle=False) as z:
                gt = z["joint_2d"][0].astype(float)
            assert np.isfinite(gt).all() and (gt != -1).all()
            target[t] = gt
            frames[t].extend([recode(im), intervention(im, gt)])
    rows, signals = [], {}
    for cond, label in enumerate(REGIMES):
        f = trace(frames, windows, cond, 1)
        b = trace(frames, windows, cond, -1)
        for i, w in enumerate(windows):
            ts = list(range(w["a"]+1, w["b"]))
            length = len(ts)
            u = np.arange(1, length+1)/(length+1)
            ft, bt = [np.stack([path[i, t] for t in ts]) for path in (f, b)]
            k = u[:, None, None]
            chord = (1-k)*np.array(w["x"]) + k*np.array(w["y"])
            gt = np.stack([target[t] for t in ts])
            D = (1-k)*ft + k*bt - chord
            G, minvar = project(chord, D)
            R = D - G
            X = np.column_stack((np.ones(length), np.full(length, np.log1p(length)/4),
                                 4*u*(1-u)))
            AB = np.clip([X @ m for m in mat], 0, 1)
            # A = full known training pool, F = filtered training pool.
            # The first letter selects the global column, the next the local.
            pred = {"chord": chord, "flow": chord + D}
            for ai, a0 in enumerate("AF"):
                for bi, b0 in enumerate("AF"):
                    pred[a0 + b0] = (chord + AB[ai, :, 0, None, None]*G
                                     + AB[bi, :, 1, None, None]*R)
            out = {s: np.linalg.norm(p-gt, axis=2).mean(axis=1) for s, p in pred.items()}
            for j, name in enumerate(("g", "r")):
                out[name+"A"] = AB[0, :, j]
                out[name+"F"] = AB[1, :, j]
            for name, v in (("g", G), ("r", R)):
                out[name+"_energy"] = inner(v, v)
                out[name+"_alignment"] = inner(v, gt-chord)
            if cond == 0:
                signals[i] = G, R
            dg, dr = G-signals[i][0], R-signals[i][1]
            out["change_g2"] = inner(dg, dg)
            out["change_r2"] = inner(dr, dr)
            out["change_gr"] = inner(dg, dr)
            for ai, name in enumerate("AF"):
                movement = AB[ai, :, 0, None, None]*dg + AB[ai, :, 1, None, None]*dr
                out["change_"+name+"2"] = inner(movement, movement)
            for j, t in enumerate(ts):
                item = dict(subject=subj, sequence=seq, camera=cam,
                            a=w["a"], b=w["b"], frame=t, L=length,
                            side_match=w["side_match"], condition=label)
                item.update({s: arr[j] for s, arr in out.items()})
                rows.append(item)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dexycb", type=Path, help="Parent of YYYYMMDD-subject-XX folders")
    cli.add_argument("--out", type=Path, default=BASE/"rebuilt"/"factorial.csv.gz")
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--limit", type=int, default=0, help="Debug on first N sequences")
    args = cli.parse_args()
    matrices = json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    mat = [np.array(matrices[key]) for key in ("M_all_known_11878", "M_clean_3281")]
    with gzip.open(DATA/"anchor_windows.json.gz", "rt", encoding="utf8") as stream:
        windows = json.load(stream)
    grouped = defaultdict(list)
    for w in windows:
        grouped[w["subject"], w["sequence"], w["camera"]].append(w)
    jobs = [(args.dexycb, key, group, mat) for key, group in sorted(grouped.items())]
    assert len(jobs) == 49 and len(windows) == 2306
    jobs = jobs[:args.limit or None]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print("DIS medium", cv2.__version__, "NumPy", np.__version__, flush=True)
    count = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        with gzip.GzipFile(str(args.out), "wb", mtime=0, compresslevel=6) as f:
            with io.TextIOWrapper(f, encoding="utf8", newline="") as sink:
                for i, rows in enumerate(pool.map(solve, jobs), 1):
                    if i == 1:
                        writer = csv.DictWriter(sink, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    count += len(rows)
                    print(f"{i}/{len(jobs)} sequences, {count} observations", flush=True)
    if not args.limit:
        assert count == 3 * 14981


if __name__ == "__main__":
    main()
