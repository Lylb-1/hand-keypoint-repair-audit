"""Optional external DIS replay on licensed data.

Starts from locked windows, side eligibility and detector anchors. See README.
For the ParityLab export the first 2 tensors are contiguous little-endian UV
and UV-valid buffers. All projected joint annotations are read only in memory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import io
import json
from pathlib import Path
import pickle
import re
import zipfile

import cv2
import numpy as np
from replay_flow import DATA, BASE, PALM, REGIMES, project, trace, intervention, grey, recode

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def latin1(s, encoding):
    if encoding != "latin1" or not isinstance(s, str):
        raise ValueError("Unexpected byte encoding")
    return s.encode("latin1")


class NumericAnnotation(pickle.Unpickler):
    # Only for locally obtained official HO-3D numeric meta files.
    def find_class(self, module, name):
        return {("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
                ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
                ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
                ("_codecs", "encode"): latin1}[(module, name)]


def hand_2d(path):
    with path.open("rb") as file:
        item = NumericAnnotation(file, encoding="latin1").load()
    p = np.asarray(item["handJoints3D"], float)[ORDER] * np.array([1., -1., -1.])
    projected = (np.asarray(item["camMat"], float) @ p.T).T
    return projected[:, :2] / np.maximum(1.e-6, projected[:, 2:3])


def read_images(args, item, needed, active):
    sub, seq, cam = (item[k] for k in ["subject", "sequence", "camera"])
    assert all(re.fullmatch(r"[0-9A-Za-z_-]+", s) for s in [sub, seq, cam])
    if sub.startswith("HG"):
        folder = args.ho / seq
        for t in sorted(needed):
            bgr = cv2.imdecode(np.fromfile(str(folder/"rgb"/f"{t:04d}.jpg"), np.uint8),
                                cv2.IMREAD_COLOR)
            gt = hand_2d(folder/"meta"/f"{t:04d}.pkl") if t in active else None
            yield t, bgr, gt
    elif int(sub) < 7:
        folder = args.export / seq / cam
        frames = (folder/"camera"/"frames.jsonl").read_text(encoding="utf8").splitlines()
        ids = [int(Path(json.loads(x)["source_locator"]["member"]).stem.split("_")[-1])
               for x in frames]
        fn = folder/"annotation"/"keypoints"/"keypoints.pt"
        with zipfile.ZipFile(fn) as z:
            prefix = next(x for x in z.namelist() if x.endswith("data.pkl"))[:-8]
            assert z.read(prefix+"byteorder") == b"little"
            uv = np.frombuffer(z.read(prefix+"data/0"), "<f4").reshape(len(ids), 2, 21, 2)
            flags = np.frombuffer(z.read(prefix+"data/1"), np.bool_).reshape(len(ids), 2, 21)
            hand = int(flags[:, :, 0].mean(axis=0).argmax())
        vid = cv2.VideoCapture(str(folder/"observation"/"rgb.mkv"))
        try:
            for j, t in enumerate(ids):
                ok, im = vid.read()
                assert ok
                if t in needed:
                    if t in active:
                        assert flags[j, hand].all()
                    yield t, im, uv[j, hand].astype(float) if t in active else None
            assert not vid.read()[0]
        finally:
            vid.release()
    else:
        folder, = args.dex.glob("*-subject-"+sub+"/"+seq+"/"+cam)
        images = {int(x.stem.split("_")[-1]):x for x in folder.glob("color_*.jpg")}
        labels = {int(x.stem.split("_")[-1]):x for x in folder.glob("labels_*.npz")}
        for t in sorted(needed):
            bgr = cv2.imdecode(np.fromfile(str(images[t]), np.uint8), cv2.IMREAD_COLOR)
            gt = None
            if t in active:
                with np.load(labels[t], allow_pickle=False) as z:
                    gt = z["joint_2d"][0].astype(float)
            yield t, bgr, gt


def records(args, item, windows, matrices):
    needed = {t for w in windows for t in range(w["a"], w["b"]+1)}
    active = {t for w in windows for t in w["scored"]}
    stress = {t for w in windows if w["kind"] == "synth" for t in range(w["a"]+1, w["b"])}
    images, target = {}, {}
    for t, im, gt in read_images(args, item, needed, active):
        assert im.shape == (480, 640, 3)
        images[t] = [grey(im)]
        if t in active:
            assert gt.shape == (21, 2) and np.isfinite(gt).all() and (gt != -1).all()
            target[t] = gt
        if t in stress:
            images[t].extend([recode(im), intervention(im, gt)])
    assert needed == images.keys()
    for c, label in enumerate(REGIMES):
        use = [w for w in windows if not c or w["kind"] == "synth"]
        if not use:
            continue
        f, b = trace(images, use, c, 1), trace(images, use, c, -1)
        for i, w in enumerate(use):
            ts = w["scored"]
            L = w["b"]-w["a"]-1
            u = (np.asarray(ts)-w["a"])/(L+1)
            z = u[:, None, None]
            chord = (1-z)*np.array(w["x"]) + z*np.array(w["y"])
            flow = (1-z)*np.stack([f[i, t] for t in ts])+z*np.stack([b[i, t] for t in ts])
            gt = np.stack([target[t] for t in ts])
            palm = gt[:, PALM]
            rad = np.sqrt(np.sum((palm-palm.mean(axis=1, keepdims=True))**2, axis=2).mean(axis=1))
            G, _ = project(chord, flow-chord)
            R = flow-chord-G
            X = np.column_stack((np.ones(len(ts)), np.full(len(ts), np.log1p(L)/4),
                                 4*u*(1-u)))
            wt = [np.clip(X @ m, 0, 1) for m in matrices]
            pred = [chord, flow]
            for k, l in ((0,0), (0,1), (1,0), (1,1), (2,2)):
                pred.append(chord + wt[k][:, 0, None, None]*G + wt[l][:, 1, None, None]*R)
            err = np.linalg.norm(np.array(pred)-gt, axis=-1).mean(axis=-1)
            for j, t in enumerate(ts):
                yield [item["subject"],item["sequence"],item["camera"],w["pools"],
                       w["a"],w["b"],t,w["kind"],label,w["side_match"],rad[j],*err[:, j]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dex", type=Path, help="DexYCB 07-10 original folders")
    cli.add_argument("--export", type=Path, help="parity format DexYCB 01-06 exports")
    cli.add_argument("--ho", type=Path, help="HO-3D train root")
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--mode", choices=["dex","ho","sample"], required=True)
    cli.add_argument("--parts", type=Path, default=BASE/"rebuilt"/"external_parts")
    cli.add_argument("--out", type=Path, default=BASE/"rebuilt")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.parts.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    mat = json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    matrices = [np.array(mat[key]) for key in
                ("M_all_known_11878", "M_clean_3281", "M_all_legacy_11974")]
    with gzip.open(DATA/"external_windows.json.gz", "rt", encoding="utf8") as f:
        items = json.load(f)
    sampled = set()
    tasks = []
    for i, item in enumerate(items):
        sub = item["subject"]
        corpus = "ho" if sub.startswith("HG") else "dex"
        flavour = "ho" if corpus == "ho" else "export" if int(sub) < 7 else "local"
        if args.mode == "sample":
            if flavour in sampled or len(item["windows"]) < 3:
                continue
            sampled.add(flavour)
        elif corpus != args.mode:
            continue
        windows = sorted(item["windows"], key=lambda w:(w["a"], w["b"]))
        if args.mode == "sample":
            windows = windows[:3]
        blocks = {}
        for w in windows:
            w["x"] = item["anchors"][str(w["a"])]
            w["y"] = item["anchors"][str(w["b"])]
            part = w["a"]//95 if flavour == "ho" else 0
            blocks.setdefault(part, []).append(w)
        for k, block in sorted(blocks.items()):
            tasks.append((i,k,item,block))

    def one(task):
        i, k, item, windows = task
        dst = args.parts/(args.mode+f"_{i:04d}_{k:05d}.csv")
        expected = sum(len(w["scored"])*(3 if w["kind"] == "synth" else 1) for w in windows)
        if dst.exists():
            with dst.open() as f:
                if sum(1 for _ in f) == expected:
                    return dst
        tmp = dst.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8", newline="") as output:
            wr = csv.writer(output, lineterminator="\n")
            n = 0
            for row in records(args, item, windows, matrices):
                wr.writerow(row)
                n += 1
        assert n == expected
        tmp.replace(dst)
        return dst

    dest = args.out/("external_"+args.mode+".csv.gz")
    print(args.mode, len(tasks), "batches", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        with gzip.GzipFile(str(dest), "wb", compresslevel=5, mtime=0) as out:
            out.write(b"subject,sequence,camera,pools,a,b,frame,kind,condition,side,radius,chord,flow,AA,AF,FA,FF,XX\n")
            for count, part in enumerate(pool.map(one, tasks), 1):
                out.write(part.read_bytes())
                if count % 10 == 0 or count == len(tasks):
                    print(count, "/", len(tasks), "complete", flush=True)


if __name__ == "__main__":
    main()
