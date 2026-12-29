"""Additional evaluation on the 52 VERA-Hand videos. No training.

For each single-hand VERA frame, allocate one length and one interior offset
by a fixed random stream in sorted filename order before any test score is
computed. The natural and masked conditions have disjoint target frames.
References are only used to score and to define analysis strata.
"""
from pathlib import Path
import argparse, csv, gzip, hashlib, io, json, os, re, subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from replay_flow import BASE, DATA, PALM, advect, project

SEED = 20261225
LENGTHS = np.array([2, 3, 5, 8, 10, 15, 20, 25])
DIRECTORIES = {"G":"GT/landmarks_gt", "P":"MPHands/landmarks_mp_hands",
               "H":"MPHolistic/landmarks_mp_holistic"}


def load_track(root, name, what, n):
    file = root/("IPN_HandS_landmarks_"+DIRECTORIES[what])/(name+".json")
    obj = json.loads(file.read_bytes())
    assert len(obj) == n, (name, what, n, len(obj))
    points = np.full((n, 21, 2), np.nan)
    count = np.zeros(n, int)
    side = np.zeros(n, int)
    for j in range(n):
        hands = obj[f"{name}_{j+1:06d}.jpg"].get("hand_landmarks") or []
        count[j] = len(hands)
        if len(hands) == 1:
            side[j] = {"Right":1, "Left":-1}.get(hands[0].get("handedness"), 0)
            joints = hands[0].get("landmarks", {})
            if all(str(k) in joints for k in range(21)):
                points[j] = np.array([joints[str(k)][:2] for k in range(21)])*[640,480]
    return points, count, side


def spans(flags):
    diff = np.diff(np.r_[0, np.asarray(flags, int), 0])
    return zip(np.where(diff == 1)[0], np.where(diff == -1)[0])


def anchors(P, H):
    valid = {}
    for i in range(len(P[1])):
        if max(P[1][i], H[1][i]) > 1:
            continue
        available = [d for d in (P, H) if d[1][i] == 1]
        if not available or len({d[2][i] for d in available}) != 1:
            continue
        pos, _, sides = available[0]
        p = pos[i][PALM]
        if (sides[i] and np.isfinite(pos[i]).all() and
            np.mean(np.sum((p-p.mean(axis=0))**2, axis=1)) >= 1):
            valid[i] = (pos[i], sides[i])
    return valid


def eligible(anchors, a, b):
    return a in anchors and b in anchors and anchors[a][1] == anchors[b][1]


def tags(track, t):
    p, n, s = track
    if n[t] != 1 or not s[t] or not np.isfinite(p[t]).all():
        return "absent"
    if t == 0 or t+1 == len(s) or not (s[t-1] == s[t] == s[t+1]):
        return "unavailable"
    if not np.isfinite(p[t-1:t+2]).all():
        return "unavailable"
    if min(np.linalg.norm(p[t]-p[j], axis=1).max() for j in (t-1,t+1)) <= 1.e-4:
        return "copy"
    if np.linalg.norm(2*p[t]-p[t-1]-p[t+1], axis=1).max() <= 1.e-4:
        return "linear"
    return "other"


def read_vera(file):
    data = json.loads(file.read_bytes())
    rng = np.random.default_rng(SEED)
    videos = defaultdict(list)
    for key in sorted(data):
        v, frame = key[:-4].rsplit("_", 1)
        assert re.fullmatch(r"[\w#-]+", v) and key.endswith(".jpg")
        hands = data[key]
        if len(hands) != 1:
            continue
        y = np.asarray([p if p is not None else [np.nan,np.nan]
                        for p in hands[0]["hand_pts"]], float)
        assert y.shape == (21, 2) and np.isfinite(y).all(1).any()
        L = int(rng.choice(LENGTHS))
        k = int(rng.integers(1, L+1))
        videos[v].append((int(frame)-1, y, 1 if hands[0]["is_right"] else -1, L, k))
    assert len(videos) == 52 and sum(len(x) for x in videos.values()) == 10324
    return videos


def plan(args, v, refs, N):
    P, H, G = [load_track(args.root, v, key, N) for key in "PHG"]
    av = anchors(P, H)
    natural = {}
    for i, j in spans((P[1] == 0) & (H[1] == 0)):
        if j-i <= 50 and eligible(av, i-1, j):
            for t in range(i, j):
                natural[t] = (i-1, j)
    rows = []
    for t, y, side, n, k in refs:
        assert 0 <= t < N
        row = dict(person=v.rsplit("_", 1)[0], video=v, frame=t+1, tag=tags(G, t),
                   ipn_count=G[1][t], ipn_side_match=int(G[2][t] == side),
                   available=int(t in av), both_empty=int(P[1][t]==0 and H[1][t]==0),
                   L_offer=n, k_offer=k)
        pair = row["tag"] != "absent" and row["ipn_side_match"]
        keep = np.isfinite(y).all(1)
        row["n_valid"] = int(keep.sum())
        row["label_distance"] = np.linalg.norm(G[0][t][keep]-y[keep], axis=1).mean() if pair else None
        kind = "unused"
        a, b = t-k, t-k+n+1
        if t in natural:
            a, b = natural[t]
            kind = "natural"
        elif t in av and eligible(av, a, b):
            kind = "masked"
        row["kind"] = kind
        if kind != "unused":
            row.update(a=a+1, b=b+1, side_match=int(av[a][1] == side), L=b-a-1, k=t-a)
        rows.append((row, y, G[0][t] if pair else None))
    return av, rows


def decode(ffmpeg, avi, mask, *, keep_rgb=False):
    # Stream from frame zero. No stored test images are exported.
    filters = "fps=30,select='" + "+".join(
        f"between(n,{i},{j-1})" for i,j in spans(mask)) + "'"
    cmd = [str(ffmpeg),"-nostdin","-loglevel","error","-threads","2","-i",str(avi),"-an",
           "-vf",filters,"-fps_mode","passthrough","-filter_threads","1","-pix_fmt","rgb24",
           "-f","rawvideo","pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0) as proc:
        try:
            for t in np.flatnonzero(mask):
                frame = proc.stdout.read(640*480*3)
                if len(frame) != 640*480*3:
                    raise IOError(f"Frame mismatch at {avi.name} {t}")
                rgb = np.frombuffer(frame, np.uint8).reshape(480,640,3)
                yield int(t), rgb if keep_rgb else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if proc.stdout.read(1):
                raise IOError("Unexpected frames")
            if proc.wait() != 0:
                raise IOError("Video decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def measure(frames, av, group, matrices):
    # Reuse one field per ordered frame pair. The queries are independent.
    paths = []
    for direction in (1,-1):
        jobs = defaultdict(list)
        positions = {}
        for i, (w, _, _) in enumerate(group):
            start = w["a" if direction == 1 else "b"]-1
            positions[i] = av[start][0]
            for t in range(start,w["frame"]-1,direction):
                jobs[t].append(i)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        for t in sorted(jobs, reverse=direction<0):
            field = dis.calc(frames[t], frames[t+direction], None)
            indices = jobs[t]
            z = advect(np.stack([positions[i] for i in indices]), field)
            positions.update(zip(indices, z))
        paths.append(positions)
    for i, (w, y, paired) in enumerate(group):
        u = w["k"]/(w["L"]+1)
        C = (1-u)*av[w["a"]-1][0] + u*av[w["b"]-1][0]
        V = (1-u)*paths[0][i]+u*paths[1][i]
        G = project(C[None], (V-C)[None])[0][0]
        R = V-C-G
        X = np.array([1, np.log1p(w["L"])/4, 4*u*(1-u)])
        alpha = [np.clip(X @ m, 0, 1) for m in matrices]
        pred = {"chord":C, "flow":V}
        for p, q in ((0,0),(0,1),(1,0),(1,1)):
            pred["AF"[p]+"AF"[q]] = C+alpha[p][0]*G+alpha[q][1]*R
        keep = np.isfinite(y).all(1)
        for key, z in pred.items():
            w[key] = np.linalg.norm(z[keep]-y[keep], axis=1).mean()
            if paired is not None:
                w[key+"_ipn"] = np.linalg.norm(z[keep]-paired[keep], axis=1).mean()


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--vera", type=Path, required=True)
    arg.add_argument("--ffmpeg", default="ffmpeg")
    arg.add_argument("--jobs", type=int, default=2)
    arg.add_argument("--plan", action="store_true")
    arg.add_argument("--parts", type=Path, default=BASE/"rebuilt"/"vera_parts")
    arg.add_argument("--out", type=Path, default=BASE/"rebuilt")
    args = arg.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    args.parts.mkdir(exist_ok=True, parents=True)
    videos = read_vera(args.vera)
    mats = json.loads((DATA/"model_matrices.json").read_text(encoding="utf8"))
    matrices = [np.array(mats[k]) for k in ("M_all_known_11878", "M_clean_3281")]
    with (args.root/"IPN_HandS_annotations/frame_counts.csv").open(encoding="utf-8-sig") as f:
        counts = {w["video"]:int(w["frames_ipnhands"]) for w in csv.DictReader(f)
                  if w["set"]=="test"}
    assert set(videos) == set(counts)
    people = sorted({v.rsplit("_",1)[0] for v in videos})
    assert len(people) == 13

    def one(task):
        i, (v, refs) = task
        dest = args.parts / (("plan" if args.plan else "eval")+f"{i:02d}.json")
        if dest.exists():
            return json.loads(dest.read_bytes())
        N = counts[v]
        av, rows = plan(args, v, refs, N)
        chosen = [w for w in rows if w[0]["kind"] != "unused"]
        if not args.plan and chosen:
            mask = np.zeros(N, bool)
            for w, _, _ in chosen:
                mask[w["a"]-1:w["b"]] = True
            # Process one temporal block at a time, retaining only the overlap.
            blocks = defaultdict(list)
            for x in chosen:
                blocks[(x[0]["frame"]-1)//120].append(x)
            stops = defaultdict(list)
            for batch in blocks.values():
                stops[max(x[0]["b"]-1 for x in batch)].extend(batch)
            frames = {}
            done = 0
            for t, grey in decode(args.ffmpeg, args.root/"IPN_Hand/videos"/(v+".avi"), mask):
                frames[t] = grey
                if t in stops:
                    batch = stops[t]
                    measure(frames, av, batch, matrices)
                    done += len(batch)
                    frames = {j:img for j,img in frames.items() if j >= t-102}
            assert done == len(chosen)
        output = []
        for row, y, p in rows:
            row.update(video=i+1, person=people.index(row["person"])+1)
            output.append(row)
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(output, default=lambda v:v.item()), encoding="utf-8")
        temp.replace(dest)
        return output

    combined = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for j, items in enumerate(pool.map(one, enumerate(sorted(videos.items()))),1):
            combined.extend(items)
            print(f"{j}/52 videos", flush=True)
    fields = sorted({k for row in combined for k in row})
    name = "vera_plan.csv.gz" if args.plan else "vera_scores.csv.gz"
    with gzip.GzipFile(str(args.out/name), "wb", mtime=0) as f:
        with io.TextIOWrapper(f, encoding="utf8", newline="") as sink:
            writer = csv.DictWriter(sink, fields)
            writer.writeheader()
            writer.writerows(combined)


if __name__ == "__main__":
    main()
