"""Offline numerical replay, integrity checks, and vector figure generation."""
import argparse
from pathlib import Path
import subprocess,os,sys,hashlib,time
import json

BASE=Path(__file__).resolve().parents[1]
SCRIPTS=BASE/"scripts"
NUMERICAL=("analyse_ipn","analyse_flow","analyse_targets","analyse_limits","analyse_compromise","analyse_vera",
    "analyse_tracker","analyse_boundary","analyse_robustness","analyse_paired_tracker",
    "analyse_outcomes","analyse_motion_fit","analyse_disagreement","analyse_enrolment",
    "prepare_review_units","analyse_solver","analyse_verified","analyse_ct3_refits","analyse_views","analyse_influence")
FIGURES=["2","4","5","6","7","8","9","S1"]


def file_hash(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def integrity():
    index=BASE/"SHA256SUMS"
    if not index.is_file():raise FileNotFoundError("Missing SHA256SUMS. Work from an extracted archive.")
    n=0
    for item in index.read_text(encoding="utf8").splitlines():
        expected,name=item.split("  ",1)
        path=(BASE/name).resolve()
        if BASE not in path.parents or not path.is_file() or file_hash(path)!=expected:
            raise ValueError("File failed integrity check: "+name)
        n+=1
    if not n:raise ValueError("Empty checksum index.")
    print("Verified",n,"files",flush=True)


def compare(dest):
    import pandas as pd
    ref=BASE/"results"
    def tables(directory):
        return {p.name for p in directory.iterdir() if p.is_file() and p.name.endswith((".csv",".csv.gz"))}
    wanted=tables(ref)
    actual=tables(dest)
    if wanted!=actual:raise ValueError(f"Results differ. Missing {sorted(wanted-actual)}, extra {sorted(actual-wanted)}")
    total=0
    for key in sorted(wanted):
        a,b=[pd.read_csv(root/key,low_memory=False) for root in (ref,dest)]
        # Retain the row order and labels, allow only small floating point differences.
        pd.testing.assert_frame_equal(a,b,rtol=1.e-10,atol=1.e-8,check_exact=False)
        total+=len(a)
    print(f"Verified {len(wanted)} tables ({total:,} rows).",flush=True)


def call(name,args,logdir,executable=sys.executable):
    script=SCRIPTS/(name+".py")
    start=time.monotonic()
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1",PYTHONUTF8="1",PYTHONHASHSEED="0")
    print(name,flush=True)
    p=subprocess.run([str(executable),"-B","-u",str(script),*map(str,args)],
        cwd=BASE,env=env,capture_output=True,text=True,encoding="utf8",errors="replace")
    (logdir/(name+".log")).write_text(p.stdout+p.stderr,encoding="utf8")
    if p.returncode:
        print(p.stdout[-1600:]+p.stderr[-1600:],file=sys.stderr)
        raise SystemExit(p.returncode)
    if name=="verify_aggregates":print(p.stdout.rstrip(),flush=True)
    if name=="draw_figures" and "Review text" in p.stdout:
        print("Look for possible text overlap in the plot log.",flush=True)
    return round(time.monotonic()-start,2)


def main(opt):
    if not opt.skip_integrity:integrity()
    if opt.checksums_only:return
    dest=opt.out.resolve()
    if dest==BASE or any(p==dest or p in dest.parents for p in (BASE/"data",BASE/"results",SCRIPTS)):
        raise ValueError("Choose a new output directory, separate from the recorded results.")
    if opt.full and not (BASE/"data/ipn_inner_products.npz").exists():
        raise FileNotFoundError("Full replay needs the restricted, position-level inputs listed in the data dictionary.")
    if dest.exists() and opt.full and any(x.name.endswith((".csv",".csv.gz")) for x in dest.iterdir()):
        raise FileExistsError("Full replay needs a fresh output folder. Select a different --out directory.")
    logs=dest/"logs";logs.mkdir(exist_ok=True,parents=True)
    timing={}
    results=BASE/"results"
    if opt.full:
        for name in NUMERICAL:
            timing[name]=call(name,["--out",dest],logs)
        compare(dest)
        results=dest
    if not opt.plot_only:
        timing["verify_aggregates"]=call("verify_aggregates",["--results",results],logs)
    if not opt.no_plots:
        figures=dest/"figures"
        timing["draw_figures"]=call("draw_figures",["--out",figures,"--results",results,
                                 "--figures",*FIGURES],logs,opt.plot_python)
        hashes={}
        for i in FIGURES:
            for suffix in ("pdf","svg"):
                path=(figures if suffix=="pdf" else figures/"SVG")/f"Figure_{i}.{suffix}"
                if not path.is_file() or path.stat().st_size<400:raise FileNotFoundError(path.name)
                hashes[path.name]=file_hash(path)
        (logs/"plot_hashes.json").write_text(json.dumps(hashes,indent=2)+"\n",encoding="utf8")
        ref=BASE/"figure_hashes.json"
        if ref.is_file():
            known=json.loads(ref.read_text(encoding="utf8"))
            if hashes==known:print("All vector outputs match recorded hashes.",flush=True)
            else:
                print("Vector bytes differ. Check plotting environment and fonts. Different fonts or library versions can change file bytes.",flush=True)
                if opt.require_identical:raise ValueError("Vector output differs from recorded files.")
    (logs/"seconds.json").write_text(json.dumps(timing,indent=2)+"\n",encoding="utf8")
    print("Complete. See",str(dest),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=BASE/"rebuilt")
    ap.add_argument("--plot-python",default=sys.executable,help="Optional Python executable with ReportLab.")
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--full",action="store_true",help="Regenerate estimates from licensed position-level inputs.")
    mode.add_argument("--checksums-only",action="store_true")
    mode.add_argument("--plot-only",action="store_true")
    ap.add_argument("--no-plots",action="store_true")
    ap.add_argument("--skip-integrity",action="store_true",help="For a deliberately edited working copy.")
    ap.add_argument("--require-identical",action="store_true",help="Require the original fonts and exact vector file hashes.")
    args=ap.parse_args()
    if not __debug__:ap.error("Use Python without optimization; analysis checks require assertions.")
    if args.plot_only and args.no_plots:ap.error("--plot-only conflicts with --no-plots")
    main(args)
