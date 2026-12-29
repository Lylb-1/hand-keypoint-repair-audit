"""Offline integrity checks, aggregate replay and figure rendering.
Run from an extracted repository. Always choose a new output directory.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys
root=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def verify():
    rec=(root/'SHA256SUMS').read_text('utf8').splitlines()
    for entry in rec:
        sha,k=entry.split('  ',1)
        p=(root/k).resolve()
        if root not in p.parents or not p.is_file()or digest(p)!=sha:
            raise RuntimeError('File differs from the release: '+k)
    print('Verified',len(rec),'files.')
def call(exe,script,*args):
    env=os.environ.copy()
    for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
        env[name]='1'
    subprocess.run([exe,'-B',str(root/script),*map(str,args)],check=True,env=env,cwd=root)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=root/'rebuilt')
    ap.add_argument('--plot-python',default=sys.executable,help='Python with ReportLab for core plots.')
    ap.add_argument('--checksums-only',action='store_true')
    ap.add_argument('--no-plots',action='store_true')
    ap.add_argument('--require-identical',action='store_true',help='Compare plot hashes on the recorded system.')
    args=ap.parse_args()
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    verify()
    if args.checksums_only:return
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    call(sys.executable,'extensions/verify_s9.py')
    opts=['--out',out/'core','--plot-python',args.plot_python]
    if args.no_plots:opts.append('--no-plots')
    if args.require_identical:opts.append('--require-identical')
    call(sys.executable,'core/scripts/run_all.py',*opts)
    extra=root/'extensions'
    tabs=extra/'s9_tables.py'
    if tabs.is_file():
        call(sys.executable,'extensions/s9_tables.py','--out',out/'tables')
        assert len(list((out/'tables').glob('*.tex')))==13
    if not args.no_plots:
        call(sys.executable,'extensions/plot_extra.py','--out',out/'figures')
        refs=json.loads((extra/'figure_hashes.json').read_text('utf8'))
        layout={k:digest(out/'figures'/k) for k in refs}
        if layout==refs:print('S3-S5 match the recorded PDF hashes.')
        elif args.require_identical:raise RuntimeError('S3-S5 byte difference. Check Matplotlib and fonts.')
        else:print('S3-S5 bytes differ. Compare rendering environments and fonts.')
    print('Completed aggregate checks. No original data or weights were retrieved.')
if __name__=='__main__':main()
