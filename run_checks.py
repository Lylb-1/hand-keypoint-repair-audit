"""Offline integrity checks, aggregate replay and figure rendering.
Run from an extracted repository. Always choose a new output directory.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, statistics, subprocess, sys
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
def read_table(stem):
    with (root / 'core' / 'results' / (stem + '.csv')).open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp))


def paired(rows, column, labels, effect, expected_n):
    """Index the two conditions by unit before subtracting them."""
    units = {}
    for row in rows:
        level = row[column]
        if level not in labels:
            continue
        values = units.setdefault(row['group'], {})
        if level in values:
            raise ValueError('Duplicate condition in a paired unit')
        value = effect(row)
        if not math.isfinite(value):
            raise ValueError('Expected a finite error contrast')
        values[level] = value
    if len(units) != expected_n or any(set(x) != set(labels) for x in units.values()):
        raise ValueError('Unexpected number of complete units')
    left, right = labels
    return statistics.fmean(x[left] - x[right] for x in units.values())


def agree(value, table, **keys):
    rows = [r for r in table if all(r[k] == v for k, v in keys.items())]
    if len(rows) != 1 or not math.isclose(value, float(rows[0]['effect']), abs_tol=1e-8):
        raise ValueError('Aggregate mismatch for ' + str(keys))


def primary_estimates():
    """Read only the coded means and the two comparison tables."""
    ipn = read_table('audit_ipn_units')
    ipn_ref = read_table('ipn_summary')
    print('IPN | (F - A) on other targets minus (F - A) on patterned targets')
    for split, n, label in [('val6', 6, 'Held out'), ('train31', 31, 'Leave one out')]:
        rows = [r for r in ipn if r['split'] == split]
        estimate = paired(rows, 'target', ('other', 'pattern'),
                          lambda r: float(r['FF']) - float(r['AA']), n)
        agree(estimate, ipn_ref, split=split, target='interaction')
        print(f'  {label:15s} {estimate:+.3f} px   {n} people')

    motion = read_table('audit_motion_units')
    motion_ref = read_table('paired_contrasts')
    print('DexYCB | (F - A) after the patch minus (F - A) on original images')
    print('                     DIS      CoTracker3')
    for pool, unit, n, label in [('controlled', 'sequence', 49, 'Initial'),
                                 ('6A', 'subject', 6, 'Camera 1'),
                                 ('6B', 'subject', 6, 'Camera 2')]:
        rows = [r for r in motion if r['pool'] == pool and r['unit'] == unit]
        estimates = []
        for tracker in ('dis', 'ct'):
            def difference(r):
                return float(r['FF_' + tracker]) - float(r['AA_' + tracker])
            estimate = paired(rows, 'condition', ('patch', 'original'), difference, n)
            agree(estimate, motion_ref, pool=pool, unit=unit, kind='synth',
                  regime='patch_change', term=tracker + '_filter')
            estimates.append(estimate)
        print(f'  {label:14s} {estimates[0]:+8.3f} px {estimates[1]:+8.3f} px')
    print('The initial sample has 49 sequences from four people.')
    print('The two cameras show the same six additional people.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=root/'rebuilt')
    ap.add_argument('--plot-python',default=sys.executable,help='Python with ReportLab for core plots.')
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--checksums-only',action='store_true',help='Verify the listed file hashes and exit.')
    modes.add_argument('--summary',action='store_true',help='Rebuild the primary estimates with the standard library.')
    ap.add_argument('--no-plots',action='store_true')
    ap.add_argument('--require-identical',action='store_true',help='Compare plot hashes on the recorded system.')
    args=ap.parse_args()
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    verify()
    if args.checksums_only:return
    if args.summary:
        primary_estimates()
        return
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
