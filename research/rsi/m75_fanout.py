#!/usr/bin/env python3
"""M75 CP3 runner entry (fan-out workflow research/rsi/fanout/; supervisor Cycle 49, F0' extended): one lineage per
job, each CP3 part atomic in one job, CPU vendor recorded; a part may start from a committed checkpoint produced on
another vendor (reproducibility then claimed per job vendor; evaluation claims rest on the committed traces).

Modes (argv from the job spec; run_job.py appends --library --resource-path --nothreads-shim --out-dir --work-dir
--nproc --label-procs):
  m75-train --parent P [--from L] [--upto H]
                                  resume-prep from index L (47 or a committed CP3 checkpoint; digest-checked replay of
                                  the FIFO window from the committed steps logs) + cp3-train L+1..H (default 107) with
                                  m75_scale_ppo.py; on its wall limit the last completed index is committed as a
                                  resumable checkpoint
  m75-eval --parent P [--what dev|v]
                                  cp3-eval: dev eval of the committed index-107 model (primary) or V (report only)
  merge <job result dir>...       worker side only (not allowed in a spec): checked merge into the evidence dir
m75_scale_ppo.py writes into the committed evidence dir of the checkout; every file it adds or changes there is then
copied to <out-dir>/evidence/<path relative to the evidence dir>, which the workflow commits back under
research/rsi/fanout/results/<job>/<name>/. The worker merges it into the evidence dir after checking the manifest.
The --nothreads-shim is not used (M68 CONTROL / M75 run in the default env).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
DRIVER = HERE / 'm75_scale_ppo.py'
EVIDENCE = HERE / 'evidence' / 'm75_scale_ppo_20261209'
PARENTS = (48500, 48600, 48700)
CP3_FIRST, CP3_LAST = 48, 107


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def snapshot(root):
    root = pathlib.Path(root)
    return {str(q.relative_to(root)): sha256(q) for q in sorted(root.rglob('*')) if q.is_file()}


def changed(before, after):
    return sorted(k for k, v in after.items() if before.get(k) != v)


def merge(job_dir, evidence=EVIDENCE):
    """Worker side (not a runner mode): check a committed job result dir (SHA256SUMS, rc 0) and that every evidence
    file it changed is still at its committed base sha256 here (or absent), then copy the files into the evidence
    dir. Returns the list of merged paths; raises SystemExit on any mismatch (nothing copied)."""
    job_dir, evidence = pathlib.Path(job_dir), pathlib.Path(evidence)
    rows = [l.split('  ', 1) for l in (job_dir / 'SHA256SUMS').read_text().splitlines() if l.strip()]
    bad = [nm for dg, nm in rows if sha256(job_dir / nm) != dg]
    if bad:
        raise SystemExit(f'manifest mismatch: {bad[:5]}')
    meta = json.loads((job_dir / 'm75_job.json').read_text())
    if meta['rc'] != 0:
        raise SystemExit(f'job rc {meta["rc"]}')
    base = meta['evidence_files_changed_were_committed']
    for rel, dg in meta['evidence_files_changed'].items():
        src = job_dir / 'evidence' / rel
        if sha256(src) != dg:
            raise SystemExit(f'{rel}: result file differs from the job record')
        here = evidence / rel
        if (sha256(here) if here.exists() else None) != base[rel]:
            raise SystemExit(f'{rel}: evidence changed since the job base (merge conflict)')
    for rel in meta['evidence_files_changed']:
        dst = evidence / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(job_dir / 'evidence' / rel, dst)
    return sorted(meta['evidence_files_changed'])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['merge']:
        merged = []
        for d in argv[1:]:
            merged += merge(d)
        print(json.dumps({'merged_files': len(merged)}))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['m75-train', 'm75-eval'])
    ap.add_argument('--parent', type=int, choices=PARENTS, required=True)
    ap.add_argument('--from', dest='from_index', type=int, default=CP3_FIRST - 1)
    ap.add_argument('--upto', type=int, default=CP3_LAST)
    ap.add_argument('--what', choices=['dev', 'v'], default='dev')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--nproc', type=int, default=2)
    ap.add_argument('--label-procs', type=int, default=None)
    a = ap.parse_args(argv)
    if not (CP3_FIRST - 1 <= a.from_index < a.upto <= CP3_LAST):
        ap.error('need 47 <= --from < --upto <= 107')
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lib = ['--library', a.library, '--resource-path', a.resource_path]
    common = ['--out-dir', str(EVIDENCE), '--work-dir', a.work_dir, '--nproc', str(a.nproc), '--parents', str(a.parent)]
    if a.mode == 'm75-train':
        steps = [['resume-prep', *lib, '--cp', '3', '--from-index', str(a.from_index), *common],
                 ['cp3-train', *lib, '--from-index', str(a.from_index), '--upto', str(a.upto), *common]]
    else:
        steps = [['cp3-eval', *lib, '--what', a.what, *common]]
    before = snapshot(EVIDENCE)
    log, rc = [], 0
    for st in steps:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(DRIVER), *st], stdout=open(out / f'{st[0]}.log', 'w'),
                           stderr=subprocess.STDOUT)
        log.append({'step': st[0], 'rc': r.returncode, 'wall_s': round(time.time() - t0, 1)})
        rc = r.returncode
        if rc:
            break
    after = snapshot(EVIDENCE)
    files = changed(before, after)
    for rel in files:
        dst = out / 'evidence' / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(EVIDENCE / rel, dst)
    meta = {'mode': a.mode, 'parent': a.parent, 'from': a.from_index, 'upto': a.upto, 'what': a.what, 'steps': log,
            'rc': rc,
            'driver_sha256': sha256(DRIVER), 'wrapper_sha256': sha256(pathlib.Path(__file__)),
            'evidence_files_changed': {rel: after[rel] for rel in files},
            'evidence_files_changed_were_committed': {rel: before.get(rel) for rel in files}}
    (out / 'm75_job.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: meta[k] for k in ('mode', 'parent', 'from', 'upto', 'steps', 'rc')}))
    return rc


if __name__ == '__main__':
    sys.exit(main())
