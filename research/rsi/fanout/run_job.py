#!/usr/bin/env python3
"""F0 fan-out runner step (M80): run ONE matrix entry of a validated job spec (argv list, no shell), then write
SHA256SUMS over the outputs. Usage: run_job.py --spec <path> --name <matrix name> --out-dir <dir> --work-dir <dir>
--library <so> --resource-path <dir> --nothreads-shim <so>."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan  # noqa: E402

MAX_COMMIT_FILE = 50 * 1024 * 1024
# F0 attempt 1 (run 48246835466): two runners gave bit-identical simulator / labels / fork logs but PPO updates that
# differed at ~1e-7 (a different CPU type: torch / MKL dispatch by instruction set). Pin CPU math to the portable
# baseline in every job process (inherited by all children): ATen default kernels, MKL conditional numerical
# reproducibility COMPAT, oneDNN <= SSE4.1.
PINNED_MATH_ENV = {'ATEN_CPU_CAPABILITY': 'default', 'MKL_CBWR': 'COMPAT', 'ONEDNN_MAX_CPU_ISA': 'SSE41'}


def cpu_info():
    model, flags = None, ''
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name') and model is None:
                model = line.split(':', 1)[1].strip()
            if line.startswith('flags') and not flags:
                flags = line
    except OSError:
        pass
    return {'model_name': model, 'avx2': ' avx2' in flags, 'avx512f': ' avx512f' in flags}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_manifest(out):
    out = pathlib.Path(out)
    rows = [f'{sha256(p)}  {p.relative_to(out)}' for p in sorted(out.rglob('*'))
            if p.is_file() and p.name != 'SHA256SUMS']
    (out / 'SHA256SUMS').write_text('\n'.join(rows) + '\n')
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    for k in ('spec', 'name', 'out-dir', 'work-dir', 'library', 'resource-path', 'nothreads-shim'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args()
    spec = json.loads(pathlib.Path(a.spec).read_text())
    errs = plan.validate(spec)
    if errs:
        sys.exit('invalid spec: ' + '; '.join(errs))
    entry = {e['name']: e for e in spec['matrix']}[a.name]
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nproc = os.cpu_count() or 2
    cmd = [sys.executable, str(plan.ROOT / spec['entry']), *entry['args'], '--library', a.library,
           '--resource-path', a.resource_path, '--nothreads-shim', a.nothreads_shim, '--out-dir', str(out),
           '--work-dir', a.work_dir, '--nproc', str(nproc), '--label-procs', str(spec.get('label_procs', nproc))]
    env = dict(os.environ, **PINNED_MATH_ENV)
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    meta = {'job_id': spec['job_id'], 'name': a.name, 'args': entry['args'], 'rc': rc,
            'wall_s': round(time.time() - t0, 1), 'nproc': nproc, 'spec_sha256': sha256(a.spec),
            'cpu': cpu_info(), 'pinned_math_env': PINNED_MATH_ENV,
            'run': {k: os.environ.get(k) for k in ('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'GITHUB_SHA', 'ImageOS',
                                                   'ImageVersion', 'RUNNER_ARCH')}}
    (out / 'runner_job.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    big = [str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and p.stat().st_size > MAX_COMMIT_FILE]
    for p in big:
        (out / p).unlink()
    if big:
        (out / 'dropped_large_files.json').write_text(json.dumps(big) + '\n')
    n = write_manifest(out)
    print(json.dumps(dict(meta, files=n, dropped=big)))
    return rc


if __name__ == '__main__':
    sys.exit(main())
