#!/usr/bin/env python3
"""Committed evaluation + aggregation driver for the T-20261127-66 (E7/A3) arms.

Brief M1 (2026-11-28). Makes the E7/A3 per-seed numbers recomputable from committed code.

Two modes:

  run       Evaluate arms on the rebuilt native simulator via my_test/scripts/evaluate_native.py
            with every flag explicit (stage 1, Easy=1, 10k frames, deterministic argmax), audit each
            per-action trace with survival_dodge_audit.analyze (full v2 output), gzip the traces,
            write a sha256 manifest and an e7_dagger_and_a3_baselines_v2 JSON that compares every
            per-seed alive-frame count against the T-66 evidence.

  recompute Re-run the audit from committed gzip traces + per-episode reports and check that the
            numbers in an existing v2 JSON are reproduced exactly (no simulator, no torch needed).

Examples (bounded M1 re-run, ~17.5k decisions):
  python research/rsi/run_e7_a3_eval.py run --library "$TAISEI_SIM_LIBRARY" \
      --resource-path "$TAISEI_SIM_RESOURCES" --out-dir research/rsi/evidence/m1_e7_a3_rerun_20261128 \
      --arm e7_dagger_seed48700:42152:2 --arm e2_risk_teacher:42152:1 --arm heuristic:42152:4
  python research/rsi/run_e7_a3_eval.py recompute research/rsi/evidence/m1_e7_a3_rerun_20261128

Arm spec: NAME:FIRST_SEED:EPISODES (episodes use FIRST_SEED, FIRST_SEED+1, ...). Sealed seeds
43000-43099 are refused.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import survival_dodge_audit  # noqa: E402

EVALUATE = REPO / 'my_test' / 'scripts' / 'evaluate_native.py'
T66_EVIDENCE = HERE / 'evidence' / 'e7_dagger_a3_baselines_20261127.json'
LOCK = REPO / 'my_test' / 'sim_rebuild' / 'UPSTREAM_PUBLIC.lock'
SCHEMA = 'e7_dagger_and_a3_baselines_v2'
SEALED = range(43000, 43100)
CKPT = 'research/rsi/checkpoints/e7_20261127'

# Every T-66 arm. 'no_skills' is passed only for PPO arms: evaluate_native.py refuses
# --no-skills for planner policies, whose actions are movement-only (0..17) by construction.
ARMS = {
    'e2_risk_teacher': {'policy': 'risk_teacher', 'model': None},
    'heuristic': {'policy': 'heuristic', 'model': None},
    'e1repro_control_no_skills': {'policy': 'ppo', 'model': f'{CKPT}/e1repro_control_seed48020.pt'},
    'e1repro_challenger_no_skills': {'policy': 'ppo', 'model': f'{CKPT}/e1repro_challenger_seed48020.pt'},
    'e7_dagger_seed48500': {'policy': 'ppo', 'model': f'{CKPT}/e7_dagger_seed48500.pt'},
    'e7_dagger_seed48600': {'policy': 'ppo', 'model': f'{CKPT}/e7_dagger_seed48600.pt'},
    'e7_dagger_seed48700': {'policy': 'ppo', 'model': f'{CKPT}/e7_dagger_seed48700.pt'},
}
TASK = {'stage': 1, 'difficulty': 1, 'max_frames': 10000}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_arm(spec: str):
    try:
        name, first, n = spec.split(':')
        first, n = int(first), int(n)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f'bad arm spec {spec!r}; want NAME:FIRST_SEED:EPISODES') from e
    if name not in ARMS:
        raise argparse.ArgumentTypeError(f'unknown arm {name!r}; known: {sorted(ARMS)}')
    if n < 1 or any(s in SEALED for s in range(first, first + n)):
        raise argparse.ArgumentTypeError(f'{spec}: episodes must be >=1 and avoid sealed seeds 43000-43099')
    return name, first, n


def evaluate_command(args, name, first, n, report_path, trace_path):
    arm = ARMS[name]
    cmd = [sys.executable, str(EVALUATE), '--library', args.library]
    if args.resource_path:
        cmd += ['--resource-path', args.resource_path]
    cmd += ['--stage', str(TASK['stage']), '--difficulty', str(TASK['difficulty']),
            '--max-frames', str(TASK['max_frames']), '--policy', arm['policy'],
            '--seed', str(first), '--episodes', str(n),
            '--out', str(report_path), '--trace-out', str(trace_path)]
    if arm['policy'] == 'ppo':
        cmd += ['--model', str(REPO / arm['model']), '--no-skills']
    return cmd  # never --sampled: deterministic argmax


def gzip_file(src: Path, dst: Path):
    # mtime=0 and no filename -> byte-reproducible archive for the same content.
    with src.open('rb') as fi, dst.open('wb') as raw, \
            gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)


def read_jsonl_any(path: Path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def arm_summary(reports, audit):
    alive = [r['alive_frames'] for r in reports]
    srt = sorted(alive)
    mid = len(srt) // 2
    median = srt[mid] if len(srt) % 2 else (srt[mid - 1] + srt[mid]) / 2
    return {
        'seeds': [r['seed'] for r in reports],
        'per_seed_alive_frames': alive,
        'per_seed_frames': [r['frames'] for r in reports],
        'per_seed_deaths': [r['deaths'] for r in reports],
        'per_seed_digest': [r['digest'] for r in reports],
        'mean_alive_frames': sum(alive) / len(alive),
        'median_alive_frames': median,
        'mean_deaths': sum(r['deaths'] for r in reports) / len(reports),
        'clears': sum(int(r['cleared']) for r in reports),
        'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reports),
        'bombs_used': sum(r['bombs_used'] for r in reports),
        'mean_boss_damage': sum(r['boss_damage'] for r in reports) / len(reports),
        'audit_v2': audit,  # full survival_dodge_audit.analyze output, unedited
    }


def compare_t66(name, summary):
    t66 = json.loads(T66_EVIDENCE.read_text())
    ref_seeds = t66['evaluation_seeds']
    ref = t66['arms'][name]['per_seed_alive_frames']
    rows, ok = [], True
    for seed, got in zip(summary['seeds'], summary['per_seed_alive_frames']):
        want = ref[ref_seeds.index(seed)] if seed in ref_seeds else None
        match = (want == got) if want is not None else None
        ok = ok and match is not False
        rows.append({'seed': seed, 't66': want, 'rerun': got, 'match': match})
    return {'per_seed': rows, 'all_match': ok}


def provenance(args):
    lock = dict(l.split('=', 1) for l in LOCK.read_text().splitlines() if '=' in l)
    try:
        import torch
        torch_info = {'version': torch.__version__, 'cuda_build': torch.version.cuda,
                      'git_version': getattr(torch.version, 'git_version', None),
                      'num_threads': torch.get_num_threads(), 'device': 'cpu'}
    except ImportError:
        torch_info = None
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True).stdout.strip() or None
    return {
        'repo_head_at_run': head,
        'library_path': args.library, 'library_sha256': sha256(Path(args.library)),
        'resource_path': args.resource_path,
        'upstream_public_lock': {k: lock.get(k) for k in ('REPO_URL', 'COMMIT', 'PATCH', 'PATCH_SHA256', 'SDL_TAG')},
        'patch_sha256_on_disk': sha256(LOCK.parent / lock['PATCH']),
        'torch': torch_info,
        'python': sys.version.split()[0], 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'checkpoints_sha256': {n: sha256(REPO / a['model']) for n, a in ARMS.items() if a['model']},
    }


def cmd_run(args):
    out = Path(args.out_dir)
    if out.exists():
        sys.exit(f'refusing to overwrite existing {out}')
    work = Path(args.work_dir or (out.parent / (out.name + '.work')))
    work.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True)
    total = sum(n for _, _, n in args.arm)
    result = {'schema': SCHEMA, 'brief_task': 'M1', 'compares_to': 'T-20261127-66',
              't66_evidence': str(T66_EVIDENCE.relative_to(REPO)),
              'task': {'stage_id': TASK['stage'], 'difficulty_id': TASK['difficulty'], 'character': 'Reimu A',
                       'frames_per_action': 1, 'max_frames': TASK['max_frames'],
                       'skills': 'forced NONE for PPO (--no-skills); planners are movement-only',
                       'policy': 'deterministic argmax (no --sampled)'},
              'sealed_final_seeds_used': 0, 'provenance': provenance(args), 'arms': {}, 'commands': []}
    for name, first, n in args.arm:
        report = work / f'{name}_{first}_{n}.report.jsonl'
        trace = work / f'{name}_{first}_{n}.trace.jsonl'
        cmd = evaluate_command(args, name, first, n, report, trace)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        dt = time.time() - t0
        result['commands'].append({'arm': name, 'argv': [str(c) for c in cmd],
                                   'returncode': proc.returncode, 'wall_seconds': round(dt, 1)})
        if proc.returncode != 0:
            (out / f'{name}.stderr.txt').write_text(proc.stderr[-20000:])
            result['arms'][name] = {'status': 'failed', 'returncode': proc.returncode}
            break
        reports = read_jsonl_any(report)
        audit = survival_dodge_audit.analyze(survival_dodge_audit.read_jsonl(trace))
        summary = arm_summary(reports, audit)
        summary['decisions'] = sum(1 for _ in trace.open())
        summary['checkpoint'] = ARMS[name]['model']
        summary['t66_comparison'] = compare_t66(name, summary)
        gzip_file(trace, out / f'{name}.trace.jsonl.gz')
        gzip_file(report, out / f'{name}.report.jsonl.gz')
        result['arms'][name] = summary
        print(json.dumps({'arm': name, 'alive': summary['per_seed_alive_frames'],
                          'match': summary['t66_comparison']['all_match'], 'sec': round(dt, 1)}), flush=True)
    result['total_decisions'] = sum(a.get('decisions', 0) for a in result['arms'].values())
    result['planned_decisions_upper_bound'] = total * TASK['max_frames']
    result['all_t66_match'] = all(a.get('t66_comparison', {}).get('all_match') is True
                                  for a in result['arms'].values())
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    write_manifest(out)
    print(json.dumps({'all_t66_match': result['all_t66_match'], 'decisions': result['total_decisions']}))
    return 0 if result['all_t66_match'] else 2


def write_manifest(out: Path):
    lines = [f'{sha256(p)}  {p.name}' for p in sorted(out.iterdir()) if p.name != 'SHA256SUMS']
    (out / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


def cmd_recompute(args):
    out = Path(args.evidence_dir)
    bad = []
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if sha256(out / name) != digest:
            bad.append(name)
    result = json.loads((out / 'result.json').read_text())
    checks = {}
    for name, arm in result['arms'].items():
        reports = read_jsonl_any(out / f'{name}.report.jsonl.gz')
        audit = survival_dodge_audit.analyze(read_jsonl_any(out / f'{name}.trace.jsonl.gz'))
        again = arm_summary(reports, audit)
        keys = [k for k in again if k in arm]
        diffs = [k for k in keys if again[k] != arm[k]]
        checks[name] = {'fields_checked': len(keys), 'mismatched_fields': diffs,
                        't66_all_match': arm['t66_comparison']['all_match']}
    ok = not bad and all(not c['mismatched_fields'] for c in checks.values())
    print(json.dumps({'manifest_mismatches': bad, 'arms': checks, 'recompute_ok': ok}, indent=2))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('run')
    r.add_argument('--library', required=True)
    r.add_argument('--resource-path')
    r.add_argument('--out-dir', required=True)
    r.add_argument('--work-dir', help='uncompressed traces (default: <out-dir>.work, not committed)')
    r.add_argument('--arm', type=parse_arm, action='append', required=True)
    c = sub.add_parser('recompute')
    c.add_argument('evidence_dir')
    a = p.parse_args(argv)
    return cmd_run(a) if a.mode == 'run' else cmd_recompute(a)


if __name__ == '__main__':
    sys.exit(main())
