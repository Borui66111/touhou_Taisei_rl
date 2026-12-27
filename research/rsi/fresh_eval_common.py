#!/usr/bin/env python3
"""Shared helpers for M141 / M142 (lane B, eval only): seed scan of a fresh block, sharded episode runner, collection of
committed runner outputs, Wilson interval, paired counts. No episode, replay, rule or fork code: the callers pass the
pinned drivers' modules in. Nothing here reads a result before it is complete."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import shutil
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / 'fanout' / 'results'
HEX = re.compile(r'(?<![0-9a-zA-Z])(?=[0-9a-f]*[a-f])[0-9a-f]{40,64}(?![0-9a-zA-Z])')
NUM = re.compile(r'(?<![\d.])\d{6}(?![\d.])')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def wilson(k, n, z=1.959964):
    p, zz = k / n, z * z
    mid, half = (p + zz / (2 * n)) / (1 + zz / n), z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / (1 + zz / n)
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def dotted(d, key):
    for k in key.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def seed_scan(block, lane, used, task, events, not_seed=None):
    """M140's scan rule: no integer under a seed-named key in any committed evidence / fan-out result file (this task's own
    directories skipped) and no 6-digit number in any ledger event (own events skipped; digits inside sha digests blanked
    and listed; next_action mentions listed) falls in `block`. not_seed {(event_id, value): dotted metrics key} excuses a
    ledger number that is checked to be exactly that non-seed metric."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    t = task.lower()
    vals, files = m72.evidence_seed_values(skip_prefix=f'{t}_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix=f'{t}-')
    evs = [e for e in events if not str(e.get('intervention', '')).startswith(task)]
    lo, hi = block

    def found(s):
        return [int(x) for x in NUM.findall(s) if lo <= int(x) <= hi]
    lh = [[e['event_id'], v] for e in evs for v in m64._seed_values(e) if lo <= v <= hi]
    txt, resv, digest, excused = [], [], [], []
    for e in evs:
        js = json.dumps({k: v for k, v in e.items() if k != 'next_action'})
        hit = found(HEX.sub('', js))
        for x in hit:
            key = (not_seed or {}).get((e['event_id'], x))
            if key is not None and dotted(e.get('metrics') or {}, key) == x and hit.count(x) == 1:
                excused.append([e['event_id'], x, f'metrics.{key}'])
            else:
                txt.append([e['event_id'], x])
        if len(found(js)) > len(hit):
            digest.append([e['event_id'], sorted(set(found(js)) - set(hit))])
        resv += [[e['event_id'], x] for x in found(str(e.get('next_action', '')))]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    uo = [list(u) for u in used if u[0] <= hi and lo <= u[1]]
    inb = lane[0] <= lo and hi <= lane[1]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10], 'ledger_seed_key_hits': lh,
            'ledger_text_hits': txt[:10], 'ledger_text_not_seed': excused, 'ledger_digits_inside_sha_digests': digest,
            'reservation_mentions_next_action': resv, 'used_overlaps': uo, 'files_scanned': files + rf,
            'seed_integers_scanned': len(vals) + len(rv), 'in_lane_block': inb,
            'free': not hits and not lh and not txt and not uo and inb}


def shard_of(specs, i, n):
    """Shard i of n (0-based): every n-th spec from i. The shards partition the list."""
    if not 0 <= int(i) < int(n):
        raise ValueError('shard out of range')
    return specs[int(i)::int(n)]


def run_shard(a, m93, specs, cp, shard, arm='bomb'):
    """Run [(group, cand, stage, diff, seed, dev, worst)] under a hard stop; same episode command, budget and pool code
    as the pinned runners. Returns 1 on any error (an unplayed episode stays missing: the task is then INCOMPLETE)."""
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{shard}.json', int(a.hard_stop))
    cut = []

    def job(g, c, st, d, x, dev, worst):
        key = f'{g}_{c}_{x}'
        prefix = out / g / c / arm / str(x)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(m93.episode_cmd(a, c, st, d, x, arm, prefix, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = m93.pool_run([lambda s=s: job(*s) for s in specs], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'shard': shard, 'episodes': len(specs), 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(),
         'hard_stop': int(a.hard_stop)}, default=str) + '\n')
    return 1 if errs else 0


def collect_outputs(res_root, cp, out):
    """Copy every committed runner output dir `<cp>-*` of res_root (manifest checked) into `out`; merge budgets. An
    episode file delivered by two jobs is refused."""
    charged, runners = {}, {}
    out = pathlib.Path(out)
    dirs = sorted(x for x in pathlib.Path(res_root).iterdir() if x.is_dir() and x.name.startswith(f'{cp}-'))
    for d in dirs:
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                raise SystemExit(f'manifest mismatch {d}/{rel}')
        src = d / cp
        for b in src.glob('budget_*.json'):
            for k, v in json.loads(b.read_text())['charged'].items():
                if k in charged:
                    raise SystemExit(f'{k} delivered twice')
                charged[k] = v
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1, sort_keys=True) + '\n')
    return charged, runners


class Checks:
    """Budgeted step-0 child jobs (the pinned drivers' procedure)."""
    def __init__(self, m93, path, limit):
        self.m93, self.bud = m93, m93.Budget(path, limit)

    def run(self, key, cmd, prefix, worst):
        if not self.bud.reserve(key, worst):
            raise RuntimeError(f'checks budget at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = self.m93._run(cmd, f'{prefix}.log')
        used = worst
        if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
            j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
            used = int(j.get('decisions', j.get('steps', worst)))
        self.bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)


def first_difference(a, b):
    """Index of the first differing row of two per-decision lists (None if equal)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
