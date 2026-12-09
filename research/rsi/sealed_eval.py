#!/usr/bin/env python3
"""SEALED-1 (brief 2026-12-01-d rank 1; governance G2): sealed-seed generalisation check of milestone 1.

User approval (governance G2, 2026-12-01 12:15 SGT): "Sealed-seed milestone checks (governance G2), approved by the
user 2026-12-01 12:15 SGT: one pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only,
<= 1 per 72 h."

Milestone agent (chosen by the supervisor in brief 2026-12-01-d BEFORE any sealed result; no other agent may be
sealed-evaluated here): E24 research/rsi/evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_48500/model.pt,
sha256 c41c68ca39893a82dab228d80347724903c6e5f99944330f1b529cdef2832fe8.
Reference: teacher v3-m3 (M37 path, wall mask off as committed, 20k cap) on the same seeds.

Task (primary only): Stage 1, Easy (difficulty 1 passed explicitly), Reimu A, skills NONE, deterministic, 20k cap,
wall mask ON, exactly the evaluation path that produced M54's committed Stage 1 dev eval (m54 `episode` child:
TSKILL3 install, torch_ppo.evaluate(sampled=False, force_skill_none=True, movement_mask=True, trace_scores=True,
trace_unmasked_argmax=True), read-only observer, EnvConfig with REWARD_PRESETS['v2.1'] as reward report only).
Seeds: block 1 = 43000-43015, each played once. Never any other sealed seed.

REPORT-ONLY: nothing downstream may use these numbers for training, tuning, early stopping, checkpoint selection
or method choice. There is no verdict; the generalisation gap = dev - sealed is reported.

Guards (tested in test_sealed_eval.py):
  * a sealed episode refuses any seed outside BLOCK_1; a check episode accepts only the dev seed 42152;
  * `run` refuses if any research/rsi/evidence/sealed_1_*/result.json exists, and a child refuses to overwrite an
    existing per-seed report (each sealed seed is played once);
  * the agent's model sha256 must equal AGENT_SHA256 (and the committed M54 SHA256SUMS line);
  * the budget: an episode is launched only if actual + reserved + 20,000 <= 500,000 sealed decisions; the
    16 agent episodes run first, then the teacher; any teacher seed not run is reported.
  * the sealed seed list lives only in this module (no training code imports it).

Modes: checks (dev 42152 pipeline check; no sealed episode), run (sealed block 1), episode (child),
finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
EVID = HERE / 'evidence'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'SEALED-1'
PREREGISTRATION = 'T-20261128-184'   # experiment_plan event (human_review G2 approval record: T-20261128-183)
BLOCK_1 = tuple(range(43000, 43016))
SEALED_ALL = range(43000, 43100)
CHECK_SEED = 42152
DEV_SEEDS = tuple(range(42152, 42168))
CAP = 20_000
EP_SLACK = 15
SEALED_BUDGET = 500_000
CHECK_BUDGET = 30_000
JOB_TIMEOUT_S = 2 * 3600
M54_DIR = EVID / 'm54_stage3_curriculum_20261201'
AGENT_REL = 'e24_s3cur_of_48500/model.pt'
AGENT_MODEL = M54_DIR / AGENT_REL
AGENT_SHA256 = 'c41c68ca39893a82dab228d80347724903c6e5f99944330f1b529cdef2832fe8'
AGENT_DEV_DIR = M54_DIR / 'e24_s3cur_of_48500' / 'eval_s1'          # s1_<seed>.*
M37_DIR = EVID / 'm37_teacher_policy_20261130'
TEACHER_DEV_DIR = M37_DIR / 'eval' / 's1_m3'                           # <seed>.*
TEACHER_MARGIN = 3.0
WHO = ('agent', 'teacher')
APPROVAL_QUOTE = ('Sealed-seed milestone checks (governance G2), approved by the user 2026-12-01 12:15 SGT: one '
                  'pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only, <= 1 per 72 h.')


# ------------------------------------------------------------------ guards (pure, tested)
def check_episode_seed(seed, sealed):
    """sealed=True: only block 1; sealed=False (pipeline check): only the dev seed 42152."""
    seed = int(seed)
    if sealed:
        if seed not in BLOCK_1:
            raise SystemExit(f'seed {seed} is not in sealed block 1 (43000-43015)')
    else:
        if seed != CHECK_SEED or seed in SEALED_ALL:
            raise SystemExit(f'check episodes use only dev seed {CHECK_SEED}')
    return seed


def existing_results(evid=EVID):
    return sorted(str(p) for p in pathlib.Path(evid).glob('sealed_1_*/result.json'))


def refuse_if_done(evid=EVID):
    done = existing_results(evid)
    if done:
        raise SystemExit(f'SEALED-1 already has a result ({done[0]}); each sealed seed is played once')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def committed_sha(sums, rel):
    for line in pathlib.Path(sums).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip('*') == rel:
            return parts[0]
    return None


def check_model(path):
    got = sha256(path)
    if got != AGENT_SHA256:
        raise SystemExit(f'model sha256 {got} != milestone agent {AGENT_SHA256}')
    if committed_sha(M54_DIR / 'SHA256SUMS', AGENT_REL) != AGENT_SHA256:
        raise SystemExit('M54 SHA256SUMS does not list the milestone agent sha256')
    return got


def can_launch(actual, reserved, budget=SEALED_BUDGET, cap=CAP):
    return actual + reserved + cap <= budget


# ------------------------------------------------------------------ pure analysis (tested)
def wilson(k, n, z=1.959963984540054):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def first_hit_index(rows):
    """M54 definition: action index of the first pre-vulnerable alive -> not alive (or deaths increment)."""
    for r in rows:
        pre, post = r['pre'], r['post']
        if pre['alive'] and pre.get('invulnerable') is False and (post['deaths'] > pre['deaths'] or not post['alive']):
            return r['action_index']
    return None


def clear_as_cap(rep, cap=CAP):
    return cap if rep.get('won') else rep['alive_frames']


def summarize(per):
    """per: list of per-seed dicts (seed, won, cleared, deaths, bombs, alive, frames, first_hit, fatal_outward) or
    {'seed', 'status': 'not_run'}."""
    ok = [r for r in per if 'alive' in r]
    n = len(ok)
    clears = sum(bool(r['cleared']) for r in ok)
    fh = [r['first_hit'] for r in ok if r['first_hit'] is not None]
    fo = [r['fatal_outward'] for r in ok if r.get('fatal_outward') is not None]
    return {'episodes': n, 'not_run': [r['seed'] for r in per if 'alive' not in r],
            'clears': clears, 'deaths': sum(r['deaths'] for r in ok), 'bombs': sum(r['bombs'] for r in ok),
            'clear_as_cap_mean': (math.fsum(CAP if r['won'] else r['alive'] for r in ok) / n) if n else None,
            'mean_alive_report_only': (math.fsum(r['alive'] for r in ok) / n) if n else None,
            'fatal_outward': sum(fo) if len(fo) == n and n else None,
            'fatal_outward_unavailable': sorted({r['fatal_outward_unavailable'] for r in ok if r.get('fatal_outward_unavailable')}),
            'distinct_first_hit_decisions': len(set(fh)), 'episodes_without_hit': n - len(fh),
            'clear_rate_wilson95': wilson(clears, n), 'decisions': sum(r['frames'] for r in ok)}


def gap(dev, sealed):
    g = {}
    for k in ('clears', 'deaths', 'clear_as_cap_mean', 'mean_alive_report_only'):
        if dev.get(k) is None or sealed.get(k) is None:
            g[k] = None
        else:
            g[k] = round(dev[k] - sealed[k], 4)
    return g


# ------------------------------------------------------------------ io helpers
def write_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_manifest(root, name='SHA256SUMS', sub=None):
    root = pathlib.Path(root)
    base = root / sub if sub else root
    lines = []
    for p in sorted(base.rglob('*')):
        if p.is_file() and not p.name.startswith('SHA256SUMS'):
            lines.append(f'{sha256(p)}  {p.relative_to(root)}')
    (root / name).write_text('\n'.join(lines) + '\n')


# ------------------------------------------------------------------ native child: one episode
def cmd_episode(a):
    seed = check_episode_seed(a.seed, a.sealed)
    prefix = pathlib.Path(a.out_prefix)
    if pathlib.Path(str(prefix) + '.report.jsonl.gz').exists():
        sys.exit('per-seed report already exists; each seed is played once')
    if a.who == 'agent':
        return _agent_episode(a, seed, prefix)
    return _teacher_episode(a, seed, prefix)


def _agent_episode(a, seed, prefix):
    """Exactly m54_stage3_curriculum.cmd_episode for stage 1 (cap 20k), with the sealed-block guard instead of the
    dev-seed guard."""
    import torch
    import m54_stage3_curriculum as m54
    m54._install()
    import e12_ppo_warmstart as e12
    import m7_stage3_lasers as m7
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    torch.set_num_threads(1)
    check_model(a.model)
    obs_rows, lasers = [], []

    class Spy(torch_ppo.TaiseiEnv):  # read-only observer: boss state, laser log, replay save (as M54)
        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active)])
            return super()._observe(snapshot)

        def step(self, action):
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            b = self.prev[0].boss
            obs_rows.append({'move': move, 'boss': [int(b.active), int(b.phase_index), int(b.attack_id)]})
            return super().step(action)

        def __exit__(self, *exc):
            self.native.save_replay(str(prefix) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = Spy  # evaluate() looks the class up in its module globals
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                    practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])
    trace = []
    reports = torch_ppo.evaluate(cfg, a.model, episodes=1, seed=seed, sampled=False, trace_callback=trace.append,
                                 force_skill_none=True, movement_mask=True, trace_scores=True,
                                 trace_unmasked_argmax=True)
    fatal = m7.classify_fatal(trace)
    write_gz(str(prefix) + '.trace.jsonl.gz', [e12.compact_row(r) for r in trace])
    write_gz(str(prefix) + '.report.jsonl.gz', reports)
    write_gz(str(prefix) + '.obs.jsonl.gz', obs_rows)
    write_gz(str(prefix) + '.lasers.jsonl.gz', lasers)
    pathlib.Path(str(prefix) + '.fatal.json').write_text(json.dumps(fatal, sort_keys=True) + '\n')
    if len(trace) != len(obs_rows) or any(int(o['move']) != int(r['movement_action']) for o, r in zip(obs_rows, trace)):
        sys.exit('trace / observer mismatch')
    tsr = pathlib.Path(str(prefix) + '.tsr')
    if tsr.exists() and not reports[0].get('won'):
        tsr.unlink()
    sys.stdout.flush()
    os._exit(0)


def _teacher_episode(a, seed, prefix):
    """Exactly m37_teacher_policy.cmd_episode for variant m3, part s1 (20k cap, wall mask off as committed)."""
    import m7_stage3_lasers as m7
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    lasers, holder = [], {}

    class SpyEnv(torch_ppo.TaiseiEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active),
                           sum(int(l.point_count) for l in active)])
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(prefix) + '.tsr')
            return super().__exit__(*exc)

    def planner(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), TEACHER_MARGIN)
        return m36.label_of([float(x) for x in sc])

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                    practice=False, max_frames=CAP)
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=seed, planner=planner,
                                 trace_callback=trace.append, trace_scores=True)
    m7.write_gz(str(prefix) + '.trace.jsonl.gz', trace)
    m7.write_gz(str(prefix) + '.report.jsonl.gz', reports)
    m7.write_gz(str(prefix) + '.lasercount.jsonl.gz', lasers)
    tsr = pathlib.Path(str(prefix) + '.tsr')
    if a.sealed and tsr.exists() and not reports[0].get('won'):
        tsr.unlink()
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}


def _run(cmd, err_path, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    with open(err_path, 'w') as ef:
        try:
            rc = subprocess.run(cmd, stdout=ef, stderr=subprocess.STDOUT, env=_env(), timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return rc, round(time.time() - t0, 1)


def _episode_cmd(a, who, seed, prefix, sealed):
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'episode', *_lib(a), '--who', who,
           '--seed', str(seed), '--out-prefix', str(prefix), '--model', str(AGENT_MODEL)]
    return cmd + (['--sealed'] if sealed else [])


def cmd_checks(a):
    """Pipeline check on dev 42152 only (no sealed episode): the agent child reproduces M54's committed
    e24_s3cur_of_48500/eval_s1/s1_42152 trace/report/obs/lasers/fatal row for row; the teacher child reproduces
    M37's committed eval/s1_m3/42152 trace/report/lasercount row for row."""
    out = pathlib.Path(a.out_dir)
    cdir = out / 'checks'
    cdir.mkdir(parents=True, exist_ok=False)
    res = {'task': TASK_ID, 'check_seed': CHECK_SEED, 'library_sha256': sha256(a.library),
           'agent_model_sha256': check_model(AGENT_MODEL), 'decisions': {}}
    jobs = {'agent': cdir / f'agent_{CHECK_SEED}', 'teacher': cdir / f'teacher_{CHECK_SEED}'}
    with ThreadPoolExecutor(2) as ex:
        futs = {w: ex.submit(_run, _episode_cmd(a, w, CHECK_SEED, p, False), str(p) + '.stderr.txt')
                for w, p in jobs.items()}
        rcs = {w: f.result() for w, f in futs.items()}
    for who, p in jobs.items():
        rc, wall = rcs[who]
        rec = {'rc': rc, 'wall_s': wall}
        if rc == 0:
            if who == 'agent':
                ref = AGENT_DEV_DIR / f's1_{CHECK_SEED}'
                pairs = {s: (f'{p}.{s}.jsonl.gz', f'{ref}.{s}.jsonl.gz') for s in ('trace', 'report', 'obs', 'lasers')}
            else:
                ref = TEACHER_DEV_DIR / f'{CHECK_SEED}'
                pairs = {s: (f'{p}.{s}.jsonl.gz', f'{ref}.{s}.jsonl.gz') for s in ('trace', 'report', 'lasercount')}
            for s, (mine, theirs) in pairs.items():
                x, y = read_gz(mine), read_gz(theirs)
                rec[f'{s}_rows'] = len(x)
                rec[f'{s}_ref_rows'] = len(y)
                rec[f'{s}_identical'] = x == y
                rec[f'{s}_first_difference'] = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
            if who == 'agent':
                rec['fatal_identical'] = (json.loads(pathlib.Path(f'{p}.fatal.json').read_text())
                                          == json.loads(pathlib.Path(f'{ref}.fatal.json').read_text()))
            rep = read_gz(f'{p}.report.jsonl.gz')[0]
            rec.update(frames=rep['frames'], won=rep.get('won'), deaths=rep['deaths'], alive=rep['alive_frames'])
            res['decisions'][who] = rep['frames']
            pathlib.Path(str(p) + '.stderr.txt').unlink()
        res[who] = rec
    res['decisions']['total'] = sum(res['decisions'].values())
    res['all_pass'] = bool(all(res[w]['rc'] == 0 for w in WHO)
                           and all(v for k, v in res['agent'].items() if k.endswith('_identical'))
                           and all(v for k, v in res['teacher'].items() if k.endswith('_identical'))
                           and res['decisions']['total'] <= CHECK_BUDGET)
    (cdir / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res['all_pass'] else 1


def cmd_run(a):
    refuse_if_done()
    out = pathlib.Path(a.out_dir)
    if not out.name.startswith('sealed_1_'):
        sys.exit('output dir must be evidence/sealed_1_<date>')
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    if not chk.get('all_pass'):
        sys.exit('pipeline checks did not pass; no sealed episode is run')
    check_model(AGENT_MODEL)
    for w in WHO:
        (out / w).mkdir(parents=True, exist_ok=True)
    state = {'actual': 0, 'reserved': 0, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'library_sha256': sha256(a.library), 'budget': SEALED_BUDGET, 'nproc': a.nproc}
    lock = threading.Lock()
    meta_path = out / 'run_meta.json'

    def dump():
        meta_path.write_text(json.dumps(state, indent=1, sort_keys=True) + '\n')

    def one(who, seed):
        with lock:
            if not can_launch(state['actual'], state['reserved']):
                state['jobs'].append({'who': who, 'seed': seed, 'skipped': 'budget'})
                dump()
                return
            state['reserved'] += CAP
        prefix = out / who / f's1_{seed}'
        rc, wall = _run(_episode_cmd(a, who, seed, prefix, True), str(prefix) + '.stderr.txt')
        dec = read_gz(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else CAP
        with lock:
            state['reserved'] -= CAP
            state['actual'] += dec
            state['jobs'].append({'who': who, 'seed': seed, 'rc': rc, 'wall_s': wall, 'decisions': dec})
            if rc == 0:
                pathlib.Path(str(prefix) + '.stderr.txt').unlink()
            dump()

    for who in WHO:              # all agent episodes first, then the teacher
        with ThreadPoolExecutor(a.nproc) as ex:
            list(ex.map(lambda s: one(who, s), BLOCK_1))
    state['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    dump()
    finalize(out)
    write_manifest(out)
    return 0


def _per_seed(d, who, seeds, name_fn, sealed_task=None):
    """sealed_task (QA-17): a later SEALED-n driver passes 'SEALED-n' for its sealed rows so fatal outward is measured
    (survival_dodge_audit opt-in). SEALED-1's committed result was finalized without it (fatal_outward None, disclosed
    in T-185), so finalize() keeps the default and SEALED-1's recompute is unchanged."""
    import survival_dodge_audit
    per = []
    for s in seeds:
        pre = d / name_fn(s)
        rp = pathlib.Path(f'{pre}.report.jsonl.gz')
        if not rp.exists():
            per.append({'seed': s, 'status': 'not_run'})
            continue
        rep = read_gz(rp)[0]
        rows = read_gz(f'{pre}.trace.jsonl.gz')
        if len(rows) != rep['frames']:
            raise ValueError(f'{pre}: trace / report length mismatch')
        try:
            fo, why = survival_dodge_audit.analyze(rows, sealed_task=sealed_task)['metrics'][
                'fatal_outward_command_decisions'], None
        except Exception as exc:
            # QA-18: fail closed. A later SEALED-n passes sealed_task, so any error here is a defect -> re-raise with
            # context. Only SEALED-1's committed recompute (sealed_task None, finalized before QA-17) keeps the
            # pre-G2 refusal of sealed-seed rows as 'unavailable'; every other error re-raises there too.
            if sealed_task is not None or not isinstance(exc, survival_dodge_audit.InvalidTrace) \
                    or 'sealed final seed' not in str(exc):
                raise RuntimeError(f'{pre}: fatal outward check failed for seed {s} ({who}, '
                                   f'sealed_task={sealed_task!r}): {type(exc).__name__}: {exc}') from exc
            fo, why = None, f'{type(exc).__name__}: {exc}'
        per.append({'seed': s, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')),
                    'deaths': rep['deaths'], 'bombs': rep['bombs_used'], 'alive': rep['alive_frames'],
                    'frames': rep['frames'], 'truncated': bool(rep.get('truncated')),
                    'clear_as_cap': clear_as_cap(rep), 'first_hit': first_hit_index(rows), 'fatal_outward': fo,
                    'fatal_outward_unavailable': why})
    return per


def finalize(out):
    out = pathlib.Path(out)
    meta = json.loads((out / 'run_meta.json').read_text())
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    sealed = {'agent': _per_seed(out / 'agent', 'agent', BLOCK_1, lambda s: f's1_{s}'),
              'teacher': _per_seed(out / 'teacher', 'teacher', BLOCK_1, lambda s: f's1_{s}')}
    dev = {'agent': _per_seed(AGENT_DEV_DIR, 'agent', DEV_SEEDS, lambda s: f's1_{s}'),
           'teacher': _per_seed(TEACHER_DEV_DIR, 'teacher', DEV_SEEDS, lambda s: f'{s}')}
    summ = {k: {w: summarize(v[w]) for w in WHO} for k, v in (('dev', dev), ('sealed', sealed))}
    res = {'task': TASK_ID, 'preregistration': PREREGISTRATION, 'report_only': True,
           'note': 'report-only (G2): never used for training, tuning, early stopping, checkpoint selection or method choice',
           'agent': {'model': str(AGENT_MODEL.relative_to(ROOT)), 'sha256': AGENT_SHA256},
           'reference': 'teacher v3-m3 (M37 path, mask off as committed, 20k cap)',
           'task_spec': {'stage': 1, 'difficulty': 1, 'character': 'Reimu A', 'skills': 'NONE', 'cap': CAP,
                         'deterministic': True, 'agent_wall_mask': True, 'teacher_wall_mask': False},
           'sealed_block': [BLOCK_1[0], BLOCK_1[-1]], 'dev_seed_range': [DEV_SEEDS[0], DEV_SEEDS[-1]],
           'summary': summ,
           'generalisation_gap_dev_minus_sealed': {w: gap(summ['dev'][w], summ['sealed'][w]) for w in WHO},
           'per_seed_sealed': sealed, 'per_seed_dev': dev,
           'decisions': {'sealed_actual': meta['actual'], 'sealed_budget': SEALED_BUDGET,
                         'checks': chk['decisions']['total']},
           'skipped_or_failed_jobs': [j for j in meta['jobs'] if j.get('skipped') or j.get('rc') != 0],
           'library_sha256': meta['library_sha256']}
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    old = json.loads((out / 'result.json').read_text())
    tmp = out / 'result.json'
    saved = tmp.read_text()
    try:
        new = finalize(out)
    finally:
        tmp.write_text(saved)
    same = json.loads(json.dumps(new, sort_keys=True)) == old
    bad = []
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        h, rel = line.split(None, 1)
        if sha256(out / rel) != h:
            bad.append(rel)
    print(json.dumps({'result_reproduced': same, 'manifest_mismatches': bad}))
    return 0 if same and not bad else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('checks'); lib(s); s.add_argument('--out-dir', required=True)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('episode'); lib(s)
    s.add_argument('--who', choices=WHO, required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True); s.add_argument('--model', default=str(AGENT_MODEL))
    s.add_argument('--sealed', action='store_true')
    s = sub.add_parser('recompute'); s.add_argument('evidence_dir')
    s = sub.add_parser('finalize'); s.add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        finalize(a.evidence_dir)
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
