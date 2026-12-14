#!/usr/bin/env python3
"""M66: fresh-seed replication of the E28r students' zero-shot Stage 1 Normal transfer (EVALUATION ONLY).

claude/taisei-rsi-worker-brief-20261203-d.md task M66 (rank 1; supervisor Cycle 29 dispatch). No training.

Hypothesis H66 (brief): the three verified E28r children (M63 final weights, unchanged) play Stage 1 **Normal** far
  better than teacher v3-m3 on seeds none of them or the supervisor has ever seen, as M64's dev-seed numbers say
  (arm 29/48 vs teacher 2/16).
Agents: evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt (sha256 checked against M63's
  SHA256SUMS in every episode process) + teacher v3-m3 as the reference, all on the SAME seeds.
Seeds: fresh block 44000-44015 (16 seeds; not dev 42152-42167, not sealed 43000-43099, not any training block). The
  seed-key scan of the M64 method (every integer stored under a seed-named key in every *.json / *.jsonl under
  research/rsi/evidence) must find none of them before the preregistration (check b). After M66 they are a used
  "replication" block: never train on them.
Eval path (unchanged code, called in-process by a thin child here):
  students: the M64 episode child m64.cmd_episode_d (= the M54 / M61 / M63 episode child m54.cmd_episode with the
    EnvConfig difficulty 1 -> 2 by the M56 method + M56's read-only State.difficulty observer): wall mask on,
    deterministic argmax, skills NONE, 20k cap. Only the module-level allowed-seed lists of m64 / m54 are replaced
    in the child process (by [the one seed of that episode], which must be in 44000-44015 or the check seed 42152).
  teacher v3-m3: M56's own episode child m56.cmd_episode (policy v3m3, difficulty 2, 20k cap); only its
    check_eval_seed is replaced the same way.
  Every 44000-44015 episode process refuses to start unless the ledger holds the M66 experiment_plan event
  (PREREGISTRATION below).
Criteria (brief verbatim; decided before any 44000-44015 episode):
  SUPPORTED   all of: sum C_N(arm) >= 20/48; arm mean S_N >= 1.25 x teacher S_N on the same 16 seeds; C_N >= 5 on
              >= 2/3 candidates; Bombs 0 and fatal outward 0 in every (arm) episode; difficulty 2 on every step.
  FALSIFIED   sum C_N(arm) <= 12/48, or arm mean S_N < 1.10 x teacher S_N.
  otherwise INDETERMINATE; any incomplete agent (incl. the teacher) -> INDETERMINATE.
  S_N = clear-as-cap mean (20,000 if won else alive frames); arm mean S_N = mean of the three candidates' S_N.
  C_N = Stage 1 clears (report 'cleared'), as in M64.
Report only (cut in this order if needed): Stage 1 Easy on the same 16 seeds for the arm (<= 0.6M); per-seed
  first-hit decisions vs the teacher's ~3,250 / ~4,590 death points (M62 windows); dev-vs-fresh gap per candidate.
Budget: hard stop 1.2M decisions incl. checks; every process <= 2 h; whole run <= 2 h.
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
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'M66'
PREREGISTRATION = 'T-20261128-199'
AGENTS = [48500, 48600, 48700]
FRESH = list(range(44000, 44016))
CHECK_SEED = 42152
DEV = set(range(42152, 42168))
SEALED = set(range(43000, 43100))
EASY, NORMAL = 1, 2
CAP = 20_000
EP_SLACK = 15
HARD_STOP = 1_200_000
EASY_REPORT_LIMIT = 600_000
WALL_LIMIT_S = 2 * 3600
JOB_TIMEOUT_S = 2 * 3600
SUPPORT_SUM_C, FALSIFY_SUM_C = 20, 12
SUPPORT_RATIO, FALSIFY_RATIO = Fraction(125, 100), Fraction(110, 100)
SUPPORT_MIN_C, SUPPORT_MIN_C_CANDIDATES = 5, 2
HIT_WINDOWS = {'midboss_a1_3250': (3240, 3260), 'post_midboss_4590': (4580, 4600)}   # M62's teacher death points
M63_DIR = HERE / 'evidence' / 'm63_e28r_replicate_20261203'
M64_DIR = HERE / 'evidence' / 'm64_e29_normal_ppo_20261203'
M56_DIR = HERE / 'evidence' / 'm56_normal_gate_20261201'
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ small helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def committed_sha(sums_dir, rel):
    for line in (pathlib.Path(sums_dir) / 'SHA256SUMS').read_text().splitlines():
        d, n = line.split('  ', 1)
        if n == rel:
            return d
    raise KeyError(rel)


def model_path(p):
    return M63_DIR / f'e28r_s3ppo_of_{p}' / 'model.pt'


def model_sha(p):
    return committed_sha(M63_DIR, f'e28r_s3ppo_of_{p}/model.pt')


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ pure (tested)
def allowed_seed(seed):
    """Episode seeds this driver may run: the fresh block, or the dev check seed 42152 (check a only)."""
    seed = int(seed)
    if seed in SEALED:
        return False
    return seed in FRESH or seed == CHECK_SEED


def clear_as_cap(won, alive):
    return CAP if won else int(alive)


def s_n(recs, seeds=FRESH):
    """recs: [{'seed', 'won', 'alive'}]; Fraction mean over `seeds`, None if any seed is missing."""
    vals = {int(r['seed']): clear_as_cap(r['won'], r['alive']) for r in recs if r.get('alive') is not None}
    if any(s not in vals for s in seeds):
        return None
    return Fraction(sum(vals[s] for s in seeds), len(seeds))


def hit_decisions(rows):
    """Decision indices of every hit (the M57 / m54.first_hit_index rule, all hits); same as m64.hit_decisions."""
    out = []
    for r in rows:
        pre, post = r['pre'], r['post']
        if pre['alive'] and pre.get('invulnerable') is False and (post['deaths'] > pre['deaths'] or not post['alive']):
            out.append(r['action_index'])
    return out


def verdict_h66(CN, SN, SN_teacher, guard, complete):
    """CN / SN: {p: clears / Fraction S_N} for the arm; SN_teacher: Fraction; guard: {'bombs', 'fatal_outward',
    'difficulty_ok'} over the arm's primary episodes; complete: every arm and teacher episode present."""
    ev = {'complete': bool(complete), 'support': {'sum_C_N_min': SUPPORT_SUM_C, 'ratio_min': float(SUPPORT_RATIO),
                                                  'C_N_min': SUPPORT_MIN_C, 'candidates_min': SUPPORT_MIN_C_CANDIDATES},
          'falsify': {'sum_C_N_max': FALSIFY_SUM_C, 'ratio_below': float(FALSIFY_RATIO)}}
    if not complete or len(CN) != len(AGENTS) or len(SN) != len(AGENTS) or SN_teacher is None:
        return 'INDETERMINATE', dict(ev, reason='incomplete evaluation (infrastructure failure is not evidence)')
    sum_c = sum(CN.values())
    arm = Fraction(sum(SN.values()), len(SN))
    ratio = arm / SN_teacher
    n_c5 = sum(1 for c in CN.values() if c >= SUPPORT_MIN_C)
    ev.update(sum_C_N=sum_c, arm_mean_S_N=float(arm), teacher_S_N=float(SN_teacher), ratio=float(ratio),
              candidates_with_C_N_ge_5=n_c5, guard=guard)
    support = (sum_c >= SUPPORT_SUM_C and ratio >= SUPPORT_RATIO and n_c5 >= SUPPORT_MIN_C_CANDIDATES
               and guard.get('bombs') == 0 and guard.get('fatal_outward') == 0 and guard.get('difficulty_ok') is True)
    falsify = sum_c <= FALSIFY_SUM_C or ratio < FALSIFY_RATIO
    if support and falsify:   # impossible by construction (20 > 12, 1.25 > 1.10)
        raise AssertionError('SUPPORTED and FALSIFIED both hold')
    if support:
        return 'SUPPORTED', ev
    if falsify:
        return 'FALSIFIED', dict(ev, reason='sum C_N <= 12' if sum_c <= FALSIFY_SUM_C else 'ratio < 1.10')
    return 'INDETERMINATE', ev


def _ints(x):
    if isinstance(x, bool):
        return
    if isinstance(x, int):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _ints(v)
    elif isinstance(x, list):
        for v in x:
            yield from _ints(v)


def ints_in_range(obj, lo, hi):
    return sorted({i for i in _ints(obj) if lo <= i <= hi})


def projection(rates, n_easy_ok=True):
    """rates: {'student_s_per_frame', 'teacher_s_per_frame', 'student_normal_frames', 'teacher_normal_frames',
    'student_easy_frames'} (frames = expected decisions per episode, from committed dev episodes)."""
    st = rates['student_s_per_frame'] * rates['student_normal_frames'] * len(AGENTS) * len(FRESH)
    te = rates['teacher_s_per_frame'] * rates['teacher_normal_frames'] * len(FRESH)
    ez = rates['student_s_per_frame'] * rates['student_easy_frames'] * len(AGENTS) * len(FRESH) if n_easy_ok else 0.0
    primary = (st + te) / 2
    total = (st + te + ez) / 2
    return {'primary_wall_s': primary, 'with_easy_report_only_wall_s': total, 'limit_s': WALL_LIMIT_S,
            'primary_within_limit': primary <= WALL_LIMIT_S, 'all_within_limit': total <= WALL_LIMIT_S,
            'expected_decisions_primary': rates['student_normal_frames'] * 48 + rates['teacher_normal_frames'] * 16,
            'expected_decisions_easy': rates['student_easy_frames'] * 48}


# ------------------------------------------------------------------ preregistration guard
def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if (e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan'
                and TASK_ID in e.get('intervention', '')):
            return True
    return False


def _guard_seed(seed):
    if not allowed_seed(seed):
        sys.exit(f'seed {seed} not allowed (fresh block 44000-44015 or check seed 42152 only; sealed refused)')
    if int(seed) in FRESH and not preregistered():
        sys.exit(f'seed {seed}: fresh-block episodes need the M66 preregistration {PREREGISTRATION} in the ledger')


# ------------------------------------------------------------------ children (one native init per process)
def cmd_episode_student(a):
    _guard_seed(a.seed)
    p = int(a.agent)
    if p not in AGENTS:
        sys.exit('unknown agent')
    model, sha = model_path(p), model_sha(p)
    if sha256(model) != sha:
        sys.exit('model sha256 mismatch vs M63 SHA256SUMS')
    import m64_e29_normal_ppo as m64
    import m54_stage3_curriculum as m54
    m64.EVAL_SEEDS = [int(a.seed)]      # allowed-seed lists of the unchanged M64 / M54 episode children
    m54.S1_EVAL = [int(a.seed)]
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=str(model), model_sha256=sha,
                            stage=1, seed=int(a.seed), cap=CAP, difficulty=int(a.difficulty),
                            out_prefix=a.out_prefix, stop_after=a.stop_after)
    return m64.cmd_episode_d(ns)


def cmd_episode_teacher(a):
    _guard_seed(a.seed)
    import m56_normal_gate as m56
    seed = int(a.seed)

    def check_eval_seed(s):
        if int(s) != seed or not allowed_seed(s):
            raise SystemExit('seed not allowed')
    m56.check_eval_seed = check_eval_seed
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, policy='v3m3',
                            difficulty=int(a.difficulty), seed=seed, max_frames=CAP, out_prefix=a.out_prefix,
                            work_dir=a.work_dir, stop_after=None, keep_tsr=False)
    return m56.cmd_episode(ns)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}


def _run(cmd, log_path, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    with open(log_path, 'w') as ef:
        try:
            rc = subprocess.run(cmd, stdout=ef, stderr=subprocess.STDOUT, env=_env(), timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return rc, round(time.time() - t0, 1)


def student_cmd(a, p, d, seed, prefix, stop_after=None):
    c = ME + ['episode-student', *_lib(a), '--agent', str(p), '--difficulty', str(d), '--seed', str(seed),
              '--out-prefix', str(prefix)]
    return c + (['--stop-after', str(stop_after)] if stop_after else [])


def teacher_cmd(a, d, seed, prefix):
    return ME + ['episode-teacher', *_lib(a), '--difficulty', str(d), '--seed', str(seed), '--out-prefix', str(prefix),
                 '--work-dir', str(pathlib.Path(a.work_dir) / 'm56_work')]


class Budget:
    def __init__(self, spent, path):
        self.lock = threading.Lock()
        self.spent = spent
        self.reserved = 0
        self.easy = 0
        self.jobs = []
        self.path = pathlib.Path(path)

    def reserve(self, n, easy=False):
        with self.lock:
            if self.spent + self.reserved + n > HARD_STOP:
                return False
            if easy and self.easy + n > EASY_REPORT_LIMIT:
                return False
            self.reserved += n
            if easy:
                self.easy += n
            return True

    def settle(self, reserved, used, rec, easy=False):
        with self.lock:
            self.reserved -= reserved
            self.spent += used
            if easy:
                self.easy += used - reserved
            self.jobs.append(dict(rec, charged=used))
            self.dump()

    def note(self, rec):
        with self.lock:
            self.jobs.append(rec)
            self.dump()

    def dump(self):
        self.path.write_text(json.dumps({'spent': self.spent, 'easy_report_only_spent': self.easy,
                                         'jobs': self.jobs}, indent=1, sort_keys=True) + '\n')


def _episode_job(a, bud, kind, p, d, seed, prefix, easy=False, deadline=None):
    job = f'{kind}_{p}_{d}_{seed}'
    if deadline is not None and time.time() > deadline:
        bud.note({'job': job, 'skipped': 'report_only_wall_deadline'})
        return
    worst = CAP + EP_SLACK
    if not bud.reserve(worst, easy):
        bud.note({'job': job, 'skipped': 'hard_stop' if not easy else 'hard_stop_or_easy_limit'})
        return
    prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = teacher_cmd(a, d, seed, prefix) if kind == 'teacher' else student_cmd(a, p, d, seed, prefix)
    rc, wall = _run(cmd, str(prefix) + '.stderr.txt')
    rp = pathlib.Path(str(prefix) + '.report.jsonl.gz')
    ok = rc == 0 and rp.exists() and pathlib.Path(str(prefix) + '.difficulty.json').exists()
    frames = read_gz(rp)[0]['frames'] if ok else None
    if ok:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for q in prefix.parent.glob(prefix.name + '.*'):
            if not q.name.endswith('.stderr.txt'):
                q.unlink()
    bud.settle(worst, frames if ok else worst, {'job': job, 'kind': kind, 'agent': p, 'difficulty': d, 'seed': seed,
                                                'rc': rc, 'wall_s': wall, 'frames': frames}, easy)


def _student_prefix(out, p, d, seed):
    return out / f'e28r_{p}' / ('eval_s1n' if d == NORMAL else 'eval_s1_easy') / f's1_{seed}'


def _teacher_prefix(out, seed):
    return out / 'teacher_v3m3' / 'eval_s1n' / f's1_{seed}'


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    if not preregistered():
        sys.exit(f'not preregistered ({PREREGISTRATION} missing from the ledger)')
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    if not chk.get('pass'):
        sys.exit('checks did not pass; not launching')
    t0 = time.time()
    bud = Budget(chk['decisions_total'], out / 'run_jobs.json')
    primary = []
    for i, s in enumerate(FRESH):           # interleave: teacher + 3 students per seed, seed order
        primary.append(('teacher', None, NORMAL, s, _teacher_prefix(out, s)))
        for p in AGENTS:
            primary.append(('student', p, NORMAL, s, _student_prefix(out, p, NORMAL, s)))
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda j: _episode_job(a, bud, *j), primary))
    t_primary = time.time()
    deadline = t0 + WALL_LIMIT_S - 10 * 60
    easy = [('student', p, EASY, s, _student_prefix(out, p, EASY, s)) for s in FRESH for p in AGENTS]
    if not a.skip_easy:
        with ThreadPoolExecutor(max_workers=a.nproc) as ex:
            list(ex.map(lambda j: _episode_job(a, bud, *j, easy=True, deadline=deadline), easy))
    meta = {'task': TASK_ID, 'preregistration': PREREGISTRATION, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
            'primary_done_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t_primary)),
            'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'wall_s': round(time.time() - t0, 1),
            'primary_wall_s': round(t_primary - t0, 1), 'nproc': a.nproc, 'checks_decisions': chk['decisions_total'],
            'run_decisions': bud.spent - chk['decisions_total'], 'decisions_total': bud.spent,
            'easy_report_only_decisions': bud.easy, 'hard_stop': HARD_STOP, 'library': a.library,
            'library_sha256': sha256(a.library)}
    import torch
    meta['torch'] = torch.__version__
    (out / 'run_meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ checks (before the preregistration)
def _same_gz(x, y):
    return read_gz(x) == read_gz(y)


def evidence_seed_scan(root=EVIDENCE, lo=FRESH[0], hi=FRESH[-1]):
    """M64 check (e) method on the fresh block (every integer under a seed-named key, every json / jsonl file;
    m64._seed_values unchanged). This task's own evidence dir (m66_*: it lists the block it is about to use) is
    excluded and counted separately."""
    import m64_e29_normal_ppo as m64
    hits, files, n_ints, own = [], 0, 0, 0
    for q in sorted(pathlib.Path(root).rglob('*')):
        if q.suffix not in ('.json', '.jsonl') or not q.is_file():
            continue
        if q.relative_to(root).parts[0].startswith('m66_'):
            own += 1
            continue
        files += 1
        try:
            text = q.read_text()
            objs = [json.loads(text)] if q.suffix == '.json' else [json.loads(l) for l in text.splitlines() if l.strip()]
        except (ValueError, UnicodeDecodeError):
            continue
        for o in objs:
            for v in m64._seed_values(o):
                n_ints += 1
                if lo <= v <= hi:
                    hits.append([str(q.relative_to(root)), v])
    return {'block': [lo, hi], 'files_scanned': files, 'own_m66_files_excluded': own, 'seed_integers_scanned': n_ints,
            'overlaps': hits[:50], 'n_overlaps': len(hits), 'pass': not hits}


def ledger_scan(lo=FRESH[0], hi=FRESH[-1]):
    """Report only: every integer anywhere in the ledger (not only seed keys) that falls in the block."""
    hits = []
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        v = ints_in_range(e, lo, hi)
        if v:
            hits.append({'event_id': e['event_id'], 'values': v})
    return {'events_with_ints_in_block': hits, 'n': len(hits)}


def source_scan(lo=FRESH[0], hi=FRESH[-1]):
    """Report only: literal mentions of the block's numbers in research/rsi/*.py and my_test/**/*.py (excluding this
    file and its test)."""
    pats = [str(s) for s in range(lo, hi + 1)]
    hits = []
    for q in sorted(list(HERE.glob('*.py')) + list((ROOT / 'my_test').rglob('*.py'))):
        if q.name in ('m66_fresh_normal_transfer.py', 'test_m66_fresh_normal_transfer.py'):
            continue
        try:
            t = q.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for s in pats:
            if s in t:
                hits.append([str(q.relative_to(ROOT)), s])
    return {'files_with_literal': hits, 'n': len(hits)}


def _frames_mean(paths):
    v = [read_gz(q)[0]['frames'] for q in paths]
    return mean(v)


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    prior = []
    if (out / 'checks.json').exists():      # an earlier checks attempt in this evidence dir: its decisions stay charged
        old = json.loads((out / 'checks.json').read_text())
        prior = old.get('prior_attempts', []) + [{'decisions_total_attempt': old['decisions_attempt'] if 'decisions_attempt'
                                                  in old else old['decisions_total'], 'pass': old.get('pass')}]
    res = {'task': TASK_ID, 'fresh_seeds': FRESH, 'prior_attempts': prior}
    for q in out.iterdir():                 # the episode writers refuse to overwrite: clear the previous attempt's files
        if q.name != 'checks.json':
            q.unlink()
    res['model_sha256'] = {str(p): {'committed_m63': model_sha(p), 'file': sha256(model_path(p)),
                                    'ok': sha256(model_path(p)) == model_sha(p)} for p in AGENTS}
    # (b) seed scan first: no fresh-block episode is run here anyway (the children refuse before the prereg).
    res['seed_scan'] = evidence_seed_scan()
    res['ledger_scan_report_only'] = ledger_scan()
    res['source_scan_report_only'] = source_scan()

    def student():
        pre = out / 'evalpath_48500_normal_42152'
        rc, wall = _run(student_cmd(a, 48500, NORMAL, CHECK_SEED, pre), str(pre) + '.stderr.txt')
        ref = M64_DIR / 'parents' / 'e28r_48500' / 'eval_s1n' / f's1_{CHECK_SEED}'
        r = {'rc': rc, 'wall_s': wall, 'reference': str(ref.relative_to(ROOT))}
        if rc == 0:
            same = {k: _same_gz(f'{pre}.{k}.jsonl.gz', f'{ref}.{k}.jsonl.gz')
                    for k in ('trace', 'report', 'obs', 'lasers', 'm56obs')}
            same.update({k: pathlib.Path(f'{pre}.{k}.json').read_text() == pathlib.Path(f'{ref}.{k}.json').read_text()
                         for k in ('fatal', 'difficulty', 'm56meta')})
            rt = pathlib.Path(f'{pre}.tsr')
            # report only (as M46 / M47 / M53): the .tsr container is not byte-stable across library builds
            r['tsr_byte_identical_report_only'] = (rt.exists() and sha256(rt) == sha256(f'{ref}.tsr')
                                                   if pathlib.Path(f'{ref}.tsr').exists() else not rt.exists())
            rep = read_gz(f'{pre}.report.jsonl.gz')[0]
            dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
            r.update(identical_vs_m64=same, frames=rep['frames'], won=rep.get('won'), deaths=rep['deaths'],
                     reported_difficulty=dj['reported_difficulty_values'])
            r['pass'] = bool(all(same.values()) and dj['reported_difficulty_values'] == [NORMAL])
            pathlib.Path(str(pre) + '.stderr.txt').unlink()
            r['s_per_frame'] = wall / rep['frames']
        else:
            r['pass'] = False
        return r

    def teacher():
        pre = out / 'teacher_v3m3_normal_42152'
        rc, wall = _run(teacher_cmd(a, NORMAL, CHECK_SEED, pre), str(pre) + '.stderr.txt')
        ref = M56_DIR / 'eval' / 'v3m3' / f'eval_{CHECK_SEED}'
        r = {'rc': rc, 'wall_s': wall, 'reference': str(ref.relative_to(ROOT))}
        if rc == 0:
            same = {k: _same_gz(f'{pre}.{k}.jsonl.gz', f'{ref}.{k}.jsonl.gz') for k in ('trace', 'report', 'm56obs')}
            same['difficulty'] = (pathlib.Path(f'{pre}.difficulty.json').read_text()
                                  == pathlib.Path(f'{ref}.difficulty.json').read_text())
            rep = read_gz(f'{pre}.report.jsonl.gz')[0]
            dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
            r.update(identical_vs_m56=same, frames=rep['frames'], won=rep.get('won'), deaths=rep['deaths'],
                     reported_difficulty=dj['reported_difficulty_values'])
            r['pass'] = bool(all(same.values()) and dj['reported_difficulty_values'] == [NORMAL])
            pathlib.Path(str(pre) + '.stderr.txt').unlink()
            r['s_per_frame'] = wall / rep['frames']
        else:
            r['pass'] = False
        return r

    with ThreadPoolExecutor(max_workers=2) as ex:
        fs, ft = ex.submit(student), ex.submit(teacher)
        res['evalpath_student_48500_normal_42152'] = fs.result()
        res['evalpath_teacher_v3m3_normal_42152'] = ft.result()
    # (c) wall projection from the check episodes' rates and committed dev episode lengths
    st, te = res['evalpath_student_48500_normal_42152'], res['evalpath_teacher_v3m3_normal_42152']
    if st['pass'] and te['pass']:
        stn = _frames_mean([M64_DIR / 'parents' / f'e28r_{p}' / 'eval_s1n' / f's1_{s}.report.jsonl.gz'
                            for p in AGENTS for s in sorted(DEV)])
        ten = _frames_mean([M56_DIR / 'eval' / 'v3m3' / f'eval_{s}.report.jsonl.gz' for s in sorted(DEV)])
        ste = _frames_mean([M63_DIR / f'e28r_s3ppo_of_{p}' / 'eval_s1' / f's1_{s}.report.jsonl.gz'
                            for p in AGENTS for s in sorted(DEV)])
        rates = {'student_s_per_frame': st['s_per_frame'], 'teacher_s_per_frame': te['s_per_frame'],
                 'student_normal_frames': stn, 'teacher_normal_frames': ten, 'student_easy_frames': ste}
        res['projection'] = dict(projection(rates), inputs=rates,
                                 frames_source='committed dev reports: M64 parents Normal, M56 v3-m3 Normal, M63 Easy')
    worst = CAP + EP_SLACK                  # a failed check episode is charged at its worst case
    res['decisions'] = {'evalpath_student': st.get('frames') or worst, 'evalpath_teacher': te.get('frames') or worst}
    res['decisions_attempt'] = sum(res['decisions'].values())
    res['decisions_total'] = res['decisions_attempt'] + sum(x['decisions_total_attempt'] for x in prior)
    res['pass'] = bool(all(v['ok'] for v in res['model_sha256'].values()) and res['seed_scan']['pass']
                       and st['pass'] and te['pass'] and res.get('projection', {}).get('primary_within_limit'))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions_total')}, indent=1))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ aggregate
def _teacher_episodes(d, seeds=FRESH):
    per, complete = [], True
    for s in seeds:
        pre = d / f's1_{s}'
        rp = pathlib.Path(f'{pre}.report.jsonl.gz')
        if not rp.exists():
            complete = False
            per.append({'seed': s, 'status': 'not_run'})
            continue
        rep = read_gz(rp)[0]
        rows = read_gz(f'{pre}.trace.jsonl.gz')
        dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
        if len(rows) != rep['frames']:
            raise ValueError(f'{pre}: trace / report length mismatch')
        hits = hit_decisions(rows)
        per.append({'seed': s, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')),
                    'alive': rep['alive_frames'], 'frames': rep['frames'], 'deaths': rep['deaths'],
                    'bombs': rep['bombs_used'], 'first_hit_decision': hits[0] if hits else None,
                    'hit_decisions': hits, 'reported_difficulty': dj['reported_difficulty_values']})
    ok = [r for r in per if 'alive' in r]
    diff_ok = all(r['reported_difficulty'] == [NORMAL] for r in ok)
    complete = complete and diff_ok and len(ok) == len(seeds)
    S = s_n(ok, seeds) if complete else None
    return {'complete': complete, 'reported_difficulty_ok': diff_ok, 'per_seed': per,
            'won': sum(r['won'] for r in ok), 'clears': sum(r['cleared'] for r in ok),
            'deaths': sum(r['deaths'] for r in ok), 'bombs': sum(r['bombs'] for r in ok),
            'S': float(S) if S is not None else None, 'S_fraction': [S.numerator, S.denominator] if S is not None else None,
            'window_hits': {k: sum(any(lo <= h <= hi for h in r['hit_decisions']) for r in ok)
                            for k, (lo, hi) in HIT_WINDOWS.items()}}


def _student_episodes(d, difficulty):
    import m64_e29_normal_ppo as m64
    if not d.exists():
        return {'complete': False}
    e = m64._episodes(d, seeds=FRESH, difficulty=difficulty)
    return e


def _dev_reference():
    m64r = json.loads((M64_DIR / 'result.json').read_text())
    dev = {}
    for p in AGENTS:
        en = m64r['parents'][f'parent_{p}']['eval_normal']
        dev[str(p)] = {'C_N': en['clears'], 'D_N': en['deaths'], 'S_N': en['S']}
    t = m64r['teacher_v3m3_normal_report_only']
    dev['teacher_v3m3'] = {'C_N': t['won'], 'D_N': t['deaths'], 'S_N': t['S_N_recomputed']}
    return {'source': 'M64 result.json (parents = the E28r children, Normal 16 dev seeds) + M56 teacher reports',
            'dev': dev}


def aggregate(out):
    out = pathlib.Path(out)
    run = json.loads((out / 'run_meta.json').read_text())
    jobs = json.loads((out / 'run_jobs.json').read_text())
    res = {'schema': 'm66_fresh_normal_transfer_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'fresh_seeds': FRESH, 'sealed_final_seeds_used': 0, 'stage': 1, 'difficulty': NORMAL, 'cap': CAP,
           'agents': {}, 'run_meta': run}
    CN, SN, guard, complete = {}, {}, {'bombs': 0, 'fatal_outward': 0, 'difficulty_ok': True}, True
    for p in AGENTS:
        en = _student_episodes(out / f'e28r_{p}' / 'eval_s1n', NORMAL)
        c = {'model': str(model_path(p).relative_to(ROOT)), 'model_sha256': model_sha(p), 'eval_normal': en}
        if en.get('complete'):
            CN[p] = en['clears']
            SN[p] = s_n([{'seed': r['seed'], 'won': r['won'], 'alive': r['alive']} for r in en['per_seed']])
            guard['bombs'] += en['bombs']
            guard['fatal_outward'] += en['fatal_outward'] or 0
            guard['difficulty_ok'] &= bool(en['reported_difficulty_ok'])
            c.update(C_N=en['clears'], won_N=en['won'], D_N=en['deaths'], S_N=float(SN[p]),
                     S_N_fraction=[SN[p].numerator, SN[p].denominator])
        else:
            complete = False
        ee_dir = out / f'e28r_{p}' / 'eval_s1_easy'
        if ee_dir.exists():
            ee = _student_episodes(ee_dir, EASY)
            c['eval_easy_report_only'] = ee
            if ee.get('complete'):
                c.update(C_E_report_only=ee['clears'], D_E_report_only=ee['deaths'], S_E_report_only=ee['S'])
        res['agents'][f'e28r_{p}'] = c
    te = _teacher_episodes(out / 'teacher_v3m3' / 'eval_s1n')
    res['teacher_v3m3'] = te
    complete &= te['complete']
    SNt = Fraction(te['S_fraction'][0], te['S_fraction'][1]) if te['S_fraction'] else None
    v, ev = verdict_h66(CN, SN, SNt, guard, complete)
    # report only: first hits vs the teacher's death points, per seed
    ps = {}
    for s in FRESH:
        row = {'teacher_first_hit': None}
        tr = [r for r in te['per_seed'] if r['seed'] == s and 'alive' in r]
        if tr:
            row.update(teacher_first_hit=tr[0]['first_hit_decision'], teacher_S=clear_as_cap(tr[0]['won'], tr[0]['alive']))
        for p in AGENTS:
            en = res['agents'][f'e28r_{p}']['eval_normal']
            r = [x for x in en.get('per_seed', []) if x['seed'] == s and 'alive' in x]
            if r:
                row[f'e28r_{p}_first_hit'] = r[0]['first_hit_decision']
                row[f'e28r_{p}_S'] = clear_as_cap(r[0]['won'], r[0]['alive'])
        ps[str(s)] = row
    res['per_seed_report_only'] = ps
    dev = _dev_reference()
    gap = {}
    for p in AGENTS:
        c = res['agents'][f'e28r_{p}']
        if 'C_N' in c:
            d = dev['dev'][str(p)]
            gap[str(p)] = {'dev': d, 'fresh': {'C_N': c['C_N'], 'D_N': c['D_N'], 'S_N': c['S_N']},
                           'dev_minus_fresh': {'C_N': d['C_N'] - c['C_N'], 'D_N': d['D_N'] - c['D_N'],
                                               'S_N': d['S_N'] - c['S_N']}}
    if te['complete']:
        d = dev['dev']['teacher_v3m3']
        gap['teacher_v3m3'] = {'dev': d, 'fresh': {'C_N': te['won'], 'D_N': te['deaths'], 'S_N': te['S']},
                               'dev_minus_fresh': {'C_N': d['C_N'] - te['won'], 'D_N': d['D_N'] - te['deaths'],
                                                   'S_N': d['S_N'] - te['S']}}
    res['dev_vs_fresh_gap_report_only'] = dict(gap, source=dev['source'])
    res.update(verdict_h66=v, verdict_h66_evidence=ev,
               skipped_jobs=[j for j in jobs['jobs'] if 'skipped' in j],
               failed_jobs=[j for j in jobs['jobs'] if j.get('rc') not in (0, None)],
               decisions_checks=run['checks_decisions'], decisions_run=run['run_decisions'],
               decisions_total=run['decisions_total'], hard_stop=HARD_STOP)
    return res


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + '\n')
    write_manifest(out)
    print(json.dumps({'verdict_h66': res['verdict_h66'], 'evidence': res['verdict_h66_evidence']}, indent=2,
                     default=float))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    again = json.loads(json.dumps(aggregate(out), sort_keys=True, default=float))
    com = json.loads((out / 'result.json').read_text())
    same = again == com
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'verdict_h66': again['verdict_h66']}))
    return 0 if (same and not bad) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('episode-student')
    lib(s)
    s.add_argument('--agent', type=int, required=True)
    s.add_argument('--difficulty', type=int, required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s.add_argument('--stop-after', type=int)
    s = sub.add_parser('episode-teacher')
    lib(s)
    s.add_argument('--difficulty', type=int, required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s.add_argument('--work-dir', required=True)
    for name in ('checks', 'run'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', required=True)
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        if name == 'run':
            s.add_argument('--skip-easy', action='store_true')
    for name in ('finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    if a.cmd == 'episode-student':
        return cmd_episode_student(a)
    if a.cmd == 'episode-teacher':
        return cmd_episode_teacher(a)
    if a.cmd == 'checks':
        return cmd_checks(a)
    if a.cmd == 'run':
        return cmd_run(a)
    if a.cmd == 'finalize':
        return finalize(a.evidence_dir)
    return cmd_recompute(a)


if __name__ == '__main__':
    sys.exit(main())
