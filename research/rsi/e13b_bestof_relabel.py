#!/usr/bin/env python3
"""M27 / E13b (claude/taisei-rsi-worker-brief-20261130.md): hindsight-oracle DAgger with the best-of-
continuation H = 120 oracle (config `M25_BESTOF_H120`), single factor vs committed E13 ORACLE (M17).

Opt-in: research/rsi/e13_oracle_relabel.py (M17), oracle_lookahead.py (M16 defaults) and
m25_best_of_continuation.py are NOT changed; this driver reuses their code and swaps only the relabelling
oracle. M16/M17/M25 evidence still recompute identically.

Hypothesis H27: relabelling the same pre-hit windows with the best-of H = 120 oracle improves on E13 ORACLE
(M16-oracle labels), paired by parent.

Recipe = E13 ORACLE (T-20261128-97) exactly: e13_oracle_relabel.cmd_train (E8 children e8_child_of_48500/
48600/48700 with weights + Adam state, 4 x 20k student-driven decisions, beta = 0, training seeds
e9.train_seed('ON', parent) = 53500 / 54600 / 55700 onwards (= E13 ORACLE's blocks), e7_dagger.collect /
fit unchanged, Stage 1 Easy, skills NONE, no movement mask; after every iteration the 120 alive decisions
before each hit transition ('alive_drop') are relabelled in a separate single-threaded replay process
(oracle_nothreads.c + TAISEI_LOG_ASYNC=0; per-step digests and teacher labels must match, fail closed).

Single factor = the relabelling oracle, M25_BESTOF_H120:
  danger predicate and pruning as M16 (teacher max score < -1; candidates = top 8 by teacher score + stay;
  non-danger keeps the teacher label); every candidate action is held K_HOLD = 8 frames, then continued by
  {E2 teacher, E13 ORACLE-48500 student (deterministic masked argmax, skill NONE, 1 torch thread; sha256
  pinned)} up to H = 120 frames (hit = 'alive_drop'); best-of: safe iff either continuation survives;
  label = the M16 label rule on the best-of outcomes (highest teacher score among safe candidates, lowest
  index on ties; empty safe set -> latest best-of death frame, then score, then lower index).
  Lazy evaluation (allowed by the brief only with a 200/200 identity check, committed before the
  preregistration): candidates are evaluated in label order (teacher score desc, index asc), the teacher
  continuation first and the student continuation only if the teacher continuation is hit; the first
  witnessed-safe candidate is the label. This returns exactly the full best-of label by construction.
No new CONTROL: references = committed E13 ORACLE (6384.25 / 5720.9375 / 5436.0) and the committed E13
CONTROL (= E9-ON, reproduced exactly in T-100: 5950.6875 / 4853.5 / 6098.6875), 16-seed means.
Evaluation as M17 (e13 eval-episode, deterministic, unmasked, 16 dev seeds 42152-42167, gate v2,
audit v2, beyond-teacher vs T-66).

Modes: lazycheck / fidelity-check / g0 (pre-preregistration checks), run (orchestration), train / label /
fresh (child processes), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402
import e9_dagger_continue as e9  # noqa: E402
import e12_ppo_warmstart as e12  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import idle_audit  # noqa: E402
import m25_best_of_continuation as m25  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-115'
TASK_ID = 'M27'
CONFIG_NAME = m25.FUTURE_CONFIG            # 'M25_BESTOF_H120'
PARENTS = e13.PARENTS
SPEC = dict(e13.SPEC)
EVAL_SEEDS = e13.EVAL_SEEDS
FORBIDDEN = e13.FORBIDDEN
H, K_HOLD = m25.H, m25.K_HOLD               # 120, 8
HIT_RULE = 'alive_drop'
WORST_PER_TARGET = (ol.PRUNE_TOP + 1) * 2 * H   # 2,160 frames: 9 candidates x 2 continuations x 120
HARD_STOP = 7_000_000                        # per candidate (brief: <= 7M with the written reason)
LABEL_HARD = 5_000_000                       # relabel replay + lookahead per candidate (reserve for the rest)
E13_DIR = 'research/rsi/evidence/e13_oracle_relabel_20261129'
M25_DIR = 'research/rsi/evidence/m25_best_of_continuation_20261130'
E13_ORACLE_MEANS = {48500: 6384.25, 48600: 5720.9375, 48700: 5436.0}    # T-20261128-100, 16 seeds
E13_CONTROL_MEANS = dict(e13.E9_ON_MEANS)                                # T-20261128-100 (= T-77)
E13_MECH_ORACLE_RATE = 0.141                                             # T-20261128-100 (M16 oracle)
MECH_PARENT = e13.MECH_PARENT
N_FIDELITY, FIDELITY_SEED = 12, 2727
G0 = {'parent': 48700, 'seed': 42152, 'alive': 5544}


def cand(parent):
    return f'e13b_bestof_of_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ pure helpers (tested)
def label_order(scores, candidates):
    """Candidates in M16 label order: teacher score descending, lower index first on ties
    (= ol.first_argmax restricted to the safe set)."""
    return sorted(candidates, key=lambda a: (-scores[a], a))


def bestof_outcome(o_teacher, o_student):
    """Best-of outcome; o_student is None when the teacher continuation already survived (lazy)."""
    if o_teacher['alive']:
        return {'alive': True, 'death_frame': None, 'witness': 'teacher', 'teacher': o_teacher, 'student': o_student}
    if o_student is None:
        raise ValueError('teacher continuation hit: the student continuation must be evaluated')
    b = m25.best_of(o_teacher, o_student)
    b.update(teacher=o_teacher, student=o_student)
    return b


def lazy_label(scores, evaluate):
    """M16 label rule on best-of outcomes with lazy evaluation. evaluate(a) -> best-of outcome (memoised by
    the caller). Returns (label, safe_found, danger). Non-danger -> teacher label, nothing evaluated."""
    teacher = ol.first_argmax(scores)
    if not ol.is_danger(scores):
        return teacher, None, False
    cands = ol.prune_candidates(scores)
    for a in label_order(scores, cands):
        if evaluate(a)['alive']:
            return a, [a], True
    outc = {a: evaluate(a) for a in cands}
    best = max(cands, key=lambda a: (outc[a]['death_frame'] or 0, scores[a], -a))
    return best, [], True


def lazy_query(scores, actions, evaluate):
    """Best-of alive status of `actions` plus whether the full 18-action best-of safe set is non-empty
    (scan in label order, stop at the first witnessed-safe action)."""
    alive = {a: bool(evaluate(a)['alive']) for a in actions}
    first_safe = next((a for a in label_order(scores, range(18)) if alive.get(a, None) or
                       (a not in alive and evaluate(a)['alive'])), None)
    return {'alive': {str(a): v for a, v in sorted(alive.items())}, 'nonempty': first_safe is not None,
            'first_safe': first_safe}


def full_bestof_pruned_label(scores, teacher_out, student_out):
    """Reference: the M16 pruned label on fully evaluated best-of outcomes (non-lazy)."""
    ob = {a: m25.best_of(teacher_out[a], student_out[a]) for a in range(18)}
    return ol.pruned_label(scores, ob)[0]


def h27a_verdict(pairs, bombs_ok, complete):
    """pairs: {parent: (e13_oracle_mean, e13b_mean)}. Preregistered (brief M27)."""
    rel = {p: (n - o) / o for p, (o, n) in pairs.items()}
    ev = {'relative_change': rel, 'mean_relative_change': mean(rel.values()),
          'parents_improved': sum(v > 0 for v in rel.values()),
          'any_below_minus_10pct': any(v < -0.10 for v in rel.values()), 'bombs_ok': bombs_ok,
          'evaluation_complete': complete}
    if not complete or len(pairs) != 3:
        return 'INDETERMINATE', ev
    if ev['mean_relative_change'] <= 0:
        return 'FALSIFIED', ev
    if ev['mean_relative_change'] >= 0.05 and ev['parents_improved'] >= 2 and not ev['any_below_minus_10pct'] and bombs_ok:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def h27b_verdict(pairs, complete):
    """pairs: {parent: (control_mean, e13b_mean)}. Brief M27: SUPPORTED if mean >= +10% AND none < -10%;
    FALSIFIED if mean <= 0; otherwise / incomplete INDETERMINATE."""
    rel = {p: (n - c) / c for p, (c, n) in pairs.items()}
    ev = {'relative_change': rel, 'mean_relative_change': mean(rel.values()),
          'any_below_minus_10pct': any(v < -0.10 for v in rel.values()), 'evaluation_complete': complete}
    if not complete or len(pairs) != 3:
        return 'INDETERMINATE', ev
    if ev['mean_relative_change'] <= 0:
        return 'FALSIFIED', ev
    if ev['mean_relative_change'] >= 0.10 and not ev['any_below_minus_10pct']:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


# ------------------------------------------------------------------ child: best-of labelling
class Evaluator:
    """Memoised lazy best-of continuation evaluation at one state (one fork per continuation)."""

    def __init__(self, env, obs, policies):
        self.env, self.obs, self.policies = env, obs, policies
        self.memo, self.cont, self.frames, self.cpu, self.evals = {}, {}, 0, 0.0, 0

    def continuation(self, who, a):
        key = (who, a)
        if key not in self.cont:
            res, cpu, _ = m25.fork_jobs(self.env, self.obs, [(f'{who}{a}', who, a)], 1, self.policies)
            o = res[f'{who}{a}']
            self.cont[key] = o
            self.frames += o['frames']
            self.cpu += cpu
            self.evals += 1
        return self.cont[key]

    def __call__(self, a):
        if a not in self.memo:
            t = self.continuation('teacher', a)
            s = None if t['alive'] else self.continuation('student', a)
            self.memo[a] = bestof_outcome(t, s)
        return self.memo[a]


def _slim(o):
    return None if o is None else {k: o[k] for k in m25.OUTCOME_KEYS if k in o}


def cmd_label(a):
    """Replay one episode (digests checked every step) and label target states with M25_BESTOF_H120.
    targets: [k] (production lazy label) or {k: {'query': [actions]}} (lazy query) or
    {k: {'full': [actions]}} (both continuations for every listed action)."""
    from risk_aware_teacher import risk_aware_scores, risk_aware_action
    steps = e13.read_gz(a.replay)
    tg = json.loads(pathlib.Path(a.targets).read_text())
    mode = 'production' if isinstance(tg, list) else 'forced'
    targets = {int(k): None for k in tg} if mode == 'production' else {int(k): v for k, v in tg.items()}
    policies = {'teacher': risk_aware_action, 'student': m25.StudentPolicy()}
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads0 = ol.thread_count()
    out, last = [], max(targets)
    for r in steps:
        k = r['k']
        if k > last:
            break
        if k in targets:
            sc = risk_aware_scores(obs)
            teacher = ol.first_argmax(sc)
            if 'teacher' in r and teacher != r['teacher']:
                raise RuntimeError(f'teacher label differs from the rollout at {k}')
            ev = Evaluator(env, obs, policies)
            row = {'k': k, 'teacher': teacher, 'scores': [round(float(v), 4) for v in sc]}
            if a.full_scores:
                row['scores_full'] = [float(v) for v in sc]
            if mode == 'production':
                lab, safe, danger = lazy_label(sc, ev)
                row.update(oracle=lab, safe=safe, danger=danger)
            else:
                spec = targets[k]
                if 'query' in spec:
                    row['query'] = lazy_query(sc, [int(x) for x in spec['query']], ev)
                if 'full' in spec:
                    for x in spec['full']:
                        ev.continuation('teacher', int(x))
                        ev.continuation('student', int(x))
                row['danger'] = ol.is_danger(sc)
            row['outcomes'] = {str(x): {'alive': o['alive'], 'death_frame': o['death_frame'], 'witness': o['witness'],
                                        'teacher': _slim(o['teacher']), 'student': _slim(o['student'])}
                               for x, o in sorted(ev.memo.items())}
            row['continuations'] = {f'{w}{x}': v for (w, x), v in sorted(ev.cont.items())}
            row['frames'] = ev.frames
            row['continuation_evaluations'] = ev.evals
            row['child_cpu_s'] = round(ev.cpu, 4)
            out.append(row)
        obs, _, _, _, info = env.step((r['move'], 0))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch after decision {k}')
    e13.write_gz(a.out, out)
    print(json.dumps({'seed': a.seed, 'targets': len(out), 'threads_at_start': threads0,
                      'threads_after_student_load': ol.thread_count(),
                      'lookahead_frames': sum(o['frames'] for o in out)}), flush=True)
    os._exit(0)


def cmd_fresh(a):
    """Fresh process (normal multi-threaded Taisei): replay an M16 rollout to state i, run one continuation."""
    from risk_aware_teacher import risk_aware_action
    steps = ol.read_gz(ROOT / m25.REF16 / f'rollouts/{a.seed}.steps.jsonl.gz')
    pol = m25.StudentPolicy() if a.policy == 'student' else risk_aware_action
    env = ol.make_env(a)
    obs = ol.replay_to(env, a.seed, steps, a.index)
    out = m25.continuation_policy(env, obs, int(a.action), int(obs['deaths']), pol)
    out.update({'seed': a.seed, 'i': a.index, 'action': int(a.action), 'policy': a.policy})
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out))
        f.flush()
        os.fsync(f.fileno())
    sys.stderr.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: training (e13 recipe)
_LABEL_SPENT = [0]


def run_label_job_bestof(a, cdir, it, ep, ep_rows, targets, extra=None):
    """Replacement for e13.run_label_job: same replay/targets files, this module's best-of label mode.
    Hard stop: actual relabel spend + this job's worst case must stay <= LABEL_HARD (never cut targets)."""
    upto = max(targets) + 1
    worst = upto + WORST_PER_TARGET * len(targets)
    if _LABEL_SPENT[0] + worst > LABEL_HARD:
        raise SystemExit(f'HARD STOP: relabel spend {_LABEL_SPENT[0]} + worst case {worst} > {LABEL_HARD} '
                         f'(it{it} ep{ep}); candidate incomplete')
    rp = cdir / 'relabel' / f'it{it}_{ep}.replay.jsonl.gz'
    lp = cdir / 'relabel' / f'it{it}_{ep}{extra or ""}.labels.jsonl.gz'
    e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                       'teacher': r['teacher']} for r in ep_rows[:upto]])
    tf = cdir / 'relabel' / f'it{it}_{ep}{extra or ""}.targets.json'
    tf.write_text(json.dumps(targets))
    env = {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'LD_PRELOAD': a.nothreads_shim + (':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else '')}
    p = subprocess.run([sys.executable, __file__, 'label', '--seed', str(ep), '--replay', str(rp),
                        '--targets', str(tf), '--out', str(lp)] + _lib(a),
                       capture_output=True, text=True, env=env, timeout=e13.JOB_TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f'label job it{it} ep{ep} failed rc={p.returncode}: {p.stderr[-1500:]}')
    rows = e13.read_gz(lp)
    _LABEL_SPENT[0] += upto + sum(r['frames'] for r in rows)
    return rows


def cmd_train(a):
    a.arm = 'ORACLE'
    e13.run_label_job = run_label_job_bestof
    e13.LABEL_CAP = 10 ** 15          # never drop targets (brief: never cut the relabelled set)
    e13.PRUNED_WORST_FRAMES = WORST_PER_TARGET
    e13.PREREGISTRATION = PREREGISTRATION
    return e13.cmd_train(a)


# ------------------------------------------------------------------ orchestration helpers
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _nothreads_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1', 'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def _m16_replay(seed, upto):
    steps = ol.read_gz(ROOT / m25.REF16 / f'rollouts/{seed}.steps.jsonl.gz')
    if any(r['skill'] for r in steps[:upto]):
        raise SystemExit('M16 rollout uses skills; replay assumes skill 0')
    return [{'k': r['i'], 'move': r['move'], 'digest_after': r['digest_after'], 'teacher': r['teacher']}
            for r in steps[:upto]]


def m25_reference():
    """M25 committed full best-of outcomes: {(seed, i): (scores_rounded, teacher_out{a}, student_out{a}, pruned_bestof)}."""
    states, _, new = m25.build_states(ROOT / M25_DIR)
    t19 = {(r['seed'], r['i']): r['outcomes_h120'] for s in ol.TRAIN_SEEDS
           for r in ol.read_gz(ROOT / m25.REF19 / f'labels/{s}.h120.jsonl.gz')}
    ref = {}
    for s in states:
        key = (s['seed'], s['i'])
        ref[key] = {'pruned_bestof': s['pruned_bestof'],
                    'teacher': {a: t19[key][str(a)] for a in range(18)},
                    'student': {a: new[key]['student_h120'][str(a)] for a in range(18)}}
    return ref


def cmd_lazycheck(a):
    """Pre-preregistration: lazy production labels on M25's 200 audit states vs the full best-of label."""
    out = pathlib.Path(a.out_dir) / 'lazycheck'
    out.mkdir(parents=True, exist_ok=False)
    audit = m25.audit_rows()
    ref = m25_reference()
    rows_all, decisions = [], 0
    for s in ol.TRAIN_SEEDS:
        ks = sorted(r['i'] for r in audit if r['seed'] == s)
        rp, tf, lp = out / f'{s}.replay.jsonl.gz', out / f'{s}.targets.json', out / f'{s}.labels.jsonl.gz'
        e13.write_gz(rp, _m16_replay(s, max(ks) + 1))
        tf.write_text(json.dumps(ks))
        p = subprocess.run([sys.executable, __file__, 'label', '--seed', str(s), '--replay', str(rp), '--targets', str(tf),
                            '--out', str(lp), '--full-scores'] + _lib(a), capture_output=True, text=True,
                           env={**os.environ, **_nothreads_env(a)})
        (out / f'{s}.stdout.txt').write_text(p.stdout)
        if p.returncode != 0:
            sys.exit(f'lazycheck label job failed: {p.stderr[-1500:]}')
        rows = e13.read_gz(lp)
        decisions += max(ks) + 1 + sum(r['frames'] for r in rows)
        rows_all += [(s, r) for r in rows]
    res = lazycheck_summary(rows_all, ref, audit)
    res['decisions'] = decisions
    (out / 'lazycheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('states', 'identical_to_full_bestof', 'identical_to_m25_committed_pruned',
                                          'continuation_outcomes_checked', 'continuation_mismatches', 'pass',
                                          'decisions', 'mean_frames_per_danger_state')}))
    return 0 if res['pass'] else 1


def lazycheck_summary(rows_all, ref, audit):
    keys = {(r['seed'], r['i']) for r in audit}
    seen, same_full, same_m25, checked, mism, frames_d, ndanger, scores_eq = set(), 0, 0, 0, [], 0, 0, 0
    per_state = []
    for s, r in rows_all:
        key = (s, r['k'])
        seen.add(key)
        rf = ref[key]
        full = full_bestof_pruned_label(r['scores_full'], rf['teacher'], rf['student'])
        same_full += r['oracle'] == full
        same_m25 += r['oracle'] == rf['pruned_bestof']
        scores_eq += r['scores'] == next(x['scores'] for x in audit if (x['seed'], x['i']) == key)
        for name, o in r['continuations'].items():
            who, act = ('teacher', int(name[7:])) if name.startswith('teacher') else ('student', int(name[7:]))
            c = rf[who][act]
            checked += 1
            if any(o[f] != c[f] for f in m25.OUTCOME_KEYS):
                mism.append({'seed': s, 'i': r['k'], 'continuation': name})
        if r['danger']:
            ndanger += 1
            frames_d += r['frames']
        per_state.append({'seed': s, 'i': r['k'], 'lazy': r['oracle'], 'full': full, 'm25_pruned': rf['pruned_bestof'],
                          'danger': r['danger'], 'evaluations': r['continuation_evaluations'], 'frames': r['frames']})
    n = len(rows_all)
    return {'states': n, 'covers_all_audit_states': seen == keys, 'identical_to_full_bestof': same_full,
            'identical_to_m25_committed_pruned': same_m25, 'scores_equal_m16_rounded': scores_eq,
            'continuation_outcomes_checked': checked, 'continuation_mismatches': mism,
            'danger_states': ndanger, 'mean_frames_per_danger_state': frames_d / ndanger if ndanger else None,
            'pass': n == 200 and seen == keys and same_full == n and not mism and scores_eq == n,
            'per_state': per_state}


def cmd_fidelity_check(a):
    """12 fork-vs-fresh pairs (6 teacher + 6 student continuations, best-of path) on lazycheck states."""
    root = pathlib.Path(a.out_dir)
    lc = {}
    for s in ol.TRAIN_SEEDS:
        for r in e13.read_gz(root / 'lazycheck' / f'{s}.labels.jsonl.gz'):
            for name, o in r['continuations'].items():
                lc[(s, r['k'], name)] = o
    rng = random.Random(FIDELITY_SEED)
    teach = sorted(k for k in lc if k[2].startswith('teacher'))
    stud = sorted(k for k in lc if k[2].startswith('student'))
    pick = rng.sample(teach, N_FIDELITY // 2) + rng.sample(stud, N_FIDELITY // 2)
    fdir = root / 'fidelity'
    fdir.mkdir(exist_ok=False)
    rows, dec = [], 0
    for s, i, name in pick:
        who, act = name[:7], int(name[7:])
        fo = fdir / f'{s}_{i}_{name}.fresh.json'
        p = subprocess.run([sys.executable, __file__, 'fresh', '--seed', str(s), '--index', str(i), '--action', str(act),
                            '--policy', who, '--out', str(fo)] + _lib(a), capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f'fresh job failed: {p.stderr[-1500:]}')
        fr = json.loads(fo.read_text())
        fk = lc[(s, i, name)]
        dec += i + fr['frames']
        rows.append({'seed': s, 'i': i, 'continuation': name, 'fork_eq_fresh': all(fk[k] == fr[k] for k in m25.FIDELITY_KEYS),
                     'fork': {k: fk[k] for k in m25.FIDELITY_KEYS}, 'fresh': {k: fr[k] for k in m25.FIDELITY_KEYS}})
    res = {'pairs': len(rows), 'pass': len(rows) >= N_FIDELITY and all(r['fork_eq_fresh'] for r in rows),
           'decisions': dec, 'rows': rows}
    (root / 'fidelity.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pairs', 'pass', 'decisions')}))
    return 0 if res['pass'] else 1


def cmd_g0(a):
    root = pathlib.Path(a.out_dir) / 'g0'
    root.mkdir(parents=True, exist_ok=False)
    pre = root / f'e8_child_{G0["parent"]}_{G0["seed"]}'
    p = subprocess.run([sys.executable, str(HERE / 'e13_oracle_relabel.py'), 'eval-episode', '--parent', str(G0['parent']),
                        '--checkpoint', str(e9.reference_checkpoint(G0['parent'])), '--seed', str(G0['seed']),
                        '--trace-out', f'{pre}.trace.jsonl.gz', '--report-out', f'{pre}.report.jsonl.gz',
                        '--steps-out', f'{pre}.steps.jsonl.gz'] + _lib(a), capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f'g0 failed: {p.stderr[-1500:]}')
    rep = e13.read_gz(f'{pre}.report.jsonl.gz')[0]
    res = {**G0, 'observed_alive': rep['alive_frames'], 'frames': rep['frames'], 'pass': rep['alive_frames'] == G0['alive']}
    (root / 'g0.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res))
    return 0 if res['pass'] else 1


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    for f, key in (('lazycheck/lazycheck.json', 'pass'), ('fidelity.json', 'pass'), ('g0/g0.json', 'pass')):
        if not json.loads((out / f).read_text()).get(key):
            sys.exit(f'{f} did not pass; refusing to run')
    (out / 'logs').mkdir(exist_ok=True)
    meta_path = out / 'jobs.json'
    meta = {'provenance': e13.provenance(a), 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    sch = e13.Sched(a.nproc, meta, meta_path)
    me = [sys.executable, __file__]
    e13x = [sys.executable, str(HERE / 'e13_oracle_relabel.py')]

    def evals(parent):
        def f():
            c = cand(parent)
            for s in EVAL_SEEDS:
                pre = out / c / f'eval_{s}'
                sch.add(f'eval_{c}_{s}', e13x + ['eval-episode', '--parent', str(parent), '--checkpoint',
                                                str(out / c / 'model.pt'), '--seed', str(s),
                                                '--trace-out', f'{pre}.trace.jsonl.gz', '--report-out', f'{pre}.report.jsonl.gz',
                                                '--steps-out', f'{pre}.steps.jsonl.gz'] + _lib(a),
                        cand=c, out=f'{pre}.report.jsonl.gz')
            if parent == MECH_PARENT:
                mech(parent)
            card(parent)
        return f

    def mech(parent):
        c = cand(parent)
        mdir = out / c / 'mech'
        (mdir / 'rollouts').mkdir(parents=True, exist_ok=True)
        (mdir / 'labels').mkdir(exist_ok=True)
        (mdir / 'bestof').mkdir(exist_ok=True)
        done = []

        def after_rollout():
            done.append(1)
            if len(done) < len(e13.MECH_SEEDS):
                return
            rolls = {s: e13.read_gz(mdir / f'rollouts/{s}.steps.jsonl.gz') for s in e13.MECH_SEEDS}
            sel = ol.select_states(rolls, anchor='hit', n_bench=0)
            (mdir / 'selection.json').write_text(json.dumps(sel, indent=1, sort_keys=True))
            for s in e13.MECH_SEEDS:
                sch.add(f'mechlabel_{c}_{s}', [sys.executable, str(HERE / 'oracle_lookahead.py'), 'label', '--seed', str(s),
                                               '--rollout', str(mdir / f'rollouts/{s}.steps.jsonl.gz'),
                                               '--selection', str(mdir / 'selection.json'), '--max-conc', str(e13.FORK_CONC),
                                               '--out', str(mdir / f'labels/{s}.audit.jsonl.gz'),
                                               '--bench-out', str(mdir / f'labels/{s}.bench.jsonl.gz'),
                                               '--meta-out', str(mdir / f'labels/{s}.meta.json'),
                                               '--hit-rule', HIT_RULE] + _lib(a),
                        cand=c, env=_nothreads_env(a), out=str(mdir / f'labels/{s}.meta.json'))
                # report-only: the same states under M25_BESTOF_H120 (lazy query of the student's action)
                ks = sorted(d['i'] for d in sel['audit'] if d['seed'] == s)
                steps = rolls[s]
                if any(r['skill'] for r in steps):
                    raise SystemExit('mechanism rollout uses skills')
                rp = mdir / f'bestof/{s}.replay.jsonl.gz'
                e13.write_gz(rp, [{'k': r['i'], 'move': r['move'], 'digest_after': r['digest_after'],
                                   'teacher': r['teacher']} for r in steps[:max(ks) + 1]])
                tf = mdir / f'bestof/{s}.targets.json'
                tf.write_text(json.dumps({str(k): {'query': sorted({steps[k]['move'], steps[k]['teacher']})} for k in ks}))
                sch.add(f'mechbestof_{c}_{s}', me + ['label', '--seed', str(s), '--replay', str(rp), '--targets', str(tf),
                                                     '--out', str(mdir / f'bestof/{s}.labels.jsonl.gz')] + _lib(a),
                        cand=c, env=_nothreads_env(a), out=str(mdir / f'bestof/{s}.labels.jsonl.gz'))
        for s in e13.MECH_SEEDS:
            sch.add(f'mechroll_{c}_{s}', e13x + ['mech-rollout', '--checkpoint', str(out / c / 'model.pt'), '--seed', str(s),
                                                 '--out', str(mdir / f'rollouts/{s}.steps.jsonl.gz'),
                                                 '--report-out', str(mdir / f'rollouts/{s}.report.jsonl.gz')] + _lib(a),
                    cand=c, then=after_rollout, out=str(mdir / f'rollouts/{s}.report.jsonl.gz'))

    def card(parent):
        c = cand(parent)
        cd = out / c / 'card_sample'
        cd.mkdir(exist_ok=True)
        logs = [e13.read_gz(out / c / 'relabel' / f'it{it}.steps.jsonl.gz') for it in range(SPEC['iterations'])]
        sample = e13.card_sample(logs)
        (cd / 'sample.json').write_text(json.dumps(sample))
        import numpy as np
        final = np.load(out / c / 'aggregate_labels.npz')['final'].tolist()
        gidx, off = {}, 0
        for it, lg in enumerate(logs):
            for g, r in enumerate(lg):
                gidx[(it, r['ep'], r['k'])] = off + g
            off += len(lg)
        by = {}
        for it, ep, k in sample:
            by.setdefault((it, ep), []).append(k)
        for (it, ep), ks in sorted(by.items()):
            rows = [r for r in logs[it] if r['ep'] == ep]
            rp = cd / f'it{it}_{ep}.replay.jsonl.gz'
            if not rp.exists():
                e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                                   'teacher': r['teacher']} for r in rows[:max(ks) + 1]])
            tf = cd / f'it{it}_{ep}.targets.json'          # M16 oracle: full 18-action H = 60 (as E13)
            tf.write_text(json.dumps({str(k): list(range(18)) for k in ks}))
            sch.add(f'card_{c}_it{it}_{ep}', e13x + ['label', '--seed', str(ep), '--replay', str(rp), '--targets', str(tf),
                                                     '--out', str(cd / f'it{it}_{ep}.labels.jsonl.gz')] + _lib(a),
                    cand=c, env=_nothreads_env(a), out=str(cd / f'it{it}_{ep}.labels.jsonl.gz'))
            tb = cd / f'it{it}_{ep}.bestof.targets.json'    # best-of: lazy query of the final and teacher labels
            tb.write_text(json.dumps({str(k): {'query': sorted({final[gidx[(it, ep, k)]], rows[k]['teacher']})} for k in ks}))
            sch.add(f'cardbestof_{c}_it{it}_{ep}', me + ['label', '--seed', str(ep), '--replay', str(rp), '--targets', str(tb),
                                                         '--out', str(cd / f'it{it}_{ep}.bestof.labels.jsonl.gz')] + _lib(a),
                    cand=c, env=_nothreads_env(a), out=str(cd / f'it{it}_{ep}.bestof.labels.jsonl.gz'))

    for parent in PARENTS:
        c = cand(parent)
        sch.add(f'train_{c}', me + ['train', '--parent', str(parent), '--out-dir', str(out / c),
                                    '--nothreads-shim', a.nothreads_shim] + _lib(a),
                cand=c, then=evals(parent), out=str(out / c / 'model.pt'))
    sch.loop()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _mech_bestof(out, c):
    mdir = pathlib.Path(out) / c / 'mech'
    if not (mdir / 'selection.json').exists():
        return None
    sel = json.loads((mdir / 'selection.json').read_text())
    strat = {(d['seed'], d['i']): d['stratum'] for d in sel['audit']}
    rows, frames = [], 0
    for s in e13.MECH_SEEDS:
        p = mdir / f'bestof/{s}.labels.jsonl.gz'
        if not p.exists():
            return None
        steps = e13.read_gz(mdir / f'rollouts/{s}.steps.jsonl.gz')
        for r in e13.read_gz(p):
            frames += r['frames']
            rows.append({'stratum': strat[(s, r['k'])], 'student': steps[r['k']]['move'], 'teacher': r['teacher'],
                         'nonempty': r['query']['nonempty'], 'alive': r['query']['alive']})
        frames += len(e13.read_gz(mdir / f'bestof/{s}.replay.jsonl.gz'))

    def q(sub, who):
        den = [x for x in sub if x['nonempty']]
        fatal = [x for x in den if not x['alive'][str(x[who])]]
        return {'states': len(sub), 'nonempty_safe_set': len(den), 'oracle_fatal': len(fatal),
                'oracle_fatal_rate': ol.rate(len(fatal), len(den)),
                'oracle_fatal_that_are_stays': sum(ol.is_stay(x[who]) for x in fatal)}
    pre = [x for x in rows if x['stratum'] == 'pre_hit']
    return {'config': CONFIG_NAME, 'student_prehit': q(pre, 'student'), 'teacher_prehit': q(pre, 'teacher'),
            'student_uniform': q([x for x in rows if x['stratum'] == 'uniform'], 'student'), 'decisions': frames}


def _card(out, c, logs, train_log):
    base, dec = e13._card(out, c, 'ORACLE', logs, train_log)
    if base is None:
        return None, 0
    cd = pathlib.Path(out) / c / 'card_sample'
    import numpy as np
    final = np.load(pathlib.Path(out) / c / 'aggregate_labels.npz')['final'].tolist()
    gidx, off = {}, 0
    for it, lg in enumerate(logs):
        for g, r in enumerate(lg):
            gidx[(it, r['ep'], r['k'])] = off + g
        off += len(lg)
    sample = [tuple(x) for x in json.loads((cd / 'sample.json').read_text())]
    rows = []
    for it, ep in sorted({(it, ep) for it, ep, _ in sample}):
        p = cd / f'it{it}_{ep}.bestof.labels.jsonl.gz'
        if not p.exists():
            return None, 0
        for r in e13.read_gz(p):
            rows.append({'label': final[gidx[(it, ep, r['k'])]], 'teacher': r['teacher'], 'q': r['query']})
            dec += r['frames']
        dec += len(e13.read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))   # the best-of query replays it again
    den = [r for r in rows if r['q']['nonempty']]
    base['name'] = f'{c}_final_aggregate'
    base['task'] = TASK_ID
    base['arm'] = 'BESTOF'
    base['labels'] = ('teacher (risk_aware_teacher E2) everywhere except the 120-decision pre-hit windows, which carry '
                      f'the {CONFIG_NAME} best-of-continuation label (M16 pruned rule; H = 120, K_HOLD = 8, '
                      'continuations {E2 teacher, E13 ORACLE-48500 student}, lazy evaluation)')
    base['oracle_fatal_label_rate_sample']['oracle'] = 'M16 (H = 60, teacher continuation; full 18-action lookahead)'
    base['oracle_fatal_label_rate_sample_bestof_h120'] = {
        'oracle': CONFIG_NAME, 'sample_size': len(rows), 'nonempty_safe_set': len(den),
        'final_label_fatal': sum(not r['q']['alive'][str(r['label'])] for r in den),
        'final_label_fatal_rate': (sum(not r['q']['alive'][str(r['label'])] for r in den) / len(den)) if den else None,
        'teacher_label_fatal_rate': (sum(not r['q']['alive'][str(r['teacher'])] for r in den) / len(den)) if den else None,
        'sampling': 'same 100 states as the M16 sample; lazy best-of query (label and teacher actions + non-empty scan)'}
    base['known_defects'] = [
        'Best-of "safe" is a lower bound: an action fatal under both continuations is not proven fatal (M25).',
        'Continuation student (E13 ORACLE-48500) was trained on the 48500 E13 training-seed block (disclosed; no dev seeds).',
        'Pruned oracle: non-danger states inside windows keep the teacher label without lookahead.',
        'The model.pt training_state "labels" string is inherited from e13 (pruned oracle text); this card is authoritative.']
    return base, dec


def iteration0_vs_e13(out, c, parent):
    """E13b iteration-0 rollout must equal E13 ORACLE's (same parent/seeds/model); label differences there."""
    mine = e13.read_gz(pathlib.Path(out) / c / 'relabel' / 'it0.steps.jsonl.gz')
    ref_dir = ROOT / E13_DIR / e13.cand('ORACLE', parent) / 'relabel'
    theirs = e13.read_gz(ref_dir / 'it0.steps.jsonl.gz')
    same = mine == theirs
    lab_m, lab_t = {}, {}
    for p in sorted((pathlib.Path(out) / c / 'relabel').glob('it0_*.labels.jsonl.gz')):
        ep = int(p.name.split('_')[1].split('.')[0])
        for r in e13.read_gz(p):
            lab_m[(ep, r['k'])] = r['oracle']
    for p in sorted(ref_dir.glob('it0_*.labels.jsonl.gz')):
        ep = int(p.name.split('_')[1].split('.')[0])
        for r in e13.read_gz(p):
            lab_t[(ep, r['k'])] = r['oracle']
    common = sorted(set(lab_m) & set(lab_t))
    return {'rollout_identical_to_e13_oracle': same, 'targets_e13b': len(lab_m), 'targets_e13_oracle': len(lab_t),
            'common_targets': len(common), 'labels_differ_from_e13_oracle': sum(lab_m[k] != lab_t[k] for k in common)}


def aggregate(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    lazy = json.loads((out / 'lazycheck' / 'lazycheck.json').read_text())
    fid = json.loads((out / 'fidelity.json').read_text())
    g0 = json.loads((out / 'g0' / 'g0.json').read_text())
    teacher_ref = json.loads((ROOT / e13.TEACHER_FILE).read_text())['arms'][e13.TEACHER_ARM]['per_seed_alive_frames']
    res = {'schema': 'e13b_bestof_relabel_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {**SPEC, 'window': e13.WINDOW, 'hit_rule': HIT_RULE, 'K_hold': K_HOLD, 'H': H, 'config': CONFIG_NAME,
                    'prune_top': ol.PRUNE_TOP, 'danger_max_score': ol.DANGER_MAX_SCORE, 'label_hard_stop': LABEL_HARD,
                    'hard_stop': HARD_STOP, 'continuation_student': m25.STUDENT_CKPT, 'continuation_student_sha256': m25.STUDENT_SHA256},
           'lazycheck': {k: lazy[k] for k in ('states', 'identical_to_full_bestof', 'identical_to_m25_committed_pruned',
                                              'continuation_outcomes_checked', 'pass', 'decisions', 'mean_frames_per_danger_state')},
           'fidelity_check': {k: fid[k] for k in ('pairs', 'pass', 'decisions')}, 'g0': g0,
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'candidates': {},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)]}
    means, complete, bombs = {}, not res['failed_jobs'], 0
    for parent in PARENTS:
        c = cand(parent)
        d = out / c
        ent = {'arm': 'BESTOF', 'parent': parent}
        tl = d / 'train.jsonl'
        train_log = e8.read_jsonl(tl) if tl.exists() else []
        if len(train_log) != SPEC['iterations'] or not (d / 'model.pt').exists():
            complete = False
            res['candidates'][c] = dict(ent, status='incomplete')
            continue
        logs = [e13.read_gz(d / 'relabel' / f'it{it}.steps.jsonl.gz') for it in range(SPEC['iterations'])]
        ent['training'] = [{k: v for k, v in r.items() if k not in ('episodes', 'teacher_action_histogram',
                                                                   'label_action_histogram')} for r in train_log]
        ent['training_episode_seeds'] = [e['seed'] for r in train_log for e in r['episodes']]
        ent['model_sha256'] = e8.sha256(d / 'model.pt')
        ent['iteration0_vs_e13_oracle'] = iteration0_vs_e13(out, c, parent)
        reps, rows, steps, per_seed = [], [], [], []
        for s in EVAL_SEEDS:
            rp = d / f'eval_{s}.report.jsonl.gz'
            if not rp.exists():
                complete = False
                per_seed.append({'seed': s, 'status': 'not_run'})
                continue
            rep = e13.read_gz(rp)[0]
            tr = [e12.expand_row(r) for r in e13.read_gz(d / f'eval_{s}.trace.jsonl.gz')]
            st = e8.load_steps(d / f'eval_{s}.steps.jsonl.gz')
            if len(tr) != len(st) or len(tr) != rep['frames']:
                raise ValueError(f'{c} {s}: trace/steps/report length mismatch')
            reps.append(rep)
            rows += tr
            steps += st
            per_seed.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'], 'frames': rep['frames'],
                             'divergence_step_vs_e8_child': e8.divergence_step(st),
                             'beyond_teacher': rep['alive_frames'] > teacher_ref[s - 42152]})
        ent['per_seed'] = per_seed
        if reps:
            ent['mean_alive'] = mean(r['alive_frames'] for r in reps)
            ent['bombs_used'] = sum(r['bombs_used'] for r in reps)
            bombs += ent['bombs_used']
            ent['clears'] = sum(bool(r['cleared']) for r in reps)
            ent['timeouts_10k_not_clears'] = sum(bool(r['truncated'] and not r['cleared']) for r in reps)
            ent['beyond_teacher_count'] = sum(p.get('beyond_teacher', False) for p in per_seed)
            audit = survival_dodge_audit.analyze(rows)['metrics']
            ent['audit_v2'] = {k: audit[k] for k in (
                'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
            fz = idle_audit.analyze_v2(rows, movement_mask=False)
            fz.pop('schema')
            ent['freeze'] = fz
            ent['m2_agreement'] = e12.agreement_summary(steps)
        if len(reps) == len(EVAL_SEEDS):
            means[parent] = ent['mean_alive']
        dec = {'train_rollouts': SPEC['iterations'] * SPEC['steps'],
               'relabel_replay': sum(r['relabel'].get('replay_decisions', 0) for r in train_log),
               'relabel_lookahead': sum(r['relabel'].get('lookahead_frames', 0) for r in train_log),
               'eval': sum(r['frames'] for r in reps)}
        if parent == MECH_PARENT:
            mech = e13._mechanism(out, c)
            mb = _mech_bestof(out, c)
            if mech:
                ent['mechanism'] = mech
                dec['mechanism'] = sum(mech['decisions'].values())
            if mb:
                ent['mechanism_bestof_report_only'] = mb
                dec['mechanism_bestof'] = mb['decisions']
            if not (mech and mb):
                complete = False
        card, card_dec = _card(out, c, logs, train_log)
        if card:
            (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
            ent['dataset_card'] = f'{c}/DATASET_CARD.json'
        else:
            complete = False
        dec['dataset_card_sample'] = card_dec
        dec['total'] = sum(dec.values())
        dec['hard_stop'] = HARD_STOP
        if dec['total'] > HARD_STOP:
            complete = False
        ent['decisions'] = dec
        ent['relabel_totals'] = {k: sum(r['relabel'].get(k, 0) for r in train_log) for k in (
            'hits', 'candidate_targets', 'relabelled_states', 'danger_states', 'label_changed',
            'changed_teacher_death_within_hold', 'changed_teacher_death_after_hold',
            'changed_with_empty_safe_set', 'dropped_at_cap')}
        if ent['relabel_totals']['dropped_at_cap']:
            complete = False
        res['candidates'][c] = ent
    pa = {p: (E13_ORACLE_MEANS[p], means[p]) for p in PARENTS if p in means}
    pb = {p: (E13_CONTROL_MEANS[p], means[p]) for p in PARENTS if p in means}
    va, eva = h27a_verdict(pa, bombs == 0, complete)
    vb, evb = h27b_verdict(pb, complete)
    res['verdict'] = {'H27a': va, 'H27b': vb}
    res['verdict_evidence'] = {'H27a': eva, 'H27b': evb}
    res['references'] = {'e13_oracle_16seed_means': {str(k): v for k, v in E13_ORACLE_MEANS.items()},
                         'e13_control_16seed_means': {str(k): v for k, v in E13_CONTROL_MEANS.items()},
                         'e13_oracle_mechanism_student_prehit_fatal_m16': E13_MECH_ORACLE_RATE}
    m = res['candidates'].get(cand(MECH_PARENT), {})
    res['mechanism_report'] = {
        'student_prehit_fatal_m16_oracle': (m.get('mechanism') or {}).get('student_prehit', {}).get('oracle_fatal_rate'),
        'student_prehit_fatal_bestof_h120': (m.get('mechanism_bestof_report_only') or {}).get('student_prehit', {}).get('oracle_fatal_rate'),
        'expectation': f'<= {E13_MECH_ORACLE_RATE} (M16 oracle; report only)'}
    tot = {c: e['decisions']['total'] for c, e in res['candidates'].items() if 'decisions' in e}
    pre = lazy['decisions'] + fid['decisions'] + g0['frames']
    res['decisions'] = {'per_candidate': tot, 'pre_registration_checks': pre, 'total': sum(tot.values()) + pre,
                        'max_per_candidate': max(tot.values()) if tot else None}
    res['complete'] = complete
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence'], 'mechanism': res['mechanism_report'],
                      'decisions': res['decisions']}, indent=1))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != d]
    cards = {p: p.read_text() for p in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    same_cards = all(p.read_text() == t for p, t in cards.items())
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    for name in ('lazycheck', 'fidelity-check', 'g0', 'run'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', required=True)
        if name in ('lazycheck', 'run'):
            s.add_argument('--nothreads-shim', required=True)
        if name == 'run':
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
    s = sub.add_parser('train'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True)
    s.add_argument('--smoke-seed', type=int, help='engineering check only (47900-47999)')
    s.add_argument('--smoke-steps', type=int, help='engineering check only (1 iteration of N decisions)')
    s = sub.add_parser('label'); lib(s); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--replay', required=True); s.add_argument('--targets', required=True); s.add_argument('--out', required=True)
    s.add_argument('--full-scores', action='store_true')
    s = sub.add_parser('fresh'); lib(s)
    for k in ('--seed', '--index', '--action'):
        s.add_argument(k, type=int, required=True)
    s.add_argument('--policy', choices=['teacher', 'student'], required=True); s.add_argument('--out', required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode in ('label', 'fresh') and a.seed in FORBIDDEN:
        sys.exit('forbidden seed')
    return {'lazycheck': cmd_lazycheck, 'fidelity-check': cmd_fidelity_check, 'g0': cmd_g0, 'run': cmd_run,
            'train': cmd_train, 'label': cmd_label, 'fresh': cmd_fresh,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
