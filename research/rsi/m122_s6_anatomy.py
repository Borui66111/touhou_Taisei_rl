#!/usr/bin/env python3
"""M122 (lane A): Stage 6 death anatomy under fork2 -- diagnosis on SPENT VAL logs (no training, no new seed, no dev,
no sealed seed; no counted episode).

Brief claude/taisei-rsi-worker-brief-20261213-c.md (supervisor Cycle 84; carries brief -b section 2 with the T class
ruled exactly). This file and its declaration (`declare` mode -> declaration.json) are committed BEFORE any sample
life loss is classified; the plumbing smoke (`smoke` mode) runs on 2 episodes outside both samples.

Question: are Stage 6 Easy life losses of the M119 ARM (LATE-107-COMBO + S30F shield on the kinematic fork fd2_m0 +
M112 learned layer + M98 rule) now TRAPPED (no dodge exists 15 decisions before the death), UNSEEN by the arm's active
fork, or ESCAPABLE but mis-escaped by the shield?

SAMPLE (fixed by the brief; val only):
  primary  = M119 CP1 ARM S6E: fanout/results/m119-cp1-20261212/cp1-<p>/cp1/s6e/m119_f2_of_<p>/bomb/139100..139107,
             lineages 48500 / 48600 / 48700 (24 episodes; every life loss; 75 by the committed traces);
  report   = M120 CP1 ARM S6E: fanout/results/m120-cp1-20261213/cp1-<p>/cp1/s6e/m120_tele_of_<p>/bomb/145100..145107
             (24 episodes; 74 life losses); report only.
  smoke    = M119 CP1 ARM S5E 48500 / 139005 and 48700 / 139005 (outside both samples; first life loss only).
PIPELINE (one episode per process, single-threaded Taisei: oracle_nothreads.c shim, TAISEI_LOG_ASYNC=0, 1 torch
  thread): open-loop re-simulation of the committed actions (trace col 0, Bomb at the committed bomb_steps; = the
  committed replay child's input, as M118) through torch_ppo.TaiseiEnv with TSKILL3 v1 installed (m54._install) and a
  history layer (pushes every observed native snapshot into a tti_fork2.ProjectileHistory, as M119's Fork2Env does).
  Fidelity (fail closed per episode -> skipped and counted): before every step native player.alive == trace col 3;
  primary + smoke: at EVERY decision the M119 ARM stack recomputed here (STUDENT below) reproduces the committed shield
  row [move, a, over, t_chosen, t_new, fallback] exactly and a == trace col 0 (the policy identity of the student);
  report: at every window decision and every 10th decision the tele_r6 fork (tti_fork_tele radius 6, the M120 ARM's
  fork) reproduces the committed row (t of trace col 1 == row col 3; if overridden / fallback, t of row col 1 ==
  row col 4; M118's check).
LIFE LOSS at decision k: trace col 3 == 1 and col 4 == 0 (pre alive, post not alive).
CLASSES per life loss (first match in this order; precedence declared here):
  B      Bomb active at S_k (native player.bomb_active before the fatal step) OR the killer (M118 find_killer, from
         native S_k / S_{k+1}) is an enemy body or unidentified ("Bomb active / other").
  N      T not evaluable: j = k - 15 < 0 or j before the previous life loss's respawn end (M57 state_plan rule: first
         decision after the previous hit whose pre-state is alive and not invulnerable).
  T      trapped: at j = k - 15 (M57 VERDICT_K), from the native state, each of the 18 moves is held K_HOLD = 8 frames
         and continued up to H = 120 frames with m25_best_of_continuation.continuation_policy (hit rule alive_drop,
         H_PREFIX 60), continuation set {v3-m3 teacher (unmasked first argmax of risk_aware_scores_geom(obs, raw
         bullets, margin 3), as M37 / M57), STUDENT}; safe iff a continuation survives (m57_death_anatomy.best_of_safe:
         teacher first, student only for teacher-fatal actions); T iff the safe set is empty. Skill 0 everywhere
         (continuation_policy steps (move, 0); no Bomb in the hold or either continuation).
  U      unseen: at j0 = k - 5 the arm's ACTIVE fork (primary: fd2_m0 fork2 with the replay's history; report: tele_r6)
         predicts no hit for the PLAYED action (trace col 0 at j0, held) within its 60-frame horizon (decoded None).
  E-sel  escapable (not T), fork saw it (not U), and the shield overrode (row col 2 == 1) at some decision j0..k.
  E-pass escapable, fork saw it, the shield did not override at any decision j0..k (safe / fallback / Bomb rule).
STUDENT = the M119 ARM full stack's movement with the Bomb channel forced 0: LATE-107-COMBO (model file + sha =
  m119.model_path / committed_model_sha of m119_f2_of_<p>) masked deterministic argmax -> tti_shield_ext.
  shield_action_ext(x2, masked logits, move, H = tsb.H 30, fallback = tsb.FALLBACK) with x2 = tti_fork2.substitute_tti
  (x, fork2 fd2_m0 first hits of the current snapshot and history) -- M119's Fork2Guard computation; the M112 learned
  layer and the M98 rule only add Bomb requests, which are forced 0 here. Same student for the report sample (ruling b).
T COVERAGE: primary = every life loss. Report sample = a seeded random half (random.Random(122) sample of
  ceil(74 / 2) = 37 of its life-loss keys, sorted; fallback of brief -b section 2 applied where it costs the primary
  nothing: the full-T worst case 1.66M exceeds 1.5M, this plan's worst case does not). Report-sample life losses without
  T get no primary class (reported separately: their B / U / E view ignoring T).
REPORT ONLY: the arm's fork predicts the death at j0 (t <= d + 2, d = 6; M118's rule); M118's exact played-path fork at
  j0; killer kind, NOCLEAR share (killer projectile flags & 16), nonlinear (M118 motion > 2 px over k-10..k), boss phase
  index at death and the class table by boss phase; safe-set size histogram and witnesses; T x U cross table (and the
  classes with U before T); Bomb stock and Bomb active at k - 15 and committed Bomb steps in k-15..k for every T life
  loss; overrides / fallbacks j0..k; per lineage. Not computed (budget): T with LATE-107 argmax alone as the student.
PREREGISTERED READING (brief -b section 2, on the PRIMARY classes; shares of all S6 life losses in the primary sample):
  T >= 40 % -> "S6 needs earlier positioning"; E-sel >= 40 % -> "shield escape selection"; U >= 30 % -> "perception
  still blind"; otherwise "mixed". Every rule that holds is reported; the reading is the first in this order. No
  SUPPORTED / FALSIFIED claim.
BUDGET: <= 1.5M decisions (replay steps + continuation frames + smoke + fidelity), hard stop 2.0M; the declared worst
  case is checked before launching.
Modes: declare | smoke | run (orchestration) | diag / fresh (children) | compute | recompute
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
RES = HERE / 'fanout' / 'results'
OUT = HERE / 'evidence' / 'm122_s6_anatomy_20261213'
TASK_ID = 'M122'
PARENTS = (48500, 48600, 48700)
SAMPLES = {
    'primary': ('m119-cp1-20261212', 's6e', 'm119_f2_of', list(range(139100, 139108)), 'fork2'),
    'report': ('m120-cp1-20261213', 's6e', 'm120_tele_of', list(range(145100, 145108)), 'tele'),
}
SMOKE = [('m119-cp1-20261212', 's5e', 'm119_f2_of', 48500, 139005), ('m119-cp1-20261212', 's5e', 'm119_f2_of', 48700,
                                                                       139005)]
VERDICT_K = 15            # = m57_death_anatomy.VERDICT_K (checked at use)
K_HOLD, H, H_PREFIX = 8, 120, 60   # = m57 / m25 (checked at use)
J0_OFFSET = 5
TOL = 2
TELE_RADIUS = 6.0
FORK2_MODE, FORK2_MARGIN = 'fd2', 0.0
NOCLEAR = 1 << 4
CHECK_EVERY = 10
HALF_SEED = 122
N_FIDELITY = 4
BUDGET, HARD_STOP = 1_500_000, 2_000_000
CLASSES = ('B', 'N', 'T', 'U', 'E-sel', 'E-pass')
READING = (('T', 0.40, 'S6 needs earlier positioning'), ('E-sel', 0.40, 'shield escape selection'),
           ('U', 0.30, 'perception still blind'))
PINS = {'m57_death_anatomy.py': None, 'm25_best_of_continuation.py': None, 'tti_fork2.py': '3e2597d1',
        'tti_fork_tele.py': '93599bb2', 'tti_shield_ext.py': '4690b012', 'oracle_lookahead.py': '558d2791',
        'tti_shield_bomb.py': 'c3c14a5b', 'm118_fork_fidelity.py': None, 'm119_kinematic_fork.py': None}
JOB_TIMEOUT_S = 3 * 3600


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(line) for line in f if line.strip()]


def pins():
    out = {}
    for f, pre in PINS.items():
        s = sha256(HERE / f)
        if pre is not None and not s.startswith(pre):
            raise SystemExit(f'pin mismatch: {f} {s[:8]} != {pre}')
        out[f] = s
    return out


# ------------------------------------------------------------------ pure: sample, plan, classes (tested)
def episode_rel(job, group, arm, p, seed):
    return f'{job}/cp1-{p}/cp1/{group}/{arm}_{p}/bomb/{seed}'


def sample_episodes(name):
    job, group, arm, seeds, _ = SAMPLES[name]
    return [episode_rel(job, group, arm, p, s) for p in PARENTS for s in seeds]


def smoke_episodes():
    return [episode_rel(j, g, a, p, s) for j, g, a, p, s in SMOKE]


def life_losses(trace):
    """Decisions k with pre-alive 1 and post-alive 0 (BOMB trace cols 3 / 4)."""
    return [i for i, r in enumerate(trace) if int(r[3]) == 1 and int(r[4]) == 0]


def half(keys, seed=HALF_SEED):
    keys = sorted(keys)
    return sorted(random.Random(seed).sample(keys, math.ceil(len(keys) / 2)))


def state_worst(states):
    return states * 18 * (K_HOLD + H) * 2


def t_skip(j, k, prev_hit, respawn_end):
    """M57 state_plan rule for the T state j = k - 15: None if evaluable, else the reason. respawn_end = the first
    decision after prev_hit whose pre-state is alive and not invulnerable (None = not reached by decision j)."""
    if j < 0:
        return 'before_frame0'
    if prev_hit is not None and (respawn_end is None or j < respawn_end):
        return 'before_previous_respawn_end'
    return None


def predicts(t, d):
    return t is not None and int(t) <= d + TOL


def classify(d):
    """d: per-life-loss record -> class letter, or None (report sample, T not computed: no class at all)."""
    if not d['t_selected']:
        return None
    if d['bomb_active_k'] or d['killer']['kind'] in ('enemy', 'unidentified'):
        return 'B'
    if d['t_skip'] is not None:
        return 'N'
    if d['safe_n'] == 0:
        return 'T'
    if d['t_played_j0'] is None:
        return 'U'
    return 'E-sel' if d['overrides_j0k'] > 0 else 'E-pass'


def classify_u_first(d):
    """Report: the same classes with U before N / T."""
    if not d['t_selected']:
        return None
    if d['bomb_active_k'] or d['killer']['kind'] in ('enemy', 'unidentified'):
        return 'B'
    if d['t_played_j0'] is None:
        return 'U'
    if d['t_skip'] is not None:
        return 'N'
    if d['safe_n'] == 0:
        return 'T'
    return 'E-sel' if d['overrides_j0k'] > 0 else 'E-pass'


def reading(counts):
    n = sum(counts.get(c, 0) for c in CLASSES)
    sh = {c: (counts.get(c, 0) / n if n else 0.0) for c in CLASSES}
    trig = [txt for c, thr, txt in READING if n and sh[c] >= thr]
    return {'reading': trig[0] if trig else 'mixed', 'triggered': trig, 'shares': {c: round(v, 4) for c, v in sh.items()},
            'n': n}


def wilson(x, n, z=1.96):
    if not n:
        return None
    p = x / n
    dd = 1 + z * z / n
    c = (p + z * z / (2 * n)) / dd
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return [round(c - w, 4), round(c + w, 4)]


# ------------------------------------------------------------------ declaration (pure over committed files)
def plan():
    """Episodes, life losses and T selection from the committed traces (no native call)."""
    out = {'primary': [], 'report': [], 'smoke': []}
    for name in ('primary', 'report'):
        for rel in sample_episodes(name):
            tr = read_gz(RES / f'{rel}.trace.jsonl.gz')
            out[name].append({'episode': rel, 'life_losses': life_losses(tr), 'decisions': len(tr)})
    for rel in smoke_episodes():
        tr = read_gz(RES / f'{rel}.trace.jsonl.gz')
        out['smoke'].append({'episode': rel, 'life_losses': life_losses(tr)[:1], 'decisions': len(tr)})
    keys = [[e['episode'], k] for e in out['report'] for k in e['life_losses']]
    sel = half([tuple(x) for x in keys])
    out['report_t_selected'] = [list(x) for x in sel]
    return out


def t_states_of(pl, name, rel):
    e = [x for x in pl[name] if x['episode'] == rel][0]
    if name == 'report':
        sel = {tuple(x) for x in pl['report_t_selected']}
        return [k for k in e['life_losses'] if (rel, k) in sel]
    return list(e['life_losses'])


def worst_case(pl):
    w = {}
    for name in ('primary', 'report', 'smoke'):
        rep = sum(max(e['life_losses']) + 2 for e in pl[name] if e['life_losses'])
        st = sum(len(t_states_of(pl, name, e['episode'])) for e in pl[name])
        w[name] = {'replay': rep, 't_states': st, 'fork_worst': state_worst(st), 'total': rep + state_worst(st)}
    sm = pl['smoke'][0]
    s = sm['life_losses'][0] - VERDICT_K
    w['fidelity'] = {'pairs': N_FIDELITY, 'total': N_FIDELITY * (s + 1 + H)}
    w['total'] = sum(v['total'] for v in w.values())
    full_report = sum(len(e['life_losses']) for e in pl['report'])
    w['full_t_everywhere_total'] = w['total'] - w['report']['fork_worst'] + state_worst(full_report)
    return w


def cmd_declare(a):
    import m57_death_anatomy as m57
    import m25_best_of_continuation as m25
    if (m57.VERDICT_K, m57.K_HOLD, m57.H, m57.H_PREFIX) != (VERDICT_K, K_HOLD, H, H_PREFIX) or \
            (m25.K_HOLD, m25.H, m25.H_PREFIX, m25.HIT_RULE) != (K_HOLD, H, H_PREFIX, 'alive_drop'):
        raise SystemExit('M57 / M25 constants differ')
    pl = plan()
    w = worst_case(pl)
    if w['total'] > BUDGET:
        raise SystemExit(f'declared worst case {w["total"]} > budget {BUDGET}')
    OUT.mkdir(parents=True, exist_ok=True)
    dec = {'task': TASK_ID, 'brief': 'claude/taisei-rsi-worker-brief-20261213-c.md (carries -b section 2)',
           'script': 'research/rsi/m122_s6_anatomy.py', 'script_sha256': sha256(__file__), 'pins': pins(),
           'functions_cited': {'m57_death_anatomy.best_of_safe': 'research/rsi/m57_death_anatomy.py',
                               'm25_best_of_continuation.continuation_policy':
                                   'research/rsi/m25_best_of_continuation.py',
                               'm25_best_of_continuation.fork_jobs': 'research/rsi/m25_best_of_continuation.py'},
           'constants': {'VERDICT_K': VERDICT_K, 'K_HOLD': K_HOLD, 'H': H, 'H_PREFIX': H_PREFIX,
                         'hit_rule': 'alive_drop', 'J0_OFFSET': J0_OFFSET, 'TOL': TOL, 'TELE_RADIUS': TELE_RADIUS,
                         'FORK2': [FORK2_MODE, FORK2_MARGIN], 'NOCLEAR': NOCLEAR, 'HALF_SEED': HALF_SEED,
                         'N_FIDELITY': N_FIDELITY},
           'classes': list(CLASSES), 'reading': [list(r) for r in READING],
           'sample': {k: SAMPLES[k][:4] for k in SAMPLES}, 'smoke': [list(s) for s in SMOKE], 'plan': pl,
           'worst_case': w, 'budget': BUDGET, 'hard_stop': HARD_STOP,
           'life_losses': {n: sum(len(e['life_losses']) for e in pl[n]) for n in ('primary', 'report')},
           'rules': __doc__}
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'worst_case': w['total'], 'full_t_everywhere': w['full_t_everywhere_total'],
                      'life_losses': dec['life_losses'], 'report_t_selected': len(pl['report_t_selected'])}))


# ------------------------------------------------------------------ native child
def _load_episode(rel):
    pre = RES / rel
    ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
    tr = read_gz(f'{pre}.trace.jsonl.gz')
    rows = read_gz(f'{pre}.shield.jsonl.gz')
    bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    if len(tr) != len(rows) or len(tr) != ep['decisions'] or ep['arm'] != 'bomb' or bomb['steps'] != len(tr):
        raise RuntimeError(f'integrity failure {pre}')
    bs = set(int(s) for s in bomb['bomb_steps'])
    return {'ep': ep, 'trace': tr, 'rows': rows, 'bomb_steps': sorted(bs),
            'acts': [(int(r[0]), 1 if i in bs else 0) for i, r in enumerate(tr)], 'fatal': life_losses(tr),
            'stage': int(ep['stage']), 'difficulty': int(ep['difficulty']), 'cap': int(ep['cap']),
            'seed': int(ep['seed']), 'cand': ep['cand']}


class Native:
    """Env + history + student / teacher policies inside one child process."""

    def __init__(self, a, e):
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        import m54_stage3_curriculum as m54
        m54._install()
        import m36_teacher_geom as m36
        import m119_kinematic_fork as m119
        import tti_fork2 as f2
        import tti_fork_tele as tele
        import tti_shield_bomb as tsb
        import tti_shield_ext
        from native_rl import torch_ppo
        from native_rl.env import EnvConfig, REWARD_PRESETS
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        from risk_aware_teacher import risk_aware_scores_geom
        self.torch, self.tp, self.f2, self.tele, self.tsb, self.ext = torch, torch_ppo, f2, tele, tsb, tti_shield_ext
        self.mask, self.apply_mask, self.m36, self.scores = movement_action_mask, apply_movement_mask, m36, \
            risk_aware_scores_geom
        p = int(str(e['cand']).rsplit('_', 1)[1])
        c = f'm119_f2_of_{p}'
        path = m119.model_path(c)
        if sha256(path) != m119.committed_model_sha(c):
            raise RuntimeError('student model sha256 mismatch (fail closed)')
        self.model_sha = sha256(path)
        self.model, _ = torch_ppo.load_policy(str(path), 'cpu')
        self.model.eval()
        self.h, self.fb = tsb.H, tsb.FALLBACK
        hist = f2.ProjectileHistory()
        holder = {'obs': None}
        self.hist, self.holder = hist, holder

        class HistEnv(torch_ppo.TaiseiEnv):
            def reset(self, *args, **kw):
                obs, info = super().reset(*args, **kw)
                hist.push(self.prev)
                holder['obs'] = obs
                return obs, info

            def step(self, action):
                out = super().step(action)
                hist.push(self.prev)
                holder['obs'] = out[0]
                return out
        cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'],
                        difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
        self.env = HistEnv(cfg)

    def stack(self, obs):
        """M119 ARM movement (Bomb channel forced 0): (move, a, over, t_chosen, t_new, fallback, first2)."""
        if self.holder['obs'] is not obs:
            raise RuntimeError('student: observation is not the env\'s latest (fail closed)')
        torch = self.torch
        with torch.no_grad():
            x = torch.as_tensor(self.tp.skill_features(obs), dtype=torch.float32).unsqueeze(0)
            logits = self.model(x)[0]
        lg = self.apply_mask(logits, [self.mask(obs)])
        move = int(lg.argmax(dim=1).item())
        first2, _info = self.f2.first_hit(self.env.prev, self.hist, FORK2_MODE, FORK2_MARGIN)
        x2 = self.f2.substitute_tti(x[0].tolist(), first2)
        a, over, inf = self.ext.shield_action_ext(x2, lg[0].tolist(), move, self.h, self.fb)
        return [move, int(a), int(over), inf.get('t_chosen'), inf.get('t_new'), int(inf.get('reason') == 'fallback')], \
            first2

    def student(self, obs):
        return self.stack(obs)[0][1]

    def teacher(self, obs):
        sc = self.scores(obs, self.m36.raw_enemy_bullets(self.env, obs), 3.0)
        return self.m36.label_of([float(x) for x in sc])


def _slim(o):
    return {k: o[k] for k in ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256')}


def t_search(nat, obs):
    """The M57 best-of at the current state (teacher first, student for teacher-fatal actions)."""
    import m25_best_of_continuation as m25
    import m57_death_anatomy as m57
    pols = {'teacher': nat.teacher, 'student': nat.student}
    res_t, _, _ = m25.fork_jobs(nat.env, obs, [(f't{x}', 'teacher', x) for x in range(18)], 1, pols)
    teach = {str(x): res_t[f't{x}'] for x in range(18)}
    fatal = [x for x in range(18) if not teach[str(x)]['alive']]
    stud = {}
    if fatal:
        res_s, _, _ = m25.fork_jobs(nat.env, obs, [(f's{x}', 'student', x) for x in fatal], 1, pols)
        stud = {str(x): res_s[f's{x}'] for x in fatal}
    safe, wit = m57.best_of_safe(teach, stud)
    frames = sum(o['frames'] for o in teach.values()) + sum(o['frames'] for o in stud.values())
    return {'safe': safe, 'witness': {str(k): v for k, v in wit.items()}, 'frames': frames,
            'teacher': {k: _slim(v) for k, v in teach.items()}, 'student': {k: _slim(v) for k, v in stud.items()}}


def cmd_diag(a):
    import m118_fork_fidelity as m118
    from native_rl import obs_tskill3 as t3
    if t3.SCHEMA != 'tskill3_v1':
        raise SystemExit('unexpected TSKILL3 schema')
    e = _load_episode(a.episode)
    kind = a.kind
    fork = 'tele' if kind == 'report' else 'fork2'
    full_check = kind in ('primary', 'smoke')
    fatal = e['fatal'] if kind != 'smoke' else e['fatal'][:1]
    tset = set(int(x) for x in a.t_states.split(',')) if a.t_states else set()
    if not tset <= set(fatal):
        raise SystemExit('T states must be life losses of this episode')
    res = {'episode': a.episode, 'kind': kind, 'fork': fork, 'seed': e['seed'], 'cand': e['cand'],
           'stage': e['stage'], 'fatal': fatal, 't_selected': sorted(tset)}
    last = max(fatal)
    need = set()
    for k in fatal:
        need |= set(range(max(0, k - VERDICT_K), k + 2))
    nat = Native(a, e)
    env, tr, rows = nat.env, e['trace'], e['rows']
    plan_j = {k - VERDICT_K: k for k in tset}
    snaps, tplayed, mism, pre, tstate = {}, {}, [], [], {}
    checked = 0
    cost = {'replay': 0, 'fork_frames': 0}
    t0 = time.time()
    with env:
        obs, _ = env.reset(seed=e['seed'])
        for i in range(last + 1):
            st = env.prev[0]
            alive, inv = int(st.player.alive), bool(obs['player'][7]) if len(obs['player']) > 7 else None
            pre.append((alive, inv))
            if int(tr[i][3]) != alive:
                mism.append([i, 'pre_alive'])
            if full_check:
                row, first2 = nat.stack(obs)
                checked += 1
                want = [int(rows[i][0]), int(rows[i][1]), int(rows[i][2]), rows[i][3], rows[i][4], int(rows[i][5])]
                if row != want or int(tr[i][0]) != row[1] or int(tr[i][1]) != row[0]:
                    mism.append([i, 'stack', row, want])
                if i in need:
                    tplayed[i] = nat.f2.decode(first2)[int(tr[i][0])]
            elif i in need or i % CHECK_EVERY == 0:
                tt = nat.tele.predicted_first_hit(env.prev, TELE_RADIUS)[0]
                checked += 1
                if tt[int(tr[i][1])] != rows[i][3] or ((int(rows[i][2]) or int(rows[i][5])) and
                                                       tt[int(rows[i][1])] != rows[i][4]):
                    mism.append([i, 'tele'])
                tplayed[i] = tt[int(tr[i][0])]
            if i in need:
                snaps[i] = m118.extract(env.prev)
                snaps[i]['stock'] = nat.tsb.obs_stock(obs)
                snaps[i]['bomb_active_obs'] = nat.tsb.obs_bomb_active(obs)
            if mism:
                break
            if i in plan_j:
                k = plan_j[i]
                prev = [h for h in e['fatal'] if h < k]
                ph = prev[-1] if prev else None
                re_ = None if ph is None else next((j for j in range(ph + 1, i + 1) if pre[j][0] and not pre[j][1]),
                                                   None)
                sk = t_skip(i, k, ph, re_)
                rec = {'j': i, 'skip': sk}
                if sk is None:
                    if a.max_t_frames is not None and cost['fork_frames'] >= a.max_t_frames:
                        raise SystemExit('T fork budget exhausted (fail closed)')
                    r = t_search(nat, obs)
                    cost['fork_frames'] += r['frames']
                    rec.update(r)
                    rec['executed'] = int(tr[i][0])
                tstate[k] = rec
            obs, _, term, trunc, _ = env.step(e['acts'][i])
            cost['replay'] += 1
            if i + 1 in need:
                snaps[i + 1] = m118.extract(env.prev)
            if (term or trunc) and i < last:
                mism.append([i, 'ended_early'])
                break
    for k in tset:                          # T states before frame 0 are never reached in the loop
        if k - VERDICT_K < 0:
            tstate[k] = {'j': k - VERDICT_K, 'skip': 'before_frame0'}
    res.update(checked=checked, mismatches=mism[:5], cost=cost, wall_s=round(time.time() - t0, 1),
               model_sha256=nat.model_sha)
    res['pass'] = not mism and cost['replay'] == last + 1
    deaths = []
    if res['pass']:
        for k in fatal:
            sk, sk1 = snaps[k], snaps.get(k + 1)
            killer = m118.find_killer(sk, sk1, e['acts'][k][0])
            j0 = max(0, k - J0_OFFSET)
            d = k - j0 + 1
            hz = min(t3.TTI_HORIZON, d + TOL)
            seq = [x[0] for x in e['acts'][j0:j0 + hz]]
            motion = None
            jm = max(0, k - 10)
            if killer['kind'] == 'projectile':
                z0 = [z for z in snaps[jm]['proj'] if z[0] == killer['id']]
                zk = [z for z in sk['proj'] if z[0] == killer['id']]
                if z0 and zk:
                    n = k - jm
                    motion = round(math.hypot(zk[0][1] - (z0[0][1] + z0[0][3] * n),
                                              zk[0][2] - (z0[0][2] + z0[0][4] * n)), 3)
            ts = tstate.get(k)
            js = k - VERDICT_K
            rec = {'k': k, 'killer': killer, 'frame': sk['frame'], 'boss_active': sk['boss_active'],
                   'boss_phase': sk['boss_phase'], 'bomb_active_k': int(sk['bomb_active']),
                   'noclear': bool(killer['kind'] == 'projectile' and int(killer.get('flags', 0)) & NOCLEAR),
                   'motion_error_px': motion,
                   'entity_type': ('laser' if killer['kind'] == 'laser' else
                                   ('projectile/' + ('nonlinear' if motion is not None and motion > 2.0 else 'linear'))
                                   if killer['kind'] == 'projectile' else killer['kind']),
                   'j0': j0, 't_played_j0': tplayed.get(j0), 'played_j0': int(tr[j0][0]),
                   'fork_predicts_death_j0': predicts(tplayed.get(j0), d),
                   't_exact_j0': m118.fork_exact(snaps[j0], seq, hz),
                   'overrides_j0k': sum(int(rows[j][2]) for j in range(j0, k + 1)),
                   'fallbacks_j0k': sum(int(rows[j][5]) for j in range(j0, k + 1)),
                   'bomb_steps_j_k': [b for b in e['bomb_steps'] if js <= b <= k],
                   't_selected': k in tset}
            if js >= 0 and js in snaps:
                rec['stock_j'] = snaps[js]['stock']
                rec['bomb_active_j'] = int(snaps[js]['bomb_active'])
            if ts is not None:
                rec['t_skip'] = ts['skip']
                rec['safe_n'] = None if ts['skip'] else len(ts['safe'])
                rec['safe'] = ts.get('safe')
                rec['witness'] = ts.get('witness')
                rec['executed_j'] = ts.get('executed')
            else:
                rec['t_skip'], rec['safe_n'] = None, None
            rec['class'] = classify(rec)
            rec['class_u_first'] = classify_u_first(rec)
            deaths.append(rec)
    res['deaths'] = deaths
    res['tstate'] = {str(k): v for k, v in tstate.items()}
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(out, 'wb', mtime=0) as f:
        f.write((json.dumps(res, sort_keys=True) + '\n').encode())
    print(json.dumps({'episode': a.episode, 'pass': res['pass'], 'deaths': len(deaths), 'cost': cost,
                      'wall_s': res['wall_s']}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: a normal process (no shim, no fork) replays to state s and runs one continuation in-process."""
    import m25_best_of_continuation as m25
    e = _load_episode(a.episode)
    nat = Native(a, e)
    with nat.env:
        obs, _ = nat.env.reset(seed=e['seed'])
        for i in range(a.s):
            obs, _, term, trunc, _ = nat.env.step(e['acts'][i])
            if term or trunc:
                raise RuntimeError('ended early')
        pol = nat.teacher if a.policy == 'teacher' else nat.student
        out = m25.continuation_policy(nat.env, obs, int(a.action), int(obs['deaths']), pol)
    print(json.dumps({k: out[k] for k in ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def shim_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def plain_env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _name(rel):
    return rel.replace('/', '__')


def jobs_of(pl, kind, out_dir):
    names = {'primary': 'primary', 'report': 'report', 'smoke': 'smoke'}
    out = []
    for e in pl[kind]:
        if not e['life_losses']:
            continue
        ts = t_states_of(pl, kind, e['episode'])
        out.append({'episode': e['episode'], 'kind': kind, 't_states': ts,
                    'out': str(pathlib.Path(out_dir) / names[kind] / f"{_name(e['episode'])}.json.gz"),
                    'worst': max(e['life_losses']) + 2 + state_worst(len(ts))})
    return out


def run_jobs(a, jobs, ledger):
    pending = sorted([j for j in jobs if not pathlib.Path(j['out']).exists()], key=lambda j: -j['worst'])
    running = []
    while pending or running:
        while pending and len(running) < a.nproc:
            j = pending.pop(0)
            pathlib.Path(j['out']).parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, __file__, 'diag', *_lib(a), '--episode', j['episode'], '--kind', j['kind'],
                   '--out', j['out'], '--t-states', ','.join(str(x) for x in j['t_states'])]
            errf = open(j['out'][:-len('.json.gz')] + '.stderr.txt', 'w')
            running.append((j, subprocess.Popen(cmd, env=shim_env(a), stdout=subprocess.PIPE, stderr=errf, text=True),
                            time.time(), errf))
        time.sleep(1.0)
        for item in list(running):
            j, p, t0, errf = item
            if p.poll() is None:
                if time.time() - t0 > JOB_TIMEOUT_S:
                    p.kill()
                continue
            running.remove(item)
            errf.close()
            outp = p.stdout.read()
            ledger[j['episode']] = {'rc': p.returncode, 'wall_s': round(time.time() - t0, 1),
                                    'summary': json.loads(outp.strip().splitlines()[-1])
                                    if p.returncode == 0 and outp.strip() else None}
            print(json.dumps({j['episode']: ledger[j['episode']]}), flush=True)
    return ledger


def cmd_smoke(a):
    pl = plan()
    out = OUT / 'smoke'
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs_of(pl, 'smoke', OUT)
    led = run_jobs(a, jobs, {})
    first = read_gz(jobs[0]['out'])[0]
    st = list(first['tstate'].values())[0]
    rng = random.Random(HALF_SEED)
    pairs = [('teacher', x) for x in rng.sample(sorted(int(k) for k in st['teacher']), 2)]
    if st['student']:
        pairs += [('student', int(x)) for x in rng.sample(sorted(st['student']), min(2, len(st['student'])))]
    pairs += [('teacher', x) for x in rng.sample([x for x in range(18) if ('teacher', x) not in pairs],
                                                 N_FIDELITY - len(pairs))]
    fid = []
    for pol, act in pairs:
        p = subprocess.run([sys.executable, __file__, 'fresh', *_lib(a), '--episode', jobs[0]['episode'],
                            '--s', str(st['j']), '--action', str(act), '--policy', pol], env=plain_env(),
                           capture_output=True, text=True, timeout=JOB_TIMEOUT_S)
        if p.returncode != 0:
            raise SystemExit(f'fresh failed: {p.stderr[-1500:]}')
        fresh = json.loads(p.stdout.strip().splitlines()[-1])
        forked = st[pol][str(act)]
        fid.append({'policy': pol, 'action': act, 'fresh': fresh,
                    'equal': all(fresh[k] == forked[k] for k in fresh)})
    res = {'jobs': led, 'fidelity': fid, 'fidelity_cost': sum(st['j'] + f['fresh']['frames'] for f in fid),
           'pass': all(v['rc'] == 0 and v['summary'] and v['summary']['pass'] for v in led.values())
           and all(f['equal'] for f in fid)}
    (out / 'smoke.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'pass': res['pass'], 'fidelity_equal': sum(f['equal'] for f in fid)}))


def cmd_run(a):
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__):
        raise SystemExit('script differs from the declaration (fail closed)')
    pl = dec['plan']
    if pl != plan():
        raise SystemExit('plan differs from the declaration (fail closed)')
    spent = int(a.spent)
    jobs = []
    for kind in a.kinds.split(','):
        jobs += jobs_of(pl, kind, OUT)
    worst = sum(j['worst'] for j in jobs if not pathlib.Path(j['out']).exists())
    if spent + worst > HARD_STOP:
        raise SystemExit(f'spent {spent} + worst {worst} > hard stop {HARD_STOP}')
    lp = OUT / 'jobs.json'
    led = json.loads(lp.read_text()) if lp.exists() else {}
    led = run_jobs(a, jobs, led)
    lp.write_text(json.dumps(led, indent=1, sort_keys=True) + '\n')


# ------------------------------------------------------------------ compute (pure over committed outputs)
def _share(rows, pred):
    n = len(rows)
    x = sum(1 for r in rows if pred(r))
    return {'n': n, 'x': x, 'p': round(x / n, 4) if n else None, 'wilson95': wilson(x, n)}


def table(deaths, key='class'):
    return {c: sum(1 for d in deaths if d[key] == c) for c in CLASSES}


def summarize(deaths, skipped):
    cls = [d for d in deaths if d['class'] is not None]
    out = {'life_losses': len(deaths), 'classified': len(cls), 'episodes_skipped': skipped,
           'classes': table(cls), 'reading': reading(table(cls)),
           'class_shares_wilson': {c: _share(cls, lambda d, c=c: d['class'] == c) for c in CLASSES},
           'classes_u_first': table([d for d in deaths if d['class_u_first'] is not None], 'class_u_first'),
           'noclear': _share(deaths, lambda d: d['noclear']),
           'noclear_by_class': {c: _share([d for d in cls if d['class'] == c], lambda d: d['noclear'])
                                for c in CLASSES},
           'entity_type': {}, 'boss_phase': {}, 'by_lineage': {}, 'safe_n_hist': {}, 'witness': {}}
    for d in deaths:
        out['entity_type'][d['entity_type']] = out['entity_type'].get(d['entity_type'], 0) + 1
        bp = str(d['boss_phase']) if d['boss_active'] else 'no_boss'
        b = out['boss_phase'].setdefault(bp, {'n': 0, 'noclear': 0, 'classes': {}})
        b['n'] += 1
        b['noclear'] += int(d['noclear'])
        if d['class'] is not None:
            b['classes'][d['class']] = b['classes'].get(d['class'], 0) + 1
        ln = d['lineage']
        lb = out['by_lineage'].setdefault(str(ln), {'n': 0, 'classes': {}})
        lb['n'] += 1
        if d['class'] is not None:
            lb['classes'][d['class']] = lb['classes'].get(d['class'], 0) + 1
        if d['safe_n'] is not None:
            out['safe_n_hist'][str(d['safe_n'])] = out['safe_n_hist'].get(str(d['safe_n']), 0) + 1
            for w in (d['witness'] or {}).values():
                out['witness'][w] = out['witness'].get(w, 0) + 1
    tk = [d for d in deaths if d['safe_n'] is not None]
    out['t_cross_u'] = {'T&U': sum(1 for d in tk if d['safe_n'] == 0 and d['t_played_j0'] is None),
                        'T&seen': sum(1 for d in tk if d['safe_n'] == 0 and d['t_played_j0'] is not None),
                        'notT&U': sum(1 for d in tk if d['safe_n'] > 0 and d['t_played_j0'] is None),
                        'notT&seen': sum(1 for d in tk if d['safe_n'] > 0 and d['t_played_j0'] is not None)}
    out['fork_predicts_death_j0'] = _share(deaths, lambda d: d['fork_predicts_death_j0'])
    out['exact_predicts_death_j0'] = _share(deaths, lambda d: predicts(d['t_exact_j0'], d['k'] - d['j0'] + 1))
    out['override_j0k'] = _share(deaths, lambda d: d['overrides_j0k'] > 0)
    out['fallback_j0k'] = _share(deaths, lambda d: d['fallbacks_j0k'] > 0)
    tt = [d for d in cls if d['class'] == 'T']
    out['t_bomb_report'] = {'n': len(tt), 'stock_at_j_hist': {}, 'bomb_active_at_j': sum(d.get('bomb_active_j', 0)
                                                                                       for d in tt),
                            'with_committed_bomb_step_j_k': sum(1 for d in tt if d['bomb_steps_j_k'])}
    for d in tt:
        s = str(d.get('stock_j'))
        out['t_bomb_report']['stock_at_j_hist'][s] = out['t_bomb_report']['stock_at_j_hist'].get(s, 0) + 1
    def is_b(d):
        return bool(d['bomb_active_k'] or d['killer']['kind'] in ('enemy', 'unidentified'))
    out['view_ignoring_t'] = {'B': sum(1 for d in deaths if is_b(d)),
                              'U': sum(1 for d in deaths if not is_b(d) and d['t_played_j0'] is None),
                              'seen_override': sum(1 for d in deaths if not is_b(d)
                                                   and d['t_played_j0'] is not None and d['overrides_j0k'] > 0),
                              'seen_no_override': sum(1 for d in deaths if not is_b(d)
                                                      and d['t_played_j0'] is not None and d['overrides_j0k'] == 0)}
    return out


def compute(out_dir=None, write=True):
    d = pathlib.Path(out_dir or OUT)
    dec = json.loads((d / 'declaration.json').read_text())
    pl = dec['plan']
    res = {'task': TASK_ID, 'declaration_sha256': sha256(d / 'declaration.json'), 'samples': {}, 'cost': {}}
    total = 0
    for kind in ('primary', 'report'):
        deaths, skipped, cost = [], [], {'replay': 0, 'fork_frames': 0}
        for e in pl[kind]:
            if not e['life_losses']:
                continue
            r = read_gz(d / kind / f"{_name(e['episode'])}.json.gz")[0]
            cost['replay'] += r['cost']['replay']
            cost['fork_frames'] += r['cost']['fork_frames']
            if not r['pass']:
                skipped.append(e['episode'])
                continue
            if r['fatal'] != e['life_losses'] or r['t_selected'] != t_states_of(pl, kind, e['episode']):
                raise RuntimeError(f'output differs from the declared plan: {e["episode"]}')
            for x in r['deaths']:
                x['episode'] = e['episode']
                x['lineage'] = int(e['episode'].split('/cp1-')[1].split('/')[0])
                deaths.append(x)
        res['samples'][kind] = summarize(deaths, skipped)
        res['cost'][kind] = cost
        total += cost['replay'] + cost['fork_frames']
    sm = json.loads((d / 'smoke' / 'smoke.json').read_text())
    smc = sum(v['summary']['cost']['replay'] + v['summary']['cost']['fork_frames'] for v in sm['jobs'].values())
    res['cost']['smoke'] = {'jobs': smc, 'fidelity': sm['fidelity_cost']}
    total += smc + sm['fidelity_cost']
    res['cost']['total_decisions'] = total
    res['budget'] = {'budget': BUDGET, 'hard_stop': HARD_STOP, 'within': total <= BUDGET}
    res['reading'] = res['samples']['primary']['reading']
    if write:
        (d / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
        rows = []
        for kind in ('primary', 'report'):
            for e in pl[kind]:
                if e['life_losses']:
                    r = read_gz(d / kind / f"{_name(e['episode'])}.json.gz")[0]
                    rows += [{**x, 'episode': e['episode'], 'sample': kind} for x in r['deaths']]
        with gzip.GzipFile(d / 'per_life_loss.jsonl.gz', 'wb', mtime=0) as f:
            for x in rows:
                f.write((json.dumps(x, sort_keys=True) + '\n').encode())
    return res


def cmd_compute(a):
    r = compute(a.out_dir)
    print(json.dumps({'reading': r['reading'], 'primary_classes': r['samples']['primary']['classes'],
                      'report_classes': r['samples']['report']['classes'], 'decisions': r['cost']['total_decisions']}))


def cmd_recompute(a):
    d = pathlib.Path(a.out_dir or OUT)
    committed = json.loads((d / 'result.json').read_text())
    r = compute(d, write=False)
    ok = json.loads(json.dumps(r, sort_keys=True)) == committed
    print(json.dumps({'result_reproduced': ok, 'reading': r['reading']['reading']}))
    if not ok:
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    sub.add_parser('declare')
    for name in ('smoke', 'run', 'diag', 'fresh'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if name in ('smoke', 'run'):
            s.add_argument('--nothreads-shim', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
        if name == 'run':
            s.add_argument('--kinds', default='primary,report')
            s.add_argument('--spent', type=int, default=0)
        if name in ('diag', 'fresh'):
            s.add_argument('--episode', required=True)
        if name == 'diag':
            s.add_argument('--kind', choices=['primary', 'report', 'smoke'], required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--t-states', default='')
            s.add_argument('--max-t-frames', type=int, default=None)
        if name == 'fresh':
            s.add_argument('--s', type=int, required=True)
            s.add_argument('--action', type=int, required=True)
            s.add_argument('--policy', choices=['teacher', 'student'], required=True)
    for name in ('compute', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('--out-dir', default=None)
    a = p.parse_args(argv)
    {'declare': cmd_declare, 'smoke': cmd_smoke, 'run': cmd_run, 'diag': cmd_diag, 'fresh': cmd_fresh,
     'compute': cmd_compute, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    main()
