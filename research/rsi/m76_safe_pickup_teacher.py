#!/usr/bin/env python3
"""M76 (G6 LONG, lane B): P2 collectibles via the oracle-safe pickup teacher T76 (Stage 1 Easy).

claude/taisei-rsi-worker-brief-20261209.md task M76 (rank 2; supervisor Cycle 45).
H76 (brief): M74's T_B (persistent gate, pull w = .048 toward y 140) reaches the auto-collect line (15.6 % of alive
time above y 160) but dies (8/12 clears, 24 deaths), so its pickups fell (0.92x). Vetoing T_B's move wherever the
simulator oracle shows a hit within 60 decisions keeps the pull and removes the deaths; its labels on the student's own
states then teach the anchored student to collect more without losing clears (first learned P2 progress).

Teacher T76 (brief; new labelling method -> auditor before any result counts; no core module edited):
  at decision state s, a_B = T_B(s) (M74's T_B: m74_gate_teacher.py byte-identical, bound to variant 'tb', w = .048),
  a_3 = v3-m3(s).  a_B == a_3 -> a_3.  Otherwise fork ONE child with oracle_lookahead.fork_lookahead (unchanged
  function, hit rule 'alive_drop', one child) that plays a_B and then T_B, 60 decisions in total; no hit in the child
  -> a_B, else -> a_3.
  * The child's policy is supplied by binding oracle_lookahead.continuation (a module-level name that
    fork_lookahead calls) to t76_continuation for the life of the labelling process -- fork_lookahead itself and
    the hit rule (oracle_lookahead.is_hit, 'alive_drop') are called unchanged. (M13's own continuation holds the
    action 8 frames and then follows the E2 teacher; the brief's continuation is a_B once, then T_B.)
  * hit = oracle_lookahead.is_hit(alive_drop) on any of the child's steps (the child stops at the first hit or when
    the episode ends; an episode end without a hit -- stage clear -- counts as no hit). One decision = one frame.
  * The child steps the native env class directly (native_rl.env.TaiseiEnv.step), so the parent's read-only
    observers (difficulty, pickup meter, shadow counters) never see lookahead frames.
  * Masking: as a POLICY (CP1) a_B / a_3 and every continuation move are masked first maxima of the teacher scores
    under the evaluation wall mask (M73/M74 teacher-episode convention); as a LABELLER of student states (CP2)
    a_B / a_3 are the unmasked first maxima (M73/M74 aux-label convention), the continuation is masked as in CP1.
  * Every lookahead decision is charged to the budget.
Report-only upper bound v4(T_B) (m65.play_v4 with T_B as base planner): run only if the CP1 budget left after the 24
primary episodes covers it (else cut, reason recorded -- as M65 cut its Stage 1 Easy v4 report).

THIN WRAPPER around research/rsi/m74_gate_teacher.py (sha256 pinned, checked in every process) and through it
m73 / m72 / m70 / m67 / m61 (each pinned by its own parent); oracle_lookahead.py and pickup_meter.py pinned too.

Modes: checks / cp1 / recompute; children: teacher-episode / fresh / veto-test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m74_gate_teacher as m74  # noqa: E402
import m73_poc_teacher as m73  # noqa: E402
import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
import pickup_meter as pm  # noqa: E402
from m58_oracle_relabel import sha256, read_gz, write_gz  # noqa: E402

M74_SHA256 = 'ab7034c314386fd633508b85e7a11a251b6c009535b9e854f9e24f43683b3bfb'
ORACLE_SHA256 = '558d2791420e9a142030deb225fafcd25cbb16a812f91d1c08f97164b3abd73f'
PICKUP_METER_SHA256 = 'dfb37ae84a161aa71659dd1542ab6da8b10be9a9c8bbaf81b76cd8899d635b07'
SHIM_SOURCE_SHA256_FILE = 'oracle_nothreads.c'
PREREGISTRATION = 'T-20261128-232'          # next free ID at commit time (renumbered on conflict)
PREREG_MARK = 'M76 preregistration'
TASK_ID, EXPERIMENT = 'M76', 'E38'
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm76_safe_pickup_teacher_20261209'
M74_DIR = EVIDENCE / 'm74_gate_teacher_20261206'
EASY = 1
TB = 'tb'                                   # M74 variant bound in every M76 process (w = .048)
VETO_H = 60                                 # lookahead decisions per fork (a_B + 59 x T_B)
HIT_RULE = 'alive_drop'
TEACHERS = ('v3m3', 't76')

# ---- seeds (brief; lane B owns 110000-119999; lane A owns 104000-109999 -- never touched)
LANE_B = (110000, 119999)
LANE_A = (104000, 109999)
TEACHER_BLOCK = (110000, 110999)
TEACHER_SEEDS = list(range(110000, 110012))
CHECK_SEEDS = [110500]                      # one pre-prereg T76 pipeline episode (training side, not a CP1 seed)
DEV_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
CAP = 20_000
EP_WORST = CAP + m61.EP_SLACK

# ---- CP1 thresholds (brief verbatim)
CP1_PICK_RATIO = Fraction(130, 100)
CP1_MIN_CLEARS = 11
CP1_DEATH_SLACK = 4
CP1_MIN_ABOVE_SHARE = Fraction(3, 100)
# ---- CP2 thresholds (brief verbatim = M74's)
M72_CONTROL_VAL = {'pickups': 12644, 'clears': 12, 'deaths': 3}
CP2_MIN_PICKUPS, CP2_MIN_CLEARS, CP2_MAX_DEATHS = 14541, 11, 9
UNAMBIGUOUS_REL = Fraction(2, 100)          # G7 2a / brief session rule: > 2 % relative, or >= 1 count for integers

# ---- budgets (brief): M76 <= 15M, <= 3 worker runs, by 2026-12-12 12:00 SGT. Lines set in the preregistration.
TOTAL_BUDGET = 15_000_000
CHECKS_LIMIT = 900_000
# CP1: the brief's line is 2.5M (projection from the pre-prereg pipeline episode: 2.25M). The hard stop adds 0.25M of
# reservation slack (written reason in the preregistration): the budget reserves EP_WORST + the lookahead ceiling for
# every in-flight T76 episode, so with 2 concurrent episodes the 12th T76 reservation would otherwise need the average
# T76 episode to cost <= 186k (measured 167k).
CP1_LINE, CP1_HARD_STOP = 2_500_000, 2_750_000
T76_EP_LOOKAHEAD_CEIL = 300_000             # per T76 CP1 episode (1.9x the pipeline's 155,850); reaching it fails closed
CP2_HARD_STOP, CP3_HARD_STOP = 10_000_000, 2_000_000
CP2_PHASE_LOOKAHEAD_CEIL = 600_000          # per training phase process (CP2 design; see the preregistration)
FIDELITY_MIN = 20
FIDELITY_SEED = 7600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def m74_file_ok():
    return sha256(HERE / 'm74_gate_teacher.py') == M74_SHA256


def pins_ok():
    return {'m74': m74_file_ok(), 'm73': m74.m73_file_ok(), 'm72': m73.m72_file_ok(), 'm70': m72.m70_file_ok(),
            'm67': m70.m67_file_ok(), 'm61': m67.m61_file_ok(),
            'oracle_lookahead': sha256(HERE / 'oracle_lookahead.py') == ORACLE_SHA256,
            'pickup_meter': sha256(HERE / 'pickup_meter.py') == PICKUP_METER_SHA256}


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in json.dumps(e):
            return True
    return False


# ------------------------------------------------------------------ pure rules (tested)
def t76_rule(a_b, a_3, hit):
    """Brief: a_B == a_3 -> a_3; else the fork decides: no hit -> a_B, hit -> a_3. `hit` is ignored (may be None)
    when a_B == a_3 (no fork is made)."""
    if a_b == a_3:
        return a_3
    if hit is None:
        raise ValueError('a_B != a_3 needs a lookahead outcome')
    return a_3 if hit else a_b


def outcome_hit(outcome):
    """A fork outcome is a hit iff the child recorded a hit frame (episode end without a hit = no hit)."""
    return outcome.get('death_frame') is not None


def _rel_margin(value, threshold, higher_is_better=True):
    if threshold == 0:
        return None
    d = (Fraction(value) - Fraction(threshold)) if higher_is_better else (Fraction(threshold) - Fraction(value))
    return d / abs(Fraction(threshold))


def cp1_pass(t, v):
    """Brief CP1 (12 seeds 110000-110011, Stage 1 Easy 20k, same seeds both teachers): T76 pooled pickups >= 1.30 x
    v3-m3; T76 clears >= 11/12; T76 deaths <= v3-m3 deaths + 4; T76 alive share above the line (y < 160) >= 3 %."""
    need_p = CP1_PICK_RATIO * v['pickups']
    share = Fraction(t['alive_above_poc'], t['alive']) if t['alive'] else Fraction(0)
    p1 = t['pickups'] >= need_p
    p2 = t['clears'] >= CP1_MIN_CLEARS
    p3 = t['deaths'] <= v['deaths'] + CP1_DEATH_SLACK
    p4 = share >= CP1_MIN_ABOVE_SHARE
    # G7 2a "unambiguous": every condition clears by > 2 % relative (ratios / shares) or by >= 1 count (integers)
    un = {'pickups': bool(t['pickups'] > need_p * (1 + UNAMBIGUOUS_REL)),
          'clears': bool(t['clears'] >= CP1_MIN_CLEARS + 1),
          'deaths': bool(t['deaths'] <= v['deaths'] + CP1_DEATH_SLACK - 1),
          'above_share': bool(share > CP1_MIN_ABOVE_SHARE * (1 + UNAMBIGUOUS_REL))}
    ok = bool(p1 and p2 and p3 and p4)
    return {'pickups': [t['pickups'], v['pickups']], 'pickup_ratio': float(Fraction(t['pickups'], v['pickups']))
            if v['pickups'] else None, 'pickups_threshold': float(need_p), 'pickups_pass': bool(p1),
            'clears': t['clears'], 'clears_pass': bool(p2),
            'deaths': [t['deaths'], v['deaths']], 'deaths_threshold': v['deaths'] + CP1_DEATH_SLACK,
            'deaths_pass': bool(p3), 'alive_share_above_line': float(share), 'above_pass': bool(p4),
            'pass': ok, 'unambiguous_by_condition': un, 'unambiguous_pass': bool(ok and all(un.values()))}


def cp2_pass(arm_pick, arm_clears, arm_deaths):
    """Brief CP2 (M74's verbatim): ARM pooled val pickups >= 14,541; ARM val clears >= 11/12; ARM pooled val deaths
    <= 9 (96400-96403, vs M72's committed CONTROL children)."""
    return m73.cp2_pass(arm_pick, arm_clears, arm_deaths)


def allowed_seed(kind, seed):
    if seed in SEALED or LANE_A[0] <= seed <= LANE_A[1]:
        return False
    return {'cp1': seed in TEACHER_SEEDS, 'check': seed in CHECK_SEEDS}.get(kind, False)


def lookahead_projection(pipeline, n_episodes=12):
    """CP1 cost projection from the pre-prereg pipeline episode: per-episode decisions + lookahead frames."""
    per = pipeline['frames'] + pipeline['lookahead_frames']
    return {'t76_per_episode': per, 't76_12_episodes': per * n_episodes,
            'v3m3_12_episodes_worst': EP_WORST * n_episodes}


# ------------------------------------------------------------------ T76 (native; labelling process only)
_STATE = {'bound': False}
FORK_LOG = []


def bind():
    """M74 bound to T_B (w = .048) in this process; oracle_lookahead.continuation -> t76_continuation."""
    p = pins_ok()
    if not all(p.values()):
        raise SystemExit(f'pinned driver differs (sha256): {p}')
    m74.bind(TB)
    ol.continuation = t76_continuation
    _STATE['bound'] = True


def _base_step(env, move):
    from native_rl.env import TaiseiEnv as BaseEnv
    return BaseEnv.step(env, (int(move), 0))


def tb_masked(env, obs):
    from native_rl.ppo_v2 import movement_action_mask
    _, s_t, _, _, _ = m73.tpoc_label(env, obs)
    return m73.masked_first_max(s_t, movement_action_mask(obs))


def t76_continuation(env, obs, action, deaths0, hit_rule=HIT_RULE):
    """Child policy for fork_lookahead: decision 1 = `action` (a_B), decisions 2..60 = T_B (masked first max);
    stops at the first hit (oracle_lookahead.is_hit, alive_drop) or when the episode ends."""
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    if hit_rule != HIT_RULE:
        raise ValueError(hit_rule)
    env.cfg.max_frames = env.elapsed + VETO_H + 1          # this copy only: never stop at the episode time limit
    digests, moves, death, frames = [], [], None, 0
    for t in range(1, VETO_H + 1):
        move = int(action) if t == 1 else tb_masked(env, obs)
        obs, _, term, trunc, info = _base_step(env, move)
        frames += 1
        moves.append(move)
        digests.append(int(obs['gameplay_digest']))
        if ol.is_hit(obs, info, deaths0, hit_rule, STATUS_LOST):
            death = t
            break
        if term or info['status'] != STATUS_RUNNING:
            break
    return {'alive': death is None, 'death_frame': death, 'frames': frames,
            'digest_end': digests[-1] if digests else None,
            'digest_seq_sha256': hashlib.sha256(json.dumps(digests).encode()).hexdigest(),
            'moves_sha256': hashlib.sha256(json.dumps(moves).encode()).hexdigest()}


def t76_decide(env, obs, i, masked=True, record=True):
    """T76 at decision state obs (index i): returns (label, a_B, a_3, outcome-or-None)."""
    from native_rl.ppo_v2 import movement_action_mask
    if not _STATE['bound']:
        raise RuntimeError('bind() first')
    a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
    if masked:
        mask = movement_action_mask(obs)
        a_b, a_3 = m73.masked_first_max(s_t, mask), m73.masked_first_max(s3, mask)
    else:
        a_b, a_3 = a_t, a3
    if a_b == a_3:
        return a_3, a_b, a_3, None
    res, cpu, wall = ol.fork_lookahead(env, obs, [a_b], 1, HIT_RULE)
    out = res[a_b]
    hit = outcome_hit(out)
    lab = t76_rule(a_b, a_3, hit)
    if record:
        FORK_LOG.append([int(i), int(a_b), int(a_3), int(hit), out['death_frame'], out['frames'],
                         out['digest_seq_sha256'], out['moves_sha256'], int(g)])
    return lab, a_b, a_3, out


# ------------------------------------------------------------------ child: teacher episode
def cmd_teacher_episode(a):
    """One Stage 1 Easy 20k episode of a teacher as the policy, M74's teacher-episode procedure (torch_ppo.evaluate
    planner path, deterministic; M56 difficulty observer; pickup meter; M73 shadow counters with T_B bound) with
    teacher in {v3m3, t76}. T76 runs single-threaded (oracle_nothreads shim) and forks at a_B != a_3."""
    import m56_normal_gate as m56
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.ppo_v2 import movement_action_mask
    seed = int(a.seed)
    check = allowed_seed('check', seed)
    if a.teacher not in TEACHERS or not (check or allowed_seed('cp1', seed)):
        sys.exit('teacher / seed not allowed')
    if not check and not preregistered():
        sys.exit('CP1 teacher episodes need the M76 preregistration in the ledger')
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    bind()
    prefix = pathlib.Path(a.out_prefix)
    holder = {}
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, EASY, holder)
    meter = pm.EpisodeMeter(keep_decisions=True)
    torch_ppo.TaiseiEnv = pm.make_meter_env(torch_ppo.TaiseiEnv, meter)
    torch_ppo.TaiseiEnv = m73.make_shadow_env(torch_ppo.TaiseiEnv)
    tel = {'mask_intervened': 0, 'gate_true': 0, 'decisions': 0, 'forks': 0, 'vetoes': 0, 'lookahead_frames': 0,
           'tb_label_differs_v3m3': 0, 'executed_tb': 0}
    ceil = int(a.lookahead_ceiling)

    def planner(obs):
        env = holder['env']
        i = tel['decisions']
        tel['decisions'] += 1
        if a.teacher == 'v3m3':
            a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
            act = m73.masked_first_max(s3, movement_action_mask(obs))
            tel['gate_true'] += int(g)
            tel['mask_intervened'] += int(act != a3)
            tel['tb_label_differs_v3m3'] += int(a_t != a3)
            return act
        lab, a_b, a_3, out = t76_decide(env, obs, i, masked=True)
        tel['tb_label_differs_v3m3'] += int(a_b != a_3)
        if out is not None:
            tel['forks'] += 1
            tel['vetoes'] += int(outcome_hit(out))
            tel['lookahead_frames'] += int(out['frames'])
            if tel['lookahead_frames'] > ceil:
                raise RuntimeError(f'lookahead ceiling {ceil} reached (episode fails closed)')
        tel['executed_tb'] += int(lab == a_b)
        return lab

    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=EASY,
                    practice=False, max_frames=CAP)
    trace = []
    t0 = time.time()
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=seed, planner=planner, trace_callback=trace.append)
    m56._stamp_report(prefix, EASY)
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    write_gz(f'{prefix}.report.jsonl.gz', reports)
    pm_s = m70.write_meter(prefix, meter, extra={'kind': 'check' if check else 'cp1', 'teacher': a.teacher,
                                                 'seed': seed})
    write_gz(f'{prefix}.forks.jsonl.gz', FORK_LOG)
    tel['forks_sha256'] = hashlib.sha256(json.dumps(FORK_LOG).encode()).hexdigest()
    tel['wall_s'] = round(time.time() - t0, 1)
    m73.write_shadow(prefix, extra=dict(tel, teacher=a.teacher, seed=seed, shadow_variant=TB, shadow_w=.048))
    r = reports[0]
    print(json.dumps({'teacher': a.teacher, 'seed': seed, 'frames': r['frames'], 'cleared': r.get('cleared'),
                      'deaths': r['deaths'], 'pickups': pm_s['confirmed_item_pickups'],
                      'alive_above_poc': m73.SHADOW['alive_above_poc'], 'forks': tel['forks'],
                      'vetoes': tel['vetoes'], 'lookahead_frames': tel['lookahead_frames'], 'wall_s': tel['wall_s']}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: fresh-process fidelity
def _view(obs):
    p = obs['player']
    return {'logical_frame': int(obs['logical_frame']), 'player_x': float(p[0]), 'player_y': float(p[1]),
            'alive': bool(obs['skill_state'][0]), 'deaths': int(obs['deaths'])}


def _post_ok(obs, row):
    v, t = _view(obs), row['post']
    return all(v[k] == t[k] for k in ('logical_frame', 'player_x', 'player_y', 'alive', 'deaths'))


def replay_trace(env, seed, trace, upto):
    """Plain re-simulation of an episode's executed moves (trace rows) up to decision `upto`; every post state is
    checked against the trace (logical frame, x, y, alive, deaths) -- fail closed."""
    obs, _ = env.reset(seed=seed)
    for i, row in enumerate(trace[:upto]):
        obs, _, _, _, _ = env.step((int(row['movement_action']), 0))
        if not _post_ok(obs, row):
            raise RuntimeError(f'replay post-state mismatch at decision {i}')
    return obs


def cmd_fresh(a):
    """Fidelity: a FRESH plain process (no fork, no shim) resets the seed, replays the parent's executed moves to
    each selected fork state, recomputes a_B / a_3 there and runs t76_continuation in-process; outcome (hit frame,
    frames, digest-sequence sha256, move-sequence sha256) must equal the fork child's."""
    from native_rl.env import EnvConfig, TaiseiEnv
    bind()
    pre = pathlib.Path(a.prefix)
    trace = read_gz(f'{pre}.trace.jsonl.gz')
    forks = {r[0]: r for r in read_gz(f'{pre}.forks.jsonl.gz')}
    idx = [int(x) for x in a.indices.split(',')]
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=EASY,
                    practice=False, max_frames=CAP)
    rows = []
    from native_rl.ppo_v2 import movement_action_mask
    with TaiseiEnv(cfg) as env:                       # one native init per process; reset per state
        for i in idx:
            f = forks[i]
            env.cfg.max_frames = CAP                      # t76_continuation raised it on the previous state
            obs = replay_trace(env, int(a.seed), trace, i)
            a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
            mask = movement_action_mask(obs)
            a_b, a_3 = m73.masked_first_max(s_t, mask), m73.masked_first_max(s3, mask)
            out = t76_continuation(env, obs, a_b, int(obs['deaths']))
            match = (a_b == f[1] and a_3 == f[2] and int(outcome_hit(out)) == f[3] and out['death_frame'] == f[4]
                     and out['frames'] == f[5] and out['digest_seq_sha256'] == f[6] and out['moves_sha256'] == f[7])
            rows.append({'i': i, 'a_b': a_b, 'a_3': a_3, 'hit': int(outcome_hit(out)), 'death_frame': out['death_frame'],
                         'frames': out['frames'], 'digest_seq_sha256': out['digest_seq_sha256'], 'match': bool(match)})
    pathlib.Path(a.out).write_text(json.dumps(rows, sort_keys=True) + '\n')
    print(json.dumps({'n': len(rows), 'matches': sum(r['match'] for r in rows),
                      'frames': sum(r['frames'] for r in rows) + sum(idx)}))
    sys.stdout.flush()
    os._exit(0)


def select_fidelity(forks, n=FIDELITY_MIN, seed=FIDELITY_SEED):
    """>= n fork states: every vetoed fork up to n // 2 (earliest first), the rest uniform among the others
    (random.Random(seed)); sorted by decision index."""
    vet = [r[0] for r in forks if r[3]]
    non = [r[0] for r in forks if not r[3]]
    take_v = vet[:n // 2]
    rng = random.Random(seed)
    k = min(len(non), n - len(take_v))
    take_n = rng.sample(non, k) if k else []
    return sorted(take_v + take_n)


# ------------------------------------------------------------------ child: veto test on a committed known-hit state
def known_hit_state(d=M74_DIR / 'cp1' / 'tb', seeds=range(103000, 103012), back=30):
    """From M74's committed T_B CP1 episodes (trace + shadow rows): the first hit (pre alive, post not alive) whose
    decision i = hit - back is alive, has T_B label != v3-m3 label, and executed the T_B label (mask did not bind)
    -> T_B's own continuation from i reproduces the committed path, so a T76 fork at i must see that hit at
    child step back + 1."""
    for s in seeds:
        pre = pathlib.Path(d) / f's1_{s}'
        if not pathlib.Path(f'{pre}.trace.jsonl.gz').exists():
            continue
        tr = read_gz(f'{pre}.trace.jsonl.gz')
        sh = read_gz(f'{pre}.shadow_rows.jsonl.gz')
        sh = sh[0] if sh and isinstance(sh[0], list) and sh[0] and isinstance(sh[0][0], list) else sh
        for j, r in enumerate(tr):
            if r['pre']['alive'] and not r['post']['alive']:
                i = j - back
                if i < 0:
                    continue
                alive, g, a_t, a3, move = sh[i]
                hits_between = any(tr[k]['pre']['alive'] and not tr[k]['post']['alive'] for k in range(i, j))
                if alive and a_t != a3 and move == a_t and not hits_between:
                    return {'source': str(pathlib.Path(f'{pre}.trace.jsonl.gz').relative_to(HERE)), 'seed': s,
                            'i': i, 'hit_decision': j, 'expected_child_hit_step': j - i + 1, 'a_tb': a_t, 'a_v3m3': a3}
    return None


def cmd_veto_test(a):
    """Shim process: replay M74's committed T_B episode to the known-hit state (post states checked), run t76_decide
    there (one fork): the veto must fire (label = a_3) with the child's hit at the expected step."""
    from native_rl.env import EnvConfig, TaiseiEnv
    import torch
    torch.set_num_threads(1)
    bind()
    k = json.loads(a.state)
    pre = HERE / k['source'].replace('.trace.jsonl.gz', '')
    tr = read_gz(f'{pre}.trace.jsonl.gz')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=EASY,
                    practice=False, max_frames=CAP)
    with TaiseiEnv(cfg) as env:
        obs = replay_trace(env, int(k['seed']), tr, int(k['i']))
        lab, a_b, a_3, out = t76_decide(env, obs, int(k['i']), masked=True, record=False)
        # parent unchanged after the fork: its next step must reproduce the committed post state
        obs2, _, _, _, _ = env.step((int(tr[k['i']]['movement_action']), 0))
        parent_ok = _post_ok(obs2, tr[k['i']])
    res = {'state': k, 'a_b': a_b, 'a_3': a_3, 'label': lab, 'outcome': out,
           'veto_fired': bool(out is not None and outcome_hit(out) and lab == a_3),
           'child_hit_step_matches': bool(out is not None and out['death_frame'] == k['expected_child_hit_step']),
           'parent_unchanged_after_fork': bool(parent_ok), 'frames': int(k['i']) + 1 + (out['frames'] if out else 0)}
    res['pass'] = bool(res['veto_fired'] and res['child_hit_step_matches'] and parent_ok and a_b == k['a_tb']
                       and a_3 == k['a_v3m3'])
    pathlib.Path(a.out).write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, default=str))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _env(a, shim):
    import m58_oracle_relabel as m58
    return m58._env(a.nothreads_shim if shim else None)


def _run(cmd, log, env):
    import m58_oracle_relabel as m58
    return m58._run(cmd, str(log), env=env, timeout=4 * 3600)


def teacher_job(a, bud, teacher, seed, d, ceil):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / f's1_{seed}'
    job = f'{teacher}_s1_{seed}'
    if pathlib.Path(f'{prefix}.shadow.json').exists():
        return
    worst = EP_WORST + (ceil if teacher == 't76' else 0)
    if not bud.reserve(job, worst):
        bud.note({'job': job, 'skipped': 'hard_stop'})
        return
    rc, wall = _run(ME + ['teacher-episode', *_lib(a), '--teacher', teacher, '--seed', str(seed),
                          '--out-prefix', str(prefix), '--lookahead-ceiling', str(ceil)],
                    f'{prefix}.stderr.txt', _env(a, teacher == 't76'))
    used, extra = worst, {}
    if rc == 0:
        rep = read_gz(f'{prefix}.report.jsonl.gz')[0]
        sh = json.loads(pathlib.Path(f'{prefix}.shadow.json').read_text())
        used = int(rep['frames']) + int(sh['lookahead_frames'])
        extra = {'frames': rep['frames'], 'lookahead_frames': sh['lookahead_frames']}
        pathlib.Path(f'{prefix}.stderr.txt').unlink()
    bud.settle(job, used, dict({'job': job, 'rc': rc, 'wall_s': wall}, **extra))
    print(f'{time.strftime("%H:%M:%S")} {job} rc {rc} wall {wall} used {used} total {bud.total()}', flush=True)


def run_pool(jobs, n):
    m72.Pool(n).run(jobs)


def provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'shim_sha256': sha256(a.nothreads_shim),
            'shim_source_sha256': sha256(HERE / SHIM_SOURCE_SHA256_FILE), 'python': sys.version.split()[0],
            'torch': torch.__version__, 'm74_sha256': M74_SHA256, 'm73_sha256': m74.M73_SHA256,
            'm72_sha256': m73.M72_SHA256, 'm70_sha256': m72.M70_SHA256, 'm67_sha256': m70.M67_SHA256,
            'm61_sha256': m67.M61_SHA256, 'oracle_lookahead_sha256': ORACLE_SHA256,
            'pickup_meter_sha256': PICKUP_METER_SHA256,
            'risk_aware_teacher_sha256': sha256(HERE / 'risk_aware_teacher.py'),
            'm76_sha256': sha256(HERE / 'm76_safe_pickup_teacher.py')}


def used_ranges():
    return m74.used_ranges() + [m74.TEACHER_BLOCK, LANE_A]


def seed_scan():
    """M72 / M74 scan rule on the 1,000-block 110000-110999 (every integer under a seed-named key in every evidence
    *.json / *.jsonl except this task's own directory; ledger seed keys; used / forbidden ranges incl. M73 / M74
    blocks and lane A's 104000-109999)."""
    import m64_e29_normal_ppo as m64
    vals, files = m72.evidence_seed_values(skip_prefix='m76_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    blk = TEACHER_BLOCK
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    uo = [u for u in used_ranges() if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': LANE_B[0] <= blk[0] and blk[1] <= LANE_B[1],
            'free': not hits and not lh and not uo}


def _w(path, obj):
    m70._w(path, obj)


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': pins_ok(), 'provenance': provenance(a), 'seed_scan': seed_scan()}
    m74.bind(TB)
    res['tb_bound'] = {'w': m74._BOUND.get('w'), 'gate_min_items': m73.GATE_MIN_ITEMS}
    res['m74_fixture_check_tb'] = m74.fixture_check(m74.M73_FIXTURES)
    res['label_rule_unit'] = {'equal_no_fork': t76_rule(3, 3, None) == 3, 'no_hit_takes_b': t76_rule(5, 3, False) == 5,
                              'hit_takes_3': t76_rule(5, 3, True) == 3}
    kh = known_hit_state()
    res['known_hit_state'] = kh
    _w(out / 'checks.json', res)
    static_ok = (all(res['pins'].values()) and res['seed_scan']['free'] and res['seed_scan']['in_lane_b']
                 and res['m74_fixture_check_tb']['pass'] and all(res['label_rule_unit'].values()) and kh is not None)
    res['static_ok'] = bool(static_ok)
    _w(out / 'checks.json', res)
    if not static_ok or a.static_only:
        print(json.dumps({k: v for k, v in res.items() if k != 'provenance'}, indent=1, default=float))
        return 0 if static_ok else 1
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_LIMIT)
    # (1) veto test on the committed known-hit state
    vt = out / 'veto_test.json'
    if not vt.exists():
        rc, wall = _run(ME + ['veto-test', *_lib(a), '--state', json.dumps(kh), '--out', str(vt)],
                        out / 'veto_test.log', _env(a, True))
        r = json.loads(vt.read_text()) if vt.exists() else {'pass': False, 'rc': rc}
        bud.settle('veto_test', r.get('frames', 0), {'job': 'veto_test', 'rc': rc, 'wall_s': wall})
    res['veto_test'] = json.loads(vt.read_text()) if vt.exists() else {'pass': False}
    # (2) T76 pipeline episode on the check seed (also the cost measurement)
    pdir = out / 'pipeline'
    teacher_job(a, bud, 't76', CHECK_SEEDS[0], pdir, T76_EP_LOOKAHEAD_CEIL)
    pre = pdir / f's1_{CHECK_SEEDS[0]}'
    if pathlib.Path(f'{pre}.shadow.json').exists():
        rep = read_gz(f'{pre}.report.jsonl.gz')[0]
        pk = json.loads(pathlib.Path(f'{pre}.pickups.json').read_text())
        sh = json.loads(pathlib.Path(f'{pre}.shadow.json').read_text())
        forks = read_gz(f'{pre}.forks.jsonl.gz')
        pipe = {'teacher': 't76', 'seed': CHECK_SEEDS[0], 'frames': rep['frames'], 'cleared': bool(rep.get('cleared')),
                'deaths': rep['deaths'], 'pickups': pk['confirmed_item_pickups'], 'alive': sh['alive'],
                'alive_above_poc': sh['alive_above_poc'], 'forks': sh['forks'], 'vetoes': sh['vetoes'],
                'lookahead_frames': sh['lookahead_frames'], 'wall_s': sh['wall_s'],
                'no_fork_when_equal': sh['forks'] == sh['tb_label_differs_v3m3'],
                'fork_log_rows': len(forks)}
        res['pipeline_episode'] = pipe
        res['cp1_projection'] = lookahead_projection(pipe)
        # (3) fresh-process fidelity on >= 20 fork states
        idx = select_fidelity(forks)
        fo = out / 'fidelity.json'
        if not fo.exists() and len(idx) >= FIDELITY_MIN:
            rc, wall = _run(ME + ['fresh', *_lib(a), '--prefix', str(pre), '--seed', str(CHECK_SEEDS[0]),
                                  '--indices', ','.join(map(str, idx)), '--out', str(fo)],
                            out / 'fidelity.log', _env(a, False))
            used = sum(idx) + sum(r[5] for r in forks if r[0] in set(idx))
            bud.settle('fidelity', used, {'job': 'fidelity', 'rc': rc, 'wall_s': wall})
        rows = json.loads(fo.read_text()) if fo.exists() else []
        res['fidelity'] = {'indices': idx, 'n': len(rows), 'matches': sum(r['match'] for r in rows),
                           'vetoed_in_sample': sum(r['hit'] for r in rows),
                           'pass': bool(len(rows) >= FIDELITY_MIN and all(r['match'] for r in rows))}
    else:
        res['pipeline_episode'] = {'failed': True}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['all_pass'] = bool(static_ok and res['veto_test'].get('pass') and res.get('fidelity', {}).get('pass')
                           and res['pipeline_episode'].get('no_fork_when_equal'))
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('provenance',)}, indent=1, default=float)[:8000])
    return 0


# ------------------------------------------------------------------ CP1
def teacher_summary(d, teacher):
    """M73's per-teacher summary + M76 fork counters (from the shadow files)."""
    m73.TEACHER_SEEDS = list(TEACHER_SEEDS)
    s = m73.teacher_summary(d, teacher)
    if s is None:
        return None
    tot = {k: 0 for k in ('forks', 'vetoes', 'lookahead_frames', 'executed_tb', 'tb_label_differs_v3m3', 'decisions')}
    for seed in TEACHER_SEEDS:
        sh = json.loads(pathlib.Path(f'{pathlib.Path(d) / f"s1_{seed}"}.shadow.json').read_text())
        for k in tot:
            tot[k] += int(sh.get(k, 0))
    s.update(tot)
    s['veto_rate'] = tot['vetoes'] / tot['forks'] if tot['forks'] else None
    s['fork_share_of_decisions'] = tot['forks'] / tot['decisions'] if tot['decisions'] else None
    s['above_poc_pickups'] = s['y_band'].get('above_poc', 0)
    s['below_poc_pickups'] = s['y_band'].get('below_poc', 0)
    return s


def cp1_compute(out):
    out = pathlib.Path(out)
    s = {t: teacher_summary(out / 'cp1' / t, t) for t in TEACHERS}
    if any(v is None for v in s.values()):
        return s, {'pass': False, 'reason': 'incomplete (infrastructure failure or budget stop)'}
    g = cp1_pass(s['t76'], s['v3m3'])
    g['difficulty_ok'] = all(v['difficulty_ok'] for v in s.values())
    g['bombs'] = {t: s[t]['bombs'] for t in TEACHERS}
    if not g['difficulty_ok']:
        g['pass'], g['unambiguous_pass'], g['reason'] = False, False, 'difficulty check failed'
    return s, g


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M76 preregistration in the ledger')
    bind()
    out = pathlib.Path(a.out_dir)
    bud = m67.Budget(out / 'cp1' / 'budget.json', 0, CP1_HARD_STOP)
    ceil = T76_EP_LOOKAHEAD_CEIL
    t0 = time.time()
    # t76 first (longest), interleaved with v3m3
    jobs = [lambda s=s: teacher_job(a, bud, 't76', s, out / 'cp1' / 't76', ceil) for s in TEACHER_SEEDS]
    jobs += [lambda s=s: teacher_job(a, bud, 'v3m3', s, out / 'cp1' / 'v3m3', ceil) for s in TEACHER_SEEDS]
    run_pool(jobs, a.nproc)
    _w(out / 'cp1' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a)})
    return cp1_finalize(out)


def cp1_finalize(out):
    out = pathlib.Path(out)
    s, g = cp1_compute(out)
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'cp1': g, 'teachers': s,
           'seeds': TEACHER_SEEDS, 'decisions_cp1': sum(bud['charged'].values()),
           'failed_jobs': [j for j in bud['jobs'] if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in bud['jobs'] if 'skipped' in j]}
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({'cp1': g, 'decisions_cp1': res['decisions_cp1']}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ recompute
def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if (out / n).exists() and sha256(out / n) != d]
    res = {'manifest_mismatches': bad}
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        _, g = cp1_compute(out)
        res['cp1_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp1']
        res['cp1_pass'] = g['pass']
    print(json.dumps(res, default=float))
    return 0 if not bad and res.get('cp1_reproduced', True) else 1


def write_manifest(out, name='SHA256SUMS'):
    m70.write_manifest(out, name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('checks', 'cp1'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--static-only', action='store_true')
    s = sub.add_parser('teacher-episode')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--teacher', required=True, choices=TEACHERS)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s.add_argument('--lookahead-ceiling', type=int, default=T76_EP_LOOKAHEAD_CEIL)
    s = sub.add_parser('fresh')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--prefix', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--indices', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('veto-test')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--state', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('recompute')
    s.add_argument('evidence_dir', nargs='?', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'cp1': cmd_cp1, 'teacher-episode': cmd_teacher_episode, 'fresh': cmd_fresh,
            'veto-test': cmd_veto_test, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
