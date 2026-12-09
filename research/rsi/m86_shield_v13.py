#!/usr/bin/env python3
"""M86 (G6 LONG, lane B): M81's test-time TTI shield with v1.3 sliding-window laser hazards, Stage 3 Easy at 20k.

Brief claude/taisei-rsi-worker-brief-20261209-g.md task M86 (rank 2, supervisor Cycle 52).
H86: M81's remaining Stage 3 deaths shift to bullet+laser because the shield's TTI treats lasers as static; M79 showed
v1.3 (sliding window, physical point correspondence) beats v1.1 on misses and false alarms on fresh states. Using v1.3
laser hazards inside the shield lengthens Stage 3 survival.

Arms (E28r children = M63 committed models, deterministic argmax, wall mask on, skills NONE, the M81 episode harness
torch_ppo.evaluate with TSKILL3 v1 installed by m54._install):
  SHIELD-v1  = M81 exactly: m81_tti_shield.ShieldGuard(h* = 30) over research/rsi/tti_shield.py (sha256 pinned
               1ceaa6d4..., byte-identical to M81's preregistration commit 93d95acd).
  SHIELD-v13 = the same pure rule tti_shield.shield_action(x', masked_logits, chosen, 30) where x' is the policy's own
               input vector x with ONLY its 18 time-to-impact entries x[552:570] replaced by the TSKILL3 v1.3 entries
               computed from the SAME snapshot the policy observed (obs_tskill3.tskill3_block(snapshot,
               schema=SCHEMA_V13, velocity_mode='exported')[6:24], cast to float32 like the v1 block). The policy still
               consumes its unchanged v1 observation.
Written interpretation (fixed before any data): the v1.3 block is computed with velocity_mode='exported' (v1's bullet
velocities; an explicit argument tskill3_block already supports) so that the ONLY difference to SHIELD-v1 is the laser
hazard model (v1.3 sliding window with Taisei's collision radius). With v1.3's default 'fd_nomove' the bullet hazards of
PFLAG_NOMOVE bullets would also change, and SHIELD-v13 would not equal SHIELD-v1 on no-laser states, which the brief's
step 0 requires.

Step 0 (fail closed, before the preregistration; `checks` mode):
  (a) tti_shield.py sha256 = TTI_SHIELD_SHA256 (pinned; also asserted at run time in every episode process);
  (b) v1.3 uses only the current snapshot: the v1.3 TTI is computed inside the environment's reset/step from
      env.prev (the snapshot whose v1 block the policy consumes) by obs_tskill3.tskill3_block with no prev_snapshot,
      no fork, no future frame, no oracle (AST-checked in the tests); at every decision the guard asserts that the
      policy's captured input x[552:570] equals the v1 block cached for that same observation (same snapshot);
  (c) SHIELD-v13 = SHIELD-v1 bit-for-bit on states with no collision-active laser segment: on a pipeline episode
      (check seed 118500, Stage 3 Easy, SHIELD-v13 arm) every no-laser decision has v1.3 TTI == v1 TTI (float32,
      exactly) and the v13 shield action == the v1 shield action; a committed fixture of those states is re-checked
      offline by the tests;
  (d) the M86 SHIELD-v1 harness reproduces M81's committed CP2 episode (e28r_s3ppo_of_48500, seed 115000, 10k cap,
      SHIELD h = 30) exactly: trace rows, shield rows and final digest (identity check; replays a committed episode).
CP1 (<= 2.5M): fresh 118000-118015, Stage 3 Easy 20k, both arms, same seeds, 3 children; report Stage 1 Normal 20k
  118100-118107 both arms. PASS (all): SHIELD-v13 arm-mean 20k value >= 1.05 x SHIELD-v1; >= 2/3 children improve; no
  child < 0.97 x; Bombs 0; SHIELD-v13 override rate <= 8 % of alive decisions (pooled Stage 3); SHIELD-v13 stay share
  not > SHIELD-v1 stay share + 0.10 (pooled Stage 3 alive decisions).
CP2 (<= 3.5M, only on an unambiguous CP1 pass): dev 42152-42167, both arms Stage 3 Easy 20k; SHIELD-v13 also Stage 1
  Easy 20k guard + Stage 1 Normal 20k report. SUPPORTED iff dev S3 arm-mean 20k value SHIELD-v13 >= 1.05 x SHIELD-v1
  AND Easy guard >= 47/48 clears with <= 24 deaths. FALSIFIED: CP1 FAIL or CP2 ratio < 1.00. Else INDETERMINATE.
Episode value at a 20k cap: alive frames, a clear counts 20,000 (clear-as-cap, QA-15). Report: Stage 3 clears per arm,
10k-truncated value (10,000 if the episode lasted >= 10,000 decisions, else alive frames; comparable to M81 CP3),
deaths by class (m7 classify_fatal, laser-proximate share), override rate, action-change rate, stay share.

Modes: episode (native child) / checks / m86-cp1 / m86-cp2 (runner entries, one child per job) / collect / recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import tti_shield  # noqa: E402  (pure, pinned)
import m81_tti_shield as m81  # noqa: E402  (pure at import)

TASK_ID = 'M86'
PREREG_MARK = 'M86 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm86_shield_v13_20261210'
M63_DIR, M81_DIR = m81.M63_DIR, m81.OUT_DIR
E28R = m81.E28R
TTI_SHIELD_SHA256 = '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd'   # = 93d95acd (M81 prereg)
H_STAR = 30
ARMS = ('v1', 'v13')
CP1_S3 = list(range(118000, 118016))
CP1_N = list(range(118100, 118108))
CHECK_SEED = 118500
BLOCK = (118000, 118999)
CP2_DEV = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
IDENTITY = ('e28r_s3ppo_of_48500', 115000)          # M81 CP2 committed SHIELD episode (10k cap)
CAP, CAP10, EP_SLACK = 20_000, 10_000, 15
CP1_RATIO, CP1_FLOOR, CP1_MIN_IMPROVED = Fraction(105, 100), Fraction(97, 100), 2
MAX_OVERRIDE, MAX_STAY_DELTA = Fraction(8, 100), Fraction(10, 100)
CP2_RATIO, EASY_MIN_CLEARS, EASY_MAX_DEATHS = Fraction(105, 100), 47, 24
CP1_HARD_STOP, CP2_HARD_STOP, M86_BUDGET = 2_500_000, 3_500_000, 6_000_000
UNAMBIGUOUS_REL = Fraction(2, 100)
STAY = 0
TTI_LO, TTI_HI = tti_shield.TTI_OFFSET, tti_shield.TTI_OFFSET + 18
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
read_gz, write_gz = m81.read_gz, m81.write_gz


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_pin():
    if sha256(HERE / 'tti_shield.py') != TTI_SHIELD_SHA256:
        raise RuntimeError('tti_shield.py changed (sha256 pin)')


# ------------------------------------------------------------------ pure: values and rules
def value20(rep):
    """Clear-as-cap at the 20k cap (QA-15): 20,000 if cleared, else alive frames."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def value10(ep):
    """10k-truncated value (report; M81 CP3 rule): 10,000 if the episode lasted >= 10,000 decisions, else alive frames."""
    return CAP10 if int(ep['decisions']) >= CAP10 else int(ep['report']['alive_frames'])


def bombs(rep):
    return m81.bombs(rep)


def arm_stats(values):
    """values: {child: {'v1': [...], 'v13': [...]}} -> per-child means, arm means, ratios, improved count."""
    means = {c: {a: Fraction(sum(v[a]), len(v[a])) for a in ARMS} for c, v in values.items()}
    arm = {a: sum(m[a] for m in means.values()) / len(means) for a in ARMS}
    ratio = {c: m['v13'] / m['v1'] for c, m in means.items()}
    return means, arm, ratio, sum(1 for r in ratio.values() if r > 1)


def cp1_rule(values, bombs_total, mech):
    """values: {child: {'v1': [16 S3 20k values], 'v13': [...]}}; bombs_total: all CP1 episodes; mech: pooled Stage 3
    {'v1': {'alive_decisions', 'stay', 'overrides'}, 'v13': {...}}."""
    means, arm, ratio, improved = arm_stats(values)
    ov = Fraction(mech['v13']['overrides'], mech['v13']['alive_decisions'])
    st = {a: Fraction(mech[a]['stay'], mech[a]['alive_decisions']) for a in ARMS}
    c = {'arm_ratio': arm['v13'] >= CP1_RATIO * arm['v1'], 'improved': improved >= CP1_MIN_IMPROVED,
         'floor': all(r >= CP1_FLOOR for r in ratio.values()), 'bombs': bombs_total == 0,
         'override_rate': ov <= MAX_OVERRIDE, 'stay_share': st['v13'] - st['v1'] <= MAX_STAY_DELTA}
    un = {'arm_ratio': arm['v13'] > CP1_RATIO * arm['v1'] * (1 + UNAMBIGUOUS_REL),
          'improved': improved >= CP1_MIN_IMPROVED + 1,
          'floor': all(r > CP1_FLOOR * (1 + UNAMBIGUOUS_REL) for r in ratio.values()), 'bombs': bombs_total == 0,
          'override_rate': ov < MAX_OVERRIDE * (1 - UNAMBIGUOUS_REL),
          'stay_share': st['v13'] - st['v1'] < MAX_STAY_DELTA * (1 - UNAMBIGUOUS_REL)}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'arm_mean': arm, 'arm_ratio': arm['v13'] / arm['v1'],
            'child_means': means, 'child_ratio': ratio, 'improved': improved, 'bombs': bombs_total,
            'override_rate_v13': ov, 'stay_share': st, 'stay_delta': st['v13'] - st['v1']}


def cp2_rule(values, easy, cp1_pass):
    """values: {child: {'v1': [16 dev S3 20k values], 'v13': [...]}}; easy: SHIELD-v13 Stage 1 Easy guard
    {'clears', 'deaths', 'episodes'}. SUPPORTED iff v13 arm mean >= 1.05 x v1 AND Easy >= 47/48, deaths <= 24.
    FALSIFIED iff CP1 FAIL or ratio < 1.00. Else INDETERMINATE."""
    means, arm, ratio, improved = arm_stats(values)
    r = arm['v13'] / arm['v1']
    c = {'arm_ratio': arm['v13'] >= CP2_RATIO * arm['v1'], 'easy_clears': easy['clears'] >= EASY_MIN_CLEARS,
         'easy_deaths': easy['deaths'] <= EASY_MAX_DEATHS}
    falsified = (not cp1_pass) or r < 1
    verdict = 'FALSIFIED' if falsified else ('SUPPORTED' if all(c.values()) else 'INDETERMINATE')
    return {'conditions': c, 'verdict': verdict, 'arm_mean': arm, 'arm_ratio': r, 'child_means': means,
            'child_ratio': ratio, 'improved': improved, 'easy': easy}


def no_laser_identity(rows):
    """Step 0 (c) on guard rows of a SHIELD-v13 episode: rows [move, a13, over13, t_chosen13, t_new13, has_laser,
    a1, tti_differs]. Returns counts; pass iff every no-laser row has tti_differs == 0 and a13 == a1."""
    nl = [r for r in rows if not r[5]]
    bad_tti = sum(1 for r in nl if r[7])
    bad_act = sum(1 for r in nl if r[1] != r[6])
    las = [r for r in rows if r[5]]
    return {'decisions': len(rows), 'no_laser': len(nl), 'no_laser_tti_mismatch': bad_tti,
            'no_laser_action_mismatch': bad_act, 'laser': len(las),
            'laser_tti_differs': sum(1 for r in las if r[7]), 'laser_action_differs': sum(1 for r in las if r[1] != r[6]),
            'pass': bool(nl) and bad_tti == 0 and bad_act == 0}


def shield_pair(f):
    """Fixture row {'x_tti1': [18], 'x_tti13': [18], 'masked_logits': [...], 'chosen': a} -> (v1 action, v13 action)."""
    lg = [float('-inf') if v is None else v for v in f['masked_logits']]
    x1 = [0.0] * TTI_LO + list(f['x_tti1'])
    x13 = [0.0] * TTI_LO + list(f['x_tti13'])
    return (tti_shield.shield_action(x1, lg, f['chosen'], H_STAR)[0],
            tti_shield.shield_action(x13, lg, f['chosen'], H_STAR)[0])


def mech_of(trace):
    """m81.trace_mechanism of one trace (rows [action, action_before_guard, override, pre_alive, post_alive, deaths])
    plus overrides on alive decisions."""
    m = m81.trace_mechanism(trace)
    m['alive_overrides'] = sum(1 for r in trace if r[2] and r[3])
    return m


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in e.get('intervention', ''):
                return e['event_id']
    return None


def measurement_status(cp):
    """Status of this task's measurement event for checkpoint cp ('CP1'), or None."""
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            m = e.get('metrics') or {}
            if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == cp:
                return e.get('status')
    return None


def seed_scan86():
    """M72 / M74 / M76 / M77 / M79 / M81 scan rule on the block 118000-118999 (evidence seed-keyed integers except this
    task's dir, ledger seed keys, used / forbidden ranges incl. lane A 104000-109999 and lane B's used blocks)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    import m77_laser_tti as m77
    vals, files = m72.evidence_seed_values(skip_prefix='m86_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    blk = BLOCK
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    used = m77.used_ranges() + [(112000, 112999), (113000, 113999), (114000, 114999), (115000, 115999),
                                (116000, 116999), (117000, 117999)]
    uo = [u for u in used if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': 110000 <= blk[0] and blk[1] <= 119999, 'free': not hits and not lh and not uo}


# ------------------------------------------------------------------ run-time: v1.3 TTI from the observed snapshot
class _V13:
    cache = []      # (obs, tti1 float32 list (the policy's v1 block entries), tti13 float32 list, n laser segments)


def tti_v13_of(snapshot):
    """The 18 TSKILL3 v1.3 time-to-impact entries of ONE snapshot (current only: no prev_snapshot, no fork, no future
    frame, no oracle), float32 like the policy's v1 block; plus the number of collision-active laser segments."""
    import numpy as np
    from native_rl import obs_tskill3 as t3
    blk = t3.tskill3_block(snapshot, schema=t3.SCHEMA_V13, velocity_mode='exported')
    tti = np.asarray(blk, dtype=np.float32)[6:24]
    return [float(v) for v in tti], len(t3.laser_segments(snapshot[1]))


def install_v13():
    """After m54._install() (TSKILL3 v1): wrap the patched TaiseiEnv so every reset / step also stores, for the returned
    observation, the v1 block entries the policy will consume (looked up in e23's cache) and the v1.3 entries of the same
    snapshot env.prev."""
    import e23_tskill3_aux as e23
    from native_rl import torch_ppo
    base = torch_ppo.TaiseiEnv

    def remember(obs, snapshot):
        blk = None
        for o, b in reversed(e23._T3.cache):
            if o is obs:
                blk = b
                break
        if blk is None:
            raise RuntimeError('no TSKILL3 v1 block cached for this observation')
        t13, nseg = tti_v13_of(snapshot)
        _V13.cache.append((obs, [float(v) for v in blk[6:24]], t13, nseg))
        del _V13.cache[:-6]

    class V13Env(base):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            remember(obs, self.prev)
            return obs, info

        def step(self, action):
            out = super().step(action)
            remember(out[0], self.prev)
            return out
    torch_ppo.TaiseiEnv = V13Env


class ShieldGuardV13(m81.ShieldGuard):
    """SHIELD-v13: m81.ShieldGuard's checks, then the pure shield on the policy's x with x[552:570] replaced by the
    v1.3 entries of the same snapshot. Rows: [move, a13, over13, t_chosen13, t_new13, has_laser, a1, tti_differs]."""
    def __call__(self, obs, move):
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
        if int(lg.argmax(dim=1).item()) != int(move):
            raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
        ent = next((e for e in reversed(_V13.cache) if e[0] is obs), None)
        if ent is None:
            raise RuntimeError('guard: no v1.3 entry for this observation (fail closed)')
        _, t1, t13, nseg = ent
        x = self.cap.x[0].tolist()
        if x[TTI_LO:TTI_HI] != t1:
            raise RuntimeError('guard: policy input TTI != cached v1 block of the same snapshot (fail closed)')
        x13 = x[:TTI_LO] + list(t13) + x[TTI_HI:]
        lgl = lg[0].tolist()
        a, over, info = tti_shield.shield_action(x13, lgl, int(move), self.h)
        a1 = tti_shield.shield_action(x, lgl, int(move), self.h)[0]
        self.rows.append([int(move), int(a), int(over), info.get('t_chosen'), info.get('t_new'), int(nseg > 0),
                          int(a1), int(t13 != t1)])
        if getattr(self, 'fixture', None) is not None and len(self.fixture) < 4000:
            self.fixture.append({'x_tti1': t1, 'x_tti13': t13, 'masked_logits': [None if v == float('-inf') else v
                                                                                  for v in lgl],
                                 'chosen': int(move), 'has_laser': int(nseg > 0), 'a1': int(a1), 'a13': int(a)})
        return int(a)


def cmd_episode(a):
    """One episode of an E28r child through torch_ppo.evaluate (the M81 / M54 harness), arm SHIELD-v1 or SHIELD-v13."""
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pin()
    m81._single_thread()
    m54._install()
    seed = int(a.seed)
    if seed in SEALED:
        sys.exit('sealed seed')
    allowed = (BLOCK[0] <= seed <= BLOCK[1] or (a.dev and seed in CP2_DEV and measurement_status('CP1') == 'succeeded')
               or (a.identity and (a.cand, seed) == IDENTITY and a.arm == 'v1'))
    if not allowed:
        sys.exit('M86 episodes: lane-B block 118000-118999; dev seeds only after a passed CP1; identity check only')
    if a.cand not in E28R or sha256(a.model) != m81.committed_sha(M63_DIR / 'SHA256SUMS', f'{a.cand}/model.pt'):
        sys.exit('model sha256 mismatch')
    cap = CAP10 if a.identity else CAP
    diff = int(a.difficulty) if a.difficulty else (1 if a.stage == 3 else 2)
    if a.arm == 'v13':
        install_v13()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage, difficulty=diff,
                    practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])
    orig = torch_ppo.load_policy
    holder = {'g': None}

    def load(path, device):
        model, meta = orig(path, device)
        holder['cap'] = m81.Capture(model)
        return model, meta
    torch_ppo.load_policy = load
    fixture = [] if a.fixture else None

    class G:
        def __call__(self, obs, move):
            if holder['g'] is None:
                holder['g'] = (ShieldGuardV13 if a.arm == 'v13' else m81.ShieldGuard)(holder['cap'], H_STAR)
                holder['g'].fixture = fixture
            return holder['g'](obs, move)
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, a.model, episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=G())
    rep = dict(reps[0])
    import m7_stage3_lasers as m7
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    rows = holder['g'].rows if holder['g'] is not None else []
    res = {'cand': a.cand, 'arm': a.arm, 'h': H_STAR, 'stage': a.stage, 'difficulty': diff, 'seed': seed, 'cap': cap,
           'report': rep, 'decisions': len(trace), 'overrides': sum(r[2] for r in trace),
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal, 'model_sha256': sha256(a.model),
           'tti_shield_sha256': TTI_SHIELD_SHA256, 'mechanism': mech_of(trace)}
    if a.arm == 'v13':
        res['v13'] = no_laser_identity(rows)
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    write_gz(f'{prefix}.shield.jsonl.gz', rows)
    if fixture is not None:
        write_gz(f'{prefix}.fixture.jsonl.gz', fixture)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}, default=str))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
Budget, pool_run, _run, _lib = m81.Budget, m81.pool_run, m81._run, m81._lib


def episode_cmd(a, cand, stage, seed, arm, prefix, difficulty=None, dev=False, identity=False, fixture=False):
    cmd = ME + ['episode', *_lib(a), '--cand', cand, '--model', str(M63_DIR / cand / 'model.pt'), '--stage',
                str(stage), '--seed', str(seed), '--arm', arm, '--out-prefix', str(prefix)]
    if difficulty:
        cmd += ['--difficulty', str(difficulty)]
    if dev:
        cmd.append('--dev')
    if identity:
        cmd.append('--identity')
    if fixture:
        cmd.append('--fixture')
    return cmd


def run_episodes(a, out, bud, specs, report_only=()):
    """specs: [(group, cand, stage, difficulty, seed, arm, dev)] in priority order. Episodes whose group is in
    report_only are cut (not failed) when the budget cannot reserve them."""
    cut = []

    def job(group, cand, stage, diff, seed, arm, dev):
        key = f'{group}_{cand}_{arm}_{seed}'
        prefix = out / group / cand / arm / str(seed)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = CAP + EP_SLACK
        if not bud.reserve(key, worst):
            if group in report_only:
                cut.append(key)
                return
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, cand, stage, seed, arm, prefix, difficulty=diff, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = pool_run([lambda s=s: job(*s) for s in specs], a.nproc)
    return errs, cut


def cp1_specs(cand):
    s = [('s3', cand, 3, 1, x, arm, False) for x in CP1_S3 for arm in ARMS]
    s += [('s1n', cand, 1, 2, x, arm, False) for x in CP1_N for arm in ARMS]
    return s


def cp2_specs(cand):
    s = [('s3', cand, 3, 1, x, arm, True) for x in CP2_DEV for arm in ARMS]
    s += [('s1e', cand, 1, 1, x, 'v13', True) for x in CP2_DEV]
    s += [('s1n', cand, 1, 2, x, 'v13', True) for x in CP2_DEV]
    return s


def cmd_runner(a, cp):
    """Runner entry (fan-out, run_job.py): one child's CP episodes, both arms in the same job (same CPU); budget = a
    third of the checkpoint line; Stage 1 Normal report episodes are cut first."""
    if prereg_id() is None:
        sys.exit('M86 checkpoints need the M86 preregistration in the ledger')
    if cp == 'cp2' and measurement_status('CP1') != 'succeeded':
        sys.exit('CP2 needs a passed CP1 measurement event')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    limit = (CP1_HARD_STOP if cp == 'cp1' else CP2_HARD_STOP) // 3
    bud = Budget(out / f'budget_{a.cand}.json', limit)
    specs = cp1_specs(a.cand) if cp == 'cp1' else cp2_specs(a.cand)
    errs, cut = run_episodes(a, out, bud, specs, report_only=('s1n',))
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps({'cand': a.cand, 'errors': errs,
                                                                           'cut_by_budget': cut}) + '\n')
    return 1 if errs else 0


def _ep(out, group, c, arm, s):
    p = out / group / c / arm / f'{s}.json'
    return json.loads(p.read_text()) if p.exists() else None


def _pool_mech(eps):
    tot = {}
    for e in eps:
        for k, v in e['mechanism'].items():
            tot[k] = tot.get(k, 0) + v
    tot['action_change_rate'] = round(tot['action_changes'] / max(1, tot['alive_pairs']), 4) if tot else None
    tot['stay_share'] = round(tot['stay'] / max(1, tot['alive_decisions']), 4) if tot else None
    return tot


def _fatal(eps):
    f = {}
    for e in eps:
        for k, v in (e.get('fatal') or {}).items():
            if isinstance(v, int):
                f[k] = f.get(k, 0) + v
    f['laser_proximate_share'] = round((f.get('laser_proximate', 0) + f.get('both', 0)) /
                                       max(1, f.get('fatal_transitions', 0)), 4)
    return f


def _report(eps):
    return {'episodes': len(eps), 'clears': sum(int(bool(e['report']['cleared'])) for e in eps),
            'deaths': sum(int(e['report'].get('deaths', 0)) for e in eps),
            'mean_value20': round(sum(value20(e['report']) for e in eps) / max(1, len(eps)), 2),
            'mean_value10': round(sum(value10(e) for e in eps) / max(1, len(eps)), 2),
            'bombs': sum(bombs(e['report']) for e in eps), 'overrides': sum(e['overrides'] for e in eps),
            'decisions': sum(e['decisions'] for e in eps), 'fatal': _fatal(eps), 'mechanism': _pool_mech(eps)}


def cp1_compute(out_dir):
    out = pathlib.Path(out_dir) / 'cp1'
    values, s3eps, bombs_total, per_child = {}, {a: [] for a in ARMS}, 0, {}
    for c in E28R:
        values[c] = {}
        for arm in ARMS:
            eps = [_ep(out, 's3', c, arm, s) for s in CP1_S3]
            if any(e is None for e in eps):
                return {'verdict': 'INCOMPLETE', 'decisions': None}
            values[c][arm] = [value20(e['report']) for e in eps]
            s3eps[arm] += eps
            bombs_total += sum(bombs(e['report']) for e in eps)
            per_child.setdefault(c, {})[arm] = _report(eps)
    normal = {}
    for c in E28R:
        for arm in ARMS:
            eps = [e for e in (_ep(out, 's1n', c, arm, s) for s in CP1_N) if e is not None]
            bombs_total += sum(bombs(e['report']) for e in eps)
            normal.setdefault(c, {})[arm] = _report(eps) if eps else None
    mech = {arm: {'alive_decisions': sum(e['mechanism']['alive_decisions'] for e in s3eps[arm]),
                  'stay': sum(e['mechanism']['stay'] for e in s3eps[arm]),
                  'overrides': sum(e['mechanism']['alive_overrides'] for e in s3eps[arm])} for arm in ARMS}
    rule = cp1_rule(values, bombs_total, mech)
    v13id = {}
    for e in s3eps['v13']:
        for k, v in (e.get('v13') or {}).items():
            if isinstance(v, int) and not isinstance(v, bool):
                v13id[k] = v13id.get(k, 0) + v
    bud = _budget(out)
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'values': values,
            'stage3': {arm: _report(s3eps[arm]) for arm in ARMS}, 'stage3_per_child': per_child,
            'normal_report': normal, 'v13_laser_stats_stage3': v13id, 'decisions': bud['decisions'],
            'runners': bud.get('runners'), 'cut_by_budget': bud.get('cut')}


def cp2_compute(out_dir, cp1_pass):
    out = pathlib.Path(out_dir) / 'cp2'
    values, s3eps, per_child = {}, {a: [] for a in ARMS}, {}
    easy_eps, normal_eps = [], []
    for c in E28R:
        values[c] = {}
        for arm in ARMS:
            eps = [_ep(out, 's3', c, arm, s) for s in CP2_DEV]
            if any(e is None for e in eps):
                return {'verdict': 'INCOMPLETE', 'decisions': None}
            values[c][arm] = [value20(e['report']) for e in eps]
            s3eps[arm] += eps
            per_child.setdefault(c, {})[arm] = _report(eps)
        ee = [_ep(out, 's1e', c, 'v13', s) for s in CP2_DEV]
        if any(e is None for e in ee):
            return {'verdict': 'INCOMPLETE', 'decisions': None}
        easy_eps += ee
        normal_eps += [e for e in (_ep(out, 's1n', c, 'v13', s) for s in CP2_DEV) if e is not None]
    easy = {'clears': sum(int(bool(e['report']['cleared'])) for e in easy_eps),
            'deaths': sum(int(e['report'].get('deaths', 0)) for e in easy_eps), 'episodes': len(easy_eps)}
    rule = cp2_rule(values, easy, cp1_pass)
    bud = _budget(out)
    return {'rule': rule, 'verdict': rule['verdict'], 'values': values,
            'stage3': {arm: _report(s3eps[arm]) for arm in ARMS}, 'stage3_per_child': per_child,
            'easy_guard': _report(easy_eps), 'normal_report_v13': _report(normal_eps) if normal_eps else None,
            'bombs': sum(bombs(e['report']) for e in s3eps['v1'] + s3eps['v13'] + easy_eps + normal_eps),
            'decisions': bud['decisions'], 'runners': bud.get('runners'), 'cut_by_budget': bud.get('cut')}


def _budget(out):
    p = out / 'budget.json'
    if not p.exists():
        return {'decisions': None}
    b = json.loads(p.read_text())
    return {'decisions': sum(b['charged'].values()), 'runners': b.get('runners'), 'cut': b.get('cut')}


def cmd_collect(a):
    """Copy the committed runner outputs of job <job_id> (manifests checked) into the evidence dir and compute."""
    import shutil
    cp = a.cp
    res_root = pathlib.Path(a.results_dir) / a.job_id
    out = pathlib.Path(a.out_dir) / cp
    charged, jobs, runners, cut = {}, [], {}, []
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / cp
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            m = json.loads(b.read_text())
            charged.update(m['charged'])
            jobs += m['jobs']
        summ = d / f'{cp}_summary.json'
        if summ.exists():
            cut += json.loads(summ.read_text()).get('cut_by_budget', [])
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'jobs': jobs, 'runners': runners, 'cut': cut},
                                                indent=1, sort_keys=True) + '\n')
    res = cp1_compute(a.out_dir) if cp == 'cp1' else cp2_compute(a.out_dir, _cp1_pass(a.out_dir))
    (out / f'{cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    if 'rule' in res:
        print(json.dumps(res['rule'], default=str, indent=1))
    return 0


def _cp1_pass(out_dir):
    r = cp1_compute(out_dir)
    return bool(r.get('rule', {}).get('pass'))


def cmd_checks(a):
    """Step 0 (local, before the preregistration): pin, seed scan, identity check vs M81, no-laser fixture episode."""
    check_pin()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'tti_shield_sha256': sha256(HERE / 'tti_shield.py'), 'pin_ok': True, 'seed_scan': seed_scan86()}
    bud = Budget(out / 'budget.json', 60_000)
    # (d) identity: M86's SHIELD-v1 harness = M81's committed CP2 episode (10k cap)
    c, s = IDENTITY
    pre = out / 'identity' / f'{c}_{s}'
    if not pathlib.Path(f'{pre}.json').exists():
        if not bud.reserve('identity', CAP10 + EP_SLACK):
            sys.exit('checks budget')
        pre.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, c, 3, s, 'v1', pre, identity=True), f'{pre}.log')
        used = json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0 else CAP10 + EP_SLACK
        bud.settle('identity', used, {'job': 'identity', 'rc': rc, 'wall_s': wall})
        if rc != 0:
            sys.exit(f'identity episode rc {rc}')
    ref = M81_DIR / 'cp2' / 's3' / c / 'shield' / str(s)
    mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
    theirs = json.loads(pathlib.Path(f'{ref}.json').read_text())
    res['identity'] = {'episode': [c, s], 'trace_equal': read_gz(f'{pre}.trace.jsonl.gz') == read_gz(f'{ref}.trace.jsonl.gz'),
                       'shield_equal': read_gz(f'{pre}.shield.jsonl.gz') == read_gz(f'{ref}.shield.jsonl.gz'),
                       'digest_equal': mine['report'].get('digest') == theirs['report'].get('digest'),
                       'decisions': [mine['decisions'], theirs['decisions']]}
    res['identity']['pass'] = all(res['identity'][k] for k in ('trace_equal', 'shield_equal', 'digest_equal'))
    # (c) no-laser identity on a SHIELD-v13 pipeline episode (check seed, Stage 3 Easy, 20k cap)
    c2 = E28R[0]
    pre2 = out / 'pipeline' / f'{c2}_{CHECK_SEED}_v13'
    if not pathlib.Path(f'{pre2}.json').exists():
        if not bud.reserve('pipeline', CAP + EP_SLACK):
            sys.exit('checks budget')
        pre2.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, c2, 3, CHECK_SEED, 'v13', pre2, fixture=True), f'{pre2}.log')
        used = json.loads(pathlib.Path(f'{pre2}.json').read_text())['decisions'] if rc == 0 else CAP + EP_SLACK
        bud.settle('pipeline', used, {'job': 'pipeline', 'rc': rc, 'wall_s': wall})
        if rc != 0:
            sys.exit(f'pipeline episode rc {rc}')
    ep = json.loads(pathlib.Path(f'{pre2}.json').read_text())
    rows = read_gz(f'{pre2}.shield.jsonl.gz')
    res['no_laser_identity'] = no_laser_identity(rows)
    fx = read_gz(f'{pre2}.fixture.jsonl.gz')
    fixture = [f for f in fx if not f['has_laser']][:300] + [f for f in fx if f['has_laser']][:300]
    write_gz(out / 'fixture_no_laser_and_laser.jsonl.gz', fixture)
    pathlib.Path(f'{pre2}.fixture.jsonl.gz').unlink(missing_ok=True)
    offline = [shield_pair(f) for f in fixture]
    res['fixture'] = {'rows': len(fixture), 'no_laser_rows': sum(1 for f in fixture if not f['has_laser']),
                      'no_laser_equal': sum(1 for f, (x1, x13) in zip(fixture, offline) if not f['has_laser'] and x1 == x13
                                            and f['x_tti1'] == f['x_tti13']),
                      'recorded_actions_reproduced': sum(1 for f, (x1, x13) in zip(fixture, offline)
                                                         if x1 == f['a1'] and x13 == f['a13'])}
    res['pipeline_episode'] = {k: ep[k] for k in ('cand', 'seed', 'decisions', 'overrides', 'fatal', 'mechanism')}
    res['pipeline_episode'].update(cleared=ep['report']['cleared'], alive=ep['report']['alive_frames'],
                                   deaths=ep['report']['deaths'], value20=value20(ep['report']))
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    nl = res['fixture']
    res['pass'] = bool(res['pin_ok'] and res['seed_scan']['free'] and res['identity']['pass']
                       and res['no_laser_identity']['pass'] and nl['no_laser_equal'] == nl['no_laser_rows']
                       and nl['recorded_actions_reproduced'] == nl['rows'])
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--stage', type=int, required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--difficulty', type=int, default=None)
    for k in ('dev', 'identity', 'fixture'):
        s.add_argument(f'--{k}', action='store_true')
    for name in ('m86-cp1', 'm86-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'cand'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('checks')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s.add_argument('--job-id', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(HERE / 'fanout' / 'results'))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        r = {}
        if (pathlib.Path(a.out_dir) / 'cp1').exists():
            r['cp1'] = cp1_compute(a.out_dir)
        if (pathlib.Path(a.out_dir) / 'cp2').exists():
            r['cp2'] = cp2_compute(a.out_dir, _cp1_pass(a.out_dir))
        print(json.dumps(r, default=str, indent=1))
        return 0
    if a.mode == 'm86-cp1':
        return cmd_runner(a, 'cp1')
    if a.mode == 'm86-cp2':
        return cmd_runner(a, 'cp2')
    return {'episode': cmd_episode, 'checks': cmd_checks, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
