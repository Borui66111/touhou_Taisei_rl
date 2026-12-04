#!/usr/bin/env python3
"""M70 (G6 LONG): P2 collectibles -- ground-truth-validated pickup meter + a pickup bonus in the M63 anchored-PPO
recipe, ARM vs a trained CONTROL (Stage 3 Easy / Stage 1 Easy).

claude/taisei-rsi-worker-brief-20261205.md task M70 (rank 1; supervisor Cycle 35).
H70 (brief): the students ignore items (no reward for them). A pickup bonus added to the M63 anchored-PPO recipe
raises confirmed item pickups on Stage 1 Easy by >= 25% over a trained CONTROL without losing clears.

THIN WRAPPER around research/rsi/m67_v4_demo_ppo.py (byte-identical, sha256 pinned in M67_SHA256 and checked in every
process), which wraps the byte-identical m61_stage3_ppo.py (the M61 / M63 anchored-PPO driver). Only M67's CONTROL
code path is used (no demos). New module research/rsi/pickup_meter.py (read-only meter from get_state). No simulator
patch, no core-module change.

Recipe (both arms; M63 = m61.cmd_phase unchanged): parents = the three E28r children (M63 model.pt, sha256 checked);
TSKILL3 v1, reward v2.1, gamma 0.999, GAE 0.95, entropy 0.01, lr 1e-4, rollout 512, fresh Adam in process 0 and
restored afterwards, critic warm-up 25,088 (Stage 3) sharing process 0, 25,088 PPO decisions per phase, phases
alternate Stage 3 Easy (even) / Stage 1 Easy (odd), training caps 10k / 20k, aux CE lambda 1 toward v3.1 (Stage 3) /
v3-m3 (Stage 1), aux buffer 200k FIFO starting from the lineage's M54 aggregate (m61.cmd_rebuild), wall mask on,
skills NONE; torch seeds 100 p + j + 1,000,000 (M63's formula), paired across arms. Phase indices 0-5 (warm-up +
6 PPO phases): the 12-phase length plus the aux rebuild (2.41M) does not fit the brief's CP2 line (<= 2.5M) with the
validation, so the M67/M68 CP2 length is used (same as M68 CONTROL and M71); written before any training.
ARM ('pick') = CONTROL + BETA unscaled reward units (alive-frame units) per collected item (any type), i.e.
+ BETA x reward_scale (0.01) = +0.30 per item on top of the v2.1 per-decision reward; CONTROL ('ctrl') unchanged.
BETA = min(30 alive decisions x 1.0, 0.1 x |death penalty 300|) = min(30, 30) = 30.

Seeds (written before any episode; checks/seed_scan.json): rollout 92000-92999 (48500), 89000-89999 (48600),
84000-84999 (48700) -- the brief's suggested 93000+ / 94000+ overlap M64's used block 93100-94099 (evidence and ledger),
so the next free blocks with 0 evidence overlaps were taken; validation Stage 1 Easy 96400-96403 (20k), Stage 3 Easy
96500-96503 (10k); meter check 96600-96603 (Stage 1 Easy 20k); pre-preregistration pipeline check seed 96650.
Dev 42152-42167 at CP3 only; sealed 43000-43099 never.

Modes: checks / cp1 / cp2 / recompute; children: rebuild / phase / val-episode / meter-replay.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m61_stage3_ppo as m61  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import pickup_meter as pm  # noqa: E402
from m58_oracle_relabel import sha256, write_gz, read_gz, _lib  # noqa: E402

M67_SHA256 = '1929dd1bb1b339220831f76d77ac138180881a11af8ffb7e59803d911e0540f8'   # = M68 pin
PREREGISTRATION = 'T-20261128-214'
PREREG_MARK = 'M70 preregistration'
TASK_ID, EXPERIMENT = 'M70', 'E33'
ARMS = ('ctrl', 'pick')
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm70_pickup_ppo_20261205'
EASY = 1
STAGE_DIFF = {3: EASY, 1: EASY}
BLOCK = {48500: 92000, 48600: 89000, 48700: 84000}
VAL_SEEDS = {1: list(range(96400, 96404)), 3: list(range(96500, 96504))}
METER_SEEDS = list(range(96600, 96604))
CHECK_SEED = 96650
DEV_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
NEW_BLOCKS = [(92000, 92999), (89000, 89999), (84000, 84999), (96400, 96403), (96500, 96503), (96600, 96603),
              (96650, 96650)]
REJECTED_BLOCKS = [(93000, 93999), (94000, 94999)]
USED_BLOCKS = list(m67.USED_BLOCKS) + [(96000, 96019), (96100, 96119), (96200, 96203), (96300, 96303),
                                       (97000, 97999), (90000, 90999), (91000, 91999), (95100, 95100)]
FORBIDDEN_RANGES = list(m67.FORBIDDEN_RANGES) + [(97000, 97999), (90000, 91999), (96400, 96699)]
TORCH_SEED_OFFSET = 1_000_000            # M63's formula 100 p + j + 1,000,000
SURVIVAL_PER_ALIVE_DECISION = 1.0        # v2.1 survival term (alive-frame units, before reward_scale)
DEATH_PENALTY = 300.0                    # |v2_death_penalty| = the per-hit penalty (a hit costs a life)
BETA = min(30 * SURVIVAL_PER_ALIVE_DECISION, 0.1 * DEATH_PENALTY)   # 30.0
CP2_LAST_PHASE = 5
CP1_HARD_STOP, CP2_HARD_STOP, CP3_HARD_STOP, TOTAL_BUDGET = 500_000, 2_500_000, 2_000_000, 5_000_000
CP1_POWER_MIN = Fraction(99, 100)
CP2_PICK_RATIO, CP2_CLEAR_SLACK, CP2_COLLAPSE = Fraction(115, 100), 1, Fraction(80, 100)
FIN_RATIO, FIN_FALSIFY_RATIO = Fraction(125, 100), Fraction(105, 100)
SMOKE_PARENT, SMOKE_STEPS, SMOKE_WARMUP = 48500, 2048, 1024
SMOKE_CHAIN = ((0, 3, SMOKE_STEPS, SMOKE_WARMUP), (1, 1, SMOKE_STEPS, 0))
CHECK_STOP_AFTER = 3000
WALL_LIMIT_S = int(3.5 * 3600)
JOB_TIMEOUT_S = 2 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p, arm):
    return f'm70_{arm}_of_{p}'


def m67_file_ok():
    return sha256(HERE / 'm67_v4_demo_ppo.py') == M67_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan' \
                and PREREG_MARK in json.dumps(e):
            return True
    return False


def stage_difficulty(stage):
    return STAGE_DIFF[int(stage)]


def actual_torch_seed(p, j):
    return 100 * p + j + TORCH_SEED_OFFSET


def bonus_scaled(n, beta=BETA, scale=0.01):
    """Reward added to one decision of the ARM for n collected items (scaled units, as returned by env.step)."""
    return beta * n * scale


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ pure gates (tested)
def cp1_pass(episodes, replays):
    """episodes / replays: lists of meter summaries (+ 'rows_sha256', 'digest') per (parent, seed), same order."""
    elig = sum(e['power_check']['eligible'] for e in episodes)
    cons = sum(e['power_check']['consistent'] for e in episodes)
    lit = sum(e['power_check']['literal_consistent'] for e in episodes)
    imp = sum(e['impossible_pickups'] for e in episodes)
    pick = sum(e['confirmed_item_pickups'] for e in episodes)
    keys = ('confirmed_item_pickups', 'point_pickups', 'power_pickups', 'other_pickups', 'items_lost',
            'pickups_by_type', 'rows_sha256')
    same = [all(e.get(k) == r.get(k) for k in keys) and e.get('digest') == r.get('digest')
            and r.get('trace_post_mismatches', 0) == 0 for e, r in zip(episodes, replays)]
    share = Fraction(cons, elig) if elig else None
    a = share is not None and share >= CP1_POWER_MIN
    b = imp == 0
    c = len(episodes) == len(replays) and len(episodes) > 0 and all(same)
    d = pick >= 1
    return {'a_power_consistency': {'eligible_decisions': elig, 'consistent': cons,
                                    'share': float(share) if share is not None else None, 'threshold': 0.99,
                                    'pass': a, 'brief_literal_pickup_value_sum_consistent': lit},
            'b_impossible_pickups': {'n': imp, 'pass': b},
            'c_replay_identical': {'episodes': len(episodes), 'identical': sum(same), 'pass': c},
            'd_parents_pooled_pickups': {'n': pick, 'pass': d},
            'pass': bool(a and b and c and d)}


def cp2_pass(arm_pick, ctrl_pick, arm_clears, ctrl_clears, arm_s3, parent_s3):
    """arm_pick / ctrl_pick: pooled Stage 1 val pickups (3 lineages x 4 seeds); clears of 12; arm_s3 / parent_s3:
    {parent: Stage 3 val mean S} (m61.episode_value; truncation = 10,000)."""
    ratio = Fraction(arm_pick, ctrl_pick) if ctrl_pick else None
    p1 = (ctrl_pick == 0 and arm_pick > 0) or (ratio is not None and ratio >= CP2_PICK_RATIO)
    p2 = arm_clears >= ctrl_clears - CP2_CLEAR_SLACK
    coll = {str(p): bool(Fraction(arm_s3[p]) < CP2_COLLAPSE * Fraction(parent_s3[p])) for p in arm_s3}
    p3 = not any(coll.values())
    return {'pickup_ratio': float(ratio) if ratio is not None else None, 'pickups_pass': bool(p1),
            'arm_pickups': arm_pick, 'ctrl_pickups': ctrl_pick, 'clears': [arm_clears, ctrl_clears],
            'clears_pass': bool(p2), 'collapsed': coll, 'no_collapse_pass': bool(p3), 'pass': bool(p1 and p2 and p3)}


def final_verdict(arm_p, ctrl_p, par_p, arm_lin, ctrl_lin, arm_c, arm_d, ctrl_d, bombs, fatal_outward,
                  complete=True):
    """Brief final criteria (dev 42152-42167, Stage 1 Easy, pooled over 3 lineages)."""
    if not complete:
        return {'verdict': 'INDETERMINATE', 'reason': 'incomplete'}
    wins = sum(1 for p in arm_lin if arm_lin[p] > ctrl_lin[p])
    guard = arm_c >= 46 and arm_d <= max(ctrl_d + 5, 24) and bombs == 0 and fatal_outward == 0
    sup = (Fraction(arm_p) >= FIN_RATIO * ctrl_p and Fraction(arm_p) >= FIN_RATIO * par_p and wins >= 2 and guard)
    fal = Fraction(arm_p) <= FIN_FALSIFY_RATIO * ctrl_p or arm_c <= 43
    v = 'FALSIFIED' if fal else 'SUPPORTED' if sup else 'INDETERMINATE'
    return {'verdict': v, 'lineage_wins': wins, 'guard_ok': guard,
            'ratio_vs_ctrl': float(Fraction(arm_p, ctrl_p)) if ctrl_p else None,
            'ratio_vs_parents': float(Fraction(arm_p, par_p)) if par_p else None}


def seed_audit():
    for blk in NEW_BLOCKS:
        if any(m67.overlaps(blk, u) for u in USED_BLOCKS):
            raise ValueError(f'{blk} overlaps a used block')
        if any(m67.overlaps(blk, (s, s)) for s in list(SEALED)[:1]) or m67.overlaps(blk, (43000, 43099)) \
                or m67.overlaps(blk, (42152, 42167)):
            raise ValueError(f'{blk} overlaps dev / sealed')
    for i, x in enumerate(NEW_BLOCKS):
        for y in NEW_BLOCKS[i + 1:]:
            if m67.overlaps(x, y):
                raise ValueError(f'{x} and {y} overlap')
    return {'new_blocks': NEW_BLOCKS, 'pass': True}


# ------------------------------------------------------------------ wiring into m67 / m61
def apply():
    if not m67_file_ok():
        raise SystemExit('m67_v4_demo_ppo.py differs from the pinned M67 driver (sha256) -- refusing to run')
    m67.BLOCK = dict(BLOCK)
    m67.FORBIDDEN_RANGES = list(FORBIDDEN_RANGES)
    m67.STAGE_DIFF = dict(STAGE_DIFF)
    m67.TORCH_SEED_OFFSET = TORCH_SEED_OFFSET
    m67.PREREGISTRATION, m67.TASK_ID, m67.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m67.TOTAL_BUDGET = TOTAL_BUDGET
    m67.ARMS = ('ctrl', 'v4', 'pick')
    m67.apply()
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.ME = list(ME)


def make_pickup_env(base, beta, tel):
    """Innermost wrapper of the training env (both arms): meters every decision; the ARM (beta > 0) adds
    bonus_scaled(n) to the returned reward and a 'pickup' reward component (unscaled beta x n). CONTROL: the returned
    tuple is untouched (telemetry only)."""

    class PickupEnv(base):
        def step(self, action):
            pre = self.prev
            obs, reward, term, trunc, info = super().step(action)
            r = pm.diff(pm.items_of(pre), pm.player_of(pre), pm.items_of(self.prev), pm.player_of(self.prev))
            n = len(r['collected'])
            tel['decisions'] += 1
            tel['per_decision'].append(n)
            for c in r['collected']:
                tel['collected'][c[2]] += 1
            for c in r['lost']:
                tel['lost'][c[2]] += 1
            if term or trunc:
                tel['episodes'] += 1
            if beta:
                scale = float(self.cfg.reward_scale)
                add = beta * n * scale
                comp = dict(info.get('reward_components') or {})
                comp['pickup'] = beta * n
                if 'total_unscaled' in comp:
                    comp['total_unscaled'] = comp['total_unscaled'] + beta * n
                reward = reward + add
                comp['total'] = reward
                info = dict(info, reward_components=comp)
                tel['bonus_scaled_sum'] += add
            return obs, reward, term, trunc, info
    return PickupEnv


def cmd_phase_child(argv):
    argv = list(argv)
    if '--arm' not in argv:
        sys.exit('--arm ctrl|pick required')
    arm = argv[argv.index('--arm') + 1]
    if arm not in ARMS:
        sys.exit('--arm ctrl|pick required')
    smoke = '--smoke-stage' in argv
    if not smoke and not preregistered():
        sys.exit('M70 training phases need the M70 preregistration in the ledger')
    cdir = pathlib.Path(argv[argv.index('--cdir') + 1])
    j = int(argv[argv.index('--phase') + 1])
    m61._install()
    from native_rl import torch_ppo
    tel = {'arm': arm, 'phase': j, 'beta_unscaled': BETA if arm == 'pick' else 0.0, 'decisions': 0, 'episodes': 0,
           'collected': {c: 0 for c in pm.CLASSES}, 'lost': {c: 0 for c in pm.CLASSES}, 'bonus_scaled_sum': 0.0,
           'per_decision': []}
    torch_ppo.TaiseiEnv = make_pickup_env(torch_ppo.TaiseiEnv, BETA if arm == 'pick' else 0.0, tel)

    def hook():
        per = tel['per_decision']
        out = {k: v for k, v in tel.items() if k != 'per_decision'}
        out['confirmed_item_pickups'] = int(sum(tel['collected'].values()))
        out['per_decision_sha256'] = __import__('hashlib').sha256(json.dumps(per).encode()).hexdigest()
        m67._write_json(cdir / 'pickups' / f'phase{j}.json', out)
        write_gz(cdir / 'pickups' / f'phase{j}.per_decision.jsonl.gz', [per])
    m67.EXIT_HOOKS.append(hook)
    return m67.cmd_phase_child(argv)


# ------------------------------------------------------------------ child: evaluation episode with the meter
def allowed_seed(kind, stage, seed):
    if seed in SEALED:
        return False
    if kind == 'val':
        return seed in VAL_SEEDS[stage]
    if kind == 'meter':
        return stage == 1 and seed in METER_SEEDS
    if kind == 'check':
        return stage == 1 and seed == CHECK_SEED
    if kind == 'dev':
        return stage == 1 and seed in DEV_SEEDS
    return False


def cmd_val_episode(a):
    """m54 episode child (M54 / M61 / M63 path; deterministic argmax, mask on, skills NONE, Easy) + M56's read-only
    difficulty observer + the pickup meter (read-only)."""
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    stage, seed = int(a.stage), int(a.seed)
    if not allowed_seed(a.kind, stage, seed):
        sys.exit(f'seed {seed} not allowed for {a.kind}')
    if a.kind != 'check' and not preregistered():
        sys.exit('M70 episodes need the M70 preregistration in the ledger')
    cap = m54.S3_CAP if stage == 3 else m54.S1_CAP
    if cap != m61.TRAIN_CAP[stage]:
        sys.exit('cap mismatch')
    if stage == 3:
        m54.S3_EVAL = [seed]
    else:
        m54.S1_EVAL = [seed]
    prefix = pathlib.Path(a.out_prefix)
    m54._install()
    from native_rl import torch_ppo
    d = stage_difficulty(stage)
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, d, {})
    meter = pm.EpisodeMeter(keep_decisions=True)
    torch_ppo.TaiseiEnv = pm.make_meter_env(torch_ppo.TaiseiEnv, meter)
    orig_exit = os._exit

    def _exit(code):
        if code == 0:
            m56._stamp_report(prefix, d)
            write_meter(prefix, meter, extra={'kind': a.kind, 'stage': stage, 'seed': seed,
                                              'model_sha256': a.model_sha256})
        orig_exit(code)
    os._exit = _exit
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=a.model,
                            model_sha256=a.model_sha256, stage=stage, seed=seed, cap=cap, out_prefix=str(prefix),
                            stop_after=a.stop_after)
    return m54.cmd_episode(ns)


def write_meter(prefix, meter, extra=None, suffix='pickups'):
    import hashlib
    s = meter.summary()
    s['rows_sha256'] = hashlib.sha256(json.dumps(meter.rows).encode()).hexdigest()
    s.update(extra or {})
    write_gz(f'{prefix}.{suffix}_rows.jsonl.gz', meter.rows)
    pathlib.Path(f'{prefix}.{suffix}.json').write_text(json.dumps(s, sort_keys=True) + '\n')
    return s


def cmd_meter_replay(a):
    """Replay a committed episode's executed moves from the seed through the plain env (reward v1 = no teacher scoring;
    the game dynamics do not depend on the reward) and meter it again; record the final digest."""
    from native_rl.env import EnvConfig, TaiseiEnv
    prefix = pathlib.Path(a.out_prefix)
    trace = read_gz(f'{prefix}.trace.jsonl.gz')
    rep = read_gz(f'{prefix}.report.jsonl.gz')[0]
    stage, seed = int(a.stage), int(a.seed)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage,
                    difficulty=stage_difficulty(stage), practice=False, max_frames=len(trace) + 1, frames_per_action=1)
    meter = pm.EpisodeMeter(keep_decisions=True)
    digest = None
    with TaiseiEnv(cfg) as env:
        env.reset(seed=seed)
        if int(env.prev[0].difficulty) != stage_difficulty(stage):
            sys.exit('difficulty mismatch')
        mism = 0
        for r in trace:
            pre = env.prev
            obs, _, term, trunc, info = env.step((int(r['movement_action']), 0))
            meter.step(pre, env.prev)
            digest = int(info['digest'])
            q = r['post']
            if [int(obs['logical_frame']), bool(obs['skill_state'][0]), int(obs['deaths']), float(obs['player'][0]),
                    float(obs['player'][1])] != [int(q['logical_frame']), bool(q['alive']), int(q['deaths']),
                                                 float(q['player_x']), float(q['player_y'])]:
                mism += 1
    rd = rep.get('digest')
    s = write_meter(prefix, meter, extra={'kind': 'replay', 'stage': stage, 'seed': seed, 'digest': digest,
                                          'report_digest': rd, 'trace_post_mismatches': mism},
                    suffix='replay_pickups')
    print(json.dumps({'decisions': s['decisions'], 'pickups': s['confirmed_item_pickups'],
                      'digest_equal': rd is None or digest == int(rd), 'trace_post_mismatches': mism}))
    return 0


# ------------------------------------------------------------------ orchestration
class Run:
    def __init__(self, a):
        self.a = a
        self.slots = m61.Slots(a.nproc)

    def run(self, cmd, log, prio=1):
        self.slots.acquire(prio)
        try:
            return m67._run(cmd, log)
        finally:
            self.slots.release()


def episode_job(R, bud, kind, label, model, sha, stage, seed, d, prio, replay=False, stop_after=None, deadline=None):
    a = R.a
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / f's{stage}_{seed}'
    job = f'{kind}_{label}_s{stage}_{seed}'
    done = pathlib.Path(f'{prefix}.pickups.json').exists() and pathlib.Path(f'{prefix}.difficulty.json').exists()
    if not done and deadline is not None:
        R.slots.acquire(prio)          # wait for a slot, then check the wall deadline (resumable: done jobs skip)
        R.slots.release()
        if time.time() > deadline:
            bud.note({'job': job, 'skipped': 'wall_deadline'})
            return
    if not done:
        worst = (stop_after or m61.TRAIN_CAP[stage]) + m61.EP_SLACK
        if not bud.reserve(job, worst):
            bud.note({'job': job, 'skipped': 'hard_stop'})
            return
        cmd = ME + ['val-episode', *_lib(a), '--kind', kind, '--model', str(model), '--model-sha256', sha,
                    '--stage', str(stage), '--seed', str(seed), '--out-prefix', str(prefix)]
        if stop_after:
            cmd += ['--stop-after', str(stop_after)]
        rc, wall = R.run(cmd, f'{prefix}.stderr.txt', prio=prio)
        rep = read_gz(f'{prefix}.report.jsonl.gz')[0] if rc == 0 else None
        if rc == 0:
            pathlib.Path(f'{prefix}.stderr.txt').unlink()
        bud.settle(job, rep['frames'] if rep else worst, {'job': job, 'rc': rc, 'wall_s': wall,
                                                          'frames': rep['frames'] if rep else None})
        print(f'{time.strftime("%H:%M:%S")} {job} rc {rc} wall {wall} total {bud.total()}', flush=True)
        if rc != 0:
            return
    if replay and not pathlib.Path(f'{prefix}.replay_pickups.json').exists():
        n = len(read_gz(f'{prefix}.trace.jsonl.gz'))
        key = f'replay_{job}'
        if not bud.reserve(key, n):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return
        rc, wall = R.run(ME + ['meter-replay', *_lib(a), '--stage', str(stage), '--seed', str(seed),
                               '--out-prefix', str(prefix)], f'{prefix}.replay.log', prio=prio)
        bud.settle(key, n, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': n})


def rebuild_job(R, bud, p, it):
    a = R.a
    d = pathlib.Path(a.work_dir) / 'rebuild' / str(p)
    d.mkdir(parents=True, exist_ok=True)
    key = f'rebuild_{p}_it{it}'
    if (d / f'it{it}.summary.json').exists():
        return
    if not bud.reserve(key, m61.M54_STEPS):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rc, wall = R.run(ME + ['rebuild', *_lib(a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
                     d / f'it{it}.log', prio=2)
    bud.settle(key, m61.M54_STEPS, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': m61.M54_STEPS})
    print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} total {bud.total()}', flush=True)


def smoke_chain(R, bud, arm, tag):
    a = R.a
    work = pathlib.Path(a.work_dir) / f'smoke_{arm}_{tag}'
    cdir = pathlib.Path(a.out_dir) / 'checks' / f'smoke_{arm}_{tag}'
    for d in (work, cdir):
        if d.exists():
            shutil.rmtree(d)
    work.mkdir(parents=True)
    res = {}
    for j, stage, steps, warm in SMOKE_CHAIN:
        key = f'smoke_{arm}_{tag}_p{j}'
        if not bud.reserve(key, steps):
            res[f'phase{j}'] = {'rc': None, 'skipped': True}
            return res
        cmd = m61._phase_cmd(a, SMOKE_PARENT, j, work, cdir, smoke=(stage, steps, warm)) + ['--arm', arm]
        rc, wall = R.run(cmd, work / f'phase{j}.log', prio=0)
        bud.settle(key, steps, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': steps})
        res[f'phase{j}'] = {'rc': rc, 'wall_s': wall}
        if rc != 0:
            return res
    return res


def _train_rows(work, j):
    return [json.loads(l) for l in (pathlib.Path(work) / f'train_phase{j}.jsonl').read_text().splitlines()]


def smoke_compare(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    work = pathlib.Path(a.work_dir)
    r = {}
    try:
        def steps(arm, tag, j):
            return read_gz(out / f'smoke_{arm}_{tag}' / 'steps' / f'phase{j}.steps.jsonl.gz')

        def per(arm, tag, j):
            return read_gz(out / f'smoke_{arm}_{tag}' / 'pickups' / f'phase{j}.per_decision.jsonl.gz')[0]
        r['pick_identical_step_logs'] = [steps('pick', 'A', j) == steps('pick', 'B', j) for j in (0, 1)]
        r['pick_identical_train_logs'] = [_train_rows(work / 'smoke_pick_A', j) == _train_rows(work / 'smoke_pick_B', j)
                                          for j in (0, 1)]
        r['pick_identical_pickups'] = [per('pick', 'A', j) == per('pick', 'B', j) for j in (0, 1)]
        r['pick_identical_final_model'] = sha256(work / 'smoke_pick_A' / 'model_phase1.pt') == sha256(
            work / 'smoke_pick_B' / 'model_phase1.pt')
        # first rollout (before any update): ARM and CONTROL act identically; the reward differs by exactly the bonus
        s_c, s_p = steps('ctrl', 'A', 0), steps('pick', 'A', 0)
        r['first_rollout_identical_ctrl_vs_pick'] = s_c[:m61.ROLLOUT] == s_p[:m61.ROLLOUT]
        n0 = sum(per('pick', 'A', 0)[:m61.ROLLOUT])
        n0c = sum(per('ctrl', 'A', 0)[:m61.ROLLOUT])
        tc, tp = _train_rows(work / 'smoke_ctrl_A', 0)[0], _train_rows(work / 'smoke_pick_A', 0)[0]
        dt = tp['reward_components']['total'] - tc['reward_components']['total']
        r['first_rollout'] = {'pickups_pick': n0, 'pickups_ctrl': n0c, 'total_reward_diff': dt,
                              'expected_diff': bonus_scaled(n0), 'pickup_component': tp['reward_components'].get('pickup'),
                              'ctrl_has_pickup_component': 'pickup' in tc['reward_components']}
        ok1 = (r['first_rollout_identical_ctrl_vs_pick'] and n0 == n0c and abs(dt - bonus_scaled(n0)) < 1e-6
               and tp['reward_components'].get('pickup') == BETA * n0 and 'pickup' not in tc['reward_components'])
        # every ARM update: summed 'pickup' component = BETA x pickups of that rollout
        upd = []
        for j in (0, 1):
            pd = per('pick', 'A', j)
            for u, row in enumerate(_train_rows(work / 'smoke_pick_A', j)):
                lo = u * m61.ROLLOUT
                n = sum(pd[lo:lo + m61.ROLLOUT])
                upd.append([j, u, n, row['reward_components'].get('pickup')])
        r['arm_updates_pickup_component'] = upd
        ok2 = all(abs((x[3] or 0.0) - BETA * x[2]) < 1e-6 for x in upd)
        dif = [json.loads((out / 'smoke_pick_A' / 'difficulty' / f'phase{j}.json').read_text()) for j in (0, 1)]
        r['difficulty_reported'] = [x['reported'] for x in dif]
        r['stage_ids'] = [x['stage_ids'] for x in dif]
        seeds = [json.loads(l) for l in (out / 'smoke_pick_A' / 'torch_seeds.jsonl').read_text().splitlines()]
        r['torch_seeds'] = [s['torch_seed'] for s in seeds]
        ph = [json.loads(l) for l in (out / 'smoke_pick_A' / 'phases.jsonl').read_text().splitlines()]
        r['phase0_init_is_parent'] = ph[0]['init_sha256'] == m67.parent_sha(SMOKE_PARENT)
        r['phase1_adam'] = ph[1]['adam']
        r['tskill3_cache_misses'] = [x['tskill3_cache_misses'] for x in ph]
        r['pickups_smoke'] = {arm: [json.loads((out / f'smoke_{arm}_A' / 'pickups' / f'phase{j}.json').read_text())
                                    for j in (0, 1)] for arm in ARMS}
        ok = (all(r['pick_identical_step_logs']) and all(r['pick_identical_train_logs'])
              and all(r['pick_identical_pickups']) and r['pick_identical_final_model'] and ok1 and ok2
              and r['difficulty_reported'] == [[EASY], [EASY]] and r['stage_ids'] == [[3], [1]]
              and r['torch_seeds'] == [actual_torch_seed(SMOKE_PARENT, 0), actual_torch_seed(SMOKE_PARENT, 1)]
              and r['phase0_init_is_parent'] and r['phase1_adam'] == 'restored from the previous phase'
              and all(m == 0 for m in r['tskill3_cache_misses']))
        r['pass'] = bool(ok)
    except (FileNotFoundError, IndexError, KeyError, ValueError, TypeError) as exc:
        r['pass'], r['error'] = False, repr(exc)
    return r


def evidence_scan():
    import m64_e29_normal_ppo as m64
    res = {}
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    for blk in NEW_BLOCKS + REJECTED_BLOCKS:
        sc = m67.evidence_seed_scan(blocks=(blk,), skip_prefix='m70_')
        led = [[e['event_id'], v] for e in evs for v in m64._seed_values(e) if blk[0] <= v <= blk[1]]
        res[f'{blk[0]}-{blk[1]}'] = {'evidence_overlaps': sc['n_overlaps'], 'first': sc['overlaps'][:5],
                                     'files_scanned': sc['files_scanned'], 'ledger_seed_key_hits': led[:5],
                                     'used_block_overlaps': [u for u in USED_BLOCKS if m67.overlaps(u, blk)]}
    new_ok = all(res[f'{b[0]}-{b[1]}']['evidence_overlaps'] == 0 and not res[f'{b[0]}-{b[1]}']['ledger_seed_key_hits']
                 and not res[f'{b[0]}-{b[1]}']['used_block_overlaps'] for b in NEW_BLOCKS)
    return {'blocks': res, 'new_blocks_free': new_ok, 'rejected': REJECTED_BLOCKS}


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'python': sys.version.split()[0], 'torch': torch.__version__,
            'm67_sha256': M67_SHA256, 'm61_sha256': m67.M61_SHA256,
            'pickup_meter_sha256': sha256(HERE / 'pickup_meter.py'), 'm70_sha256': sha256(HERE / 'm70_pickup_ppo.py')}


def cmd_checks(a):
    """Before the preregistration: pins, parents, seed scan (0 decisions); native: aux rebuild of the 3 lineages
    (CP2 precondition), meter pipeline check on seed 96650 (3,000 decisions + replay), smoke chains (ARM twice,
    CONTROL once; parent 48500, seeds 47900+)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    apply()
    res = {'m67_sha256_ok': m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'seed_audit': seed_audit(), 'm61_seed_audit': m61.seed_audit(), 'beta_unscaled': BETA,
           'beta_scaled': bonus_scaled(1), 'provenance': provenance(a)}
    res['seed_scan'] = evidence_scan()
    _w(out / 'checks.json', res)
    if not (res['m67_sha256_ok'] and res['m61_sha256_ok'] and all(res['parent_sha256_ok'].values())
            and res['seed_scan']['new_blocks_free']):
        print(json.dumps(res, indent=1, default=float))
        return 1
    if a.static_only:
        print(json.dumps(res, indent=1, default=float))
        return 0
    R = Run(a)
    bud = m67.Budget(out / 'budget.json', 0, TOTAL_BUDGET)
    ths = [threading.Thread(target=rebuild_job, args=(R, bud, p, it)) for p in PARENTS for it in range(m61.M54_ITERS)]
    ths.append(threading.Thread(target=episode_job, args=(R, bud, 'check', 'parent_48500', m67.parent_model(48500),
                                                          m67.parent_sha(48500), 1, CHECK_SEED, out / 'meter_check', 0),
                                kwargs={'replay': True, 'stop_after': CHECK_STOP_AFTER}))
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    sm = {}
    if m61.rebuild_ok(a.work_dir, SMOKE_PARENT)[0]:
        st = [threading.Thread(target=lambda arm=arm, tag=tag: sm.__setitem__(f'{arm}_{tag}', smoke_chain(R, bud, arm, tag)))
              for arm, tag in (('ctrl', 'A'), ('pick', 'A'))]
        for t in st:
            t.start()
        for t in st:
            t.join()
        sm['pick_B'] = smoke_chain(R, bud, 'pick', 'B')
    pre = out / 'meter_check' / f's1_{CHECK_SEED}'
    try:
        e = json.loads(pathlib.Path(f'{pre}.pickups.json').read_text())
        r = json.loads(pathlib.Path(f'{pre}.replay_pickups.json').read_text())
        rep = read_gz(f'{pre}.report.jsonl.gz')[0]
        e['digest'] = rep.get('digest', r.get('digest'))
        res['meter_check'] = {'episode': e, 'replay': r, 'cp1_rule_on_check': cp1_pass([e], [r])}
    except FileNotFoundError as exc:
        res['meter_check'] = {'error': repr(exc)}
    res['rebuild'] = {str(p): m61.rebuild_ok(a.work_dir, p) for p in PARENTS}
    res['smoke_runs'] = sm
    res['smoke'] = smoke_compare(a)
    res['decisions'] = sum(bud.meta['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud.meta['charged'].items() if kk.startswith(k))
                                for k in ('rebuild_', 'check_', 'replay_', 'smoke_')}
    res['failed_jobs'] = [j for j in bud.meta['jobs'] if j.get('rc') not in (0, None)]
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('seed_scan',)}, indent=1, default=float)[:6000])
    return 0


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M70 preregistration in the ledger')
    apply()
    out = pathlib.Path(a.out_dir)
    R = Run(a)
    bud = m67.Budget(out / 'cp1' / 'budget.json', 0, CP1_HARD_STOP)
    t0 = time.time()
    ths = [threading.Thread(target=episode_job, args=(R, bud, 'meter', f'parent_{p}', m67.parent_model(p),
                                                      m67.parent_sha(p), 1, s, out / 'cp1' / f'parent_{p}', 1),
                            kwargs={'replay': True}) for p in PARENTS for s in METER_SEEDS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    _w(out / 'cp1' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a)})
    return cp1_finalize(out)


def cp1_inputs(out):
    eps, reps, per = [], [], {}
    for p in PARENTS:
        for s in METER_SEEDS:
            pre = pathlib.Path(out) / 'cp1' / f'parent_{p}' / f's1_{s}'
            e = json.loads(pathlib.Path(f'{pre}.pickups.json').read_text())
            r = json.loads(pathlib.Path(f'{pre}.replay_pickups.json').read_text())
            rep = read_gz(f'{pre}.report.jsonl.gz')[0]
            e = dict(e, digest=int(rep['digest']))
            eps.append(e)
            reps.append(r)
            per[f'{p}_{s}'] = {'pickups': e['confirmed_item_pickups'], 'point': e['point_pickups'],
                               'power': e['power_pickups'], 'other': e['other_pickups'], 'lost': e['items_lost'],
                               'by_type': e['pickups_by_type'], 'y_band': e['pickups_by_y_band'],
                               'cleared': bool(rep.get('cleared')), 'deaths': rep['deaths'], 'frames': rep['frames'],
                               'alive': rep['alive_frames'],
                               'power_eligible': e['power_check']['eligible'],
                               'power_consistent': e['power_check']['consistent'],
                               'point_score_report': e['point_score_report'],
                               'replay_digest_equal': r.get('digest') == int(rep['digest'])}
    return eps, reps, per


def cp1_finalize(out):
    out = pathlib.Path(out)
    try:
        eps, reps, per = cp1_inputs(out)
        res = {'cp1': cp1_pass(eps, reps), 'complete': True}
    except FileNotFoundError as exc:
        eps, per = [], {}
        res = {'cp1': {'pass': False, 'reason': f'incomplete: {exc!r}'}, 'complete': False}
    import competence_eval
    rows = {k: {'cleared': v['cleared'], 'deaths': v['deaths'], 'alive_frames': v['alive'], 'bombs_used': 0,
                'boss_damage': 0.0, 'confirmed_item_pickups': v['pickups']} for k, v in per.items()}
    res.update(task=TASK_ID, checkpoint='CP1', preregistration=PREREGISTRATION, per_episode=per,
               report_metrics=competence_eval.report_metrics(rows) if rows else None)
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res['decisions_cp1'] = sum(bud['charged'].values())
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({k: res[k] for k in ('cp1', 'decisions_cp1', 'failed_jobs')}, indent=1, default=float))
    return 0


def chain(R, bud, p, arm, t0):
    a = R.a
    name = cand(p, arm)
    cdir, work = pathlib.Path(a.out_dir) / name, pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(CP2_LAST_PHASE + 1):
        if (work / f'state_phase{j}.json').exists():
            continue
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{name}_phase{j}', 'skipped': 'wall_limit'})
            return
        worst = m61.phase_total(j)
        key = f'train_{name}_phase{j}'
        if not bud.reserve(key, worst):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return
        cmd = m61._phase_cmd(a, p, j, work, cdir) + ['--arm', arm]
        rc, wall = R.run(cmd, str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        bud.settle(key, worst, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': worst})
        print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} total {bud.total()}', flush=True)
        if not ok:
            return
    model = work / f'model_phase{CP2_LAST_PHASE}.pt'
    shutil.copyfile(model, cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt')
    shutil.copyfile(work / f'state_phase{CP2_LAST_PHASE}.json', cdir / f'cp2_state_phase{CP2_LAST_PHASE}.json')
    sha = sha256(model)
    ts = [threading.Thread(target=episode_job, args=(R, bud, 'val', name, model, sha, st, s,
                                                     cdir / f'val_phase{CP2_LAST_PHASE}', 1))
          for st in (1, 3) for s in VAL_SEEDS[st]]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M70 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
    if not c1['cp1']['pass']:
        sys.exit('CP1 did not pass: no training phase')
    for p in PARENTS:
        ok, _ = m61.rebuild_ok(a.work_dir, p)
        if not ok:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    apply()
    R = Run(a)
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    bud = m67.Budget(out / 'cp2' / 'budget.json', chk['decisions_by_kind']['rebuild_'], CP2_HARD_STOP)
    t0 = time.time()
    mp = out / 'cp2' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = provenance(a)
    _w(mp, meta)
    ths = [threading.Thread(target=chain, args=(R, bud, p, arm, t0)) for p in PARENTS for arm in ARMS]
    for p in PARENTS:              # parents: Stage 3 val (needed for the collapse rule); lowest priority
        for s in VAL_SEEDS[3]:
            ths.append(threading.Thread(target=episode_job, args=(R, bud, 'val', f'parent_{p}', m67.parent_model(p),
                                                                  m67.parent_sha(p), 3, s, out / f'parent_{p}' / 'val', 2)))
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return cp2_finalize(out)


def val_summary(d, stages=(1, 3)):
    import m54_stage3_curriculum as m54
    res = {}
    d = pathlib.Path(d)
    for st in stages:
        e = m54._episodes(d, st, VAL_SEEDS[st]) if d.exists() else {'complete': False}
        if not e.get('complete'):
            return None
        pk = [json.loads((d / f's{st}_{s}.pickups.json').read_text()) for s in VAL_SEEDS[st]]
        difs = [json.loads((d / f's{st}_{s}.difficulty.json').read_text())['reported_difficulty_values']
                for s in VAL_SEEDS[st]]
        res[f's{st}'] = {'mean_S': m61.s_score(e['per_seed'], VAL_SEEDS[st]), 'clears': e['clears'],
                         'deaths': e['deaths'], 'bombs': e['bombs'], 'fatal_outward': e['fatal_outward'],
                         'per_seed_S': [m61.episode_value(r) for r in e['per_seed']],
                         'pickups': sum(x['confirmed_item_pickups'] for x in pk),
                         'per_seed_pickups': [x['confirmed_item_pickups'] for x in pk],
                         'point': sum(x['point_pickups'] for x in pk), 'power': sum(x['power_pickups'] for x in pk),
                         'other': sum(x['other_pickups'] for x in pk), 'lost': sum(x['items_lost'] for x in pk),
                         'y_band': {b: sum(x['pickups_by_y_band'][b] for x in pk) for b in pm.Y_BANDS},
                         'difficulty_ok': all(x == [stage_difficulty(st)] for x in difs)}
    return res


def cp2_compute(out):
    out = pathlib.Path(out)
    vals = {f'parent_{p}': val_summary(out / f'parent_{p}' / 'val', stages=(3,)) for p in PARENTS}
    for p in PARENTS:
        for arm in ARMS:
            vals[cand(p, arm)] = val_summary(out / cand(p, arm) / f'val_phase{CP2_LAST_PHASE}')
    complete = all(v is not None for v in vals.values())
    if not complete:
        return vals, {'pass': False, 'reason': 'incomplete (infrastructure failure, budget or wall stop)'}
    g = cp2_pass(sum(vals[cand(p, 'pick')]['s1']['pickups'] for p in PARENTS),
                 sum(vals[cand(p, 'ctrl')]['s1']['pickups'] for p in PARENTS),
                 sum(vals[cand(p, 'pick')]['s1']['clears'] for p in PARENTS),
                 sum(vals[cand(p, 'ctrl')]['s1']['clears'] for p in PARENTS),
                 {p: vals[cand(p, 'pick')]['s3']['mean_S'] for p in PARENTS},
                 {p: vals[f'parent_{p}']['s3']['mean_S'] for p in PARENTS})
    return vals, g


def cp2_finalize(out):
    out = pathlib.Path(out)
    vals, g = cp2_compute(out)
    res = {'task': TASK_ID, 'checkpoint': 'CP2', 'preregistration': PREREGISTRATION, 'cp2': g,
           'complete': all(v is not None for v in vals.values()),
           'val_seeds': {str(k): v for k, v in VAL_SEEDS.items()}, 'val': vals, 'beta_unscaled': BETA}
    res['training'] = {}
    for p in PARENTS:
        for arm in ARMS:
            cdir = out / cand(p, arm)
            ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] \
                if (cdir / 'phases.jsonl').exists() else []
            pk = [json.loads((cdir / 'pickups' / f'phase{j}.json').read_text()) for j in range(CP2_LAST_PHASE + 1)
                  if (cdir / 'pickups' / f'phase{j}.json').exists()]
            dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(CP2_LAST_PHASE + 1)
                   if (cdir / 'difficulty' / f'phase{j}.json').exists()]
            res['training'][cand(p, arm)] = {
                'phases_done': len(ph), 'decisions_per_s': [x['decisions_per_s'] for x in ph],
                'episodes_started': [x['episodes_started'] for x in ph],
                'training_pickups_per_phase': [x['confirmed_item_pickups'] for x in pk],
                'training_bonus_scaled_sum': [x['bonus_scaled_sum'] for x in pk],
                'difficulty_reported': [x['reported'] for x in dif],
                'model_phase5_sha256': sha256(cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt')
                if (cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt').exists() else None}
            write_card(cdir, p, arm, ph, pk)
    bud = json.loads((out / 'cp2' / 'budget.json').read_text())
    res['decisions_cp2'] = bud['checks_decisions'] + sum(bud['charged'].values())
    res['decisions_by_kind'] = {'rebuild (checks)': bud['checks_decisions']}
    res['decisions_by_kind'].update({k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                     for k in ('train_', 'val_')})
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP2_HARD_STOP
    _w(out / 'cp2' / 'cp2.json', res)
    print(json.dumps({'cp2': g, 'decisions_cp2': res['decisions_cp2']}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ CP3 (dev evaluation + final verdict)
M63_DIR = EVIDENCE / 'm63_e28r_replicate_20261203'


def cmd_cp3(a):
    if not preregistered():
        sys.exit('CP3 needs the M70 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c2 = json.loads((out / 'cp2' / 'cp2.json').read_text())
    if not c2['cp2']['pass']:
        sys.exit('CP2 did not pass: no dev evaluation')
    apply()
    R = Run(a)
    bud = m67.Budget(out / 'cp3' / 'budget.json', 0, CP3_HARD_STOP)
    t0 = time.time()
    ths = []
    for p in PARENTS:
        for arm in ARMS:
            cdir = out / cand(p, arm)
            model = cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt'
            sha = c2['training'][cand(p, arm)]['model_phase5_sha256']
            if sha256(model) != sha:
                sys.exit(f'{model} sha256 differs from cp2.json')
            ths += [threading.Thread(target=episode_job, args=(R, bud, 'dev', cand(p, arm), model, sha, 1, s,
                                                               cdir / 'dev_s1', 1), kwargs={'deadline': a.deadline_epoch})
                    for s in DEV_SEEDS]
        ths += [threading.Thread(target=episode_job, args=(R, bud, 'dev', f'parent_{p}', m67.parent_model(p),
                                                           m67.parent_sha(p), 1, s, out / f'parent_{p}' / 'dev_s1', 2),
                                 kwargs={'deadline': a.deadline_epoch}) for s in DEV_SEEDS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    _w(out / 'cp3' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a)})
    return cp3_finalize(out)


def dev_summary(d):
    import m54_stage3_curriculum as m54
    d = pathlib.Path(d)
    e = m54._episodes(d, 1, DEV_SEEDS) if d.exists() else {'complete': False}
    if not e.get('complete'):
        return None
    pk = [json.loads((d / f's1_{s}.pickups.json').read_text()) for s in DEV_SEEDS]
    difs = [json.loads((d / f's1_{s}.difficulty.json').read_text())['reported_difficulty_values'] for s in DEV_SEEDS]
    return {'clears': e['clears'], 'deaths': e['deaths'], 'bombs': e['bombs'], 'fatal_outward': e['fatal_outward'],
            'mean_alive': e['mean_alive'], 'per_seed': [{k: r[k] for k in ('seed', 'cleared', 'deaths', 'frames', 'alive')}
                                                        for r in e['per_seed']],
            'pickups': sum(x['confirmed_item_pickups'] for x in pk),
            'per_seed_pickups': [x['confirmed_item_pickups'] for x in pk],
            'point': sum(x['point_pickups'] for x in pk), 'power': sum(x['power_pickups'] for x in pk),
            'other': sum(x['other_pickups'] for x in pk), 'lost': sum(x['items_lost'] for x in pk),
            'by_type': {t: sum(x['pickups_by_type'].get(t, 0) for x in pk) for t in sorted(
                {t for x in pk for t in x['pickups_by_type']}, key=int)},
            'y_band': {b: sum(x['pickups_by_y_band'][b] for x in pk) for b in pm.Y_BANDS},
            'power_check': [sum(x['power_check']['eligible'] for x in pk), sum(x['power_check']['consistent'] for x in pk)],
            'impossible': sum(x['impossible_pickups'] for x in pk),
            'difficulty_ok': all(x == [EASY] for x in difs)}


def m63_parent_match(p, summ):
    com = json.loads((M63_DIR / 'result.json').read_text())['candidates'][f'e28r_s3ppo_of_{p}']['eval_stage1']['per_seed']
    want = {r['seed']: [bool(r['cleared']), r['deaths'], r['frames']] for r in com}
    got = {r['seed']: [bool(r['cleared']), r['deaths'], r['frames']] for r in summ['per_seed']}
    return {'equal': want == got, 'mismatch_seeds': sorted(s for s in want if want[s] != got.get(s))}


def cp3_compute(out):
    out = pathlib.Path(out)
    dev = {f'parent_{p}': dev_summary(out / f'parent_{p}' / 'dev_s1') for p in PARENTS}
    for p in PARENTS:
        for arm in ARMS:
            dev[cand(p, arm)] = dev_summary(out / cand(p, arm) / 'dev_s1')
    complete = all(v is not None for v in dev.values())
    if not complete:
        return dev, {'verdict': 'INDETERMINATE', 'reason': 'incomplete'}, None
    match = {str(p): m63_parent_match(p, dev[f'parent_{p}']) for p in PARENTS}

    def tot(arm, k):
        return sum(dev[cand(p, arm)][k] for p in PARENTS)
    v = final_verdict(tot('pick', 'pickups'), tot('ctrl', 'pickups'), sum(dev[f'parent_{p}']['pickups'] for p in PARENTS),
                      {p: dev[cand(p, 'pick')]['pickups'] for p in PARENTS},
                      {p: dev[cand(p, 'ctrl')]['pickups'] for p in PARENTS},
                      tot('pick', 'clears'), tot('pick', 'deaths'), tot('ctrl', 'deaths'),
                      tot('pick', 'bombs'), tot('pick', 'fatal_outward'),
                      complete=all(dev[k]['difficulty_ok'] for k in dev))
    return dev, v, match


def cp3_finalize(out):
    import competence_eval
    out = pathlib.Path(out)
    dev, v, match = cp3_compute(out)
    res = {'task': TASK_ID, 'checkpoint': 'CP3', 'preregistration': PREREGISTRATION, 'verdict': v, 'dev': dev,
           'parents_equal_m63_dev_games': match, 'dev_seeds': DEV_SEEDS}
    if all(x is not None for x in dev.values()):
        res['sums'] = {g: {k: sum(dev[cand(p, g)][k] if g in ARMS else dev[f'parent_{p}'][k] for p in PARENTS)
                           for k in ('pickups', 'point', 'power', 'other', 'lost', 'clears', 'deaths', 'bombs')}
                       for g in ('pick', 'ctrl', 'parents')}
        res['report_metrics'] = {}
        for g in ('pick', 'ctrl', 'parents'):
            rows = {}
            for p in PARENTS:
                dd = dev[cand(p, g)] if g in ARMS else dev[f'parent_{p}']
                for r, n in zip(dd['per_seed'], dd['per_seed_pickups']):
                    rows[f"{p}_{r['seed']}"] = {'cleared': r['cleared'], 'deaths': r['deaths'], 'alive_frames': r['alive'],
                                                'bombs_used': 0, 'boss_damage': 0.0, 'confirmed_item_pickups': n}
            res['report_metrics'][g] = competence_eval.report_metrics(rows)
    bud = json.loads((out / 'cp3' / 'budget.json').read_text())
    res['decisions_cp3'] = sum(bud['charged'].values())
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    _w(out / 'cp3' / 'result.json', res)
    print(json.dumps({'verdict': v, 'sums': res.get('sums'), 'parents_match': match}, indent=1, default=float))
    return 0


def write_card(cdir, p, arm, ph, pk):
    if not ph:
        return
    _w(pathlib.Path(cdir) / 'DATASET_CARD.json', {
        'name': f'{cand(p, arm)}_rollout_aux_labels', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'content': 'on-policy rollout states of phase indices 0-5 (TSKILL3 v1 features in the work dir; step logs + '
                   'label files committed) with teacher labels v3.1 (Stage 3) / v3-m3 (Stage 1) from '
                   'm61.teacher_label, used as aux-CE targets (FIFO 200k after the lineage M54 aggregate)',
        'states': sum(x['decisions'] for x in ph), 'phases': [x['phase'] for x in ph],
        'stages': [x['stage'] for x in ph], 'difficulty': 'Easy (1) both stages',
        'game_seed_block': [BLOCK[p], BLOCK[p] + 999], 'torch_seeds': [actual_torch_seed(p, x['phase']) for x in ph],
        'labels_mask_invalid': sum(x['labels_mask_invalid'] for x in ph),
        'item_pickups_in_rollouts': sum(x['confirmed_item_pickups'] for x in pk),
        'reward': 'v2.1' + (f' + {BETA} (unscaled) per collected item (pickup_meter)' if arm == 'pick' else ''),
        'oracle_fatal_sample': 'not drawn at CP2 (labeller identical to M63, whose cards gave Stage 3 3-4/50 and '
                               'Stage 1 0-1/50 oracle-fatal v3.1 labels); a sample may be added at CP3',
        'known_limits': ['teacher labels are a geometric risk model, not ground truth',
                         'pickup meter counts disappear-while-attracted / within grab radius (see pickup_meter.py)']})


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if (out / n).exists() and sha256(out / n) != d]
    res = {'manifest_mismatches': bad}
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        eps, reps, _ = cp1_inputs(out)
        again = cp1_pass(eps, reps)
        res['cp1_reproduced'] = json.loads(json.dumps(again, default=float)) == com['cp1']
        res['cp1_pass'] = again['pass']
    if (out / 'cp2' / 'cp2.json').exists():
        com = json.loads((out / 'cp2' / 'cp2.json').read_text())
        _, g = cp2_compute(out)
        res['cp2_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp2']
        res['cp2_pass'] = g['pass']
    if (out / 'cp3' / 'result.json').exists():
        com = json.loads((out / 'cp3' / 'result.json').read_text())
        _, v, _ = cp3_compute(out)
        res['cp3_reproduced'] = json.loads(json.dumps(v, default=float)) == com['verdict']
        res['verdict'] = v['verdict']
    print(json.dumps(res))
    ok = not bad and res.get('cp1_reproduced', True) and res.get('cp2_reproduced', True) and res.get('cp3_reproduced', True)
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply()
        return cmd_phase_child(argv)
    if mode == 'rebuild':
        apply()
        return m61.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
    for name in ('checks', 'cp1', 'cp2', 'cp3'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=int, default=WALL_LIMIT_S)
        s.add_argument('--static-only', action='store_true')
        s.add_argument('--deadline-epoch', type=float, default=None, help='cp3: start no new episode after this time')
    s = sub.add_parser('val-episode')
    lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--kind', choices=('val', 'meter', 'check', 'dev'), required=True)
    s.add_argument('--stage', type=int, choices=[1, 3], required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--stop-after', type=int, default=None)
    s = sub.add_parser('meter-replay')
    lib(s)
    s.add_argument('--stage', type=int, choices=[1, 3], required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s = sub.add_parser('recompute')
    s.add_argument('evidence_dir', nargs='?', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'cp1': cmd_cp1, 'cp2': cmd_cp2, 'cp3': cmd_cp3, 'val-episode': cmd_val_episode,
            'meter-replay': cmd_meter_replay, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
