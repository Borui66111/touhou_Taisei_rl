#!/usr/bin/env python3
"""M73 (G6 LONG): P2 collectibles via a pickup-aware anchor teacher T_poc (Stage 1 Easy).

claude/taisei-rsi-worker-brief-20261205-c.md task M73 (rank 1; supervisor Cycle 38).
H73 (brief): the student never collects above the auto-collect line because its anchor teacher (v3-m3) targets
y = 480 (risk_aware_teacher.risk_aware_scores_geom, target_y = 480.0, position weight .016 per px). A teacher T_poc
that targets the line only when items are above the player, trained into the student through the same anchor, raises
confirmed Stage 1 Easy pickups by >= 25% without losing clears.

Teacher T_poc (brief, parameters fixed: 4 items, -28 px, 140.0; no tuning on any seed):
  * gate G = boss inactive (obs['boss'][0] false) and >= 4 of the 8 nearest items -- the same 8 items in the same
    order as obs_tskill3.item_block -- have dy < -28 px (above the player);
  * G false: scores = v3-m3 scores exactly (m58.v3m3); G true: v3-m3 scores + .016 x (|clamp(ny) - 480| -
    |clamp(ny) - 140|) per action, with the exact nx/ny, clamp and horizon (18) of risk_aware_scores_geom, i.e. the
    position term's target_y replaced by 140.0 and nothing else; label = first_argmax (m36.label_of), as v3-m3.

THIN WRAPPER around research/rsi/m72_s1_pickup_ppo.py (byte-identical, sha256 pinned in M72_SHA256 and checked in
every process) -> m70_pickup_ppo.py -> m67_v4_demo_ppo.py (CONTROL path) -> m61_stage3_ppo.py. No simulator patch, no
core-module edit. CP2's ARM = M72's CONTROL recipe exactly (arm 'ctrl', beta 0, Stage 1 Easy all 6 phases, E28r
parents, rollout blocks 85000 / 100000 / 101000, torch seeds, rebuilt aux buffer, constants) with one change: in the
training-phase processes only, m61.teacher_label (stage 1) returns the T_poc label for the new states (the aux-buffer
rebuild of the M54 aggregate keeps v3-m3 / v3.1 labels, unchanged). CONTROL = M72's committed phase-5 CONTROL
children (not retrained).

Modes: checks / cp1 / cp2 / cp3 / recompute; children: teacher-episode / fixture / rebuild / phase / val-episode.
"""
from __future__ import annotations

import argparse
import json
import math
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

import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import pickup_meter as pm  # noqa: E402
from m58_oracle_relabel import sha256, read_gz, write_gz  # noqa: E402

M72_SHA256 = 'cc93ed15a1773358b9dea6263ea69b1e742abbc7cd45fd7a296f6a83c16f1b78'
PREREGISTRATION = 'T-20261128-222'
PREREG_MARK = 'M73 preregistration'
TASK_ID, EXPERIMENT = 'M73', 'E35'
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm73_poc_teacher_20261206'
M72_DIR = EVIDENCE / 'm72_s1_pickup_ppo_20261205'
EASY = 1

# ---- T_poc (brief; fixed)
GATE_MIN_ITEMS, GATE_DY_PX, N_NEAREST = 4, -28.0, 8
POC_TARGET_Y, BASE_TARGET_Y, POS_WEIGHT, HORIZON = 140.0, 480.0, .016, 18
FEATURE_ITEM_OFFSET = 570          # obs_tskill3: 570-609 = nearest 8 items x [dx/480, dy/560, power, point, other]
TEACHERS = ('v3m3', 'tpoc')

# ---- seeds. Teacher-check block: rule fixed before the scan = the first 1,000-block upward from 102000 with no
# collision (evidence seed-keyed integers, ledger, used / forbidden ranges); checks/checks.json -> seed_scan.
TEACHER_SCAN_FROM = 102000
TEACHER_BLOCK = (102000, 102999)
TEACHER_SEEDS = list(range(TEACHER_BLOCK[0], TEACHER_BLOCK[0] + 12))
CHECK_SEEDS = [TEACHER_BLOCK[0] + 500, TEACHER_BLOCK[0] + 501]     # fixture states (pre-prereg, training side)
ROLLOUT_BLOCK = dict(m72.BLOCK)                                   # 85000 / 100000 / 101000, as M72 CONTROL
VAL_SEEDS = list(range(96400, 96404))
DEV_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
CAP = 20_000
EP_WORST = CAP + m61.EP_SLACK
FIXTURE_DECISIONS = 3000
FIXTURE_PER_KIND = 220

# ---- budgets (brief): M73 <= 3.8M; CP1 <= 0.5M; CP2 <= 1.3M incl. the 450k aux rebuild; CP3 <= 2.0M
TOTAL_BUDGET = 3_800_000
CP1_HARD_STOP, CP2_HARD_STOP, CP3_HARD_STOP = 500_000, 1_300_000, 2_000_000
CHECKS_LIMIT = 50_000
# ---- CP thresholds (brief verbatim)
CP1_PICK_RATIO, CP1_CLEAR_SLACK, CP1_DEATH_SLACK = Fraction(130, 100), 1, 6
M72_CONTROL_VAL = {'pickups': 12644, 'clears': 12, 'deaths': 3}
CP2_MIN_PICKUPS, CP2_MIN_CLEARS, CP2_MAX_DEATHS = 14541, 11, 9    # 14,541 = ceil(1.15 x 12,644)
LAST_PHASE = 5
WALL_LIMIT_S = int(3.5 * 3600)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def poc_name(p):
    return f'm73_poc_of_{p}'


def m72_ctrl_name(p):
    return f'm72_ctrl_of_{p}'


def m72_file_ok():
    return sha256(HERE / 'm72_s1_pickup_ppo.py') == M72_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan' \
                and PREREG_MARK in json.dumps(e):
            return True
    return False


# ------------------------------------------------------------------ pure T_poc helpers (tested)
def nearest_item_dys(items, px, py):
    """Raw dy (px) of the N_NEAREST items in exactly obs_tskill3.item_block's order (rows sorted by the same 6-tuple;
    the stable sort keeps item_block's order on ties)."""
    from native_rl.obs_tskill3 import ITEM_POWER, ITEM_POINT
    rows = []
    for it in items:
        dx, dy = it.position.x - px, it.position.y - py
        ty = int(it.item_type)
        rows.append(((dx * dx + dy * dy, dx / 480.0, dy / 560.0, float(ty in ITEM_POWER), float(ty in ITEM_POINT),
                      float(ty not in ITEM_POWER and ty not in ITEM_POINT)), float(dy)))
    rows.sort(key=lambda r: r[0])
    return [r[1] for r in rows[:N_NEAREST]]


def gate(boss_active, dys):
    """G: boss inactive and >= GATE_MIN_ITEMS of the (<= 8) nearest items have dy < GATE_DY_PX."""
    return (not boss_active) and sum(1 for d in list(dys)[:N_NEAREST] if d < GATE_DY_PX) >= GATE_MIN_ITEMS


def gate_from_features(feat_boss_active, feat_items):
    """G from the student's TSKILL3 feature row: boss flag (base feature) + the 40 item features (dy/560 at 5k + 1;
    zero rows for missing items never count as above)."""
    dys = [float(feat_items[5 * k + 1]) * 560.0 for k in range(N_NEAREST)]
    return gate(bool(feat_boss_active), [d for d in dys])


def gate_of(env, obs):
    """G at the decision state obs; items and player position from the pre-step snapshot env.prev (the snapshot
    obs was built from, as item_block reads it)."""
    st, arr = env.prev
    p = st.player
    return gate(bool(obs['boss'][0]), nearest_item_dys(arr['items'], p.position.x, p.position.y))


def poc_delta(obs, horizon=HORIZON):
    """Per action: .016 x (|clamp(ny) - 480| - |clamp(ny) - 140|) with risk_aware_scores_geom's nx/ny/clamp."""
    from risk_aware_teacher import DIRECTIONS, HEIGHT, TOP, BOTTOM
    p = obs['player']
    py = float(p[1]) * HEIGHT
    out = []
    for action in range(18):
        dx, dy = DIRECTIONS[action % 9]
        norm = math.hypot(dx, dy) or 1.0
        speed = 2.5 if action >= 9 else 5.5
        vy = speed * dy / norm
        cy = max(TOP, min(BOTTOM, py + vy * horizon))
        out.append(POS_WEIGHT * (abs(cy - BASE_TARGET_Y) - abs(cy - POC_TARGET_Y)))
    return out


def tpoc_scores(v3m3_scores, obs, g):
    if not g:
        return list(v3m3_scores)
    return [s + d for s, d in zip(v3m3_scores, poc_delta(obs))]


def first_max(scores):
    best, bs = 0, float('-inf')
    for i, s in enumerate(scores):
        if s > bs:
            best, bs = i, s
    return best


def masked_first_max(scores, mask):
    """Evaluation mask (taisei_wall_mask_v1) on a teacher: first maximum among the mask-valid actions (first maximum
    overall if none is valid)."""
    best, bs = None, float('-inf')
    for i, s in enumerate(scores):
        if mask[i] and s > bs:
            best, bs = i, s
    return first_max(scores) if best is None else best


def tpoc_label(env, obs):
    """(T_poc label, T_poc scores, v3-m3 label, v3-m3 scores, G)."""
    import m58_oracle_relabel as m58
    a3, s3 = m58.v3m3(env, obs)
    g = gate_of(env, obs)
    s = tpoc_scores(s3, obs, g)
    return (first_max(s) if g else a3), s, a3, s3, g


# ------------------------------------------------------------------ pure checkpoint rules (tested)
def cp1_pass(tp, v3):
    """Brief CP1 (12 training seeds, same seeds both teachers): T_poc pooled pickups >= 1.30 x v3-m3, T_poc clears >=
    v3-m3 clears - 1, T_poc deaths <= v3-m3 deaths + 6, T_poc alive share above the line > 0."""
    ratio = Fraction(tp['pickups'], v3['pickups']) if v3['pickups'] else None
    p1 = (v3['pickups'] == 0 and tp['pickups'] > 0) or (ratio is not None and ratio >= CP1_PICK_RATIO)
    p2 = tp['clears'] >= v3['clears'] - CP1_CLEAR_SLACK
    p3 = tp['deaths'] <= v3['deaths'] + CP1_DEATH_SLACK
    p4 = tp['alive_above_poc'] > 0
    return {'pickup_ratio': float(ratio) if ratio is not None else None, 'pickups': [tp['pickups'], v3['pickups']],
            'pickups_pass': bool(p1), 'clears': [tp['clears'], v3['clears']], 'clears_pass': bool(p2),
            'deaths': [tp['deaths'], v3['deaths']], 'deaths_pass': bool(p3),
            'tpoc_alive_share_above_poc': (tp['alive_above_poc'] / tp['alive']) if tp['alive'] else 0.0,
            'above_pass': bool(p4), 'pass': bool(p1 and p2 and p3 and p4)}


def cp2_pass(arm_pick, arm_clears, arm_deaths):
    """Brief CP2: ARM pooled val pickups >= 14,541 (1.15 x 12,644), ARM val clears >= 11/12, ARM pooled val deaths
    <= 9 (on 96400-96403, vs M72's committed CONTROL children)."""
    return {'arm_pickups': arm_pick, 'pickups_threshold': CP2_MIN_PICKUPS, 'pickups_pass': arm_pick >= CP2_MIN_PICKUPS,
            'pickup_ratio_vs_m72_control': arm_pick / M72_CONTROL_VAL['pickups'],
            'arm_clears': arm_clears, 'clears_pass': arm_clears >= CP2_MIN_CLEARS,
            'arm_deaths': arm_deaths, 'deaths_pass': arm_deaths <= CP2_MAX_DEATHS,
            'pass': bool(arm_pick >= CP2_MIN_PICKUPS and arm_clears >= CP2_MIN_CLEARS and arm_deaths <= CP2_MAX_DEATHS)}


def final_verdict(*args, **kw):
    """M70 / M72 final criteria verbatim (m70.final_verdict, committed and tested); ARM = T_poc students, CONTROL =
    M72's committed CONTROL children, parents = E28r children."""
    return m70.final_verdict(*args, **kw)


def overlaps(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def choose_teacher_block(busy, start=TEACHER_SCAN_FROM, limit=120000):
    s = start
    while s <= limit:
        if not busy(s):
            return s
        s += 1000
    raise ValueError('no free block')


def allowed_seed(kind, seed):
    if seed in SEALED:
        return False
    return {'cp1': seed in TEACHER_SEEDS, 'fixture': seed in CHECK_SEEDS}.get(kind, False)


# ------------------------------------------------------------------ wiring into m72 / m70 / m67 / m61
def apply():
    if not m72_file_ok():
        raise SystemExit('m72_s1_pickup_ppo.py differs from the pinned M72 driver (sha256) -- refusing to run')
    m72.PREREGISTRATION, m72.PREREG_MARK, m72.TASK_ID, m72.EXPERIMENT = PREREGISTRATION, PREREG_MARK, TASK_ID, EXPERIMENT
    m72.OUT_DIR = OUT_DIR
    m72.ME = list(ME)
    m72.cand = lambda p, arm: poc_name(p) if arm == 'ctrl' else f'm73_{arm}_of_{p}'
    m72.apply()
    if m61.ME != ME or m70.ME != ME:
        raise SystemExit('child entry point not applied')
    if dict(m70.BLOCK) != ROLLOUT_BLOCK:
        raise SystemExit('rollout blocks differ from M72')


GATE_TEL = {'decisions': 0, 'gate_true': 0, 'label_differs': 0, 'label_differs_on_gate': 0, 'rows': []}


def poc_teacher_label(env, obs, stage):
    """Replacement for m61.teacher_label in the training-phase processes only (stage 1): (T_poc label, T_poc scores,
    v3-m3 label, None, None) -> the step log's 'v31' field is the T_poc aux label, 'm3' the v3-m3 label."""
    if stage != 1:
        raise RuntimeError('M73 trains on Stage 1 only')
    a, s, a3, _, g = tpoc_label(env, obs)
    GATE_TEL['decisions'] += 1
    GATE_TEL['gate_true'] += int(g)
    GATE_TEL['label_differs'] += int(a != a3)
    GATE_TEL['label_differs_on_gate'] += int(g and a != a3)
    GATE_TEL['rows'].append(int(g))
    return a, s, a3, None, None


def cmd_phase_child(argv):
    argv = list(argv)
    if argv[argv.index('--arm') + 1] != 'ctrl':
        sys.exit('M73 trains the ctrl (beta 0) path only')
    if '--smoke-stage' not in argv and not preregistered():
        sys.exit('M73 training phases need the M73 preregistration in the ledger')
    cdir = pathlib.Path(argv[argv.index('--cdir') + 1])
    j = int(argv[argv.index('--phase') + 1])
    m61.teacher_label = poc_teacher_label

    def hook():
        rows = GATE_TEL['rows']
        out = {k: v for k, v in GATE_TEL.items() if k != 'rows'}
        out['phase'] = j
        out['rows_sha256'] = __import__('hashlib').sha256(json.dumps(rows).encode()).hexdigest()
        m67._write_json(cdir / 'gate' / f'phase{j}.json', out)
        write_gz(cdir / 'gate' / f'phase{j}.rows.jsonl.gz', [rows])
    m67.EXIT_HOOKS.append(hook)
    return m72.cmd_phase_child(argv)


# ------------------------------------------------------------------ shadow T_poc labeller (read-only, report only)
SHADOW = {'decisions': 0, 'alive': 0, 'alive_above_poc': 0, 'gate_true_alive': 0, 'agree_tpoc_on_gate': 0,
          'agree_v3m3_on_gate': 0, 'agree_tpoc_all_alive': 0, 'tpoc_v3m3_differ_alive': 0, 'mask_intervened': 0,
          'rows': []}


def make_shadow_env(base, policy_label=None):
    """Read-only: at every decision state computes G, the T_poc and v3-m3 labels (pre-step snapshot env.prev) and
    compares them with the executed move; alive share above the auto-collect line. Never alters the returned tuple."""

    class ShadowEnv(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            self._sh_obs = out[0]
            return out

        def step(self, action):
            o = self._sh_obs
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            st = self.prev[0]
            alive = bool(o['skill_state'][0])
            a, _, a3, _, g = tpoc_label(self, o)
            SHADOW['decisions'] += 1
            if alive:
                SHADOW['alive'] += 1
                SHADOW['alive_above_poc'] += int(st.player.position.y < pm.POC_Y)
                SHADOW['gate_true_alive'] += int(g)
                SHADOW['agree_tpoc_on_gate'] += int(g and move == a)
                SHADOW['agree_v3m3_on_gate'] += int(g and move == a3)
                SHADOW['agree_tpoc_all_alive'] += int(move == a)
                SHADOW['tpoc_v3m3_differ_alive'] += int(a != a3)
            SHADOW['rows'].append([int(alive), int(g), a, a3, move])
            out = super().step(action)
            self._sh_obs = out[0]
            return out
    return ShadowEnv


def write_shadow(prefix, extra=None):
    import hashlib
    rows = SHADOW['rows']
    s = {k: v for k, v in SHADOW.items() if k != 'rows'}
    s['rows_sha256'] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    s.update(extra or {})
    write_gz(f'{prefix}.shadow_rows.jsonl.gz', rows)
    pathlib.Path(f'{prefix}.shadow.json').write_text(json.dumps(s, sort_keys=True) + '\n')
    return s


def cmd_val_episode_child(argv):
    """M72's val code (m70.cmd_val_episode through m72's main) + the read-only shadow labeller (report only; CP2
    validation episodes only -- CP3 dev episodes run M72's val code unchanged)."""
    if argv[argv.index('--kind') + 1] != 'val':
        return m70.main(argv)
    prefix = argv[argv.index('--out-prefix') + 1]
    orig_make = pm.make_meter_env
    pm.make_meter_env = lambda base, meter, on_step=None: make_shadow_env(orig_make(base, meter, on_step))
    real_exit = os._exit

    def _exit(code):
        if code == 0:
            write_shadow(prefix)
        real_exit(code)
    os._exit = _exit
    return m70.main(argv)


# ------------------------------------------------------------------ child: teacher episode (CP1) / fixture
def cmd_teacher_episode(a):
    """One Stage 1 Easy 20k episode of a teacher as the policy: torch_ppo.evaluate planner path (deterministic), the
    evaluation wall mask applied to the teacher's scores (masked first maximum), M56's difficulty observer, the
    pickup meter and the shadow mechanism counters (all read-only)."""
    import m56_normal_gate as m56
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.ppo_v2 import movement_action_mask
    seed = int(a.seed)
    check = allowed_seed('fixture', seed)          # pre-prereg pipeline check on a check seed (not a CP1 episode)
    if a.teacher not in TEACHERS or not (check or allowed_seed('cp1', seed)):
        sys.exit('teacher / seed not allowed')
    if not check and not preregistered():
        sys.exit('CP1 teacher episodes need the M73 preregistration in the ledger')
    prefix = pathlib.Path(a.out_prefix)
    holder = {}
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, EASY, holder)
    meter = pm.EpisodeMeter(keep_decisions=True)
    torch_ppo.TaiseiEnv = pm.make_meter_env(torch_ppo.TaiseiEnv, meter)
    torch_ppo.TaiseiEnv = make_shadow_env(torch_ppo.TaiseiEnv)
    tel = {'mask_intervened': 0, 'gate_true': 0, 'decisions': 0}

    def planner(obs):
        env = holder['env']
        a_t, s_t, a3, s3, g = tpoc_label(env, obs)
        sc = s_t if a.teacher == 'tpoc' else s3
        un = a_t if a.teacher == 'tpoc' else a3
        act = masked_first_max(sc, movement_action_mask(obs))
        tel['decisions'] += 1
        tel['gate_true'] += int(g)
        tel['mask_intervened'] += int(act != un)
        return act

    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=EASY,
                    practice=False, max_frames=CAP)
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=seed, planner=planner, trace_callback=trace.append)
    m56._stamp_report(prefix, EASY)
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    write_gz(f'{prefix}.report.jsonl.gz', reports)
    pm_s = m70.write_meter(prefix, meter, extra={'kind': 'check' if check else 'cp1', 'teacher': a.teacher,
                                                 'seed': seed})
    write_shadow(prefix, extra=dict(tel, teacher=a.teacher, seed=seed))
    r = reports[0]
    print(json.dumps({'teacher': a.teacher, 'seed': seed, 'frames': r['frames'], 'cleared': r.get('cleared'),
                      'deaths': r['deaths'], 'pickups': pm_s['confirmed_item_pickups'],
                      'alive_above_poc': SHADOW['alive_above_poc']}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fixture(a):
    """Record committed test states (pre-prereg, check seed): a teacher plays (masked first maximum) for
    FIXTURE_DECISIONS decisions; every decision state is kept in memory with obs (player, boss, active bullets, active
    lasers), the raw bullet geometry, the 8 nearest item dys, the TSKILL3 feature row's boss flag + 40 item features,
    G, v3-m3 and T_poc scores; FIXTURE_PER_KIND G-true and G-false states are then taken evenly spaced."""
    import m58_oracle_relabel as m58
    import m36_teacher_geom as m36
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.ppo_v2 import movement_action_mask
    seed = int(a.seed)
    if a.teacher not in TEACHERS or not allowed_seed('fixture', seed):
        sys.exit('teacher / seed not allowed')
    m58._install()                      # TSKILL3 v1 observation (feature rows for the gate-equality test)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=EASY,
                    practice=False, max_frames=CAP, frames_per_action=1)
    rows = []
    with torch_ppo.TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=seed)
        if int(env.prev[0].difficulty) != EASY:
            sys.exit('difficulty mismatch')
        for k in range(a.decisions):
            raw = [list(map(float, r)) for r in m36.raw_enemy_bullets(env, obs)]
            a_t, s_t, a3, s3, g = tpoc_label(env, obs)
            f = torch_ppo.skill_features(obs)
            st, arr = env.prev
            dys = nearest_item_dys(arr['items'], st.player.position.x, st.player.position.y)
            nb = len(obs['player'])
            rows.append({'seed': seed, 'k': k, 'teacher': a.teacher,
                         'obs': {'player': [float(x) for x in obs['player']], 'boss': [float(x) for x in obs['boss']],
                                 'bullets': [[float(x) for x in b] for b in obs['bullets'] if len(b) >= 7 and b[6]],
                                 'lasers': [[float(x) for x in z] for z in obs['lasers'] if len(z) >= 4 and z[3]]},
                         'raw_bullets': raw, 'item_dys': dys, 'feat_boss_active': float(f[nb]),
                         'feat_items': [float(x) for x in f[FEATURE_ITEM_OFFSET:FEATURE_ITEM_OFFSET + 40]],
                         'gate': bool(g), 'v3m3_scores': [float(x) for x in s3], 'v3m3_label': int(a3),
                         'tpoc_scores': [float(x) for x in s_t], 'tpoc_label': int(a_t),
                         'mask': [bool(x) for x in movement_action_mask(obs)]})
            sc = s_t if a.teacher == 'tpoc' else s3
            obs, _, term, trunc, _ = env.step((masked_first_max(sc, movement_action_mask(obs)), 0))
            if term or trunc:
                break
    gt = [r for r in rows if r['gate']]
    gf = [r for r in rows if not r['gate']]

    def spaced(xs, n):
        if len(xs) <= n:
            return xs
        return [xs[(i * len(xs)) // n] for i in range(n)]
    keep = sorted(spaced(gt, FIXTURE_PER_KIND) + spaced(gf, FIXTURE_PER_KIND), key=lambda r: r['k'])
    write_gz(a.out, keep)
    print(json.dumps({'teacher': a.teacher, 'seed': seed, 'decisions': len(rows), 'gate_true': len(gt),
                      'gate_false': len(gf), 'kept': len(keep)}))
    return 0


# ------------------------------------------------------------------ orchestration helpers
def _w(path, obj):
    m70._w(path, obj)


def provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'python': sys.version.split()[0], 'torch': torch.__version__,
            'm72_sha256': M72_SHA256, 'm70_sha256': m72.M70_SHA256, 'm67_sha256': m70.M67_SHA256,
            'm61_sha256': m67.M61_SHA256, 'pickup_meter_sha256': sha256(HERE / 'pickup_meter.py'),
            'risk_aware_teacher_sha256': sha256(HERE / 'risk_aware_teacher.py'),
            'm73_sha256': sha256(HERE / 'm73_poc_teacher.py')}


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def evidence_scan(starts):
    """M72's scan rule (every integer under a seed-named key in every evidence *.json / *.jsonl except this task's
    own directory, ledger seed keys, used / forbidden ranges) on 1,000-blocks."""
    import m64_e29_normal_ppo as m64
    vals, files = m72.evidence_seed_values(skip_prefix='m73_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led_vals = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    used = list(m72.USED_BLOCKS) + list(m72.FORBIDDEN_RANGES) + list(m72.NEW_BLOCKS) + [(42152, 42167), (43000, 43099)]
    res = {}
    for s in starts:
        blk = (s, s + 999)
        hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
        led = [[i, v] for i, v in led_vals if blk[0] <= v <= blk[1]]
        res[str(s)] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
                       'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': led[:5],
                       'used_or_forbidden_overlaps': [u for u in used if overlaps(u, blk)]}
    return res


def scan_and_choose():
    starts = list(range(TEACHER_SCAN_FROM, TEACHER_SCAN_FROM + 5000, 1000))
    res = evidence_scan(starts)

    def busy(s):
        r = res[str(s)]
        return bool(r['evidence_overlaps'] or r['ledger_seed_key_hits'] or r['used_or_forbidden_overlaps'])
    return {'scan': res, 'chosen': choose_teacher_block(busy),
            'rule': 'first 1,000-block upward from 102000 with no collision'}


def teacher_job(R, bud, teacher, seed, d):
    a = R.a
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / f's1_{seed}'
    job = f'cp1_{teacher}_s1_{seed}'
    if pathlib.Path(f'{prefix}.shadow.json').exists():
        return
    if not bud.reserve(job, EP_WORST):
        bud.note({'job': job, 'skipped': 'hard_stop'})
        return
    rc, wall = R.run(ME + ['teacher-episode', *_lib(a), '--teacher', teacher, '--seed', str(seed),
                           '--out-prefix', str(prefix)], f'{prefix}.stderr.txt', prio=1)
    rep = read_gz(f'{prefix}.report.jsonl.gz')[0] if rc == 0 else None
    if rc == 0:
        pathlib.Path(f'{prefix}.stderr.txt').unlink()
    bud.settle(job, rep['frames'] if rep else EP_WORST, {'job': job, 'rc': rc, 'wall_s': wall,
                                                         'frames': rep['frames'] if rep else None})
    print(f'{time.strftime("%H:%M:%S")} {job} rc {rc} wall {wall} total {bud.total()}', flush=True)


# ------------------------------------------------------------------ checks (before the preregistration)
def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    apply()
    res = {'m72_sha256_ok': m72_file_ok(), 'm70_sha256_ok': m72.m70_file_ok(), 'm67_sha256_ok': m70.m67_file_ok(),
           'm61_sha256_ok': m67.m61_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'stage_of_phase': [m61.phase_stage(j) for j in range(LAST_PHASE + 1)], 'rollout_blocks': ROLLOUT_BLOCK,
           'child_entry_point': m61.ME, 'provenance': provenance(a)}
    sc = scan_and_choose()
    res['seed_scan'] = sc
    res['teacher_block_matches_scan'] = sc['chosen'] == TEACHER_BLOCK[0]
    m72c = json.loads((M72_DIR / 'cp1' / 'cp1.json').read_text())
    res['m72_control_children'] = {
        str(p): {'sha256_ok': sha256(M72_DIR / m72_ctrl_name(p) / f'cp1_model_phase{LAST_PHASE}.pt')
                 == m72c['training'][m72_ctrl_name(p)]['model_phase5_sha256'],
                 'val': m72c['val'][m72_ctrl_name(p)]['s1']} for p in PARENTS}
    tot = {k: sum(m72c['val'][m72_ctrl_name(p)]['s1'][k] for p in PARENTS) for k in ('pickups', 'clears', 'deaths')}
    res['m72_control_val_pooled'] = tot
    res['m72_control_val_matches_brief'] = tot == M72_CONTROL_VAL
    _w(out / 'checks.json', res)
    ok = (res['m72_sha256_ok'] and res['m70_sha256_ok'] and res['m67_sha256_ok'] and res['m61_sha256_ok']
          and all(res['parent_sha256_ok'].values()) and res['teacher_block_matches_scan']
          and all(x['sha256_ok'] for x in res['m72_control_children'].values()) and res['m72_control_val_matches_brief'])
    if not ok or a.static_only:
        print(json.dumps({k: v for k, v in res.items() if k != 'seed_scan'}, indent=1, default=float))
        print(json.dumps(sc['chosen']))
        return 0 if ok else 1
    R = m70.Run(a)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_LIMIT)
    fx = {}
    jobs = []
    for teacher, seed in (('v3m3', CHECK_SEEDS[0]), ('tpoc', CHECK_SEEDS[1])):
        def job(teacher=teacher, seed=seed):
            key = f'fixture_{teacher}_{seed}'
            path = out / f'fixture_{teacher}_{seed}.jsonl.gz'
            if not bud.reserve(key, FIXTURE_DECISIONS):
                bud.note({'job': key, 'skipped': 'hard_stop'})
                return
            rc, wall = R.run(ME + ['fixture', *_lib(a), '--teacher', teacher, '--seed', str(seed), '--out', str(path),
                                   '--decisions', str(FIXTURE_DECISIONS)], out / f'{key}.log', prio=1)
            bud.settle(key, FIXTURE_DECISIONS, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': FIXTURE_DECISIONS})
            fx[key] = {'rc': rc, 'log_tail': (out / f'{key}.log').read_text().splitlines()[-1:]}
        jobs.append(job)
    m72.Pool(a.nproc).run(jobs)
    res['fixtures'] = fx
    res['fixture_test'] = fixture_check(out)
    res['decisions'] = sum(bud.meta['charged'].values())
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'seed_scan'}, indent=1, default=float)[:6000])
    return 0


def frozen_scores_target(obs, raw_bullets, margin, target_y, horizon=18):
    """Frozen copy of risk_aware_teacher.risk_aware_scores_geom (velocity_mode 'exported') with target_y as an
    argument (test reference for T_poc on G-true states)."""
    import numpy as np
    import risk_aware_teacher as rt
    active = [b for b in obs["bullets"] if len(b) >= 7 and b[6]]
    p = obs["player"]
    px, py = float(p[0]) * rt.WIDTH, float(p[1]) * rt.HEIGHT
    boss = obs["boss"]
    target_x = max(rt.LEFT, min(rt.RIGHT, px + float(boss[1]) * rt.WIDTH)) if boss[0] else rt.WIDTH / 2.0
    n = len(active)
    moves = []
    for action in range(18):
        dx, dy = rt.DIRECTIONS[action % 9]
        norm = math.hypot(dx, dy) or 1.0
        speed = 2.5 if action >= 9 else 5.5
        moves.append((dx, dy, speed * dx / norm, speed * dy / norm))
    risks = [0.0] * 18
    if n:
        bdx = np.array([float(b[0]) * rt.WIDTH for b in active])
        bdy = np.array([float(b[1]) * rt.HEIGHT for b in active])
        bvx = np.array([float(b[2]) * 20.0 for b in active])
        bvy = np.array([float(b[3]) * 20.0 for b in active])
        th = np.array([float(r[0]) for r in raw_bullets]) + math.pi / 2.0
        ca, sa = np.cos(th), np.sin(th)
        semi_a = 0.5 * np.abs(np.array([float(r[1]) for r in raw_bullets]))
        semi_b = 0.5 * np.abs(np.array([float(r[2]) for r in raw_bullets]))
        vx = np.array([m[2] for m in moves])[:, None]
        vy = np.array([m[3] for m in moves])[:, None]
        rvx, rvy = bvx[None, :] - vx, bvy[None, :] - vy
        rs2 = rvx * rvx + rvy * rvy
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = np.where(rs2 > 1e-10, np.clip(-(bdx[None, :] * rvx + bdy[None, :] * rvy) / np.where(rs2 > 1e-10, rs2, 1.0),
                                               0.0, float(horizon)), 0.0)
        qx, qy = bdx[None, :] + rvx * tt, bdy[None, :] + rvy * tt
        uu = qx * ca[None, :] + qy * sa[None, :]
        vv = qx * sa[None, :] - qy * ca[None, :]
        dist = rt.ellipse_distance(uu, vv, np.broadcast_to(semi_a, uu.shape), np.broadcast_to(semi_b, uu.shape))
        clearance = np.maximum(0.0, dist - float(margin))
        r = 110.0 * np.exp(-clearance / 14.0) / (1.0 + tt / 18.0)
        risks = [float(x) for x in r.sum(axis=1)]
    scores = []
    for action in range(18):
        dx, dy, vx_, vy_ = moves[action]
        nx, ny = px + vx_ * horizon, py + vy_ * horizon
        wall_cost = rt._wall_penalty(px, py, nx, ny, vx_, vy_)
        position_cost = .022 * abs(max(rt.LEFT, min(rt.RIGHT, nx)) - target_x) + .016 * abs(
            max(rt.TOP, min(rt.BOTTOM, ny)) - target_y)
        risk = risks[action]
        for z in obs["lasers"]:
            if len(z) < 4 or not z[3]:
                continue
            lx, ly = float(z[0]) * rt.WIDTH, float(z[1]) * rt.HEIGHT
            t = min(horizon, 8)
            sep = math.hypot(lx - vx_ * t, ly - vy_ * t)
            clearance = max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0)
            risk += 60.0 * math.exp(-clearance / 16.0)
        motion_cost = .04 * (abs(dx) + abs(dy))
        scores.append(-risk - wall_cost - position_cost - motion_cost)
    return scores


def fixture_rows(d):
    rows = []
    for q in sorted(pathlib.Path(d).glob('fixture_*.jsonl.gz')):
        rows += read_gz(q)
    return rows


def fixture_check(d):
    """The brief's three teacher tests on the committed fixture states (also run in CI by test_m73_poc_teacher.py)."""
    from risk_aware_teacher import risk_aware_scores_geom
    import m58_oracle_relabel as m58
    rows = fixture_rows(d)
    gf = [r for r in rows if not r['gate']]
    gt = [r for r in rows if r['gate']]
    f_ident = f_rec = t_tol = t_lab = feat_eq = 0
    worst = 0.0
    for r in rows:
        s3 = [float(x) for x in risk_aware_scores_geom(r['obs'], r['raw_bullets'], m58.MARGIN)]
        g = gate(bool(r['obs']['boss'][0]), r['item_dys'])
        feat_eq += int(g == gate_from_features(r['feat_boss_active'], r['feat_items']) == r['gate'])
        if not r['gate']:
            f_rec += int(s3 == r['v3m3_scores'])
            f_ident += int(tpoc_scores(s3, r['obs'], False) == s3 and r['tpoc_scores'] == r['v3m3_scores']
                           and r['tpoc_label'] == r['v3m3_label'])
        else:
            ref = frozen_scores_target(r['obs'], r['raw_bullets'], m58.MARGIN, POC_TARGET_Y)
            got = tpoc_scores(s3, r['obs'], True)
            err = max(abs(x - y) for x, y in zip(got, ref))
            worst = max(worst, err)
            t_tol += int(err <= 1e-9)
            t_lab += int(first_max(got) == r['tpoc_label'])
    return {'states': len(rows), 'gate_false': len(gf), 'gate_true': len(gt),
            'gate_false_v3m3_recomputed_bit_identical': f_rec, 'gate_false_tpoc_bit_identical_to_v3m3': f_ident,
            'gate_true_within_1e-9_of_frozen_target140': t_tol, 'gate_true_max_abs_error': worst,
            'gate_true_label_reproduced': t_lab, 'gate_obs_equals_gate_features': feat_eq,
            'gate_true_label_differs_from_v3m3': sum(r['tpoc_label'] != r['v3m3_label'] for r in gt),
            'pass': bool(len(gf) >= 200 and len(gt) >= 200 and f_rec == f_ident == len(gf) and t_tol == t_lab == len(gt)
                         and feat_eq == len(rows))}


# ------------------------------------------------------------------ CP1: teacher check
def teacher_summary(d, teacher):
    d = pathlib.Path(d)
    per = []
    for s in TEACHER_SEEDS:
        pre = d / f's1_{s}'
        if not pathlib.Path(f'{pre}.shadow.json').exists():
            return None
        rep = read_gz(f'{pre}.report.jsonl.gz')[0]
        pk = json.loads(pathlib.Path(f'{pre}.pickups.json').read_text())
        sh = json.loads(pathlib.Path(f'{pre}.shadow.json').read_text())
        dif = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
        per.append({'seed': s, 'cleared': bool(rep.get('cleared')), 'deaths': int(rep['deaths']),
                    'frames': int(rep['frames']), 'alive_frames': int(rep['alive_frames']),
                    'bombs': int(rep['bombs_used']), 'pickups': pk['confirmed_item_pickups'],
                    'point': pk['point_pickups'], 'power': pk['power_pickups'], 'other': pk['other_pickups'],
                    'lost': pk['items_lost'], 'y_band': pk['pickups_by_y_band'], 'by_type': pk['pickups_by_type'],
                    'impossible': pk['impossible_pickups'],
                    'power_check': [pk['power_check']['eligible'], pk['power_check']['consistent']],
                    'alive': sh['alive'], 'alive_above_poc': sh['alive_above_poc'],
                    'gate_true_alive': sh['gate_true_alive'], 'tpoc_v3m3_differ_alive': sh['tpoc_v3m3_differ_alive'],
                    'mask_intervened': sh['mask_intervened'], 'difficulty_ok': dif['reported_difficulty_values'] == [EASY]})

    def tot(k):
        return sum(r[k] for r in per)
    return {'teacher': teacher, 'per_seed': per, 'pickups': tot('pickups'), 'clears': sum(r['cleared'] for r in per),
            'deaths': tot('deaths'), 'bombs': tot('bombs'), 'point': tot('point'), 'power': tot('power'),
            'other': tot('other'), 'lost': tot('lost'), 'alive': tot('alive'), 'alive_above_poc': tot('alive_above_poc'),
            'share_alive_above_poc': tot('alive_above_poc') / tot('alive') if tot('alive') else 0.0,
            'y_band': {b: sum(r['y_band'][b] for r in per) for b in pm.Y_BANDS},
            'gate_true_share_alive': tot('gate_true_alive') / tot('alive') if tot('alive') else 0.0,
            'tpoc_v3m3_label_disagreement_alive': tot('tpoc_v3m3_differ_alive') / tot('alive') if tot('alive') else 0.0,
            'mask_intervened': tot('mask_intervened'), 'impossible': tot('impossible'),
            'mean_alive_frames': tot('alive_frames') / len(per), 'difficulty_ok': all(r['difficulty_ok'] for r in per)}


def cp1_compute(out):
    out = pathlib.Path(out)
    s = {t: teacher_summary(out / 'cp1' / t, t) for t in TEACHERS}
    if any(v is None for v in s.values()):
        return s, {'pass': False, 'reason': 'incomplete (infrastructure failure or budget stop)'}
    g = cp1_pass(s['tpoc'], s['v3m3'])
    g['difficulty_ok'] = all(v['difficulty_ok'] for v in s.values())
    g['bombs'] = {t: s[t]['bombs'] for t in TEACHERS}
    if not g['difficulty_ok']:
        g['pass'], g['reason'] = False, 'difficulty check failed'
    return s, g


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M73 preregistration in the ledger')
    apply()
    out = pathlib.Path(a.out_dir)
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    R = m70.Run(a)
    bud = m67.Budget(out / 'cp1' / 'budget.json', 0, CP1_HARD_STOP)
    t0 = time.time()
    jobs = [lambda t=t, s=s: teacher_job(R, bud, t, s, out / 'cp1' / t) for s in TEACHER_SEEDS for t in TEACHERS]
    m72.Pool(a.nproc).run(jobs)
    _w(out / 'cp1' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a),
                                        'checks_decisions': chk.get('decisions')})
    return cp1_finalize(out)


def cp1_finalize(out):
    out = pathlib.Path(out)
    s, g = cp1_compute(out)
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'cp1': g, 'teachers': s,
           'seeds': TEACHER_SEEDS, 'decisions_cp1': sum(bud['charged'].values()), 'hard_stop': CP1_HARD_STOP,
           'failed_jobs': [j for j in bud['jobs'] if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in bud['jobs'] if 'skipped' in j]}
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({'cp1': g, 'decisions_cp1': res['decisions_cp1']}, indent=1, default=float))
    return 0


def cp1_y_profile(out):
    """Report only (added after CP1 ran; reads committed traces + shadow rows): where the alive player is, overall and
    on G-true states, per teacher."""
    out = pathlib.Path(out)
    res = {}
    for t in TEACHERS:
        ys, yg = [], []
        for s in TEACHER_SEEDS:
            tr = read_gz(out / 'cp1' / t / f's1_{s}.trace.jsonl.gz')
            sh = read_gz(out / 'cp1' / t / f's1_{s}.shadow_rows.jsonl.gz')
            for r, x in zip(tr, sh):
                if r['pre']['alive']:
                    y = r['pre']['player_y'] * 560.0
                    ys.append(y)
                    if x[1]:
                        yg.append(y)
        ys.sort()
        yg.sort()

        def q(a, p):
            return round(a[int(p * (len(a) - 1))], 1) if a else None
        res[t] = {'alive_decisions': len(ys), 'y_quantiles_5_25_50_75': [q(ys, p) for p in (.05, .25, .5, .75)],
                  'share_alive_y_lt_300': sum(y < 300 for y in ys) / len(ys),
                  'share_alive_y_lt_poc': sum(y < pm.POC_Y for y in ys) / len(ys),
                  'gate_true_alive': len(yg), 'gate_true_y_quantiles_5_50': [q(yg, p) for p in (.05, .5)]}
    _w(out / 'cp1' / 'y_profile.json', res)
    return res


# ------------------------------------------------------------------ CP2: student (ARM) + Stage 1 validation
def chain(R, bud, p, t0):
    a = R.a
    name = poc_name(p)
    cdir, work = pathlib.Path(a.out_dir) / name, pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(LAST_PHASE + 1):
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
        cmd = m61._phase_cmd(a, p, j, work, cdir) + ['--arm', 'ctrl']
        rc, wall = R.run(cmd, str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        bud.settle(key, worst, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': worst})
        print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} total {bud.total()}', flush=True)
        if not ok:
            return
    model = work / f'model_phase{LAST_PHASE}.pt'
    shutil.copyfile(model, cdir / f'cp2_model_phase{LAST_PHASE}.pt')
    shutil.copyfile(work / f'state_phase{LAST_PHASE}.json', cdir / f'cp2_state_phase{LAST_PHASE}.json')
    sha = sha256(model)
    for s in VAL_SEEDS:
        m70.episode_job(R, bud, 'val', name, model, sha, 1, s, cdir / f'val_phase{LAST_PHASE}', 1)


def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M73 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
    if not c1['cp1']['pass']:
        sys.exit('CP1 did not pass: no student training')
    apply()
    R = m70.Run(a)
    bud = m67.Budget(out / 'cp2' / 'budget.json', 0, CP2_HARD_STOP)
    Pool = m72.Pool
    Pool(a.nproc).run([lambda p=p, it=it: m70.rebuild_job(R, bud, p, it) for p in PARENTS
                       for it in range(m61.M54_ITERS)])
    for p in PARENTS:
        ok, _ = m61.rebuild_ok(a.work_dir, p)
        if not ok:
            _w(out / 'cp2' / 'rebuild_failed.json', {'parent': p})
            sys.exit(f'aux-buffer rebuild of {p} failed')
    t0 = time.time()
    mp = out / 'cp2' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = provenance(a)
    _w(mp, meta)
    ths = [threading.Thread(target=chain, args=(R, bud, p, t0)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return cp2_finalize(out)


def shadow_summary(d, seeds):
    d = pathlib.Path(d)
    sh = [json.loads((d / f's1_{s}.shadow.json').read_text()) for s in seeds if (d / f's1_{s}.shadow.json').exists()]
    keys = ('decisions', 'alive', 'alive_above_poc', 'gate_true_alive', 'agree_tpoc_on_gate', 'agree_v3m3_on_gate',
            'agree_tpoc_all_alive', 'tpoc_v3m3_differ_alive')
    t = {k: sum(x[k] for x in sh) for k in keys}
    t['episodes'] = len(sh)
    t['student_agreement_with_tpoc_on_gate_true'] = t['agree_tpoc_on_gate'] / t['gate_true_alive'] if t['gate_true_alive'] else None
    t['student_agreement_with_v3m3_on_gate_true'] = t['agree_v3m3_on_gate'] / t['gate_true_alive'] if t['gate_true_alive'] else None
    t['share_alive_above_poc'] = t['alive_above_poc'] / t['alive'] if t['alive'] else None
    return t


def gate_training_summary(cdir):
    per = []
    for j in range(LAST_PHASE + 1):
        q = pathlib.Path(cdir) / 'gate' / f'phase{j}.json'
        if q.exists():
            per.append(json.loads(q.read_text()))
    return per


def cp2_compute(out):
    out = pathlib.Path(out)
    vals = {poc_name(p): m70.val_summary(out / poc_name(p) / f'val_phase{LAST_PHASE}', stages=(1,)) for p in PARENTS}
    if not all(v is not None for v in vals.values()):
        return vals, {'pass': False, 'reason': 'incomplete (infrastructure failure, budget or wall stop)'}

    def tot(k):
        return sum(vals[poc_name(p)]['s1'][k] for p in PARENTS)
    g = cp2_pass(tot('pickups'), tot('clears'), tot('deaths'))
    g['m72_control_val'] = dict(M72_CONTROL_VAL)
    g['difficulty_ok'] = all(v['s1']['difficulty_ok'] for v in vals.values())
    g['bombs'], g['fatal_outward'] = tot('bombs'), tot('fatal_outward')
    if not g['difficulty_ok']:
        g['pass'], g['reason'] = False, 'difficulty check failed'
    return vals, g


def write_card(cdir, p, ph):
    if not ph:
        return
    pk = [json.loads((pathlib.Path(cdir) / 'pickups' / f'phase{x["phase"]}.json').read_text()) for x in ph]
    gt = gate_training_summary(cdir)
    _w(pathlib.Path(cdir) / 'DATASET_CARD.json', {
        'name': f'{poc_name(p)}_rollout_aux_labels', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'content': 'on-policy Stage 1 Easy rollout states of phase indices 0-5 (incl. the phase-0 critic warm-up; '
                   'TSKILL3 v1 features in the work dir; step logs + label files committed) labelled by T_poc '
                   '(m73_poc_teacher.poc_teacher_label: v3-m3 = m58.v3m3, with the position target_y 140 instead of 480 '
                   'when the boss is inactive and >= 4 of the 8 nearest items have dy < -28 px); step-log field v31 = '
                   'T_poc label, m3 = v3-m3 label. Used as aux-CE targets in the M63 recipe FIFO 200k buffer that starts '
                   'from the lineage M54 aggregate (rebuilt by replay; v3.1 / v3-m3 labels, 150,000 states)',
        'states': sum(x['decisions'] for x in ph), 'phases': [x['phase'] for x in ph],
        'stages': [x['stage'] for x in ph], 'difficulty': 'Easy (1)',
        'game_seed_block': [ROLLOUT_BLOCK[p], ROLLOUT_BLOCK[p] + 999],
        'game_seeds_used': sorted({s for x in ph for s in x['game_seeds']}),
        'torch_seeds': [m70.actual_torch_seed(p, x['phase']) for x in ph],
        'labels_mask_invalid': sum(x['labels_mask_invalid'] for x in ph),
        'gate_true_states': sum(x['gate_true'] for x in gt), 'labels_differing_from_v3m3': sum(x['label_differs'] for x in gt),
        'item_pickups_in_rollouts': sum(x['confirmed_item_pickups'] for x in pk),
        'reward': 'v2.1 (beta 0, M72 CONTROL)',
        'oracle_fatal_sample': 'not drawn (CP1 measured T_poc as a policy on 12 training seeds: clears / deaths in '
                               'cp1/cp1.json)',
        'known_limits': ['teacher labels are a geometric risk model, not ground truth',
                         'the gate parameters (4 items, -28 px, 140) are fixed by the brief, not tuned',
                         'pickup meter counts disappear-while-attracted / within grab radius (pickup_meter.py)']})


def cp2_finalize(out):
    out = pathlib.Path(out)
    vals, g = cp2_compute(out)
    res = {'task': TASK_ID, 'checkpoint': 'CP2', 'preregistration': PREREGISTRATION, 'cp2': g,
           'complete': all(v is not None for v in vals.values()), 'val_seeds': VAL_SEEDS, 'val': vals,
           'training': {}, 'gate_training': {}, 'shadow_val': {}}
    for p in PARENTS:
        cdir = out / poc_name(p)
        ph, summ = m72.training_summary(cdir)
        mp = cdir / f'cp2_model_phase{LAST_PHASE}.pt'
        summ['model_phase5_sha256'] = sha256(mp) if mp.exists() else None
        res['training'][poc_name(p)] = summ
        res['gate_training'][poc_name(p)] = gate_training_summary(cdir)
        res['shadow_val'][poc_name(p)] = shadow_summary(cdir / f'val_phase{LAST_PHASE}', VAL_SEEDS)
        write_card(cdir, p, ph)
    bud = json.loads((out / 'cp2' / 'budget.json').read_text())
    res['decisions_cp2'] = sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('rebuild_', 'train_', 'val_')}
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP2_HARD_STOP
    _w(out / 'cp2' / 'cp2.json', res)
    print(json.dumps({'cp2': g, 'decisions_cp2': res['decisions_cp2']}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ CP3: dev evaluation (queued; M70's episode code)
def cp3_models(out):
    c2 = json.loads((pathlib.Path(out) / 'cp2' / 'cp2.json').read_text())
    m72c = json.loads((M72_DIR / 'cp1' / 'cp1.json').read_text())
    ms = {}
    for p in PARENTS:
        ms[poc_name(p)] = (pathlib.Path(out) / poc_name(p) / f'cp2_model_phase{LAST_PHASE}.pt',
                           c2['training'][poc_name(p)]['model_phase5_sha256'])
        ms[m72_ctrl_name(p)] = (M72_DIR / m72_ctrl_name(p) / f'cp1_model_phase{LAST_PHASE}.pt',
                                m72c['training'][m72_ctrl_name(p)]['model_phase5_sha256'])
        ms[f'parent_{p}'] = (m67.parent_model(p), m67.parent_sha(p))
    return ms


def cmd_cp3(a):
    if not preregistered():
        sys.exit('CP3 needs the M73 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c2 = json.loads((out / 'cp2' / 'cp2.json').read_text())
    if not c2['cp2']['pass']:
        sys.exit('CP2 did not pass: no dev evaluation')
    apply()
    R = m70.Run(a)
    bud = m67.Budget(out / 'cp3' / 'budget.json', 0, CP3_HARD_STOP)
    t0 = time.time()
    ms = cp3_models(out)
    for n, (m, h) in ms.items():
        if sha256(m) != h:
            sys.exit(f'{m} sha256 differs from the committed value')
    jobs = [lambda n=n, s=s: m70.episode_job(R, bud, 'dev', n, ms[n][0], ms[n][1], 1, s, out / 'dev' / n, 1,
                                             deadline=a.deadline_epoch)
            for s in DEV_SEEDS for n in ms]
    m72.Pool(a.nproc).run(jobs)
    _w(out / 'cp3' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a)})
    return cp3_finalize(out)


def cp3_compute(out):
    out = pathlib.Path(out)
    dev = {n: m70.dev_summary(out / 'dev' / n) for p in PARENTS
           for n in (poc_name(p), m72_ctrl_name(p), f'parent_{p}')}
    if not all(x is not None for x in dev.values()):
        return dev, {'verdict': 'INDETERMINATE', 'reason': 'incomplete'}, None
    match = {str(p): m70.m63_parent_match(p, dev[f'parent_{p}']) for p in PARENTS}

    def tot(f, k):
        return sum(dev[f(p)][k] for p in PARENTS)
    v = final_verdict(tot(poc_name, 'pickups'), tot(m72_ctrl_name, 'pickups'),
                      sum(dev[f'parent_{p}']['pickups'] for p in PARENTS),
                      {p: dev[poc_name(p)]['pickups'] for p in PARENTS},
                      {p: dev[m72_ctrl_name(p)]['pickups'] for p in PARENTS},
                      tot(poc_name, 'clears'), tot(poc_name, 'deaths'), tot(m72_ctrl_name, 'deaths'),
                      tot(poc_name, 'bombs'), tot(poc_name, 'fatal_outward'),
                      complete=all(dev[k]['difficulty_ok'] for k in dev))
    return dev, v, match


def cp3_finalize(out):
    out = pathlib.Path(out)
    dev, v, match = cp3_compute(out)
    res = {'task': TASK_ID, 'checkpoint': 'CP3', 'preregistration': PREREGISTRATION, 'verdict': v, 'dev': dev,
           'parents_equal_m63_dev_games': match, 'dev_seeds': DEV_SEEDS}
    if all(x is not None for x in dev.values()):
        groups = {'arm_tpoc': poc_name, 'control_m72': m72_ctrl_name, 'parents': lambda p: f'parent_{p}'}
        res['sums'] = {g: {k: sum(dev[f(p)][k] for p in PARENTS)
                           for k in ('pickups', 'point', 'power', 'other', 'lost', 'clears', 'deaths', 'bombs')}
                       for g, f in groups.items()}
        res['y_band'] = {g: {b: sum(dev[f(p)]['y_band'][b] for p in PARENTS) for b in pm.Y_BANDS}
                         for g, f in groups.items()}
    bud = json.loads((out / 'cp3' / 'budget.json').read_text())
    res['decisions_cp3'] = sum(bud['charged'].values())
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    _w(out / 'cp3' / 'result.json', res)
    print(json.dumps({'verdict': v, 'sums': res.get('sums'), 'parents_match': match}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ recompute
def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if (out / n).exists() and sha256(out / n) != d]
    res = {'manifest_mismatches': bad}
    if list((out / 'checks').glob('fixture_*.jsonl.gz')):
        res['fixture_check'] = fixture_check(out / 'checks')
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        _, g = cp1_compute(out)
        res['cp1_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp1']
        res['cp1_pass'] = g['pass']
    if (out / 'cp2' / 'cp2.json').exists():
        m70.VAL_SEEDS = {1: list(VAL_SEEDS)}
        com = json.loads((out / 'cp2' / 'cp2.json').read_text())
        _, g = cp2_compute(out)
        res['cp2_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp2']
        res['cp2_pass'] = g['pass']
    if (out / 'cp3' / 'result.json').exists():
        com = json.loads((out / 'cp3' / 'result.json').read_text())
        _, v, _ = cp3_compute(out)
        res['cp3_reproduced'] = json.loads(json.dumps(v, default=float)) == com['verdict']
        res['verdict'] = v['verdict']
    print(json.dumps(res, default=float))
    ok = not bad and all(res.get(k, True) for k in ('cp1_reproduced', 'cp2_reproduced', 'cp3_reproduced')) \
        and res.get('fixture_check', {'pass': True})['pass']
    return 0 if ok else 1


def write_manifest(out, name='SHA256SUMS'):
    m70.write_manifest(out, name)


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
    if mode == 'val-episode':
        apply()
        return cmd_val_episode_child(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('checks', 'cp1', 'cp2', 'cp3'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=int, default=WALL_LIMIT_S)
        s.add_argument('--static-only', action='store_true')
        s.add_argument('--deadline-epoch', type=float, default=None, help='cp3: start no new episode after this time')
    for name in ('teacher-episode', 'fixture'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--teacher', required=True, choices=TEACHERS)
        s.add_argument('--seed', type=int, required=True)
        s.add_argument('--out-prefix')
        s.add_argument('--out')
        s.add_argument('--decisions', type=int, default=FIXTURE_DECISIONS)
    s = sub.add_parser('recompute')
    s.add_argument('evidence_dir', nargs='?', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode in ('teacher-episode', 'fixture'):
        apply()
        return {'teacher-episode': cmd_teacher_episode, 'fixture': cmd_fixture}[a.mode](a)
    return {'checks': cmd_checks, 'cp1': cmd_cp1, 'cp2': cmd_cp2, 'cp3': cmd_cp3, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
