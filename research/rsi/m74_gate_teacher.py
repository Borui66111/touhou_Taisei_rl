#!/usr/bin/env python3
"""M74 (G6 LONG): P2 collectibles via a persistent-gate pickup teacher (Stage 1 Easy).

claude/taisei-rsi-worker-brief-20261206.md task M74 (rank 1; supervisor Cycle 40).
H74 (brief): T_poc (M73) failed CP1 because its gate releases while the player is still below the items. A gate that
stays on while ANY of the 8 nearest items is above the player lets the teacher reach the auto-collect line; with the
same or a stronger pull to y = 140 it raises Stage 1 Easy pickups >= 30% over v3-m3 without losing clears, and the
anchored student inherits it.

Teachers (brief; parameters fixed: 1 item, -28 px, 140.0, w in {.016, .048}; no other tuning):
  * gate G1 = boss inactive (obs['boss'][0] false) and >= 1 of the 8 nearest items -- the same 8 items in the same
    order as obs_tskill3.item_block -- has dy < -28 px;
  * G1 false: scores = m58.v3m3 exactly; G1 true: per action add .016 x |clamp(ny) - 480| - w x |clamp(ny) - 140|
    (exact nx/ny, clamp and horizon 18 of risk_aware_scores_geom), i.e. the position term .016 x |ny - 480| is
    replaced by w x |ny - 140|; label = first argmax (as v3-m3);
  * T_A: w = .016 (M73's pull, only the gate changed); T_B: w = .048 (gate changed + pull x3).
CP1 selection rule (brief verbatim): among T_A / T_B with clears >= v3-m3 clears - 1 and deaths <= v3-m3 deaths + 6,
select the one with the higher pooled pickups (tie -> T_A).

THIN WRAPPER around research/rsi/m73_poc_teacher.py (byte-identical, sha256 pinned in M73_SHA256 and checked in
every process): its gate threshold (module constant GATE_MIN_ITEMS) is set to 1 and its per-action delta function
(poc_delta, called by tpoc_scores) is replaced by the brief's w-delta; everything else -- fixtures, teacher-as-policy
pipeline pieces, the shadow labeller, CP2 student chains (M72 CONTROL recipe with the teacher's aux labels for the new
states), the queued CP3 dev orchestrator, the checkpoint rules for CP2 and the final verdict -- is M73's committed
code, called unchanged. No simulator patch, no core-module edit.

Modes: checks / cp1 / cp2 / cp3 / recompute; children: teacher-episode / rebuild / phase / val-episode.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m73_poc_teacher as m73  # noqa: E402
import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import pickup_meter as pm  # noqa: E402
from m58_oracle_relabel import sha256, read_gz, write_gz  # noqa: E402

M73_SHA256 = '11a93e02bfa6b9f493754949c0d2a801e178cf7127278e19f1b3b5dd343410c8'
PREREGISTRATION = 'T-20261128-225'
PREREG_MARK = 'M74 preregistration'
TASK_ID, EXPERIMENT = 'M74', 'E36'
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm74_gate_teacher_20261206'
M73_DIR = EVIDENCE / 'm73_poc_teacher_20261206'
M73_FIXTURES = M73_DIR / 'checks'
EASY = 1

# ---- teachers (brief; fixed)
GATE_MIN_ITEMS, GATE_DY_PX, N_NEAREST = 1, -28.0, 8
POC_TARGET_Y, BASE_TARGET_Y, BASE_WEIGHT, HORIZON = 140.0, 480.0, .016, 18
VARIANTS = {'ta': .016, 'tb': .048}
TEACHERS = ('v3m3', 'ta', 'tb')
SHADOW_VARIANT_FOR_V3M3 = 'ta'    # report only: G1 / label-disagreement counters on v3-m3 episodes use T_A's labels

# ---- seeds. Teacher-check block: rule fixed before the scan = the first 1,000-block upward from 103000 with no
# collision (evidence seed-keyed integers, ledger seed keys, used / forbidden ranges incl. M73's 102000-102999);
# checks/checks.json -> seed_scan.
TEACHER_SCAN_FROM = 103000
TEACHER_BLOCK = (103000, 103999)
TEACHER_SEEDS = list(range(TEACHER_BLOCK[0], TEACHER_BLOCK[0] + 12))
CHECK_SEEDS = [TEACHER_BLOCK[0] + 500]          # one pre-prereg pipeline episode (T_B), training side
M73_BLOCK = (102000, 102999)
ROLLOUT_BLOCK = dict(m72.BLOCK)                 # 85000 / 100000 / 101000, as M72 CONTROL / M73
VAL_SEEDS = list(range(96400, 96404))
DEV_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
CAP = 20_000
EP_WORST = CAP + m61.EP_SLACK

# ---- budgets (brief): M74 <= 3.9M; CP1 <= 0.6M; CP2 <= 1.3M incl. the 450k aux rebuild; CP3 <= 2.0M
TOTAL_BUDGET = 3_900_000
CP1_HARD_STOP, CP2_HARD_STOP, CP3_HARD_STOP = 600_000, 1_300_000, 2_000_000
CHECKS_LIMIT = 50_000
# ---- CP thresholds (brief verbatim)
CP1_PICK_RATIO, CP1_CLEAR_SLACK, CP1_DEATH_SLACK = Fraction(130, 100), 1, 6
M72_CONTROL_VAL = {'pickups': 12644, 'clears': 12, 'deaths': 3}
CP2_MIN_PICKUPS, CP2_MIN_CLEARS, CP2_MAX_DEATHS = 14541, 11, 9    # 14,541 = ceil(1.15 x 12,644)
LAST_PHASE = 5
WALL_LIMIT_S = int(3.5 * 3600)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def gate_name(p):
    return f'm74_gate_of_{p}'


def m73_file_ok():
    return sha256(HERE / 'm73_poc_teacher.py') == M73_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan' \
                and PREREG_MARK in json.dumps(e):
            return True
    return False


# ------------------------------------------------------------------ pure teacher helpers (tested)
def gate1(boss_active, dys):
    """G1: boss inactive and >= 1 of the (<= 8) nearest items has dy < -28 px."""
    return (not boss_active) and sum(1 for d in list(dys)[:N_NEAREST] if d < GATE_DY_PX) >= GATE_MIN_ITEMS


def gate1_from_features(feat_boss_active, feat_items):
    dys = [float(feat_items[5 * k + 1]) * 560.0 for k in range(N_NEAREST)]
    return gate1(bool(feat_boss_active), dys)


def gate_delta(obs, w, horizon=HORIZON):
    """Per action: .016 x |clamp(ny) - 480| - w x |clamp(ny) - 140| with risk_aware_scores_geom's nx/ny/clamp."""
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
        out.append(BASE_WEIGHT * abs(cy - BASE_TARGET_Y) - w * abs(cy - POC_TARGET_Y))
    return out


def scores_w(v3m3_scores, obs, g, w):
    if not g:
        return list(v3m3_scores)
    return [s + d for s, d in zip(v3m3_scores, gate_delta(obs, w))]


def first_max(scores):
    return m73.first_max(scores)


# ------------------------------------------------------------------ pure checkpoint rules (tested)
def select_teacher(s):
    """Brief CP1 selection rule verbatim: among T_A / T_B with clears >= v3-m3 clears - 1 and deaths <= v3-m3 deaths
    + 6, select the one with the higher pooled pickups (tie -> T_A). None if neither qualifies."""
    v = s['v3m3']
    elig = [t for t in ('ta', 'tb') if s[t]['clears'] >= v['clears'] - CP1_CLEAR_SLACK
            and s[t]['deaths'] <= v['deaths'] + CP1_DEATH_SLACK]
    if not elig:
        return None
    return max(elig, key=lambda t: (s[t]['pickups'], 1 if t == 'ta' else 0))


def cp1_pass(s):
    """Brief CP1: a teacher is selected and its pooled pickups >= 1.30 x v3-m3 and its alive share above the line > 0."""
    v = s['v3m3']
    sel = select_teacher(s)
    res = {'selected': sel, 'selected_w': VARIANTS.get(sel), 'v3m3_pickups': v['pickups'],
           'eligible': {t: bool(s[t]['clears'] >= v['clears'] - CP1_CLEAR_SLACK
                                and s[t]['deaths'] <= v['deaths'] + CP1_DEATH_SLACK) for t in ('ta', 'tb')},
           'pickups': {t: s[t]['pickups'] for t in TEACHERS}, 'clears': {t: s[t]['clears'] for t in TEACHERS},
           'deaths': {t: s[t]['deaths'] for t in TEACHERS},
           'pickup_ratio': {t: (float(Fraction(s[t]['pickups'], v['pickups'])) if v['pickups'] else None)
                            for t in ('ta', 'tb')},
           'alive_share_above_poc': {t: (s[t]['alive_above_poc'] / s[t]['alive'] if s[t]['alive'] else 0.0)
                                     for t in TEACHERS}}
    if sel is None:
        res.update(pickups_pass=False, above_pass=False, selected_pass=False, **{'pass': False})
        return res
    t = s[sel]
    p1 = (v['pickups'] == 0 and t['pickups'] > 0) or (v['pickups'] > 0
                                                         and Fraction(t['pickups'], v['pickups']) >= CP1_PICK_RATIO)
    p2 = t['alive_above_poc'] > 0
    res.update(selected_pass=True, pickups_pass=bool(p1), above_pass=bool(p2), **{'pass': bool(p1 and p2)})
    return res


def cp2_pass(arm_pick, arm_clears, arm_deaths):
    return m73.cp2_pass(arm_pick, arm_clears, arm_deaths)


def final_verdict(*args, **kw):
    """M70 / M72 / M73 final criteria verbatim (m70.final_verdict)."""
    return m70.final_verdict(*args, **kw)


def overlaps(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def choose_teacher_block(busy, start=TEACHER_SCAN_FROM, limit=120000):
    return m73.choose_teacher_block(busy, start, limit)


def allowed_seed(kind, seed):
    if seed in SEALED:
        return False
    return {'cp1': seed in TEACHER_SEEDS, 'check': seed in CHECK_SEEDS}.get(kind, False)


# ------------------------------------------------------------------ frozen reference (test only)
def frozen_scores_w(obs, raw_bullets, margin, w, horizon=18):
    """Frozen copy of risk_aware_teacher.risk_aware_scores_geom (velocity_mode 'exported') with the position term
    .016 x |clamp(ny) - 480| replaced by w x |clamp(ny) - 140| (test reference for T_A / T_B on G1-true states)."""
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
        position_cost = .022 * abs(max(rt.LEFT, min(rt.RIGHT, nx)) - target_x) + w * abs(
            max(rt.TOP, min(rt.BOTTOM, ny)) - POC_TARGET_Y)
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


def fixture_check(d=M73_FIXTURES):
    """The brief's teacher tests on M73's committed fixture states (880 states; also run in CI):
    G1 false -> scores bit-identical to m58.v3m3 (recomputed) and T_A / T_B scores = v3-m3 scores; G1 true -> T_A / T_B
    scores within 1e-9 of the frozen copy with w x |ny - 140| (both w); G1(obs) = G1(features) on every state."""
    from risk_aware_teacher import risk_aware_scores_geom
    import m58_oracle_relabel as m58
    rows = m73.fixture_rows(d)
    n_false = n_true = rec = ident = feat_eq = 0
    tol = {t: 0 for t in VARIANTS}
    lab = {t: 0 for t in VARIANTS}
    differs = {t: 0 for t in VARIANTS}
    worst = {t: 0.0 for t in VARIANTS}
    for r in rows:
        s3 = [float(x) for x in risk_aware_scores_geom(r['obs'], r['raw_bullets'], m58.MARGIN)]
        g = gate1(bool(r['obs']['boss'][0]), r['item_dys'])
        feat_eq += int(g == gate1_from_features(r['feat_boss_active'], r['feat_items']))
        if not g:
            n_false += 1
            rec += int(s3 == r['v3m3_scores'])
            ident += int(all(scores_w(s3, r['obs'], False, w) == s3 for w in VARIANTS.values()))
            continue
        n_true += 1
        for t, w in VARIANTS.items():
            ref = frozen_scores_w(r['obs'], r['raw_bullets'], m58.MARGIN, w)
            got = scores_w(s3, r['obs'], True, w)
            err = max(abs(x - y) for x, y in zip(got, ref))
            worst[t] = max(worst[t], err)
            tol[t] += int(err <= 1e-9)
            lab[t] += int(first_max(got) == first_max(ref))
            differs[t] += int(first_max(got) != first_max(s3))
    ok = (n_false >= 200 and n_true >= 200 and rec == ident == n_false and feat_eq == len(rows)
          and all(tol[t] == lab[t] == n_true for t in VARIANTS))
    return {'states': len(rows), 'source': str(pathlib.Path(d).relative_to(HERE)) if pathlib.Path(d).is_absolute()
            and HERE in pathlib.Path(d).parents else str(d),
            'gate1_false': n_false, 'gate1_true': n_true,
            'gate1_false_v3m3_recomputed_bit_identical': rec, 'gate1_false_variants_bit_identical_to_v3m3': ident,
            'gate1_true_within_1e-9_of_frozen': tol, 'gate1_true_max_abs_error': worst,
            'gate1_true_label_equals_frozen_label': lab, 'gate1_true_label_differs_from_v3m3': differs,
            'gate_obs_equals_gate_features': feat_eq, 'pass': bool(ok)}


# ------------------------------------------------------------------ wiring into m73 (byte-identical) and below
_BOUND = {}


def bind(variant):
    """Point M73's module constants / helpers at M74's (gate threshold 1, delta with weight w of `variant`, task
    names, seeds). Called by apply() in every process, and by recompute (no simulator)."""
    w = VARIANTS[variant]
    m73.PREREGISTRATION, m73.PREREG_MARK, m73.TASK_ID, m73.EXPERIMENT = PREREGISTRATION, PREREG_MARK, TASK_ID, EXPERIMENT
    m73.OUT_DIR = OUT_DIR
    m73.ME = list(ME)
    m73.GATE_MIN_ITEMS = GATE_MIN_ITEMS
    m73.poc_delta = lambda obs, horizon=HORIZON: gate_delta(obs, w, horizon)
    m73.poc_name = gate_name
    m73.TEACHERS = TEACHERS
    m73.TEACHER_BLOCK, m73.TEACHER_SEEDS, m73.CHECK_SEEDS = TEACHER_BLOCK, list(TEACHER_SEEDS), list(CHECK_SEEDS)
    m73.TOTAL_BUDGET = TOTAL_BUDGET
    m73.CP1_HARD_STOP, m73.CP2_HARD_STOP, m73.CP3_HARD_STOP = CP1_HARD_STOP, CP2_HARD_STOP, CP3_HARD_STOP
    m73.write_card = write_card
    _BOUND['variant'] = variant
    _BOUND['w'] = w


def apply(variant):
    if not m73_file_ok():
        raise SystemExit('m73_poc_teacher.py differs from the pinned M73 driver (sha256) -- refusing to run')
    bind(variant)
    m73.apply()
    if m61.ME != ME or m70.ME != ME or m72.ME != ME:
        raise SystemExit('child entry point not applied')
    if dict(m70.BLOCK) != ROLLOUT_BLOCK:
        raise SystemExit('rollout blocks differ from M72')


def selected_variant(out=OUT_DIR):
    """CP2 / CP3 teacher = the one recorded by CP1 (committed cp1/cp1.json)."""
    c1 = json.loads((pathlib.Path(out) / 'cp1' / 'cp1.json').read_text())
    sel = c1['cp1']['selected']
    if sel not in VARIANTS:
        raise SystemExit('no teacher selected at CP1')
    return sel


def child_variant(argv):
    """Variant for a child process: CP2/CP3 children read the committed CP1 selection; the orchestrator also passes
    it in M74_TEACHER and the two must agree."""
    env = os.environ.get('M74_TEACHER')
    cp1 = OUT_DIR / 'cp1' / 'cp1.json'
    if cp1.exists() and json.loads(cp1.read_text())['cp1'].get('selected') in VARIANTS:
        sel = selected_variant()
        if env and env != sel:
            raise SystemExit(f'M74_TEACHER {env} != CP1 selection {sel}')
        return sel
    if env in VARIANTS:
        return env
    raise SystemExit('child needs the CP1 selection (or M74_TEACHER for checks)')


def write_card(cdir, p, ph):
    if not ph:
        return
    v = _BOUND.get('variant')
    pk = [json.loads((pathlib.Path(cdir) / 'pickups' / f'phase{x["phase"]}.json').read_text()) for x in ph]
    gt = m73.gate_training_summary(cdir)
    m73._w(pathlib.Path(cdir) / 'DATASET_CARD.json', {
        'name': f'{gate_name(p)}_rollout_aux_labels', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'teacher': {'variant': v, 'w': _BOUND.get('w')},
        'content': 'on-policy Stage 1 Easy rollout states of phase indices 0-5 (incl. the phase-0 critic warm-up; '
                   'TSKILL3 v1 features in the work dir; step logs + label files committed) labelled by the CP1-selected '
                   'M74 teacher (m73.poc_teacher_label with M74 bound: v3-m3 = m58.v3m3, plus .016 x |clamp(ny) - 480| - '
                   'w x |clamp(ny) - 140| per action when the boss is inactive and >= 1 of the 8 nearest items has dy < '
                   '-28 px); step-log field v31 = M74 teacher label, m3 = v3-m3 label. Used as aux-CE targets in the M63 '
                   'recipe FIFO 200k buffer that starts from the lineage M54 aggregate (rebuilt by replay; v3.1 / v3-m3 '
                   'labels, 150,000 states)',
        'states': sum(x['decisions'] for x in ph), 'phases': [x['phase'] for x in ph],
        'stages': [x['stage'] for x in ph], 'difficulty': 'Easy (1)',
        'game_seed_block': [ROLLOUT_BLOCK[p], ROLLOUT_BLOCK[p] + 999],
        'game_seeds_used': sorted({s for x in ph for s in x['game_seeds']}),
        'torch_seeds': [m70.actual_torch_seed(p, x['phase']) for x in ph],
        'labels_mask_invalid': sum(x['labels_mask_invalid'] for x in ph),
        'gate_true_states': sum(x['gate_true'] for x in gt), 'labels_differing_from_v3m3': sum(x['label_differs'] for x in gt),
        'item_pickups_in_rollouts': sum(x['confirmed_item_pickups'] for x in pk),
        'reward': 'v2.1 (beta 0, M72 CONTROL)',
        'oracle_fatal_sample': 'not drawn (CP1 measured the teacher as a policy on 12 training seeds: clears / deaths '
                               'in cp1/cp1.json)',
        'known_limits': ['teacher labels are a geometric risk model, not ground truth',
                         'the gate / weight parameters (1 item, -28 px, 140, w) are fixed by the brief, not tuned',
                         'pickup meter counts disappear-while-attracted / within grab radius (pickup_meter.py)']})


# ------------------------------------------------------------------ child: teacher episode (CP1 / pipeline check)
def cmd_teacher_episode(a):
    """One Stage 1 Easy 20k episode of a teacher as the policy (M73's teacher-episode procedure with M74's teachers):
    torch_ppo.evaluate planner path (deterministic), the evaluation wall mask applied to the teacher's scores (masked
    first maximum), M56's difficulty observer, the pickup meter and M73's shadow counters (all read-only)."""
    import m56_normal_gate as m56
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.ppo_v2 import movement_action_mask
    seed = int(a.seed)
    check = allowed_seed('check', seed)
    if a.teacher not in TEACHERS or not (check or allowed_seed('cp1', seed)):
        sys.exit('teacher / seed not allowed')
    if not check and not preregistered():
        sys.exit('CP1 teacher episodes need the M74 preregistration in the ledger')
    apply(a.teacher if a.teacher in VARIANTS else SHADOW_VARIANT_FOR_V3M3)
    prefix = pathlib.Path(a.out_prefix)
    holder = {}
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, EASY, holder)
    meter = pm.EpisodeMeter(keep_decisions=True)
    torch_ppo.TaiseiEnv = pm.make_meter_env(torch_ppo.TaiseiEnv, meter)
    torch_ppo.TaiseiEnv = m73.make_shadow_env(torch_ppo.TaiseiEnv)
    tel = {'mask_intervened': 0, 'gate_true': 0, 'decisions': 0}

    def planner(obs):
        env = holder['env']
        a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
        sc = s3 if a.teacher == 'v3m3' else s_t
        un = a3 if a.teacher == 'v3m3' else a_t
        act = m73.masked_first_max(sc, movement_action_mask(obs))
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
    m73.write_shadow(prefix, extra=dict(tel, teacher=a.teacher, seed=seed, shadow_variant=_BOUND['variant'],
                                        shadow_w=_BOUND['w']))
    r = reports[0]
    print(json.dumps({'teacher': a.teacher, 'seed': seed, 'frames': r['frames'], 'cleared': r.get('cleared'),
                      'deaths': r['deaths'], 'pickups': pm_s['confirmed_item_pickups'],
                      'alive_above_poc': m73.SHADOW['alive_above_poc']}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration helpers
def provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'python': sys.version.split()[0], 'torch': torch.__version__,
            'm73_sha256': M73_SHA256, 'm72_sha256': m73.M72_SHA256, 'm70_sha256': m72.M70_SHA256,
            'm67_sha256': m70.M67_SHA256, 'm61_sha256': m67.M61_SHA256,
            'pickup_meter_sha256': sha256(HERE / 'pickup_meter.py'),
            'risk_aware_teacher_sha256': sha256(HERE / 'risk_aware_teacher.py'),
            'm74_sha256': sha256(HERE / 'm74_gate_teacher.py')}


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def used_ranges():
    return (list(m72.USED_BLOCKS) + list(m72.FORBIDDEN_RANGES) + list(m72.NEW_BLOCKS)
            + [M73_BLOCK, (42152, 42167), (43000, 43099)])


def evidence_scan(starts):
    """M72's scan rule (every integer under a seed-named key in every evidence *.json / *.jsonl except this task's
    own directory, ledger seed keys, used / forbidden ranges incl. M73's block) on 1,000-blocks."""
    import m64_e29_normal_ppo as m64
    vals, files = m72.evidence_seed_values(skip_prefix='m74_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led_vals = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    res = {}
    for s in starts:
        blk = (s, s + 999)
        hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
        led = [[i, v] for i, v in led_vals if blk[0] <= v <= blk[1]]
        res[str(s)] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
                       'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': led[:5],
                       'used_or_forbidden_overlaps': [u for u in used_ranges() if overlaps(u, blk)]}
    return res


def scan_and_choose():
    starts = list(range(TEACHER_SCAN_FROM, TEACHER_SCAN_FROM + 5000, 1000))
    res = evidence_scan(starts)

    def busy(s):
        r = res[str(s)]
        return bool(r['evidence_overlaps'] or r['ledger_seed_key_hits'] or r['used_or_forbidden_overlaps'])
    return {'scan': res, 'chosen': choose_teacher_block(busy),
            'rule': 'first 1,000-block upward from 103000 with no collision'}


# ------------------------------------------------------------------ checks (before the preregistration)
def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    apply('ta')
    res = {'m73_sha256_ok': m73_file_ok(), 'm72_sha256_ok': m73.m72_file_ok(), 'm70_sha256_ok': m72.m70_file_ok(),
           'm67_sha256_ok': m70.m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'stage_of_phase': [m61.phase_stage(j) for j in range(LAST_PHASE + 1)], 'rollout_blocks': ROLLOUT_BLOCK,
           'child_entry_point': m61.ME, 'provenance': provenance(a)}
    sc = scan_and_choose()
    res['seed_scan'] = sc
    res['teacher_block_matches_scan'] = sc['chosen'] == TEACHER_BLOCK[0]
    m72c = json.loads((m73.M72_DIR / 'cp1' / 'cp1.json').read_text())
    res['m72_control_children'] = {
        str(p): {'sha256_ok': sha256(m73.M72_DIR / m73.m72_ctrl_name(p) / f'cp1_model_phase{LAST_PHASE}.pt')
                 == m72c['training'][m73.m72_ctrl_name(p)]['model_phase5_sha256'],
                 'val': m72c['val'][m73.m72_ctrl_name(p)]['s1']} for p in PARENTS}
    tot = {k: sum(m72c['val'][m73.m72_ctrl_name(p)]['s1'][k] for p in PARENTS) for k in ('pickups', 'clears', 'deaths')}
    res['m72_control_val_pooled'] = tot
    res['m72_control_val_matches_brief'] = tot == M72_CONTROL_VAL
    res['fixture_test'] = fixture_check(M73_FIXTURES)
    # bound M73 helpers = M74 pure helpers on every fixture state (both variants)
    rows = m73.fixture_rows(M73_FIXTURES)
    from risk_aware_teacher import risk_aware_scores_geom
    import m58_oracle_relabel as m58
    bound_eq = {}
    for v, w in VARIANTS.items():
        bind(v)
        n = 0
        for r in rows:
            g = m73.gate(bool(r['obs']['boss'][0]), r['item_dys'])
            s3 = [float(x) for x in risk_aware_scores_geom(r['obs'], r['raw_bullets'], m58.MARGIN)]
            n += int(g == gate1(bool(r['obs']['boss'][0]), r['item_dys'])
                     and m73.tpoc_scores(s3, r['obs'], g) == scores_w(s3, r['obs'], g, w))
        bound_eq[v] = [n, len(rows)]
    bind('ta')
    res['bound_m73_equals_m74_helpers'] = bound_eq
    _w(out / 'checks.json', res)
    ok = (res['m73_sha256_ok'] and res['m72_sha256_ok'] and res['m70_sha256_ok'] and res['m67_sha256_ok']
          and res['m61_sha256_ok'] and all(res['parent_sha256_ok'].values()) and res['teacher_block_matches_scan']
          and all(x['sha256_ok'] for x in res['m72_control_children'].values()) and res['m72_control_val_matches_brief']
          and res['fixture_test']['pass'] and all(x[0] == x[1] for x in bound_eq.values()))
    res['static_ok'] = bool(ok)
    _w(out / 'checks.json', res)
    if not ok or a.static_only:
        print(json.dumps({k: v for k, v in res.items() if k != 'seed_scan'}, indent=1, default=float))
        print(json.dumps(sc['chosen']))
        return 0 if ok else 1
    # pre-prereg pipeline check: one T_B episode on the check seed (not a CP1 seed, not used by any criterion)
    R = m70.Run(a)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_LIMIT)
    m73.teacher_job(R, bud, 'tb', CHECK_SEEDS[0], out / 'pipeline')
    pre = out / 'pipeline' / f's1_{CHECK_SEEDS[0]}'
    if pathlib.Path(f'{pre}.shadow.json').exists():
        rep = read_gz(f'{pre}.report.jsonl.gz')[0]
        pk = json.loads(pathlib.Path(f'{pre}.pickups.json').read_text())
        sh = json.loads(pathlib.Path(f'{pre}.shadow.json').read_text())
        res['pipeline_episode'] = {'teacher': 'tb', 'seed': CHECK_SEEDS[0], 'frames': rep['frames'],
                                   'cleared': bool(rep.get('cleared')), 'deaths': rep['deaths'],
                                   'pickups': pk['confirmed_item_pickups'], 'alive': sh['alive'],
                                   'alive_above_poc': sh['alive_above_poc'], 'gate_true_alive': sh['gate_true_alive']}
    else:
        res['pipeline_episode'] = {'failed': True}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'seed_scan'}, indent=1, default=float)[:6000])
    return 0


def _w(path, obj):
    m70._w(path, obj)


# ------------------------------------------------------------------ CP1: teacher check + selection
def cp1_compute(out):
    out = pathlib.Path(out)
    m73.TEACHER_SEEDS = list(TEACHER_SEEDS)
    s = {t: m73.teacher_summary(out / 'cp1' / t, t) for t in TEACHERS}
    if any(v is None for v in s.values()):
        return s, {'pass': False, 'selected': None, 'reason': 'incomplete (infrastructure failure or budget stop)'}
    g = cp1_pass(s)
    g['difficulty_ok'] = all(v['difficulty_ok'] for v in s.values())
    g['bombs'] = {t: s[t]['bombs'] for t in TEACHERS}
    if not g['difficulty_ok']:
        g['pass'], g['reason'] = False, 'difficulty check failed'
    return s, g


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M74 preregistration in the ledger')
    apply('ta')
    out = pathlib.Path(a.out_dir)
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    R = m70.Run(a)
    bud = m67.Budget(out / 'cp1' / 'budget.json', 0, CP1_HARD_STOP)
    t0 = time.time()
    jobs = [lambda t=t, s=s: m73.teacher_job(R, bud, t, s, out / 'cp1' / t) for s in TEACHER_SEEDS for t in TEACHERS]
    m72.Pool(a.nproc).run(jobs)
    _w(out / 'cp1' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a),
                                        'checks_decisions': chk.get('decisions')})
    return cp1_finalize(out)


def cp1_finalize(out):
    out = pathlib.Path(out)
    s, g = cp1_compute(out)
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'cp1': g, 'teachers': s,
           'variants': VARIANTS, 'seeds': TEACHER_SEEDS, 'decisions_cp1': sum(bud['charged'].values()),
           'hard_stop': CP1_HARD_STOP,
           'failed_jobs': [j for j in bud['jobs'] if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in bud['jobs'] if 'skipped' in j]}
    _w(out / 'cp1' / 'cp1.json', res)
    try:
        m73.TEACHERS = TEACHERS
        m73.TEACHER_SEEDS = list(TEACHER_SEEDS)
        m73.cp1_y_profile(out)                     # report only (preregistered), reads the committed traces
    except Exception as e:                          # noqa: BLE001 -- report-only, never part of the gate
        _w(out / 'cp1' / 'y_profile_error.json', {'error': repr(e)})
    print(json.dumps({'cp1': g, 'decisions_cp1': res['decisions_cp1']}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ CP2 / CP3 (M73's committed code, M74 bound)
def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M74 preregistration in the ledger')
    v = selected_variant(a.out_dir)
    os.environ['M74_TEACHER'] = v
    apply(v)
    return m73.cmd_cp2(a)


def cmd_cp3(a):
    if not preregistered():
        sys.exit('CP3 needs the M74 preregistration in the ledger')
    v = selected_variant(a.out_dir)
    os.environ['M74_TEACHER'] = v
    apply(v)
    return m73.cmd_cp3(a)


# ------------------------------------------------------------------ recompute
def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if (out / n).exists() and sha256(out / n) != d]
    res = {'manifest_mismatches': bad, 'fixture_check': fixture_check(M73_FIXTURES)}
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        _, g = cp1_compute(out)
        res['cp1_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp1']
        res['cp1_pass'], res['selected'] = g['pass'], g.get('selected')
        if g.get('selected') in VARIANTS:
            bind(g['selected'])
    if (out / 'cp2' / 'cp2.json').exists():
        m70.VAL_SEEDS = {1: list(VAL_SEEDS)}
        com = json.loads((out / 'cp2' / 'cp2.json').read_text())
        _, g = m73.cp2_compute(out)
        res['cp2_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp2']
        res['cp2_pass'] = g['pass']
    if (out / 'cp3' / 'result.json').exists():
        com = json.loads((out / 'cp3' / 'result.json').read_text())
        _, v, _ = m73.cp3_compute(out)
        res['cp3_reproduced'] = json.loads(json.dumps(v, default=float)) == com['verdict']
        res['verdict'] = v['verdict']
    print(json.dumps(res, default=float))
    ok = not bad and all(res.get(k, True) for k in ('cp1_reproduced', 'cp2_reproduced', 'cp3_reproduced')) \
        and res['fixture_check']['pass']
    return 0 if ok else 1


def write_manifest(out, name='SHA256SUMS'):
    m70.write_manifest(out, name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply(child_variant(argv))
        return m73.cmd_phase_child(argv)
    if mode == 'rebuild':
        apply(child_variant(argv))
        return m61.main(argv)
    if mode == 'val-episode':
        apply(child_variant(argv))
        return m73.cmd_val_episode_child(argv)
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
    s = sub.add_parser('teacher-episode')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--teacher', required=True, choices=TEACHERS)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s = sub.add_parser('recompute')
    s.add_argument('evidence_dir', nargs='?', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'teacher-episode':
        return cmd_teacher_episode(a)
    return {'checks': cmd_checks, 'cp1': cmd_cp1, 'cp2': cmd_cp2, 'cp3': cmd_cp3, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
