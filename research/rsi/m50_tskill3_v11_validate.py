#!/usr/bin/env python3
"""M50 (brief 2026-11-30-g): TSKILL3 v1.1 -- velocity-correct and laser-correct time-to-impact, validated natively
on Stage 3 Easy.

Schema `tskill3_v1.1` (my_test/native_rl/obs_tskill3.py, opt-in; v1 stays the default and bit-identical): same 612
features, same order; only the 18 TTI values change: (i) PFLAG_NOMOVE (1 << 8) bullets use velocity = position -
previous_position; (ii) laser segments use Taisei's collision radius max(hw - 4, 2) (src/lasers/laser.c:706, QA-13).

Design (fixed in the plan event; M34 protocol):
  policy      the E2 teacher (risk_aware_teacher.risk_aware_action, unchanged), deterministic, wall mask OFF,
              skills NONE, through torch_ppo.evaluate's planner path (as M37's 'e2' variant).
  seeds       Stage 3 Easy training seeds 47930-47933, each capped at MAX_FRAMES = 4,000 frames.
  pipecheck   the rollout child on dev seed 42152 (Stage 3, 10,000-frame cap as M37) must reproduce M37's
              committed s3_e2/42152 trace (alive frames + full action sequence). Reproduction only.
  strata      fixed before any outcome is seen, over vulnerable decisions (alive, not invulnerable):
                L  a collision-active laser segment within LASER_SEL_PX = 96 px (point-segment distance);
                O  >= 1 PFLAG_NOMOVE enemy bullet within NOMOVE_SEL_PX = 128 px (centre distance);
                U  vulnerable, neither L- nor O-eligible.
              Pooled over the 4 seeds; random.Random(SELECT_SEED): L first (min(100, n)), then O from the
              O-eligible states not already picked (min(100, n)), then U (min(50, n)). n recorded per stratum.
  truth       at every sampled state, each of the 18 movement actions held for up to 60 frames in a fork of a
              single-threaded replay (oracle_nothreads.c + TAISEI_LOG_ASYNC=0; digests checked at every replayed
              decision): first frame t in 1..60 at which the player is hit (alive_drop rule); the fork stops at
              the hit and records the nearest hazards of the hit frame (cause decomposition, report only).
  predictors  per (state, action): v1; v1.1; v1 + velocity fix only; v1 + laser fix only; E2 geometry (disc of
              radius 6 + max(collision_size), exported velocity, visual laser width; reference as M34).
              Report only: v1.1 restricted to lasers / to NOMOVE bullets / to other bullets (FP attribution).
  regression  E17 AUX-TEACHER-48700 (M34's committed model.pt, masked argmax, skills NONE) on Stage 1 training
              seed 47800, 2,000-frame cap: tskill3_v1.1 features == tskill3_v1 features at every decision
              (fail-closed, bit for bit).
  fidelity    6 (state, action) holds re-run in a fresh normal (multi-threaded) process must equal the fork.

Criteria (brief, verbatim): SUPPORTED iff v1.1 agreement >= 0.95 on O and >= 0.95 on L, v1.1 >= v1 + 0.03 on O,
v1.1 >= v1 on L, and the Stage 1 regression is bit-identical. FALSIFIED iff v1.1 <= v1 on O, or v1.1 < 0.90 on L,
or the regression differs. Otherwise INDETERMINATE. A stratum with n = 0 leaves its criteria undecidable
(-> INDETERMINATE unless a FALSIFIED condition holds). An invalid run (validity below) is INDETERMINATE (infra).
Amendment (supervisor Cycle 16, brief 2026-11-30-h; committed before any M50 outcome, event AMEND_EVENT): the
overall verdict above is kept verbatim; two component verdicts decide adoption separately.
  H50v (NOMOVE velocity rule): SUPPORTED iff v1.1 >= 0.95 on O AND v1.1 >= v1 + 0.03 on O AND the Stage 1 regression
       is bit-identical; FALSIFIED iff v1.1 <= v1 on O OR the regression differs; else INDETERMINATE. v1_vel on O is
       reported beside it.
  H50l (laser collision radius, QA-13): only if n_L >= 30, else UNTESTED (no claim); SUPPORTED iff v1.1 >= 0.95 on L
       AND v1.1 >= v1 on L; FALSIFIED iff v1.1 < 0.90 on L; else INDETERMINATE.
  Adoption: H50v SUPPORTED -> velocity rule for Stage 3 students; laser radius only on H50l SUPPORTED; H50v alone ->
       Stage 3 student schema = v1 + velocity (v1_vel schema_options), not full tskill3_v1.1.
  An invalid run makes H50v INDETERMINATE (and H50l INDETERMINATE when n_L >= 30).
Agreement = share of (state, action) pairs where (pred <= 60) == (true <= 60), as M34.

Stop: <= 400,000 decisions (rollouts + replays + holds + fidelity + pipecheck + regression), <= 60 min.
Launch not before 00:00 SGT 2026-12-01 (brief 2026-11-30-g).
Modes: run / rollout / regress / label / fresh / finalize / recompute.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))

import oracle_lookahead as ol  # noqa: E402
import m33_stay_oracle_audit as m33  # noqa: E402

TASK_ID = 'M50'
PLAN_EVENT = 'T-20261128-157'
SEEDS = (47930, 47931, 47932, 47933)
DEV_SEALED = set(range(42152, 42168)) | set(range(43000, 43100))
PIPECHECK_SEED = 42152
PIPECHECK_REF = 'research/rsi/evidence/m37_teacher_policy_20261130/eval/s3_e2'
REG_SEED, REG_FRAMES = 47800, 2000
REG_MODEL = ('research/rsi/evidence/e17_ppo_aux_oracle_20261130/aux_teacher_48700/model.pt',
             None)  # sha256 filled from M34's constant at import (same file)
MAX_FRAMES, PIPECHECK_FRAMES = 4000, 10_000
HORIZON = 60
NOMOVE_SEL_PX, LASER_SEL_PX = 128.0, 96.0
N_L, N_O, N_U = 100, 100, 50
SELECT_SEED, FIDELITY_SEED, N_FIDELITY = 5050, 5051, 6
STOP_DECISIONS = 400_000
SMOKE_SEED = 47950       # engineering smoke of rollout/label/fresh only (never in the result)
SMOKE_REG_SEED = 47801   # engineering smoke of the regression child only (never in the result)
TASK = dict(stage_id=3, difficulty=1, practice=False, frames_per_action=1)
FID_KEYS = m33.FID_KEYS
PREDICTORS = ('v1', 'v11', 'v1_vel', 'v1_laser', 'e2')
PRED_OPTS = {'v1': ('true', 'exported', 'visual'), 'v11': ('true', 'fd_nomove', 'collision'),
             'v1_vel': ('true', 'fd_nomove', 'visual'), 'v1_laser': ('true', 'exported', 'collision'),
             'e2': ('e2', 'exported', 'visual')}
CAUSE_LASER_PX, CAUSE_BULLET_TERM, CAUSE_ENEMY_PX = 2.0, 1.0, 2.0


def _reg_model():
    import m34_tskill3_validate as m34
    if m34.MODEL[0] != REG_MODEL[0]:
        raise RuntimeError('regression model differs from M34')
    return m34.MODEL


# ------------------------------------------------------------------ pure helpers (tested)
def seg_dist(px, py, ax, ay, bx, by):
    sx, sy = bx - ax, by - ay
    L2 = sx * sx + sy * sy
    qx, qy = px - ax, py - ay
    s = min(1.0, max(0.0, (qx * sx + qy * sy) / L2)) if L2 > 0 else 0.0
    return math.hypot(qx - s * sx, qy - s * sy)


def select_states(rollouts, rng_seed=SELECT_SEED):
    """rollouts: {seed: steps}; each step has i, alive, invulnerable, nomove_near (count), laser_near (bool)."""
    rng = random.Random(rng_seed)
    pool_l, pool_o, pool_u = [], [], []
    for seed in sorted(rollouts):
        for r in rollouts[seed]:
            if not r['alive'] or r['invulnerable']:
                continue
            k = (seed, r['i'])
            if r['laser_near']:
                pool_l.append(k)
            if r['nomove_near'] > 0:
                pool_o.append(k)
            if not r['laser_near'] and r['nomove_near'] == 0:
                pool_u.append(k)
    pick_l = sorted(rng.sample(pool_l, min(N_L, len(pool_l))))
    taken = set(pick_l)
    rest_o = [k for k in pool_o if k not in taken]
    pick_o = sorted(rng.sample(rest_o, min(N_O, len(rest_o))))
    pick_u = sorted(rng.sample(pool_u, min(N_U, len(pool_u))))
    rows = ([{'seed': s, 'i': i, 'stratum': 'L'} for s, i in pick_l] + [{'seed': s, 'i': i, 'stratum': 'O'} for s, i in pick_o]
            + [{'seed': s, 'i': i, 'stratum': 'U'} for s, i in pick_u])
    rows.sort(key=lambda d: (d['seed'], d['i']))
    return {'states': rows, 'n': {'L': len(pick_l), 'O': len(pick_o), 'U': len(pick_u)},
            'pool': {'L': len(pool_l), 'O': len(pool_o), 'U': len(pool_u),
                     'L_and_O': len(set(pool_l) & set(pool_o)),
                     'vulnerable': sum(1 for s in rollouts for r in rollouts[s] if r['alive'] and not r['invulnerable'])}}


def confusion(pairs):
    import m34_tskill3_validate as m34
    return m34.confusion(pairs)


def verdict(conf, regression_identical, valid):
    """conf: {stratum: {predictor: confusion}}; returns (verdict, checks)."""
    def ag(s, p):
        c = conf.get(s, {}).get(p)
        return None if not c or not c['pairs'] else c['agreement']
    o11, o1, l11, l1 = ag('O', 'v11'), ag('O', 'v1'), ag('L', 'v11'), ag('L', 'v1')
    chk = {'O_v11_ge_0.95': None if o11 is None else o11 >= 0.95,
           'L_v11_ge_0.95': None if l11 is None else l11 >= 0.95,
           'O_v11_ge_v1_plus_0.03': None if o11 is None else o11 >= o1 + 0.03 - 1e-12,
           'L_v11_ge_v1': None if l11 is None else l11 >= l1,
           'regression_identical': bool(regression_identical)}
    fal = {'O_v11_le_v1': None if o11 is None else o11 <= o1,
           'L_v11_lt_0.90': None if l11 is None else l11 < 0.90,
           'regression_differs': not regression_identical}
    if not valid:
        return 'INDETERMINATE', {'supported_checks': chk, 'falsified_checks': fal, 'reason': 'invalid run (infra)'}
    if any(v is True for v in fal.values()):
        v = 'FALSIFIED'
    elif all(v is True for v in chk.values()):
        v = 'SUPPORTED'
    else:
        v = 'INDETERMINATE'
    return v, {'supported_checks': chk, 'falsified_checks': fal}


def classify_cause(c):
    """Cause of a true hit from the hit-frame hazard summary (report only)."""
    if c is None:
        return 'none'
    if c.get('laser_margin') is not None and c['laser_margin'] <= CAUSE_LASER_PX:
        return 'laser'
    if c.get('bullet_term') is not None and c['bullet_term'] <= CAUSE_BULLET_TERM:
        return 'nomove_bullet' if c['bullet_nomove'] else 'bullet'
    if c.get('enemy_margin') is not None and c['enemy_margin'] <= CAUSE_ENEMY_PX:
        return 'enemy_body'
    return 'other'


def miss_table(labels, pred='v11'):
    """FN by true-hit cause; FP by which hazard class the predictor's own hit comes from (report only)."""
    out = {}
    for st in ('O', 'L', 'U', 'all'):
        fn, fp, tmis = {}, {}, 0
        for r in labels:
            if st != 'all' and r['stratum'] != st:
                continue
            for k in range(18):
                p, t = r['pred'][pred][k], r['true_t'][k]
                if t and not p:
                    c = classify_cause(r['truth'][str(k)].get('cause'))
                    fn[c] = fn.get(c, 0) + 1
                elif p and not t:
                    src = r['pred_parts']
                    c = ('laser' if src['lasers'][k] and src['lasers'][k] == p else
                         'nomove_bullet' if src['nomove'][k] and src['nomove'][k] == p else 'bullet')
                    fp[c] = fp.get(c, 0) + 1
                elif p and t and p != t:
                    tmis += 1
        out[st] = {'fn_by_cause': dict(sorted(fn.items())), 'fp_by_source': dict(sorted(fp.items())),
                   'both_hit_t_differs': tmis}
    return out


def effective_sample(rollouts):
    """Divergence-aware effective sample: distinct action-sequence prefixes (the E2 teacher's openings may repeat
    across seeds). Two seeds share a trajectory up to their first differing move."""
    seeds = sorted(rollouts)
    first_div = {}
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            ma, mb = [r['move'] for r in rollouts[a]], [r['move'] for r in rollouts[b]]
            d = next((j for j, (x, y) in enumerate(zip(ma, mb)) if x != y), min(len(ma), len(mb)))
            first_div[f'{a}-{b}'] = d
    return {'pairwise_first_divergent_decision': first_div,
            'distinct_trajectories': len({tuple(r['move'] for r in rollouts[s]) for s in seeds})}


def select_fidelity(labels, rng_seed=FIDELITY_SEED):
    rng = random.Random(rng_seed)
    keys = sorted((r['seed'], r['i'], a) for r in labels for a in range(18))
    return [{'seed': s, 'i': i, 'action': a} for s, i, a in rng.sample(keys, min(N_FIDELITY, len(keys)))]


# ------------------------------------------------------------------ snapshot helpers (native objects)
def hazard_flags(snapshot):
    """(nomove enemy bullets within NOMOVE_SEL_PX, collision-active laser segment within LASER_SEL_PX, min laser
    distance) from a raw snapshot."""
    from native_rl.obs_tskill3 import PFLAG_NOMOVE, PROJECTILE_ENEMY, _laser_segments_v1
    st, arrays = snapshot
    px, py = st.player.position.x, st.player.position.y
    n = 0
    for z in arrays['projectiles']:
        if z.category == PROJECTILE_ENEMY and (int(z.flags) & PFLAG_NOMOVE):
            if math.hypot(z.position.x - px, z.position.y - py) <= NOMOVE_SEL_PX:
                n += 1
    segs = _laser_segments_v1(arrays)
    dmin = min((seg_dist(px, py, *s[:4]) for s in segs), default=None)
    return n, bool(dmin is not None and dmin <= LASER_SEL_PX), dmin, len(segs)


def hit_cause(pre_snapshot, post_snapshot):
    """Nearest hazards at the hit: pre-step bullets advanced one frame (fd velocity for NOMOVE) vs the post-step
    player; laser distance minus collision radius; harmful enemy distance minus hit_radius."""
    from native_rl.obs_tskill3 import PFLAG_NOMOVE, PROJECTILE_ENEMY, laser_segments
    st0, a0 = pre_snapshot
    st1, a1 = post_snapshot
    px, py = st1.player.position.x, st1.player.position.y
    best = None
    for z in a0['projectiles']:
        if z.category != PROJECTILE_ENEMY:
            continue
        nm = bool(int(z.flags) & PFLAG_NOMOVE)
        vx, vy = ((z.position.x - z.previous_position.x, z.position.y - z.previous_position.y) if nm
                  else (z.velocity.x, z.velocity.y))
        rx, ry = px - (z.position.x + vx), py - (z.position.y + vy)
        ang = z.angle + math.pi / 2
        u = rx * math.cos(ang) + ry * math.sin(ang)
        w = rx * math.sin(ang) - ry * math.cos(ang)
        ax, ay = 0.5 * z.collision_size.x, 0.5 * z.collision_size.y
        if ax <= 0 or ay <= 0:
            continue
        term = (u * u) / (ax * ax) + (w * w) / (ay * ay)
        if best is None or term < best[0]:
            best = (term, nm, int(z.flags), int(z.spawn_id))
    lm = min((seg_dist(px, py, *s[:4]) - s[4] for s in laser_segments(a0, laser_radius='collision')), default=None)
    em = min((math.hypot(e.position.x - px, e.position.y - py) - e.hit_radius for e in a0['enemies'] if e.harmful),
             default=None)
    return {'bullet_term': None if best is None else round(best[0], 4), 'bullet_nomove': bool(best and best[1]),
            'bullet_flags': None if best is None else best[2], 'bullet_spawn_id': None if best is None else best[3],
            'laser_margin': None if lm is None else round(lm, 3), 'enemy_margin': None if em is None else round(em, 3)}


def hold(env, obs, action, deaths0):
    """action held for up to HORIZON frames; stops at the first hit (alive_drop rule, as m33.continuation_early
    with k_hold = horizon); adds the hit-frame hazard summary."""
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    env.cfg.max_frames = env.elapsed + HORIZON + 1
    digests, death_frame, mind, frames, cause = [], None, ol.min_bullet_distance(obs), 0, None
    for t in range(1, HORIZON + 1):
        pre = env.prev
        obs, _, term, trunc, info = env.step((int(action), 0))
        frames += 1
        digests.append(int(obs['gameplay_digest']))
        d = ol.min_bullet_distance(obs)
        if d is not None and (mind is None or d < mind):
            mind = d
        if ol.is_hit(obs, info, deaths0, m33.HIT_RULE, STATUS_LOST):
            death_frame = t
            cause = hit_cause(pre, env.prev)
            break
        if term or info['status'] != STATUS_RUNNING:
            break
    out = m33.m19.summarize(digests, death_frame, frames, mind, HORIZON)
    out['ended_before_horizon_without_hit'] = death_frame is None and frames < HORIZON
    out['cause'] = cause
    return out


AMEND_EVENT = 'T-20261128-159'  # amended preregistration (experiment_plan, parent T-20261128-157)
AMENDMENT = {
    'source': 'supervisor Cycle 16 amendment, brief 2026-11-30-h',
    'decided_before_any_outcome': True,
    'H50v': 'SUPPORTED iff v1.1 >= 0.95 on O and v1.1 >= v1 + 0.03 on O and the Stage 1 regression is bit-identical; '
            'FALSIFIED iff v1.1 <= v1 on O or the regression differs; otherwise INDETERMINATE. '
            'v1 + velocity only (v1_vel) on O reported beside it.',
    'H50l': 'evaluated only if n_L >= 30 (else UNTESTED, no claim, QA-13 stays open); SUPPORTED iff v1.1 >= 0.95 on L '
            'and v1.1 >= v1 on L; FALSIFIED iff v1.1 < 0.90 on L; otherwise INDETERMINATE.',
    'adoption': 'H50v SUPPORTED -> NOMOVE velocity rule adopted for Stage 3 students; laser radius only on H50l '
                'SUPPORTED; H50v alone -> Stage 3 student schema = v1 + velocity (schema_options of v1_vel), '
                'not full tskill3_v1.1.',
    'overall_verdict': 'T-20261128-157 verdict still computed and reported verbatim',
}
H50L_MIN_N = 30


def component_verdicts(conf, regression_identical, valid, n_l):
    """Brief 2026-11-30-h amendment: separate verdicts for the velocity rule (H50v) and the laser radius (H50l)."""
    def ag(s, p):
        c = conf.get(s, {}).get(p)
        return None if not c or not c['pairs'] else c['agreement']
    o11, o1, ovel, l11, l1 = ag('O', 'v11'), ag('O', 'v1'), ag('O', 'v1_vel'), ag('L', 'v11'), ag('L', 'v1')
    reg = bool(regression_identical)
    v_chk = {'O_v11_ge_0.95': None if o11 is None else o11 >= 0.95,
             'O_v11_ge_v1_plus_0.03': None if o11 is None else o11 >= o1 + 0.03 - 1e-12,
             'regression_identical': reg}
    v_fal = {'O_v11_le_v1': None if o11 is None else o11 <= o1, 'regression_differs': not reg}
    if not valid:
        hv = 'INDETERMINATE'
    elif any(x is True for x in v_fal.values()):
        hv = 'FALSIFIED'
    elif all(x is True for x in v_chk.values()):
        hv = 'SUPPORTED'
    else:
        hv = 'INDETERMINATE'
    l_chk = {'L_v11_ge_0.95': None if l11 is None else l11 >= 0.95,
             'L_v11_ge_v1': None if l11 is None else l11 >= l1}
    l_fal = {'L_v11_lt_0.90': None if l11 is None else l11 < 0.90}
    if n_l < H50L_MIN_N:
        hl = 'UNTESTED'
    elif not valid:
        hl = 'INDETERMINATE'
    elif l_fal['L_v11_lt_0.90'] is True:
        hl = 'FALSIFIED'
    elif all(x is True for x in l_chk.values()):
        hl = 'SUPPORTED'
    else:
        hl = 'INDETERMINATE'
    if hv == 'SUPPORTED' and hl == 'SUPPORTED':
        adopt = 'tskill3_v1.1 (velocity rule + laser collision radius) for Stage 3 students'
    elif hv == 'SUPPORTED':
        adopt = 'v1 + velocity (schema_options of v1_vel) for Stage 3 students; laser radius not adopted'
    elif hl == 'SUPPORTED':
        adopt = 'laser collision radius only (velocity rule not adopted)'
    else:
        adopt = 'nothing adopted'
    return {'H50v': {'verdict': hv, 'supported_checks': v_chk, 'falsified_checks': v_fal,
                     'O_agreement': {'v1': o1, 'v11': o11, 'v1_vel': ovel}, 'invalid_run': not valid},
            'H50l': {'verdict': hl, 'n_L': n_l, 'min_n_L': H50L_MIN_N, 'supported_checks': l_chk,
                     'falsified_checks': l_fal, 'L_agreement': {'v1': l1, 'v11': l11}, 'invalid_run': not valid},
            'adoption': adopt}


def predict_all(snapshot):
    """{predictor: [t]*18} plus v1.1 part predictions (lasers only / NOMOVE bullets only / other bullets only)."""
    import numpy as np
    from native_rl.obs_tskill3 import (bullet_arrays, player_paths, first_hit_frames, laser_segments, PFLAG_NOMOVE,
                                       PROJECTILE_ENEMY)
    st, arrays = snapshot
    paths = player_paths(st.player.position.x, st.player.position.y)
    pred = {}
    for name, (geo, vm, lr) in PRED_OPTS.items():
        pred[name] = first_hit_frames(paths, bullet_arrays(arrays['projectiles'], velocity_mode=vm), geo,
                                      laser_segments(arrays, laser_radius=lr)).tolist()
    b = bullet_arrays(arrays['projectiles'], velocity_mode='fd_nomove')
    nm = np.array([bool(int(z.flags) & PFLAG_NOMOVE) for z in arrays['projectiles'] if z.category == PROJECTILE_ENEMY],
                  dtype=bool)
    sub = lambda m: {k: v[m] for k, v in b.items()}  # noqa: E731
    empty = sub(np.zeros(len(nm), dtype=bool))
    parts = {'lasers': first_hit_frames(paths, empty, 'true', laser_segments(arrays, laser_radius='collision')).tolist(),
             'nomove': first_hit_frames(paths, sub(nm), 'true', None).tolist(),
             'other_bullets': first_hit_frames(paths, sub(~nm), 'true', None).tolist()}
    return pred, parts


# ------------------------------------------------------------------ child modes
def _check_seed(seed, pipecheck=False):
    if pipecheck:
        if seed != PIPECHECK_SEED:
            sys.exit('pipecheck runs on the committed M37 evaluation seed only')
        return
    if seed in DEV_SEALED or seed not in SEEDS + (SMOKE_SEED,):
        sys.exit(f'seed {seed} is not an M50 training seed')




def cmd_rollout(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_action
    _check_seed(a.seed, a.pipecheck)
    steps = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            return obs, info

        def step(self, action):
            obs = self._spy
            n, near, dmin, nseg = hazard_flags(self.prev)
            out = super().step(action)
            o2, info = out[0], out[4]
            legacy = not isinstance(action, (tuple, list))
            steps.append({'i': len(steps), 'move': int(action) if legacy else int(action[0]),
                          'skill': 0 if legacy else int(action[1]), 'legacy': legacy,
                          'alive': bool(obs['skill_state'][0]), 'post_alive': bool(o2['skill_state'][0]),
                          'invulnerable': bool(obs['player'][7]), 'pre_deaths': int(obs['deaths']),
                          'post_deaths': int(o2['deaths']), 'digest_after': int(info['digest']),
                          'nomove_near': n, 'laser_near': near,
                          'laser_dist': None if dmin is None else round(dmin, 3), 'laser_segments': nseg})
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path,
                    max_frames=PIPECHECK_FRAMES if a.pipecheck else MAX_FRAMES, **TASK)
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=risk_aware_action,
                                 trace_callback=trace.append if a.pipecheck else None)
    ol.write_gz(a.out, steps)
    ol.write_gz(a.report_out, reports)
    print(json.dumps({'seed': a.seed, 'decisions': len(steps), 'alive_frames': reports[0]['alive_frames']}))
    sys.stdout.flush()
    os._exit(0)


def cmd_regress(a):
    """Stage 1 regression: v1.1 features == v1 features at every decision of the M34 student on REG_SEED."""
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.obs_tskill3 import tskill3_features, SCHEMA, SCHEMA_V11
    if a.seed not in (REG_SEED, SMOKE_REG_SEED):
        sys.exit('not the M50 regression seed')
    torch.set_num_threads(1)
    model = _reg_model()
    path = ROOT / model[0]
    if ol.sha256(path) != model[1]:
        sys.exit('model sha256 mismatch')
    rows = {'decisions': 0, 'identical': 0, 'first_difference': None, 'nomove_bullets_seen': 0, 'laser_segments_seen': 0}

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            return obs, info

        def step(self, action):
            obs = self._spy
            x1 = tskill3_features(obs, self.prev, schema=SCHEMA)
            x2 = tskill3_features(obs, self.prev, schema=SCHEMA_V11)
            same = x1.shape == x2.shape and x1.tobytes() == x2.tobytes()
            rows['decisions'] += 1
            rows['identical'] += int(same)
            if not same and rows['first_difference'] is None:
                rows['first_difference'] = {'i': rows['decisions'] - 1,
                                            'max_abs': float(np.max(np.abs(x1.astype(np.float64) - x2)))}
            n, _, _, nseg = hazard_flags(self.prev)
            rows['nomove_bullets_seen'] += n
            rows['laser_segments_seen'] += nseg
            out = super().step(action)
            self._spy = out[0]
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1, practice=False,
                    frames_per_action=1, max_frames=REG_FRAMES)
    reports = torch_ppo.evaluate(cfg, str(path), episodes=1, seed=a.seed, sampled=False, force_skill_none=True,
                                 movement_mask=True)
    rows['alive_frames'] = reports[0]['alive_frames']
    rows['seed'] = a.seed
    rows['bit_identical'] = rows['decisions'] > 0 and rows['identical'] == rows['decisions']
    pathlib.Path(a.out).write_text(json.dumps(rows, sort_keys=True))
    print(json.dumps(rows))
    sys.stdout.flush()
    os._exit(0)




def _act(r):
    """The rollout's own action form (the E2 planner path steps with a bare movement int)."""
    return r['move'] if r.get('legacy') else (r['move'], r['skill'])


def _env(a):
    from native_rl.env import EnvConfig, TaiseiEnv
    return TaiseiEnv(EnvConfig(library_path=a.library, resource_path=a.resource_path, max_frames=MAX_FRAMES, **TASK))


def cmd_label(a):
    _check_seed(a.seed)
    steps = ol.read_gz(a.rollout)
    sel = json.loads(pathlib.Path(a.selection).read_text())
    want = {d['i']: d for d in sel['states'] if d['seed'] == a.seed}
    if a.limit:
        want = dict(sorted(want.items())[:a.limit])
    last = max(want) if want else -1
    env = _env(a)
    obs, _ = env.reset(seed=a.seed)
    threads = ol.thread_count()
    rows, frames, replayed = [], 0, 0
    for r in steps:
        i = r['i']
        if i > last:
            break
        if i in want:
            pred, parts = predict_all(env.prev)
            n, near, dmin, nseg = hazard_flags(env.prev)
            d0 = int(obs['deaths'])
            truth = {}
            for act in range(18):
                o, _ = m33.fork_one(env, obs, lambda e, ob, act=act: hold(e, ob, act, d0))
                frames += o['frames']
                truth[str(act)] = o
            st = env.prev[0]
            rows.append({'seed': a.seed, 'i': i, 'stratum': want[i]['stratum'],
                         'player': [st.player.position.x, st.player.position.y], 'nomove_near': n, 'laser_near': near,
                         'laser_dist': None if dmin is None else round(dmin, 3), 'laser_segments': nseg,
                         'pred': pred, 'pred_parts': parts,
                         'true_t': [truth[str(k)]['death_frame'] or 0 for k in range(18)], 'truth': truth})
        obs, _, _, _, info = env.step(_act(r))
        replayed += 1
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch after decision {i}')
    ol.write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({'seed': a.seed, 'replayed_decisions': replayed, 'hold_frames': frames,
                                                    'states': len(rows), 'threads_at_start': threads,
                                                    'digests_match_pass1': True}, sort_keys=True))
    print(json.dumps({'seed': a.seed, 'states': len(rows), 'hold_frames': frames}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    steps = ol.read_gz(a.rollout)
    env = _env(a)
    obs, _ = env.reset(seed=a.seed)
    for r in steps[:a.index]:
        obs, _, _, _, info = env.step(_act(r))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch after decision {r["i"]}')
    out = hold(env, obs, a.action, int(obs['deaths']))
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def cmd_run(a):
    if time.time() < 1796054400:   # 2026-12-01T00:00:00+08:00 = 2026-11-30T16:00:00Z (date -u -d ... +%s)
        sys.exit('M50 may not launch before 00:00 SGT 2026-12-01 (brief 2026-11-30-g)')
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    for d in ('rollouts', 'labels', 'fidelity', 'pipecheck', 'regression'):
        (out / d).mkdir()
    model = _reg_model()
    meta = {'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'provenance': {**m33.m19.provenance(a), 'nothreads_shim_sha256': ol.sha256(a.nothreads_shim),
                           'regression_model': model[0], 'regression_model_sha256': ol.sha256(ROOT / model[0])}}
    base = [sys.executable, __file__]
    n = a.nproc or os.cpu_count() or 1
    try:
        jobs = [('pipecheck', base + ['rollout', '--seed', str(PIPECHECK_SEED), '--pipecheck',
                                      '--out', str(out / 'pipecheck/steps.jsonl.gz'),
                                      '--report-out', str(out / 'pipecheck/report.jsonl.gz')] + _lib(a)),
                ('regression', base + ['regress', '--seed', str(REG_SEED), '--out', str(out / 'regression/regression.json')]
                 + _lib(a))]
        jobs += [(f'rollout_{s}', base + ['rollout', '--seed', str(s), '--out', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                          '--report-out', str(out / f'rollouts/{s}.report.jsonl.gz')] + _lib(a)) for s in SEEDS]
        ol.run_jobs(jobs, n, meta)
        ro = {s: ol.read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in SEEDS}
        sel = select_states(ro)
        (out / 'selection.json').write_text(json.dumps(sel, indent=1, sort_keys=True))
        ol.run_jobs([(f'label_{s}', base + ['label', '--seed', str(s), '--rollout', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                            '--selection', str(out / 'selection.json'),
                                            '--out', str(out / f'labels/{s}.jsonl.gz'),
                                            '--meta-out', str(out / f'labels/{s}.meta.json')] + _lib(a)) for s in SEEDS],
                    n, meta, extra_env=ol.label_env(a))
        labels = [r for s in SEEDS for r in ol.read_gz(out / f'labels/{s}.jsonl.gz')]
        fsel = select_fidelity(labels)
        (out / 'fidelity_selection.json').write_text(json.dumps(fsel, indent=1, sort_keys=True))
        ol.run_jobs([(f'fresh_{f["seed"]}_{f["i"]}_{f["action"]}',
                      base + ['fresh', '--seed', str(f['seed']), '--index', str(f['i']), '--action', str(f['action']),
                              '--rollout', str(out / f'rollouts/{f["seed"]}.steps.jsonl.gz'),
                              '--out', str(out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json')] + _lib(a))
                     for f in fsel], n, meta)
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def finalize(out, write=True):
    out = pathlib.Path(out)
    meta = json.loads((out / 'jobs.json').read_text())
    ro = {s: ol.read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in SEEDS}
    sel = json.loads((out / 'selection.json').read_text())
    sel_ok = json.loads(json.dumps(select_states(ro))) == sel
    labels = [r for s in SEEDS for r in ol.read_gz(out / f'labels/{s}.jsonl.gz')]
    lmeta = [json.loads((out / f'labels/{s}.meta.json').read_text()) for s in SEEDS]
    fsel = json.loads((out / 'fidelity_selection.json').read_text())
    fid_rows = []
    for f in fsel:
        fr = json.loads((out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json').read_text())
        lab = next(r for r in labels if (r['seed'], r['i']) == (f['seed'], f['i']))['truth'][str(f['action'])]
        fid_rows.append({**f, 'match': all(fr[k] == lab[k] for k in FID_KEYS) and fr.get('cause') == lab.get('cause')})
    fid_ok = fsel == select_fidelity(labels) and len(fid_rows) == min(N_FIDELITY, 18 * len(labels)) and \
        all(r['match'] for r in fid_rows)
    tr = ol.read_gz(ROOT / PIPECHECK_REF / f'{PIPECHECK_SEED}.trace.jsonl.gz')
    rr = ol.read_gz(ROOT / PIPECHECK_REF / f'{PIPECHECK_SEED}.report.jsonl.gz')[0]
    ps = ol.read_gz(out / 'pipecheck/steps.jsonl.gz')
    pr = ol.read_gz(out / 'pipecheck/report.jsonl.gz')[0]
    pipe = {'alive_frames': pr['alive_frames'], 'committed_alive_frames': rr['alive_frames'], 'decisions': len(ps),
            'committed_decisions': len(tr), 'moves_identical': [r['move'] for r in ps] == [int(x['movement_action']) for x in tr]}
    pipe['pass'] = pipe['alive_frames'] == pipe['committed_alive_frames'] and pipe['moves_identical']
    reg = json.loads((out / 'regression/regression.json').read_text())
    reg_ok = bool(reg['bit_identical']) and reg['seed'] == REG_SEED
    complete = len(labels) == len(sel['states']) and all(m['states'] == sum(1 for d in sel['states'] if d['seed'] == m['seed'])
                                                         for m in lmeta)
    single = all(m['threads_at_start'] == 1 for m in lmeta)
    valid = bool(sel_ok and fid_ok and pipe['pass'] and complete and single and meta.get('status') == 'completed')
    conf = {}
    for st in ('O', 'L', 'U', 'all'):
        rows = [r for r in labels if st == 'all' or r['stratum'] == st]
        conf[st] = {p: confusion([(r['pred'][p][k], r['true_t'][k]) for r in rows for k in range(18)]) for p in PREDICTORS}
    v, checks = verdict(conf, reg_ok, valid)
    comp = component_verdicts(conf, reg_ok, valid, sel['n']['L'])
    decisions = {'pipecheck': len(ps), 'regression': reg['decisions'], 'rollouts': sum(len(x) for x in ro.values()),
                 'replays': sum(m['replayed_decisions'] for m in lmeta), 'holds': sum(m['hold_frames'] for m in lmeta),
                 'fidelity': sum(f['i'] + json.loads((out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json').read_text())['frames']
                                 for f in fsel)}
    decisions['total'] = sum(decisions.values())
    result = {
        'task': TASK_ID, 'plan_event': PLAN_EVENT, 'schema': 'tskill3_v1.1', 'n_features': 612, 'verdict': v,
        'criteria_checks': checks, 'component_verdicts': comp,
        'amendment': {**AMENDMENT, 'event': AMEND_EVENT}, 'agreement': {st: {p: conf[st][p]['agreement'] for p in PREDICTORS} for st in conf},
        'tti': conf, 'n_per_stratum': sel['n'], 'pool': sel['pool'], 'misses_v11': miss_table(labels, 'v11'),
        'misses_v1': miss_table(labels, 'v1'), 'effective_sample': effective_sample(ro),
        'config': {'seeds': list(SEEDS), 'max_frames': MAX_FRAMES, 'horizon': HORIZON, 'stage': 3, 'difficulty': 'easy',
                   'policy': 'risk_aware_teacher.risk_aware_action (E2), unmasked, skills NONE',
                   'strata': {'L': N_L, 'O': N_O, 'U': N_U}, 'nomove_sel_px': NOMOVE_SEL_PX, 'laser_sel_px': LASER_SEL_PX,
                   'select_seed': SELECT_SEED, 'fidelity_seed': FIDELITY_SEED, 'hit_rule': 'alive_drop',
                   'predictors': {k: list(v_) for k, v_ in PRED_OPTS.items()}, 'stop_decisions': STOP_DECISIONS,
                   'regression': {'seed': REG_SEED, 'max_frames': REG_FRAMES, 'model': REG_MODEL[0]}},
        'validity': {'selection_reproduces': sel_ok, 'fidelity': {'pairs': len(fid_rows), 'pass': fid_ok, 'rows': fid_rows},
                     'pipecheck': pipe, 'complete': complete, 'single_thread_forks': single,
                     'run_status': meta.get('status'), 'valid': valid},
        'regression': reg,
        'rollouts': {str(s): {'decisions': len(ro[s]),
                              'alive_frames': ol.read_gz(out / f'rollouts/{s}.report.jsonl.gz')[0]['alive_frames']} for s in SEEDS},
        'decisions': decisions, 'within_stop': decisions['total'] <= STOP_DECISIONS,
        'sealed_final_seeds_used': 0, 'dev_eval_seeds_used': [PIPECHECK_SEED], 'dev_seed_use': 'pipeline reproduction only',
    }
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
        ol.write_manifest(out)
    return result


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result = finalize(out, write=False)
    ok = json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'verdict': result['verdict'],
                      'H50v': result['component_verdicts']['H50v']['verdict'],
                      'H50l': result['component_verdicts']['H50l']['verdict']}))
    return 0 if ok and not bad else 1


def main(argv=None):
    p0 = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = p0.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path', default=None)
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True); p.add_argument('--nothreads-shim', required=True)
    p.add_argument('--nproc', type=int, default=0)
    p = sp.add_parser('rollout'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--pipecheck', action='store_true'); p.add_argument('--out', required=True); p.add_argument('--report-out', required=True)
    p = sp.add_parser('regress'); lib(p); p.add_argument('--seed', type=int, required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('label'); lib(p); p.add_argument('--seed', type=int, required=True); p.add_argument('--rollout', required=True)
    p.add_argument('--selection', required=True); p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
    p.add_argument('--limit', type=int, default=0)
    p = sp.add_parser('fresh'); lib(p); p.add_argument('--seed', type=int, required=True); p.add_argument('--index', type=int, required=True)
    p.add_argument('--action', type=int, required=True); p.add_argument('--rollout', required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = p0.parse_args(argv)
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'run': cmd_run, 'rollout': cmd_rollout, 'regress': cmd_regress, 'label': cmd_label, 'fresh': cmd_fresh,
            'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
