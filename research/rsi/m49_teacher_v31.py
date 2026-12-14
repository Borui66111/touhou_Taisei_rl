#!/usr/bin/env python3
"""M49 (brief 2026-11-30-f, carried over unchanged into -g): teacher v3.1 = finite-difference velocity for
task-driven PFLAG_NOMOVE bullets.

Preregistration: the ledger experiment_plan event citing M49 (PREREGISTRATION below). Measurement only, no
training. Rebuilt simulator (public Taisei 5668c41b + patch), Reimu A, Easy, 1-frame actions, deterministic
teacher policies (first maximum of the 18 scores), wall mask OFF, skills NONE, one process per episode, up to
`nproc` in parallel. Launch not before 00:00 SGT 2026-12-01 (brief -g: preparation only on 2026-11-30).

Teachers:
  m3  = v3-m3 = first argmax of risk_aware_scores_geom(obs, raw, margin=3) (M36 T-134, M37 T-138), the
        default velocity_mode='exported' (bit-identical to the pre-M49 function: fuzz test vs a frozen copy);
  v31 = teacher v3.1 = the same with velocity_mode='fd_nomove': for every obs-selected enemy bullet whose
        flags contain PFLAG_NOMOVE (1 << 8, Taisei src/projectile.h:73) the velocity is
        v_eff = position - previous_position (both exported by the FFI; M48: exact on 229,309 / 229,309
        pairs); every other bullet keeps the exported velocity (its previous_position equals position at
        snapshot time, Taisei src/projectile.c:622). Nothing else changes: the same 64 obs-selected bullets
        (TaiseiEnv._observe's closest-approach order, which itself uses the exported velocity), the same
        geometry, margin, risk formula, walls, position term, lasers.
The raw snapshot plumbing (raw_enemy_bullets_v31) replicates TaiseiEnv._observe's selection; the child
fails closed if it does not align with obs['bullets'] bit for bit or if its (angle, cs_x, cs_y) differ from
M36's m36_teacher_geom.raw_enemy_bullets (unchanged).

Phase 1 (training seeds, both arms, scoring/report only):
  Stage 3 Easy 47900-47907, max_frames 10,000; Stage 1 Easy 47920-47923, max_frames 20,000.
Phase 2 (dev confirmation, v31 only; runs whatever phase 1 shows):
  Stage 3 Easy 42152-42159, 10,000; Stage 1 Easy held-out 42160-42167, 20,000.
  References (committed M37, T-138): E2 Stage 3 3,802.25; v3-m3 Stage 3 2,540.5 (first hit 635 on 8/8);
  v3-m3 Stage 1 (42160-42167) 12,564.4 (12,564.375), 3 deaths, 8/8 clears.
Pipeline check (before preregistration): this driver's m3 child on Stage 3 dev seed 42152 (max_frames 650)
  reproduces M37's committed s3_m3/42152 trace on every decision 0..647 (movement action, post position,
  alive, deaths).

H49 (phase 2; thresholds are the brief's literal numbers):
  SUPPORTED  Stage 3 dev mean alive >= 4562.7 (1.2 x E2) AND first hit at a decision > 635 on >= 6/8 dev
             seeds (no hit within the cap counts as > 635) AND Stage 1 held-out mean >= 11936
             (0.95 x v3-m3) AND Stage 1 clears >= 7/8 AND Bombs 0 (both phase-2 blocks).
  FALSIFIED  Stage 3 dev mean < 2794.6 (1.1 x v3-m3) OR first hit still at decision 635 on >= 6/8 dev
             seeds OR Stage 1 held-out mean < 0.9 x 12564.4 (= 11307.96).
  otherwise INDETERMINATE. An incomplete phase-2 episode (budget skip, rc != 0, timeout) -> INDETERMINATE
  (infrastructure failures are not evidence).
Mechanism (report only): new first-hit decision and its cause class (hitting bullet PFLAG_NOMOVE or not;
  linear-extrapolation residual over k = 1..14 with v_eff vs with the exported velocity); v31 vs m3 action
  disagreement share (shadow scores of the other variant at every decision) on Stage 1 and Stage 3; stay
  share; gate v2 (E2 shadow, as M37); effective sample (distinct first-hit decisions and distinct action
  prefixes up to the first hit, F2).
Budget: hard stop 700,000 simulator decisions in total incl. the pipeline check; an episode starts only if
  spent + reserved + its max_frames <= 700,000. Fixed order: phase 1 Stage 3 (m3, v31 per seed) -> phase 1
  Stage 1 -> phase 2 Stage 3 -> phase 2 Stage 1. Worst case 2 x (8 x 10k + 4 x 20k) + 8 x 10k + 8 x 20k =
  560k + 650.

Modes: pipecheck / smoke / run (parent), episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import pathlib
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m7_stage3_lasers as m7  # noqa: E402  (pure helpers; no native code at module level)

TASK_ID = 'M49'
PREREGISTRATION = 'T-20261128-156'
SEALED = set(range(43000, 43100))
DEV_ALL = set(range(42152, 42168))
P1_S3 = tuple(range(47900, 47908))
P1_S1 = tuple(range(47920, 47924))
P2_S3 = tuple(range(42152, 42160))
P2_S1 = tuple(range(42160, 42168))
SMOKE_SEED = 47950                       # engineering smoke only (training seed outside both phases)
CAP_S1, CAP_S3 = 20_000, 10_000
HARD_STOP = 700_000
PFLAG_NOMOVE = 1 << 8
PFLAG_NOCOLLISION = 1 << 12
OVERRIDE_TOL = 0.5                       # px/frame: |v_eff - v_exported| counted as an override (report only)
HIT_HISTORY = 16                         # snapshots kept for the first-hit cause analysis
HIT_RADIUS = 200.0                       # px: bullets kept per snapshot for the cause analysis
RESID_K = 14
# brief literals (M37 committed references)
REF = {'e2_s3': 3802.25, 'm3_s3': 2540.5, 'm3_s1': 12564.4, 'm3_s1_exact': 12564.375, 'm3_first_hit_s3': 635}
SUP_S3_MEAN = 4562.7
SUP_S1_MEAN = 11936.0
SUP_S1_CLEARS = 7
SUP_HIT_SEEDS = 6
FAL_S3_MEAN = 2794.6
FAL_S1_MEAN = 0.9 * 12564.4
PIPE = dict(part='s3', stage=3, seed=42152, max_frames=650, last_decision=647, variant='m3',
            trace='research/rsi/evidence/m37_teacher_policy_20261130/eval/s3_m3/42152.trace.jsonl.gz')
VARIANTS = ('m3', 'v31')


# ------------------------------------------------------------------ job plan (pure, tested)
def plan_jobs():
    """(phase, part, variant, seed, max_frames) in the fixed priority order."""
    jobs = []
    for s in P1_S3:
        jobs += [('p1', 's3', 'm3', s, CAP_S3), ('p1', 's3', 'v31', s, CAP_S3)]
    for s in P1_S1:
        jobs += [('p1', 's1', 'm3', s, CAP_S1), ('p1', 's1', 'v31', s, CAP_S1)]
    jobs += [('p2', 's3', 'v31', s, CAP_S3) for s in P2_S3]
    jobs += [('p2', 's1', 'v31', s, CAP_S1) for s in P2_S1]
    return jobs


def worst_case():
    return sum(j[4] for j in plan_jobs()) + PIPE['max_frames']


def check_seed(phase, part, variant, seed):
    if seed in SEALED:
        raise SystemExit('sealed seed')
    allowed = {('p1', 's3'): P1_S3, ('p1', 's1'): P1_S1, ('p2', 's3'): P2_S3, ('p2', 's1'): P2_S1,
               ('pipe', 's3'): (PIPE['seed'],), ('smoke', 's3'): (SMOKE_SEED,), ('smoke', 's1'): (SMOKE_SEED,)}
    if seed not in allowed.get((phase, part), ()) or variant not in VARIANTS:
        raise SystemExit(f'seed {seed} / variant {variant} not allowed in {phase}/{part}')
    if phase == 'p2' and variant != 'v31':
        raise SystemExit('phase 2 runs v31 only')
    if phase == 'pipe' and variant != 'm3':
        raise SystemExit('the pipeline check runs m3 only')
    if phase in ('p1', 'smoke') and seed in DEV_ALL:
        raise SystemExit('training-seed phase on a dev seed')


# ------------------------------------------------------------------ pure helpers (tested)
def v_eff(flags, pos, prev, vel):
    """Velocity used by v3.1 for one bullet: pos - prev for PFLAG_NOMOVE bullets with a previous position,
    else the exported velocity."""
    if (int(flags) & PFLAG_NOMOVE) and prev is not None:
        return (pos[0] - prev[0], pos[1] - prev[1])
    return (vel[0], vel[1])


def first_events(rows):
    """First hit (pre alive -> post not alive) and first death-counter increment, as action indices."""
    hit = death = None
    for r in rows:
        pre, post = r['pre'], r['post']
        if hit is None and pre['alive'] and not post['alive']:
            hit = r['action_index']
        if death is None and post['deaths'] > pre['deaths']:
            death = r['action_index']
        if hit is not None and death is not None:
            break
    return hit, death


def mean(xs):
    return math.fsum(xs) / len(xs) if xs else None


def hit_after(h, ref=REF['m3_first_hit_s3']):
    """First hit 'at a decision > 635': None (no hit within the cap) counts as > 635."""
    return h is None or h > ref


def verdict_h49(s3, s1, complete):
    """s3 / s1: per-seed lists (P2_S3 / P2_S1 order) of dicts with alive_frames, first_hit_decision, cleared,
    bombs_used. Thresholds are the brief's literals."""
    if not complete:
        return 'INDETERMINATE', 'incomplete phase-2 episode (budget skip, rc != 0 or timeout)'
    m_s3, m_s1 = mean([r['alive_frames'] for r in s3]), mean([r['alive_frames'] for r in s1])
    later = sum(1 for r in s3 if hit_after(r['first_hit_decision']))
    at635 = sum(1 for r in s3 if r['first_hit_decision'] == REF['m3_first_hit_s3'])
    clears = sum(1 for r in s1 if r['cleared'])
    bombs = sum(r['bombs_used'] for r in s3 + s1)
    desc = (f'Stage 3 dev mean {m_s3:.2f}; first hit > 635 on {later}/8 (at 635 on {at635}/8); Stage 1 held-out '
            f'mean {m_s1:.2f}, clears {clears}/8; Bombs {bombs}')
    if m_s3 >= SUP_S3_MEAN and later >= SUP_HIT_SEEDS and m_s1 >= SUP_S1_MEAN and clears >= SUP_S1_CLEARS \
            and bombs == 0:
        return 'SUPPORTED', desc
    reasons = []
    if m_s3 < FAL_S3_MEAN:
        reasons.append(f'Stage 3 mean < {FAL_S3_MEAN}')
    if at635 >= SUP_HIT_SEEDS:
        reasons.append('first hit still at 635 on >= 6/8')
    if m_s1 < FAL_S1_MEAN:
        reasons.append(f'Stage 1 mean < {FAL_S1_MEAN:.2f}')
    if reasons:
        return 'FALSIFIED', desc + ' -> ' + '; '.join(reasons)
    return 'INDETERMINATE', desc


def resid_max(hist, k_max=RESID_K):
    """hist: list of (pos, vel) of one bullet at consecutive snapshots, oldest first, last = reference
    (the snapshot before the hit). Max over k = 1..k_max (where available) of |pos_ref - (pos_{ref-k} +
    k * vel_{ref-k})|; None if no history."""
    if len(hist) < 2:
        return None
    ref = hist[-1][0]
    out = 0.0
    for k in range(1, min(k_max, len(hist) - 1) + 1):
        (x, y), (vx, vy) = hist[-1 - k]
        out = max(out, math.hypot(ref[0] - (x + k * vx), ref[1] - (y + k * vy)))
    return out


def prefix_hash(actions):
    return hashlib.sha256(json.dumps(list(actions)).encode()).hexdigest()[:16]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ raw snapshot plumbing (native objects)
def raw_enemy_bullets_v31(env, obs):
    """(angle, cs_x, cs_y, flags, fd_x, fd_y) of the enemy bullets in obs['bullets'] order, from env.prev,
    replicating TaiseiEnv._observe's selection/sort exactly (as m36.raw_enemy_bullets); fd = position -
    previous_position (every FFI bullet carries a previous position). Fails closed on misalignment."""
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    st, arrays = env.prev
    p = st.player
    px, py = p.position.x, p.position.y
    threats = []
    for z in arrays['projectiles']:
        if z.category != PROJECTILE_ENEMY:
            continue
        dx, dy = z.position.x - px, z.position.y - py
        vx, vy = z.velocity.x - p.velocity.x, z.velocity.y - p.velocity.y
        v2 = vx * vx + vy * vy
        t = min(30.0, max(0.0, -(dx * vx + dy * vy) / v2)) if v2 > 1e-9 else 0.0
        threats.append((math.hypot(dx + vx * t, dy + vy * t), math.hypot(dx, dy), z))
    threats.sort(key=lambda x: (x[0], x[1]))
    raw = []
    for k, (_, __, z) in enumerate(threats[:env.cfg.max_projectiles]):
        b = obs['bullets'][k]
        if b[0] != (z.position.x - px) / 480 or b[1] != (z.position.y - py) / 560 or not b[6]:
            raise RuntimeError('raw snapshot does not align with obs bullets')
        raw.append((float(z.angle), float(z.collision_size.x), float(z.collision_size.y), int(z.flags),
                    float(z.position.x - z.previous_position.x), float(z.position.y - z.previous_position.y),
                    float(z.velocity.x), float(z.velocity.y)))
    if sum(1 for b in obs['bullets'] if len(b) >= 7 and b[6]) != len(raw):
        raise RuntimeError('active obs bullet count differs from the raw selection')
    return raw


# ------------------------------------------------------------------ native child: one episode
def cmd_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    check_seed(a.phase, a.part, a.variant, a.seed)
    stage = 1 if a.part == 's1' else 3
    out = pathlib.Path(a.out_prefix)
    lasers, holder, aux = [], {}, []
    ring = collections.deque(maxlen=HIT_HISTORY)
    hit_info = {}

    def near_bullets(st, arr):
        p = st.player
        px, py = float(p.position.x), float(p.position.y)
        d = {}
        for z in arr['projectiles']:
            if z.category != PROJECTILE_ENEMY or (int(z.flags) & PFLAG_NOCOLLISION):
                continue
            x, y = float(z.position.x), float(z.position.y)
            if math.hypot(x - px, y - py) > HIT_RADIUS:
                continue
            d[int(z.spawn_id)] = (x, y, float(z.previous_position.x), float(z.previous_position.y),
                                  float(z.velocity.x), float(z.velocity.y), int(z.flags),
                                  float(z.collision_size.x), float(z.collision_size.y))
        return {'lf': int(st.logical_frame), 'player': (px, py), 'alive': bool(st.player.alive), 'b': d}

    def analyse_hit():
        cur, pre = ring[-1], ring[-2]
        ppx, ppy = cur['player']
        cands = []
        for sid, b in pre['b'].items():
            if sid in cur['b']:
                continue
            ve = v_eff(b[6], (b[0], b[1]), (b[2], b[3]), (b[4], b[5]))
            cands.append((math.hypot(b[0] + ve[0] - ppx, b[1] + ve[1] - ppy), sid, b))
        cands.sort()
        rec = {'hit_logical_frame': cur['lf'], 'player': [ppx, ppy], 'n_vanished_candidates': len(cands)}
        if not cands or cands[0][0] > 24.0:
            rec['cause_class'] = 'unidentified'
            rec['nearest_vanished_dist'] = cands[0][0] if cands else None
            return rec
        dist, sid, b = cands[0]
        hist_eff, hist_exp = [], []
        for snap in list(ring)[:-1]:
            if sid in snap['b']:
                c = snap['b'][sid]
                hist_eff.append(((c[0], c[1]), v_eff(c[6], (c[0], c[1]), (c[2], c[3]), (c[4], c[5]))))
                hist_exp.append(((c[0], c[1]), (c[4], c[5])))
            else:
                hist_eff, hist_exp = [], []
        rec.update(cause_class='nomove' if b[6] & PFLAG_NOMOVE else 'moving', spawn_id=sid, flags=b[6],
                   size=[b[7], b[8]], dist_extrapolated=dist, history_frames=len(hist_eff),
                   resid_max_k14_v_eff=resid_max(hist_eff), resid_max_k14_exported=resid_max(hist_exp))
        return rec

    class SpyEnv(torch_ppo.TaiseiEnv):  # read-only: laser log, env handle, hit-cause ring, replay save
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active),
                           sum(int(l.point_count) for l in active)])
            ring.append(near_bullets(st, arr))
            if not hit_info and len(ring) >= 2 and ring[-2]['alive'] and not ring[-1]['alive']:
                hit_info.update(analyse_hit())
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            return super().__exit__(*exc)

    def planner(obs):
        env = holder['env']
        raw = raw_enemy_bullets_v31(env, obs)
        ref = m36.raw_enemy_bullets(env, obs)
        if [r[:3] for r in raw] != [tuple(x) for x in ref]:
            raise RuntimeError('v3.1 raw plumbing differs from M36 raw_enemy_bullets')
        raw6 = [r[:6] for r in raw]
        s_m3 = [float(x) for x in risk_aware_scores_geom(obs, [r[:3] for r in raw], 3.0)]
        s_v31 = [float(x) for x in risk_aware_scores_geom(obs, raw6, 3.0, velocity_mode='fd_nomove')]
        a_m3, a_v31 = m36.label_of(s_m3), m36.label_of(s_v31)
        n_nomove = sum(1 for r in raw if r[3] & PFLAG_NOMOVE)
        n_override = sum(1 for r in raw if (r[3] & PFLAG_NOMOVE)
                         and math.hypot(r[4] - r[6], r[5] - r[7]) > OVERRIDE_TOL)
        act, shadow = (a_m3, a_v31) if a.variant == 'm3' else (a_v31, a_m3)
        aux.append([len(aux), act, shadow, n_nomove, n_override])
        return act

    torch_ppo.TaiseiEnv = SpyEnv  # evaluate() looks the class up in its module globals
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=1,
                    practice=False, max_frames=int(a.max_frames))
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=planner,
                                 trace_callback=trace.append, trace_scores=True)
    m7.write_gz(str(out) + '.trace.jsonl.gz', trace)
    m7.write_gz(str(out) + '.report.jsonl.gz', reports)
    m7.write_gz(str(out) + '.lasercount.jsonl.gz', lasers)
    m7.write_gz(str(out) + '.aux.jsonl.gz', aux)
    pathlib.Path(str(out) + '.hit.json').write_text(json.dumps(hit_info, sort_keys=True) + '\n')
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _episode_cmd(a, phase, part, variant, seed, max_frames, prefix):
    return [sys.executable, __file__, 'episode', '--phase', phase, '--part', part, '--variant', variant,
            '--seed', str(seed), '--max-frames', str(max_frames), '--out-prefix', str(prefix)] + _lib(a)


def cmd_pipecheck(a):
    out = pathlib.Path(a.out_dir) / 'pipecheck'
    out.mkdir(parents=True, exist_ok=False)
    p = PIPE
    prefix = out / f'{p["part"]}_{p["variant"]}_{p["seed"]}'
    rc, wall = m7._run(_episode_cmd(a, 'pipe', p['part'], p['variant'], p['seed'], p['max_frames'], prefix),
                       f'{prefix}.stderr.txt')
    rec = {'rc': rc, 'wall_s': wall, **p}
    if rc == 0:
        rep = m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]
        mine = [r for r in m7.read_jsonl(f'{prefix}.trace.jsonl.gz') if r['action_index'] <= p['last_decision']]
        ref = [r for r in m7.read_jsonl(ROOT / p['trace']) if r['action_index'] <= p['last_decision']]

        def key(r):
            return (r['action_index'], r['movement_action'], r['post']['player_x'], r['post']['player_y'],
                    r['post']['alive'], r['post']['deaths'])
        aux = m7.read_jsonl(f'{prefix}.aux.jsonl.gz')
        hit, death = first_events(mine)
        rec.update(decisions=rep['frames'], n_rows=len(mine), n_rows_ref=len(ref),
                   identical_to_m37=[key(r) for r in mine] == [key(r) for r in ref],
                   first_hit_decision=hit, first_death_decision=death,
                   plumbing={'decisions_with_nomove_slot': sum(1 for x in aux if x[3] > 0),
                             'nomove_slots': sum(x[3] for x in aux),
                             'nomove_slots_overridden': sum(x[4] for x in aux)})
        rec['reproduced'] = rec['identical_to_m37'] and len(mine) == p['last_decision'] + 1
    res = {'library_sha256': sha256(a.library), 'check': rec, 'reproduced': bool(rec.get('reproduced')),
           'decisions': rec.get('decisions', p['max_frames'])}
    (out / 'pipecheck.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res['reproduced'] else 1


def cmd_smoke(a):
    """Engineering smoke on training seed 47950 (outside both phases): code path only; not evidence."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f'smoke_{a.part}_v31_{SMOKE_SEED}'
    rc, wall = m7._run(_episode_cmd(a, 'smoke', a.part, 'v31', SMOKE_SEED, a.max_frames, prefix), f'{prefix}.stderr.txt')
    rec = {'rc': rc, 'wall_s': wall, 'part': a.part, 'seed': SMOKE_SEED, 'max_frames': a.max_frames}
    if rc == 0:
        aux = m7.read_jsonl(f'{prefix}.aux.jsonl.gz')
        rec.update(decisions=m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'],
                   decisions_with_nomove_slot=sum(1 for x in aux if x[3] > 0),
                   nomove_slots_overridden=sum(x[4] for x in aux))
    print(json.dumps(rec, sort_keys=True))
    return 0 if rc == 0 else 1


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    if not pc.get('reproduced'):
        sys.exit('pipeline check did not reproduce: not running')
    edir = out / 'eval'
    edir.mkdir(exist_ok=False)
    for phase, part, variant, _, _ in plan_jobs():
        (edir / f'{phase}_{part}_{variant}').mkdir(exist_ok=True)
    lock = threading.Lock()
    state = {'spent': pc['decisions'], 'reserved': 0, 'jobs': []}

    def dump():
        (edir / 'jobs.json').write_text(json.dumps(state['jobs'], indent=1) + '\n')

    def one(job):
        phase, part, variant, seed, cap = job
        with lock:
            if state['spent'] + state['reserved'] + cap > HARD_STOP:
                rec = {'phase': phase, 'part': part, 'variant': variant, 'seed': seed, 'max_frames': cap,
                       'skipped': 'budget'}
                state['jobs'].append(rec)
                dump()
                return rec
            state['reserved'] += cap
        prefix = edir / f'{phase}_{part}_{variant}' / str(seed)
        rc, wall = m7._run(_episode_cmd(a, phase, part, variant, seed, cap, prefix), f'{prefix}.stderr.txt',
                           timeout=7200)
        dec = m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else cap
        rec = {'phase': phase, 'part': part, 'variant': variant, 'seed': seed, 'max_frames': cap, 'rc': rc,
               'wall_s': wall, 'decisions': dec}
        with lock:
            state['reserved'] -= cap
            state['spent'] += dec
            state['jobs'].append(rec)
            dump()
        print(json.dumps(rec), flush=True)
        return rec

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, plan_jobs()))
    dump()
    print(json.dumps(finalize(out), indent=2, sort_keys=True)[:6000])


def _arm(out, name, seeds):
    """(per-seed summaries, trace rows) or (None, None) if any seed is missing."""
    per, rows = [], []
    for seed in seeds:
        p = out / 'eval' / name / str(seed)
        if not pathlib.Path(f'{p}.report.jsonl.gz').exists():
            return None, None
        rep = m7.read_jsonl(f'{p}.report.jsonl.gz')[0]
        tr = m7.read_jsonl(f'{p}.trace.jsonl.gz')
        lc = m7.read_jsonl(f'{p}.lasercount.jsonl.gz')
        aux = m7.read_jsonl(f'{p}.aux.jsonl.gz')
        hitrec = json.loads(pathlib.Path(f'{p}.hit.json').read_text())
        hit, death = first_events(tr)
        acts = [r['movement_action'] for r in tr]
        vul = {r['action_index'] for r in tr if r['pre']['alive'] and not r['pre'].get('invulnerable', False)}
        per.append({'seed': seed, 'alive_frames': rep['alive_frames'], 'frames': rep['frames'],
                    'deaths': rep['deaths'], 'bombs_used': rep['bombs_used'], 'cleared': bool(rep['cleared']),
                    'truncated': bool(rep['truncated']), 'first_hit_decision': hit, 'first_death_decision': death,
                    'prefix_to_first_hit': prefix_hash(acts[:(hit + 1) if hit is not None else len(acts)]),
                    'frames_with_active_laser': sum(1 for x in lc if x[2] > 0),
                    'disagree': sum(1 for x in aux if x[1] != x[2]), 'decisions_aux': len(aux),
                    'disagree_vulnerable': sum(1 for x in aux if x[1] != x[2] and x[0] in vul),
                    'vulnerable_aux': sum(1 for x in aux if x[0] in vul),
                    'decisions_with_nomove_slot': sum(1 for x in aux if x[3] > 0),
                    'nomove_slots_overridden': sum(x[4] for x in aux), 'first_hit_cause': hitrec})
        rows += tr
    return per, rows


def _summ(per, rows, laser):
    import m37_teacher_policy as m37
    s = m37._summ(per, rows, laser)
    s['distinct_prefixes_to_first_hit'] = len({r['prefix_to_first_hit'] for r in per})
    s['shadow_disagreement_share'] = (sum(r['disagree'] for r in per) / sum(r['decisions_aux'] for r in per)
                                      if per else None)
    nv = sum(r['vulnerable_aux'] for r in per)
    s['shadow_disagreement_share_vulnerable'] = sum(r['disagree_vulnerable'] for r in per) / nv if nv else None
    s['decisions_with_nomove_slot'] = sum(r['decisions_with_nomove_slot'] for r in per)
    s['nomove_slots_overridden'] = sum(r['nomove_slots_overridden'] for r in per)
    s['first_hit_cause_classes'] = dict(collections.Counter(r['first_hit_cause'].get('cause_class', 'no_hit')
                                                            for r in per))
    return s


BLOCKS = (('p1_s3_m3', P1_S3, True), ('p1_s3_v31', P1_S3, True), ('p1_s1_m3', P1_S1, False),
          ('p1_s1_v31', P1_S1, False), ('p2_s3_v31', P2_S3, True), ('p2_s1_v31', P2_S1, False))


def finalize(out):
    out = pathlib.Path(out)
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    jobs = json.loads((out / 'eval' / 'jobs.json').read_text())
    ok = {(j['phase'], j['part'], j['variant'], j['seed']) for j in jobs if not j.get('skipped') and j.get('rc') == 0}
    res = {'schema': 'm49_teacher_v31_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'library_sha256': pc['library_sha256'], 'pipecheck': pc, 'caps': {'s1': CAP_S1, 's3': CAP_S3},
           'references_m37': REF, 'movement_mask': False, 'skills': 'NONE', 'deterministic': True, 'arms': {}}
    for name, seeds, laser in BLOCKS:
        phase, part, variant = name.split('_')
        complete = all((phase, part, variant, s) in ok for s in seeds)
        per, rows = _arm(out, name, seeds) if complete else (None, None)
        res['arms'][name] = {'complete': True, **_summ(per, rows, laser)} if per is not None else {'complete': False}
    A = res['arms']
    if A['p2_s3_v31']['complete'] and A['p2_s1_v31']['complete']:
        res['h49_verdict'], res['h49_reason'] = verdict_h49(A['p2_s3_v31']['per_seed'], A['p2_s1_v31']['per_seed'], True)
    else:
        res['h49_verdict'], res['h49_reason'] = verdict_h49(None, None, False)
    res['skipped_jobs'] = [j for j in jobs if j.get('skipped')]
    res['failed_jobs'] = [j for j in jobs if not j.get('skipped') and j.get('rc') != 0]
    eval_dec = sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped'))
    res['decisions'] = {'pipecheck': pc['decisions'], 'eval': eval_dec, 'total': pc['decisions'] + eval_dec,
                        'hard_stop': HARD_STOP}
    res['jobs'] = sorted(jobs, key=lambda j: (j['phase'], j['part'], j['variant'], j['seed']))
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    keep = ('mean_alive_frames', 'per_seed_alive_frames', 'per_seed_deaths', 'deaths_total', 'bombs_used', 'clears',
            'first_hit_decisions', 'stay_rate', 'laser_proximate_share', 'shadow_disagreement_share',
            'first_hit_cause_classes', 'distinct_prefixes_to_first_hit', 'complete')
    return {k: v for k, v in res.items() if k not in ('jobs', 'arms', 'pipecheck')} | {
        'arms': {k: {kk: vv for kk, vv in v.items() if kk in keep} for k, v in res['arms'].items()}}


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    committed = json.loads((out / 'result.json').read_text())
    finalize(out)
    again = json.loads((out / 'result.json').read_text())
    ok = committed == again
    print(json.dumps({'result_reproduced': ok}))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('pipecheck', 'smoke', 'run', 'episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'episode':
            s.add_argument('--phase', choices=('p1', 'p2', 'pipe', 'smoke'), required=True)
            s.add_argument('--part', choices=('s1', 's3'), required=True)
            s.add_argument('--variant', choices=VARIANTS, required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--max-frames', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--out-dir', required=True)
        if name == 'smoke':
            s.add_argument('--part', choices=('s1', 's3'), required=True)
            s.add_argument('--max-frames', type=int, required=True)
        if name == 'run':
            s.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        print(json.dumps(finalize(a.out_dir), indent=2, sort_keys=True)[:6000])
        return 0
    return {'pipecheck': cmd_pipecheck, 'smoke': cmd_smoke, 'run': cmd_run, 'episode': cmd_episode,
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
