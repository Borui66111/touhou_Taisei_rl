#!/usr/bin/env python3
"""M48 (brief 2026-11-30-f): where is exported bullet velocity wrong? Velocity-export audit, Stages 1-3.

Measurement only: no training, no lookahead, risk_aware_scores_geom unchanged. Preregistration: the
ledger experiment_plan event citing M48 (PREREGISTRATION below, filled in after it is committed).

Policy: the v3-m3 teacher (first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), 3)),
deterministic, unmasked, skills NONE, Reimu A, Easy, 1-frame actions, through native_rl.torch_ppo.evaluate
exactly as M37's episode child (EnvConfig(stage_id, difficulty=1, practice=False, max_frames)).
Episodes (training seeds only; never dev 42152-42167 or sealed 43000-43099):
  Stage 1 Easy 47910 (20k cap), Stage 2 Easy 47911 (10k cap), Stage 3 Easy 47912 and 47900 (10k cap).
  47900 doubles as the pipeline check: its moves and digests must equal M45's committed
  rollouts/47900.steps.jsonl.gz on the shared prefix (1,500 decisions).

Per decision t (pre-step state S_t = env.prev; post-step state S_{t+1}): a read-only spy reads every
projectile of the FFI snapshot. Logged set = collision-active enemy bullets: category PROJECTILE_ENEMY and
PFLAG_NOCOLLISION (1 << 12) not set (enemy bullets with NOCOLLISION are counted separately, report only).
A bullet-frame pair (t, t+1) = the same spawn_id in S_t and S_{t+1} with logical_frame(S_{t+1}) =
logical_frame(S_t) + 1. Computed in the child at full double precision:
  err_t = |(pos_{t+1} - pos_t) - v_exported_t|; inconsistent := err_t > 0.5 px.
  class bits per pair: PFLAG_NOMOVE (1 << 8) set; in the observation's 64 kept bullets at t (closest-approach
  order, replicated from env._observe and checked bit for bit against obs['bullets'], fail closed); centre
  distance to the player at t <= 48 px.
  For inconsistent pairs only: max over k = 1..min(30, contiguous presence) of the linear-extrapolation
  residual |pos_{t+k} - (pos_t + k v)| with (i) v = v_exported_t and (ii) v_fd = pos_t - pos_{t-1} (only if
  the bullet is in S_{t-1} with contiguous frames); also the max over k <= 14; and whether the FFI's
  pos_t - previous_position_t equals v_fd within 1e-3 px.
Logs per episode (committed): <seed>.frames.jsonl.gz (per decision: frame, alive / invulnerable / deaths,
move, digest, player position, boss active / phase_index / attack_id, bullet counts and the pair counts by
class), <seed>.incons.jsonl.gz (per inconsistent pair: t, spawn_id, flags, size, err, distance, class bits,
residual maxima), <seed>.report.jsonl.gz (torch_ppo.evaluate report), <seed>.meta.json.

Tables (pure, from the logs; per stage, per stage segment, per seed):
  (a) inconsistent share of pairs, split by PFLAG_NOMOVE set / not set;
  (b) the same restricted to the observation's 64 kept bullets and to bullets within 48 px;
  (c) share of vulnerable decisions (pre alive and not invulnerable) with >= 1 inconsistent bullet within 48 px;
  (d) for inconsistent pairs: distribution of the max residual (k <= 30 and k <= 14) with exported and
      finite-difference velocity, by NOMOVE / size / flags; the hitting class of M45 = 7x7, flags 0x4100;
  (e) every inconsistent pair WITHOUT PFLAG_NOMOVE grouped by (flags, size, segment).
Segments (pure, from the per-decision boss fields): boss segments = maximal runs of decisions with
  boss.active = 1. >= 2 segments: before the first = 'opening', first = 'midboss', between first and second
  = 'post_midboss', last = 'boss', after the last = 'post_boss', further middle segments 'boss_seg<n>' and
  'interlude<n>'. 1 segment: 'opening', 'boss_seg0', 'after_boss_seg0'. 0 segments: 'opening'. Boss-segment
  decisions are further split by phase_index ('<segment>_a<phase_index>').
Preregistered decision rule (brief, per stage; Stage 3 pools its two seeds): (c) >= 1% -> MATERIAL;
  (c) < 0.1% -> NEGLIGIBLE; otherwise MINOR. Invalid run (child rc != 0, obs alignment failure, 47900 prefix
  mismatch vs M45, no vulnerable decision in a stage) -> INCONCLUSIVE for that stage.
Budget: hard stop 60,000 simulator decisions (pipeline check 1,500 + the 4 episodes; caps 20k/10k/10k/10k
  frames bound them at ~50.8k).

Modes: episode (child) / pipecheck / run / finalize / recompute.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'M48'
PREREGISTRATION = 'T-20261128-152'
EPISODES = (                                   # (stage, seed, max_frames)
    (1, 47910, 20000),
    (2, 47911, 10000),
    (3, 47912, 10000),
    (3, 47900, 10000),
)
PIPE_SEED = 47900
PIPE_CAP = 1500
M45_STEPS = 'research/rsi/evidence/m45_stage3_diagnosis_20261130/rollouts/47900.steps.jsonl.gz'
SEALED = set(range(43000, 43100))
DEV_ALL = set(range(42152, 42168))
PFLAG_NOMOVE = 1 << 8
PFLAG_NOCOLLISION = 1 << 12
HIT_FLAGS = 0x4100
HIT_SIZE = '7.0x7.0'
INCONS_PX = 0.5
NEAR_PX = 48.0
K_MAX = 30
K_SHORT = 14
RESID_PX = 3.0
FD_TOL = 1e-3
MARGIN = 3.0
MATERIAL = 0.01
NEGLIGIBLE = 0.001
HARD_STOP = 60_000


# ------------------------------------------------------------------ io
def write_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def rate(n, d):
    return n / d if d else None


def first_argmax(xs):
    best = 0
    for i, x in enumerate(xs):
        if x > xs[best]:
            best = i
    return best


# ------------------------------------------------------------------ pure: pairs and residuals
def class_key(nomove, top64, near):
    return f"m{int(bool(nomove))}t{int(bool(top64))}n{int(bool(near))}"


def pair_error(b0, b1):
    """b = dict with x, y, vx, vy (b0 at t, b1 at t+1): |(pos1 - pos0) - v0|."""
    return math.hypot((b1['x'] - b0['x']) - b0['vx'], (b1['y'] - b0['y']) - b0['vy'])


def size_class(b):
    return f"{round(abs(b['sx']), 1)}x{round(abs(b['sy']), 1)}"


class ResidualTracker:
    """Tracks inconsistent pair starts and their linear-extrapolation residuals as frames arrive.
    start(t, b_t, b_tm1) registers a pair start at t (b_tm1 = the same bullet at t-1 with contiguous frames,
    or None). advance(T, frame_ok, by_sid) feeds the snapshot S_T (frame_ok = logical frame contiguous with
    S_{T-1}); a start ends when its bullet is missing, the frames are not contiguous, or k reaches K_MAX."""

    def __init__(self, k_max=K_MAX, k_short=K_SHORT):
        self.k_max, self.k_short = k_max, k_short
        self.pending = {}
        self.done = []

    def start(self, t, b, bm1, extra):
        vfd = None if bm1 is None else (b['x'] - bm1['x'], b['y'] - bm1['y'])
        rec = dict(extra)
        rec.update(t=t, x0=b['x'], y0=b['y'], ve=(b['vx'], b['vy']), vfd=vfd, k=0,
                   exp30=0.0, exp14=0.0, fd30=None if vfd is None else 0.0, fd14=None if vfd is None else 0.0)
        if vfd is not None:
            rec['prevpos_eq_fd'] = math.hypot((b['x'] - b['px']) - vfd[0], (b['y'] - b['py']) - vfd[1]) <= FD_TOL
        else:
            rec['prevpos_eq_fd'] = None
        self.pending[(t, b['spawn_id'])] = rec

    def advance(self, T, frame_ok, by_sid):
        fin = []
        for key, r in self.pending.items():
            sid = key[1]
            b = by_sid.get(sid) if frame_ok else None
            if b is None:
                fin.append(key)
                continue
            k = T - r['t']
            ex = math.hypot(b['x'] - (r['x0'] + k * r['ve'][0]), b['y'] - (r['y0'] + k * r['ve'][1]))
            r['exp30'] = max(r['exp30'], ex)
            if k <= self.k_short:
                r['exp14'] = max(r['exp14'], ex)
            if r['vfd'] is not None:
                fd = math.hypot(b['x'] - (r['x0'] + k * r['vfd'][0]), b['y'] - (r['y0'] + k * r['vfd'][1]))
                r['fd30'] = max(r['fd30'], fd)
                if k <= self.k_short:
                    r['fd14'] = max(r['fd14'], fd)
            r['k'] = k
            if k >= self.k_max:
                fin.append(key)
        for key in fin:
            self._finish(key)

    def flush(self):
        for key in list(self.pending):
            self._finish(key)

    def _finish(self, key):
        r = self.pending.pop(key)
        rd = lambda v: None if v is None else round(v, 4)  # noqa: E731
        out = {k: v for k, v in r.items() if k not in ('x0', 'y0', 've', 'vfd', 'exp30', 'exp14', 'fd30', 'fd14', 'k')}
        out.update(spawn_id=key[1], exp30=rd(r['exp30']), exp14=rd(r['exp14']), fd30=rd(r['fd30']),
                   fd14=rd(r['fd14']), k_avail=r['k'])
        self.done.append(out)


def frame_pairs(t, s0, s1, sm1, top64, tracker):
    """Pairs of decision t. s* = {'lf': int, 'player': [x, y], 'by': {sid: bullet}} (only collision-active
    enemy bullets); sm1 may be None. Returns (counts by class, unpaired count, inconsistent-near flag)."""
    ok = s1['lf'] == s0['lf'] + 1
    okm1 = sm1 is not None and s0['lf'] == sm1['lf'] + 1
    counts, unpaired, near_inc = {}, 0, False
    px, py = s0['player']
    for sid, b in s0['by'].items():
        b1 = s1['by'].get(sid) if ok else None
        if b1 is None:
            unpaired += 1
            continue
        nomove = bool(b['flags'] & PFLAG_NOMOVE)
        dist = math.hypot(b['x'] - px, b['y'] - py)
        near = dist <= NEAR_PX
        t64 = sid in top64
        err = pair_error(b, b1)
        inc = err > INCONS_PX
        key = class_key(nomove, t64, near) + f"i{int(inc)}"
        counts[key] = counts.get(key, 0) + 1
        if inc:
            near_inc = near_inc or near
            bm1 = sm1['by'].get(sid) if okm1 else None
            tracker.start(t, b, bm1, {'flags': b['flags'], 'size': size_class(b), 'err': round(err, 4),
                                      'dist': round(dist, 3), 'nomove': nomove, 'top64': t64, 'near': near})
    return counts, unpaired, near_inc


# ------------------------------------------------------------------ pure: segments and tables
def segment_labels(frames):
    """frames: per-decision rows with 'boss' = [active, phase_index, attack_id]. Returns a label per row."""
    act = [bool(r['boss'][0]) for r in frames]
    segs, i = [], 0
    while i < len(act):
        if act[i]:
            j = i
            while j + 1 < len(act) and act[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    lab = [None] * len(frames)
    n = len(segs)
    for idx in range(len(frames)):
        if n == 0:
            lab[idx] = 'opening'
            continue
        pos = None
        for si, (a, b) in enumerate(segs):
            if a <= idx <= b:
                pos = ('seg', si)
                break
        if pos is None:
            before = sum(1 for (a, b) in segs if b < idx)
            pos = ('gap', before)
        kind, k = pos
        if n == 1:
            name = 'boss_seg0' if kind == 'seg' else ('opening' if k == 0 else 'after_boss_seg0')
        else:
            if kind == 'seg':
                name = 'midboss' if k == 0 else ('boss' if k == n - 1 else f'boss_seg{k}')
            else:
                name = ('opening' if k == 0 else 'post_midboss' if k == 1 else 'post_boss' if k == n
                        else f'interlude{k}')
        if kind == 'seg':
            name = f"{name}_a{frames[idx]['boss'][1]}"
        lab[idx] = name
    return lab


def rollup(label):
    return label.split('_a')[0] if '_a' in label and label.rsplit('_a', 1)[1].lstrip('-').isdigit() else label


def _acc(d, key, counts):
    a = d.setdefault(key, {})
    for k, v in counts.items():
        a[k] = a.get(k, 0) + v


def _share(counts, pred):
    tot = sum(v for k, v in counts.items() if pred(k))
    inc = sum(v for k, v in counts.items() if pred(k) and k.endswith('i1'))
    return {'pairs': tot, 'inconsistent': inc, 'share': rate(inc, tot)}


def ab_table(counts):
    m = lambda k, c: k[k.index(c) + 1] == '1'  # noqa: E731
    out = {'all': _share(counts, lambda k: True),
           'nomove': _share(counts, lambda k: m(k, 'm')),
           'moving_flag': _share(counts, lambda k: not m(k, 'm')),
           'top64': _share(counts, lambda k: m(k, 't')),
           'top64_nomove': _share(counts, lambda k: m(k, 't') and m(k, 'm')),
           'top64_moving_flag': _share(counts, lambda k: m(k, 't') and not m(k, 'm')),
           'near48': _share(counts, lambda k: m(k, 'n')),
           'near48_nomove': _share(counts, lambda k: m(k, 'n') and m(k, 'm')),
           'near48_moving_flag': _share(counts, lambda k: m(k, 'n') and not m(k, 'm'))}
    return out


def verdict(c_share, valid):
    if not valid or c_share is None:
        return 'INCONCLUSIVE'
    if c_share >= MATERIAL:
        return 'MATERIAL'
    if c_share < NEGLIGIBLE:
        return 'NEGLIGIBLE'
    return 'MINOR'


def _quant(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(math.floor(q * (len(xs) - 1) + 0.5)))]


def resid_summary(rows):
    def s(key):
        v = [r[key] for r in rows if r[key] is not None]
        return {'n': len(v), 'median': _quant(v, 0.5), 'p90': _quant(v, 0.9), 'max': max(v) if v else None,
                'over_3px': sum(1 for x in v if x > RESID_PX)}
    return {'n': len(rows), 'exp_k30': s('exp30'), 'exp_k14': s('exp14'), 'fd_k30': s('fd30'), 'fd_k14': s('fd14'),
            'fd_unavailable': sum(1 for r in rows if r['fd30'] is None),
            'prevpos_eq_fd': sum(1 for r in rows if r['prevpos_eq_fd']),
            'prevpos_checked': sum(1 for r in rows if r['prevpos_eq_fd'] is not None),
            'k_avail_ge14': sum(1 for r in rows if r['k_avail'] >= K_SHORT)}


def episode_tables(frames, incons):
    lab = segment_labels(frames)
    counts_all, counts_seg, counts_roll = {}, {}, {}
    vul, vul_inc, vul_seg = 0, 0, {}
    for r, l in zip(frames, lab):
        _acc(counts_all, 'all', r['counts'])
        _acc(counts_seg, l, r['counts'])
        _acc(counts_roll, rollup(l), r['counts'])
        if r['alive'] and not r['inv']:
            vul += 1
            vul_inc += bool(r['near_inc'])
            vs = vul_seg.setdefault(rollup(l), [0, 0])
            vs[0] += 1
            vs[1] += bool(r['near_inc'])
    t2l = {r['t']: l for r, l in zip(frames, lab)}
    return lab, counts_all.get('all', {}), counts_seg, counts_roll, (vul, vul_inc), vul_seg, t2l


def stage_report(eps):
    """eps: list of (seed, frames, incons, meta). Pools the stage's seeds."""
    tot, seg, roll, vul_seg, inc_rows, per_seed = {}, {}, {}, {}, [], {}
    vul = [0, 0]
    for seed, frames, incons, meta in eps:
        lab, call, cseg, croll, (v, vi), vseg, t2l = episode_tables(frames, incons)
        _acc({'x': tot}, 'x', call)
        for k, c in cseg.items():
            _acc(seg, k, c)
        for k, c in croll.items():
            _acc(roll, k, c)
        for k, (a, b) in vseg.items():
            q = vul_seg.setdefault(k, [0, 0])
            q[0] += a
            q[1] += b
        vul[0] += v
        vul[1] += vi
        for r in incons:
            inc_rows.append(dict(r, seed=seed, segment=t2l.get(r['t'])))
        per_seed[str(seed)] = {'vulnerable_decisions': v, 'vul_with_incons_near48': vi, 'c_share': rate(vi, v),
                               'table_ab': ab_table(call), 'decisions': len(frames), 'segments_seen':
                               sorted(set(rollup(l) for l in lab)), **{k: meta[k] for k in
                               ('alive_frames', 'deaths', 'won', 'cleared', 'bombs_used', 'truncated') if k in meta}}
    c = rate(vul[1], vul[0])
    # (d) residual summaries
    d_groups = {}
    for r in inc_rows:
        for g in ('all', 'nomove' if r['nomove'] else 'moving_flag',
                  f"{'nomove' if r['nomove'] else 'moving_flag'}|{r['size']}|0x{r['flags']:x}"):
            d_groups.setdefault(g, []).append(r)
    d = {g: resid_summary(rows) for g, rows in sorted(d_groups.items())}
    hit = [r for r in inc_rows if r['size'] == HIT_SIZE and r['flags'] == HIT_FLAGS]
    hit_fd14 = [r['fd14'] for r in hit if r['fd14'] is not None and r['k_avail'] >= 1]
    hitting_class = {'n': len(hit), **resid_summary(hit),
                     'fd_k14_over_3px_share': rate(sum(1 for x in hit_fd14 if x > RESID_PX), len(hit_fd14))}
    # POST HOC, report only (added after the first finalize; no verdict reads it): the same residual summary
    # restricted to inconsistent pairs within 48 px of the player (the collision-relevant subset).
    near_rows = [r for r in inc_rows if r['near']]
    post_hoc = {'near48_all': resid_summary(near_rows),
                'near48_hitting_class_7x7_0x4100': resid_summary([r for r in hit if r['near']])}
    # (e) inconsistent pairs without PFLAG_NOMOVE
    e_groups = {}
    for r in inc_rows:
        if r['nomove']:
            continue
        k = f"0x{r['flags']:x}|{r['size']}|{r['segment']}"
        g = e_groups.setdefault(k, {'n': 0, 'near48': 0, 'top64': 0, 'max_err': 0.0, 'seeds': set(),
                                    'example': None})
        g['n'] += 1
        g['near48'] += r['near']
        g['top64'] += r['top64']
        g['max_err'] = max(g['max_err'], r['err'])
        g['seeds'].add(r['seed'])
        if g['example'] is None:
            g['example'] = {'seed': r['seed'], 't': r['t'], 'spawn_id': r['spawn_id'], 'err': r['err']}
    e = {k: dict(v, seeds=sorted(v['seeds'])) for k, v in sorted(e_groups.items())}
    return {'vulnerable_decisions': vul[0], 'vul_with_incons_near48': vul[1], 'c_share': c,
            'table_ab': ab_table(tot), 'table_ab_by_segment': {k: ab_table(v) for k, v in sorted(roll.items())},
            'table_ab_by_segment_attack': {k: ab_table(v) for k, v in sorted(seg.items())},
            'table_c_by_segment': {k: {'vulnerable': a, 'with_incons_near48': b, 'share': rate(b, a)}
                                   for k, (a, b) in sorted(vul_seg.items())},
            'table_d': d, 'hitting_class_7x7_0x4100': hitting_class, 'table_d_near48_post_hoc': post_hoc,
            'table_e_no_nomove': e, 'n_inconsistent_pairs_no_nomove': sum(v['n'] for v in e.values()),
            'per_seed': per_seed}


# ------------------------------------------------------------------ native child: one episode
def check_seed(seed):
    if seed in SEALED or seed in DEV_ALL or seed not in {s for _, s, _ in EPISODES}:
        sys.exit(f'seed {seed} is not an M48 training seed')


def _snap(env):
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    st, arrays = env.prev
    p = st.player
    by, nocoll = {}, 0
    for z in arrays['projectiles']:
        if z.category != PROJECTILE_ENEMY:
            continue
        if int(z.flags) & PFLAG_NOCOLLISION:
            nocoll += 1
            continue
        by[int(z.spawn_id)] = {'spawn_id': int(z.spawn_id), 'x': float(z.position.x), 'y': float(z.position.y),
                               'px': float(z.previous_position.x), 'py': float(z.previous_position.y),
                               'vx': float(z.velocity.x), 'vy': float(z.velocity.y),
                               'sx': float(z.collision_size.x), 'sy': float(z.collision_size.y),
                               'flags': int(z.flags)}
    b = st.boss
    return {'lf': int(st.logical_frame), 'player': [float(p.position.x), float(p.position.y)], 'by': by,
            'nocoll': nocoll, 'boss': [int(b.active), int(b.phase_index), int(b.attack_id)]}


def obs_top64(env, obs):
    """spawn_ids of the bullets env._observe keeps (same selection/sort), checked against obs bit for bit."""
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
    ids = set()
    for k, (_, __, z) in enumerate(threats[:env.cfg.max_projectiles]):
        b = obs['bullets'][k]
        if b[0] != (z.position.x - px) / 480 or b[1] != (z.position.y - py) / 560 or not b[6]:
            raise RuntimeError('raw snapshot does not align with obs bullets')
        ids.add(int(z.spawn_id))
    if sum(1 for b in obs['bullets'] if len(b) >= 7 and b[6]) != len(ids):
        raise RuntimeError('active obs bullet count differs from the raw selection')
    return ids


def cmd_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    if not a.pipecheck:
        check_seed(a.seed)
    elif a.seed != PIPE_SEED:
        sys.exit('pipecheck seed must be 47900')
    holder, frames, st = {}, [], {'snaps': [], 'top': None, 'obs': None}
    tracker = ResidualTracker()

    class SpyEnv(torch_ppo.TaiseiEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            st['obs'] = obs
            st['snaps'] = [_snap(self)]
            return obs, info

        def step(self, action):
            obs = st['obs']
            top = obs_top64(self, obs)
            s0 = st['snaps'][-1]
            sm1 = st['snaps'][-2] if len(st['snaps']) >= 2 else None
            legacy = not isinstance(action, (tuple, list))
            move = int(action) if legacy else int(action[0])
            out = super().step(action)
            o2, info = out[0], out[4]
            s1 = _snap(self)
            t = len(frames)
            counts, unpaired, near_inc = frame_pairs(t, s0, s1, sm1, top, tracker)
            tracker.advance(t + 1, s1['lf'] == s0['lf'] + 1, s1['by'])
            frames.append({'t': t, 'lf': s0['lf'], 'lf_next': s1['lf'], 'move': move,
                           'alive': bool(obs['skill_state'][0]), 'post_alive': bool(o2['skill_state'][0]),
                           'inv': bool(obs['player'][7]), 'deaths': int(obs['deaths']),
                           'digest_after': int(info['digest']),
                           'player': [round(v, 3) for v in s0['player']], 'boss': s0['boss'],
                           'n_coll': len(s0['by']), 'n_nocoll': s0['nocoll'], 'n_top64': len(top),
                           'counts': counts, 'unpaired': unpaired, 'near_inc': near_inc})
            st['snaps'] = [s0, s1]
            st['obs'] = o2
            return out

    def planner(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), MARGIN)
        return m36.label_of([float(x) for x in sc])

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage, difficulty=1,
                    practice=False, max_frames=int(a.max_frames))
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=planner)
    tracker.flush()
    pre = pathlib.Path(a.out_prefix)
    write_gz(f'{pre}.frames.jsonl.gz', frames)
    write_gz(f'{pre}.incons.jsonl.gz', sorted(tracker.done, key=lambda r: (r['t'], r['spawn_id'])))
    write_gz(f'{pre}.report.jsonl.gz', reports)
    rep = reports[0]
    meta = {'stage': a.stage, 'seed': a.seed, 'max_frames': int(a.max_frames), 'decisions': len(frames),
            'pipecheck': bool(a.pipecheck), **{k: rep.get(k) for k in ('alive_frames', 'deaths', 'won', 'cleared',
                                                                      'bombs_used', 'truncated', 'frames') if k in rep}}
    pathlib.Path(f'{pre}.meta.json').write_text(json.dumps(meta, sort_keys=True, indent=1) + '\n')
    print(json.dumps(meta))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _run(cmd, log):
    t0 = time.time()
    with open(log, 'w') as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, round(time.time() - t0, 1)


def _episode_cmd(a, stage, seed, cap, prefix, pipecheck=False):
    return ([sys.executable, __file__, 'episode', '--stage', str(stage), '--seed', str(seed), '--max-frames',
             str(cap), '--out-prefix', str(prefix)] + (['--pipecheck'] if pipecheck else []) + _lib(a))


def prefix_check(frames, root=ROOT):
    ref = read_gz(root / M45_STEPS)
    n = min(len(ref), len(frames))
    mv = sum(1 for i in range(n) if frames[i]['move'] != ref[i]['move'])
    dg = sum(1 for i in range(n) if frames[i]['digest_after'] != ref[i]['digest_after'])
    al = sum(1 for i in range(n) if frames[i]['post_alive'] != ref[i]['post_alive'])
    return {'compared': n, 'ref_len': len(ref), 'move_mismatches': mv, 'digest_mismatches': dg,
            'alive_mismatches': al, 'identical': n == len(ref) and mv == 0 and dg == 0 and al == 0}


def cmd_pipecheck(a):
    out = pathlib.Path(a.out_dir) / 'pipecheck'
    out.mkdir(parents=True, exist_ok=False)
    pre = out / f's3_{PIPE_SEED}'
    rc, wall = _run(_episode_cmd(a, 3, PIPE_SEED, PIPE_CAP, pre, pipecheck=True), f'{pre}.log')
    rec = {'rc': rc, 'wall_s': wall, 'stage': 3, 'seed': PIPE_SEED, 'max_frames': PIPE_CAP}
    if rc == 0:
        fr = read_gz(f'{pre}.frames.jsonl.gz')
        rec.update(decisions=len(fr), prefix_vs_m45=prefix_check(fr))
    res = {'library_sha256': sha256(a.library), 'check': rec,
           'reproduced': bool(rec.get('prefix_vs_m45', {}).get('identical')), 'decisions': rec.get('decisions', 0)}
    (out / 'pipecheck.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(res))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    ep = out / 'episodes'
    ep.mkdir(parents=True, exist_ok=False)
    spent = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())['decisions']
    if spent + sum(cap + 250 for _, _, cap in EPISODES) > HARD_STOP:
        sys.exit('worst case exceeds the hard stop')

    def job(e):
        stage, seed, cap = e
        pre = ep / f's{stage}_{seed}'
        rc, wall = _run(_episode_cmd(a, stage, seed, cap, pre), f'{pre}.log')
        return {'stage': stage, 'seed': seed, 'max_frames': cap, 'rc': rc, 'wall_s': wall}

    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        jobs = list(ex.map(job, EPISODES))
    for j in jobs:
        m = ep / f"s{j['stage']}_{j['seed']}.meta.json"
        j['decisions'] = json.loads(m.read_text())['decisions'] if j['rc'] == 0 and m.exists() else j['max_frames'] + 250
        spent += j['decisions']
    (out / 'jobs.json').write_text(json.dumps({'jobs': jobs, 'spent': spent, 'hard_stop': HARD_STOP},
                                              indent=2, sort_keys=True) + '\n')
    finalize(out)


def finalize(out, write=True):
    out = pathlib.Path(out)
    J = json.loads((out / 'jobs.json').read_text())
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    stages, valid = {}, {}
    pref = None
    for stage in (1, 2, 3):
        eps = []
        ok = pc['reproduced']
        for j in J['jobs']:
            if j['stage'] != stage:
                continue
            pre = out / 'episodes' / f"s{stage}_{j['seed']}"
            if j['rc'] != 0:
                ok = False
                continue
            fr = read_gz(f'{pre}.frames.jsonl.gz')
            inc = read_gz(f'{pre}.incons.jsonl.gz')
            meta = json.loads(pathlib.Path(f'{pre}.meta.json').read_text())
            if j['seed'] == PIPE_SEED:
                pref = prefix_check(fr)
                ok = ok and pref['identical']
            eps.append((j['seed'], fr, inc, meta))
        rep = stage_report(eps) if eps else {}
        ok = ok and bool(eps) and rep.get('vulnerable_decisions', 0) > 0
        rep['verdict'] = verdict(rep.get('c_share'), ok)
        rep['valid'] = ok
        stages[str(stage)] = rep
    s1 = stages['1']
    res = {'task': TASK_ID, 'preregistration': PREREGISTRATION,
           'rule': {'material_c_ge': MATERIAL, 'negligible_c_lt': NEGLIGIBLE, 'incons_px': INCONS_PX,
                    'near_px': NEAR_PX, 'k_max': K_MAX, 'k_short': K_SHORT},
           'verdicts': {s: stages[s]['verdict'] for s in stages},
           'c_shares': {s: stages[s].get('c_share') for s in stages},
           'stages': stages, 'pipeline_check': pc, 'prefix_47900_vs_m45_full_run': pref,
           'decisions': {'pipecheck': pc['decisions'],
                         'episodes': {f"s{j['stage']}_{j['seed']}": j['decisions'] for j in J['jobs']},
                         'total': J['spent'], 'hard_stop': HARD_STOP},
           'implications': {
               'stage1_for_M41_M44': ('proceed unchanged' if s1['verdict'] == 'NEGLIGIBLE' else
                                      'run as preregistered; name it in limits; schema bump urgent'
                                      if s1['verdict'] == 'MATERIAL' else
                                      'MINOR: run as preregistered; name it in limits'),
               'm49_prior_fd_hitting_class_k14_over_3px_share':
                   stages['3'].get('hitting_class_7x7_0x4100', {}).get('fd_k14_over_3px_share')}}
    if write:
        (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    old = json.loads((out / 'result.json').read_text())
    new = finalize(out, write=False)
    same = json.dumps(old, sort_keys=True) == json.dumps(json.loads(json.dumps(new)), sort_keys=True)
    print(json.dumps({'recompute_identical': same}))
    if not same:
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', choices=['episode', 'pipecheck', 'run', 'finalize', 'recompute'])
    p.add_argument('--library')
    p.add_argument('--resource-path')
    p.add_argument('--out-dir', default=str(HERE / 'evidence' / 'm48_velocity_audit_20261130'))
    p.add_argument('--out-prefix')
    p.add_argument('--stage', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--max-frames', type=int)
    p.add_argument('--pipecheck', action='store_true')
    p.add_argument('--jobs', type=int, default=2)
    a = p.parse_args(argv)
    {'episode': cmd_episode, 'pipecheck': cmd_pipecheck, 'run': cmd_run,
     'finalize': lambda x: finalize(x.out_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    main()
