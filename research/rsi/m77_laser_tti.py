#!/usr/bin/env python3
"""M77 (G6 LONG, lane B): Stage 3 laser-motion TTI -- TSKILL3 schema v1.2 (ground-truth check, then the student).

claude/taisei-rsi-worker-brief-20261209.md task M77 (rank 3, lane B queued; supervisor Cycle 45).
H77 (brief): Stage 3 deaths are laser-limited and the radius fix failed because the TTI features assume lasers are
static over the 60-frame horizon (M54: "motion, not radius"). Extrapolating each collision-active laser segment's
endpoints with their finite-difference velocity makes TTI agree with the simulator's ground truth, and a student
given those values survives Stage 3 longer.

Schema change (core module my_test/native_rl/obs_tskill3.py -> auditor): SCHEMA_V12 = v1.1 plus laser segments moved
per frame by each endpoint's finite-difference velocity (previous decision's segments matched by laser spawn_id and
segment index; unmatched -> static). Same feature dimension; bullets unchanged. v1 / v1.1 bit-identical (committed
regression fixture generated with the pre-change module, sha256 7fc28350...).

CP1 (this driver): ground truth. E28r child 48500 (M63, deterministic, TSKILL3 v1 student as committed) plays Stage 3
Easy 10k on 112000-112019; 400 laser-proximate decision states (a collision-active laser segment within 100 px of
the player) are drawn with numpy default_rng(7700); at each, for each of the 18 actions one fork child holds the
action for 60 frames (oracle_lookahead.fork_lookahead unchanged, hit rule alive_drop; the child policy is bound via
oracle_lookahead.continuation) = the true first-hit frame; per (state, action) the v1.1 and v1.2 "hit within 60"
predictions (TTI first-hit frame > 0) are compared with it.

Modes: fixture / checks / cp1 / recompute; children: rollout / label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import time
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

NS = types.SimpleNamespace
TASK_ID, EXPERIMENT = 'M77', 'E39'
PREREG_MARK = 'M77 preregistration'
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm77_laser_tti_20261209'
OBS_TSKILL3_PRE_SHA256 = '7fc2835082b711fdfcb1baacc6a4725c1d398a3bc3a6346690c79fcb732b9171'
FIXTURE_N, FIXTURE_SEED = 300, 7701


# ------------------------------------------------------------------ synthetic snapshots (pure; fixture + tests)
def _v(x, y):
    return NS(x=float(x), y=float(y))


def snapshot_from_spec(spec):
    """(state, arrays) namespace snapshot from a JSON spec (the fields obs_tskill3 reads)."""
    ps = [NS(category=int(c), position=_v(x, y), previous_position=_v(qx, qy), velocity=_v(vx, vy),
             collision_size=_v(sx, sy), angle=float(ang), flags=int(fl))
          for c, x, y, qx, qy, vx, vy, sx, sy, ang, fl in spec['projectiles']]
    pts, ls = [], []
    for active, sid, poly in spec['lasers']:
        ls.append(NS(collision_active=int(active), spawn_id=int(sid), first_point=len(pts), point_count=len(poly)))
        pts += [NS(position=_v(x, y), half_width=float(hw)) for x, y, hw in poly]
    st = NS(player=NS(position=_v(*spec['player']), velocity=_v(*spec.get('player_vel', (0.0, 0.0)))))
    return st, {'projectiles': ps, 'lasers': ls, 'laser_points': pts,
                'items': [NS(position=_v(x, y), item_type=int(t)) for x, y, t in spec['items']]}


def rand_spec(rng):
    pl = [rng.uniform(20, 460), rng.uniform(20, 540)]
    ps = []
    for _ in range(rng.randint(0, 60)):
        x, y = pl[0] + rng.uniform(-150, 150), pl[1] + rng.uniform(-150, 150)
        nm = rng.random() < 0.4
        flags = ((1 << 8) | (0x4000 if rng.random() < 0.5 else 0)) if nm else rng.choice([0, 0x10, 0x4000])
        if nm:
            prev = [x - rng.uniform(-4, 4), y - rng.uniform(-4, 4)]
            vx = vy = 0.0
        else:
            prev = [x, y]
            vx, vy = rng.uniform(-5, 5), rng.uniform(-5, 5)
        ps.append([1 if rng.random() < 0.9 else 2, x, y, prev[0], prev[1], vx, vy, rng.choice([6, 7, 8, 12]),
                   rng.choice([6, 7, 12]), rng.uniform(-3.2, 3.2), flags])
    ls = []
    for k in range(rng.randint(0, 4)):
        poly = [[pl[0] + rng.uniform(-120, 120), pl[1] + rng.uniform(-120, 120), rng.uniform(1, 14)]
                for _ in range(rng.randint(2, 6))]
        ls.append([int(rng.random() < 0.8), 1000 + k, poly])
    its = [[rng.uniform(0, 480), rng.uniform(0, 560), rng.randint(1, 7)] for _ in range(rng.randint(0, 12))]
    return {'player': pl, 'player_vel': [rng.uniform(-5.6, 5.6), rng.uniform(-5.6, 5.6)], 'projectiles': ps,
            'lasers': ls, 'items': its}


def fixture_specs(n=FIXTURE_N, seed=FIXTURE_SEED):
    rng = random.Random(seed)
    return [rand_spec(rng) for _ in range(n)]


def block_repr(block):
    return [repr(float(x)) for x in block]


def cmd_fixture(a):
    """Write the v1 / v1.1 regression fixture with the module as it is now (must be the pre-change obs_tskill3)."""
    from native_rl import obs_tskill3 as T
    src = ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'
    if sha256(src) != OBS_TSKILL3_PRE_SHA256:
        sys.exit('obs_tskill3.py is not the pre-change module')
    specs = fixture_specs()
    out = {'obs_tskill3_sha256': OBS_TSKILL3_PRE_SHA256, 'n': len(specs), 'seed': FIXTURE_SEED,
           'specs': specs, 'v1': [], 'v11': []}
    for sp in specs:
        snap = snapshot_from_spec(sp)
        out['v1'].append(block_repr(T.tskill3_block(snap)))
        out['v11'].append(block_repr(T.tskill3_block(snap, schema=T.SCHEMA_V11)))
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, sort_keys=True) + '\n')
    print(json.dumps({'n': len(specs), 'out': str(p), 'sha256': sha256(p)}))
    return 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------ CP1 constants (brief)
PARENT = 48500
STATE_SEEDS = list(range(112000, 112020))
LANE_B = (110000, 119999)
LANE_A = (104000, 109999)
STATE_BLOCK = (112000, 112999)
S3_CAP = 10_000
N_STATES, SELECT_SEED = 400, 7700
PROXIMITY_PX = 100.0
HOLD_H = 60
HIT_RULE = 'alive_drop'
CP1_MISS_RATIO = 0.5
CP1_FA_RATIO = 1.10
CP1_HARD_STOP = 1_000_000
SEALED = set(range(43000, 43100))
DEV = set(range(42152, 42168))
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e):
            return True
    return False


CHECK_SEED = 112500                         # one pre-prereg pipeline episode (training side, not a CP1 seed)


def allowed_seed(seed, check=False):
    ok = (seed == CHECK_SEED) if check else (seed in STATE_SEEDS)
    return ok and seed not in SEALED and seed not in DEV and not LANE_A[0] <= seed <= LANE_A[1]


def seg_point_dist(px, py, ax, ay, bx, by):
    sx, sy = bx - ax, by - ay
    L2 = sx * sx + sy * sy
    s = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - ax) * sx + (py - ay) * sy) / L2))
    dx, dy = px - (ax + s * sx), py - (ay + s * sy)
    return math.hypot(dx, dy)


def nearest_laser_px(arrays, px, py):
    """Distance from the player point to the nearest collision-active laser segment centreline (None if none)."""
    best = None
    pts = arrays['laser_points']
    for las in arrays['lasers']:
        if not las.collision_active:
            continue
        seg = pts[las.first_point:las.first_point + las.point_count]
        for p, q in zip(seg[:-1], seg[1:]):
            d = seg_point_dist(px, py, p.position.x, p.position.y, q.position.x, q.position.y)
            best = d if best is None or d < best else best
    return best


def select_states(rows_by_seed, n=N_STATES, seed=SELECT_SEED):
    """Eligible = alive, not invulnerable, a collision-active laser segment within 100 px, not the episode's first
    decision; draw n without replacement with numpy default_rng(7700) over the eligible list in (seed, k) order."""
    import numpy as np
    elig = [(s, r['k']) for s in sorted(rows_by_seed) for r in rows_by_seed[s]
            if r['alive'] and not r['invulnerable'] and r['k'] > 0 and r['laser_px'] is not None
            and r['laser_px'] <= PROXIMITY_PX]
    if len(elig) < n:
        raise ValueError(f'only {len(elig)} eligible states')
    ix = np.sort(np.random.default_rng(seed).choice(len(elig), size=n, replace=False))
    return [list(elig[int(i)]) for i in ix], len(elig)


def confusion(pred_first, true_first):
    """per (state, action): true hit = true_first not None; predicted hit = pred_first > 0."""
    tp = fn = fp = tn = 0
    for pf, tf in zip(pred_first, true_first):
        ph, th = pf > 0, tf is not None
        tp += ph and th
        fn += (not ph) and th
        fp += ph and not th
        tn += (not ph) and not th
    return {'tp': tp, 'misses': fn, 'false_alarms': fp, 'tn': tn}


def cp1_pass(c11, c12):
    """Brief CP1: v1.2 misses <= 0.5 x v1.1 misses and v1.2 false alarms <= 1.10 x v1.1's."""
    from fractions import Fraction
    m_ok = Fraction(c12['misses']) <= Fraction(1, 2) * c11['misses']
    f_ok = Fraction(c12['false_alarms']) <= Fraction(110, 100) * c11['false_alarms']
    # G7 2a unambiguous: > 2 % relative margin on both ratio conditions
    un_m = Fraction(c12['misses']) < Fraction(1, 2) * c11['misses'] * Fraction(98, 100)
    un_f = Fraction(c12['false_alarms']) < Fraction(110, 100) * c11['false_alarms'] * Fraction(98, 100)
    return {'v11': c11, 'v12': c12, 'miss_ratio': (c12['misses'] / c11['misses']) if c11['misses'] else None,
            'false_alarm_ratio': (c12['false_alarms'] / c11['false_alarms']) if c11['false_alarms'] else None,
            'misses_pass': bool(m_ok), 'false_alarms_pass': bool(f_ok), 'pass': bool(m_ok and f_ok),
            'unambiguous_pass': bool(m_ok and f_ok and un_m and un_f)}


# ------------------------------------------------------------------ native: rollout (E28r child, deterministic)
def cmd_rollout(a):
    """E28r child 48500 (M63, sha256 checked) on Stage 3 Easy 10k, M54's evaluation path (TSKILL3 v1 switch,
    deterministic argmax, wall mask on, skills NONE); read-only spy: per decision move, skill, digest_after, alive,
    invulnerable, nearest collision-active laser distance (pre-step snapshot)."""
    import torch
    import m54_stage3_curriculum as m54
    import m67_v4_demo_ppo as m67
    seed = int(a.seed)
    if not allowed_seed(seed, a.check):
        sys.exit('seed not allowed')
    if not a.check and not preregistered():
        sys.exit('needs the M77 preregistration')
    model = m67.parent_model(PARENT)
    if sha256(model) != m67.parent_sha(PARENT):
        sys.exit('parent sha256 mismatch')
    torch.set_num_threads(1)
    m54._install()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    rows = []

    class Spy(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            self._o = out[0]
            st = self.prev[0]
            if int(st.difficulty) != 1 or int(st.stage_id) != 3:
                raise RuntimeError('stage / difficulty mismatch')
            return out

        def step(self, action):
            o = self._o
            st, arr = self.prev
            p = st.player
            out = super().step(action)
            rows.append({'k': len(rows), 'move': int(action[0]), 'skill': int(action[1]),
                         'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                         'laser_px': nearest_laser_px(arr, p.position.x, p.position.y),
                         'digest_after': int(out[4]['digest']), 'difficulty': int(st.difficulty)})
            self._o = out[0]
            return out

    torch_ppo.TaiseiEnv = Spy
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])
    reports = torch_ppo.evaluate(cfg, str(model), episodes=1, seed=seed, sampled=False, force_skill_none=True,
                                 movement_mask=True)
    from m58_oracle_relabel import write_gz
    write_gz(f'{a.out_prefix}.steps.jsonl.gz', rows)
    write_gz(f'{a.out_prefix}.report.jsonl.gz', reports)
    r = reports[0]
    print(json.dumps({'seed': seed, 'frames': r['frames'], 'alive_frames': r['alive_frames'], 'deaths': r['deaths'],
                      'proximate': sum(1 for x in rows if x['laser_px'] is not None and x['laser_px'] <= PROXIMITY_PX)}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ native: label (replay + predictions + forks)
def hold_continuation(env, obs, action, deaths0, hit_rule=HIT_RULE):
    """Fork child policy: hold `action` for 60 frames (skill NONE); stop at the first hit (alive_drop) or when the
    episode ends. Steps the native env class directly."""
    import oracle_lookahead as ol
    from native_rl.env import TaiseiEnv as BaseEnv
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    env.cfg.max_frames = env.elapsed + HOLD_H + 1
    digests, death, frames = [], None, 0
    for t in range(1, HOLD_H + 1):
        obs, _, term, trunc, info = BaseEnv.step(env, (int(action), 0))
        frames += 1
        digests.append(int(obs['gameplay_digest']))
        if ol.is_hit(obs, info, deaths0, hit_rule, STATUS_LOST):
            death = t
            break
        if term or info['status'] != STATUS_RUNNING:
            break
    return {'alive': death is None, 'death_frame': death, 'frames': frames,
            'digest_seq_sha256': hashlib.sha256(json.dumps(digests).encode()).hexdigest()}


def predictions(snapshot, prev_snapshot):
    """18 first-hit frames under v1.1 and v1.2 (0 = none), computed exactly as tskill3_block does (checked against
    its encoded TTI values)."""
    from native_rl import obs_tskill3 as T
    st, arrays = snapshot
    px, py = st.player.position.x, st.player.position.y
    b = T.bullet_arrays(arrays['projectiles'], velocity_mode='fd_nomove')
    paths = T.player_paths(px, py)
    f11 = T.first_hit_frames(paths, b, lasers=T.laser_segments(arrays, laser_radius='collision'))
    segs12 = T.moving_laser_segments(arrays, prev_snapshot[1], laser_radius='collision')
    f12 = T.first_hit_frames(paths, b, lasers=segs12)
    blk11 = T.tskill3_block(snapshot, schema=T.SCHEMA_V11)
    blk12 = T.tskill3_block(snapshot, schema=T.SCHEMA_V12, prev_snapshot=prev_snapshot)
    if T.encode_tti(f11) != blk11[6:24] or T.encode_tti(f12) != blk12[6:24]:
        raise AssertionError('predictions differ from tskill3_block')
    moving = sum(1 for sg in segs12 if len(sg) == 9)
    return [int(x) for x in f11], [int(x) for x in f12], {'segments': len(segs12), 'moving_segments': moving}


def cmd_label(a):
    """Shim process (single-threaded): replay the committed rollout (digest_after checked on every decision); at each
    selected decision k: v1.1 / v1.2 predictions (previous decision's snapshot kept) and 18 fork children (hold 60)."""
    import oracle_lookahead as ol
    from native_rl.env import EnvConfig, TaiseiEnv, REWARD_PRESETS
    from m58_oracle_relabel import read_gz, write_gz
    import torch
    torch.set_num_threads(1)
    seed = int(a.seed)
    if not allowed_seed(seed, a.check) or (not a.check and not preregistered()):
        sys.exit('seed not allowed / not preregistered')
    ol.continuation = hold_continuation
    steps = read_gz(f'{a.rollout_prefix}.steps.jsonl.gz')
    ks = sorted(int(k) for k in a.ks.split(','))
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])
    out, look = [], 0
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=seed)
        prev_snap = None
        want = set(ks)
        for k in range(ks[-1] + 1):
            if k in want:
                snap = env.prev
                if int(snap[0].logical_frame) != int(obs['logical_frame']):
                    raise RuntimeError('snapshot / obs mismatch')
                if prev_snap is None or int(prev_snap[0].logical_frame) != int(snap[0].logical_frame) - 1:
                    raise RuntimeError('previous snapshot is not the previous decision')
                f11, f12, segs = predictions(snap, prev_snap)
                res, cpu, wall = ol.fork_lookahead(env, obs, list(range(18)), 1, HIT_RULE)
                true = [res[x]['death_frame'] for x in range(18)]
                look += sum(res[x]['frames'] for x in range(18))
                out.append({'seed': seed, 'k': k, 'f11': f11, 'f12': f12, 'true': true, **segs,
                            'digests': [res[x]['digest_seq_sha256'] for x in range(18)],
                            'laser_px': steps[k]['laser_px']})
            prev_snap = env.prev
            r = steps[k]
            obs, _, _, _, info = env.step((r['move'], r['skill']))
            if int(info['digest']) != r['digest_after']:
                raise RuntimeError(f'replay digest mismatch at decision {k}')
    write_gz(a.out, out)
    print(json.dumps({'seed': seed, 'states': len(out), 'replayed': ks[-1] + 1, 'lookahead': look}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: a fresh plain process (no shim, no fork) replays the rollout to each check state and runs
    hold_continuation in-process for every action; digest-sequence sha256 and hit frame must equal the fork child's."""
    from native_rl.env import EnvConfig, TaiseiEnv, REWARD_PRESETS
    from m58_oracle_relabel import read_gz
    steps = read_gz(f'{a.rollout_prefix}.steps.jsonl.gz')
    lab = {r['k']: r for r in read_gz(a.labels)}
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])
    rows, frames = [], 0
    with TaiseiEnv(cfg) as env:
        for k in sorted(lab):
            for x in range(18):
                env.cfg.max_frames = S3_CAP
                obs, _ = env.reset(seed=int(a.seed))
                for r in steps[:k]:
                    obs, _, _, _, info = env.step((r['move'], r['skill']))
                    if int(info['digest']) != r['digest_after']:
                        raise RuntimeError('replay digest mismatch')
                o = hold_continuation(env, obs, x, int(obs['deaths']))
                frames += k + o['frames']
                rows.append({'k': k, 'action': x, 'match': o['digest_seq_sha256'] == lab[k]['digests'][x]
                             and o['death_frame'] == lab[k]['true'][x]})
    pathlib.Path(a.out).write_text(json.dumps({'rows': rows, 'frames': frames}, sort_keys=True) + '\n')
    print(json.dumps({'n': len(rows), 'matches': sum(r['match'] for r in rows), 'frames': frames}))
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
    return m58._run(cmd, str(log), env=env, timeout=2 * 3600)


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def used_ranges():
    import m76_safe_pickup_teacher as m76
    return m76.used_ranges() + [(110000, 110999)]


def seed_scan():
    """M72 / M74 / M76 scan rule on the block 112000-112999 (evidence seed-keyed integers except this task's dir,
    ledger seed keys, used / forbidden ranges incl. lane A 104000-109999 and M76's 110000-110999)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    vals, files = m72.evidence_seed_values(skip_prefix='m77_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    blk = STATE_BLOCK
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    uo = [u for u in used_ranges() if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': LANE_B[0] <= blk[0] and blk[1] <= LANE_B[1], 'free': not hits and not lh and not uo}


def cp1_compute(out):
    from m58_oracle_relabel import read_gz
    out = pathlib.Path(out)
    sel_p = out / 'cp1' / 'selection.json'
    if not sel_p.exists():
        return None, {'pass': False, 'reason': 'incomplete (no selection)'}
    sel = json.loads(sel_p.read_text())
    rows = []
    for s in STATE_SEEDS:
        ks = [k for ss, k in sel['states'] if ss == s]
        if not ks:
            continue
        q = out / 'cp1' / 'labels' / f's3_{s}.labels.jsonl.gz'
        if not q.exists():
            return None, {'pass': False, 'reason': f'incomplete (labels of {s} missing)'}
        got = read_gz(q)
        if [r['k'] for r in got] != ks:
            return None, {'pass': False, 'reason': f'labels of {s} do not match the selection'}
        rows += got
    if len(rows) != N_STATES:
        return None, {'pass': False, 'reason': 'incomplete'}
    f11 = [x for r in rows for x in r['f11']]
    f12 = [x for r in rows for x in r['f12']]
    tr = [x for r in rows for x in r['true']]
    g = cp1_pass(confusion(f11, tr), confusion(f12, tr))
    # report only
    err = {}
    for name, f in (('v11', f11), ('v12', f12)):
        e = [abs(pf - tf) for pf, tf in zip(f, tr) if tf is not None and pf > 0]
        err[name] = {'n': len(e), 'mean_abs_frame_error': (sum(e) / len(e)) if e else None}
    rep = {'true_hits': sum(1 for x in tr if x is not None), 'pairs': len(tr),
           'states_with_moving_segments': sum(1 for r in rows if r['moving_segments']),
           'first_hit_frame_error_on_true_hits': err,
           'disagreeing_pairs_v11_v12': sum(1 for a_, b_ in zip(f11, f12) if (a_ > 0) != (b_ > 0))}
    return rows, dict(g, report=rep)


def fixture_check(path=OUT_DIR / 'checks' / 'fixture_v1_v11.json'):
    """v1 / v1.1 tskill3_block outputs of the changed module equal the committed pre-change outputs bit for bit (also
    when a previous snapshot is passed, which v1 / v1.1 ignore)."""
    from native_rl import obs_tskill3 as T
    f = json.loads(pathlib.Path(path).read_text())
    n1 = n2 = n3 = 0
    for i, (sp, b1, b11) in enumerate(zip(f['specs'], f['v1'], f['v11'])):
        snap = snapshot_from_spec(sp)
        prev = snapshot_from_spec(f['specs'][i - 1])
        n1 += block_repr(T.tskill3_block(snap)) == b1
        n2 += block_repr(T.tskill3_block(snap, schema=T.SCHEMA_V11)) == b11
        n3 += block_repr(T.tskill3_block(snap, schema=T.SCHEMA_V11, prev_snapshot=prev)) == b11
    return {'n': f['n'], 'generated_with_obs_tskill3_sha256': f['obs_tskill3_sha256'], 'v1_identical': n1,
            'v11_identical': n2, 'v11_identical_with_prev_snapshot': n3, 'pass': n1 == n2 == n3 == f['n']}


def translating_case():
    """Horizontal laser y 200 moving down 3 px/frame (previous decision y 197), collision radius max(9 - 4, 2) = 5;
    player (200, 300) staying: 100 - 3 t <= 5 -> first frame 32; static v1.1: none."""
    def spec(y):
        return {'player': [200.0, 300.0], 'projectiles': [], 'lasers': [[1, 7, [[100.0, y, 9.0], [300.0, y, 9.0]]]],
                'items': []}
    return snapshot_from_spec(spec(200.0)), snapshot_from_spec(spec(197.0)), 32


def rotating_case(phi_off=0.3, rho=80.0, omega=0.03):
    """Laser polyline on a ray from the pivot (240, 300) (points at r = 0, 50, 100, 150, half-width 9 -> radius 5)
    rotating by omega per frame (previous decision at theta0 - omega, theta0 = -pi/2); player at polar (rho,
    theta0 + phi_off). Under finite-difference extrapolation every point moves by r x u per frame (u = the unit-ray
    difference), so the polyline stays the ray O + s (d0 + u t): the first frame is the first integer t >= the smaller
    root of cross(P - O, d0 + u t)^2 = r^2 |d0 + u t|^2 (closed form, independent of the module). Also returns the
    true-rotation frame ceil((phi_off - asin(r / rho)) / omega) for reference."""
    O, th0, R = (240.0, 300.0), -math.pi / 2, 5.0

    def poly(th):
        return [[O[0] + r * math.cos(th), O[1] + r * math.sin(th), 9.0] for r in (0.0, 50.0, 100.0, 150.0)]
    P = (O[0] + rho * math.cos(th0 + phi_off), O[1] + rho * math.sin(th0 + phi_off))

    def spec(th):
        return {'player': list(P), 'projectiles': [], 'lasers': [[1, 3, poly(th)]], 'items': []}
    d0 = (math.cos(th0), math.sin(th0))
    u = (math.cos(th0) - math.cos(th0 - omega), math.sin(th0) - math.sin(th0 - omega))
    q = (P[0] - O[0], P[1] - O[1])
    c0, c1 = q[0] * d0[1] - q[1] * d0[0], q[0] * u[1] - q[1] * u[0]
    # (c0 + c1 t)^2 - R^2 (|d0|^2 + 2 t d0.u + t^2 |u|^2) <= 0
    A = c1 * c1 - R * R * (u[0] ** 2 + u[1] ** 2)
    B = 2 * c0 * c1 - 2 * R * R * (d0[0] * u[0] + d0[1] * u[1])
    C = c0 * c0 - R * R * (d0[0] ** 2 + d0[1] ** 2)
    disc = B * B - 4 * A * C
    roots = sorted(((-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)))
    t_fd = next(t for t in range(1, 61) if roots[0] <= t <= roots[1] or (A < 0 and (t <= roots[0] or t >= roots[1])))
    true = math.ceil((phi_off - math.asin(R / rho)) / omega)
    return snapshot_from_spec(spec(th0)), snapshot_from_spec(spec(th0 - omega)), t_fd, true


def synthetic_check():
    from native_rl import obs_tskill3 as T
    res = {}
    for name, (cur, prev, *exp) in (('translating', translating_case()), ('rotating', rotating_case())):
        st, arr = cur
        px, py = st.player.position.x, st.player.position.y
        b = T.bullet_arrays([], 'fd_nomove')
        f12 = int(T.first_hit_frames(T.player_paths(px, py), b,
                                     lasers=T.moving_laser_segments(arr, prev[1], 'collision'))[0])
        f11 = int(T.first_hit_frames(T.player_paths(px, py), b, lasers=T.laser_segments(arr, 'collision'))[0])
        blk = T.tskill3_block(cur, schema=T.SCHEMA_V12, prev_snapshot=prev)
        res[name] = {'v12_first': f12, 'v11_first': f11, 'expected_v12': exp[0],
                     'true_rotation_frame': exp[1] if len(exp) > 1 else None,
                     'block_tti_a0': float(blk[6]), 'block_matches': bool(blk[6] == T.encode_tti([f12])[0])}
    res['pass'] = all(r['v12_first'] == r['expected_v12'] and r['v11_first'] == 0 and r['block_matches']
                      for r in res.values())
    return res


def cmd_checks(a):
    import m67_v4_demo_ppo as m67
    from m58_oracle_relabel import read_gz
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'fixture_check': fixture_check(), 'synthetic': synthetic_check(), 'seed_scan': seed_scan(),
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'),
           'oracle_lookahead_sha256': sha256(HERE / 'oracle_lookahead.py'),
           'parent': {'model': str(m67.parent_model(PARENT).relative_to(HERE)),
                      'sha256_ok': sha256(m67.parent_model(PARENT)) == m67.parent_sha(PARENT)},
           'library_sha256': sha256(a.library), 'shim_sha256': sha256(a.nothreads_shim)}
    static_ok = (res['fixture_check']['pass'] and res['synthetic']['pass'] and res['seed_scan']['free']
                 and res['seed_scan']['in_lane_b'] and res['parent']['sha256_ok'])
    res['static_ok'] = bool(static_ok)
    _w(out / 'checks.json', res)
    if not static_ok:
        print(json.dumps(res, indent=1, default=str)[:4000])
        return 1
    # pre-prereg pipeline check on CHECK_SEED: rollout, 2 eligible states labelled, fresh-process fidelity
    pre = out / 'pipeline' / f's3_{CHECK_SEED}'
    pre.parent.mkdir(parents=True, exist_ok=True)
    dec = 0
    if not pathlib.Path(f'{pre}.report.jsonl.gz').exists():
        rc, _ = _run(ME + ['rollout', *_lib(a), '--seed', str(CHECK_SEED), '--out-prefix', str(pre), '--check'],
                     f'{pre}.rollout.log', _env(a, False))
    rep = read_gz(f'{pre}.report.jsonl.gz')[0]
    steps = read_gz(f'{pre}.steps.jsonl.gz')
    dec += int(rep['frames'])
    elig = [r['k'] for r in steps if r['alive'] and not r['invulnerable'] and r['k'] > 0 and r['laser_px'] is not None
            and r['laser_px'] <= PROXIMITY_PX]
    ks = [elig[0], elig[len(elig) // 2]] if elig else []
    lab = f'{pre}.labels.jsonl.gz'
    if ks:
        rc, _ = _run(ME + ['label', *_lib(a), '--seed', str(CHECK_SEED), '--rollout-prefix', str(pre), '--ks',
                           ','.join(map(str, ks)), '--out', lab, '--check'], f'{pre}.label.log', _env(a, True))
        lr = read_gz(lab)
        dec += max(ks) + 1 + sum(sum(1 if t is None else 0 for t in r['true']) for r in lr) * 0
        fo = out / 'fidelity.json'
        rc2, _ = _run(ME + ['fresh', *_lib(a), '--seed', str(CHECK_SEED), '--rollout-prefix', str(pre), '--labels', lab,
                            '--out', str(fo)], out / 'fidelity.log', _env(a, False))
        fd = json.loads(fo.read_text())
        dec += fd['frames']
        llog = [l for l in pathlib.Path(f'{pre}.label.log').read_text().splitlines() if l.startswith('{')]
        dec += json.loads(llog[-1])['lookahead']
        res['pipeline'] = {'seed': CHECK_SEED, 'frames': rep['frames'], 'deaths': rep['deaths'],
                           'alive_frames': rep['alive_frames'], 'eligible_states': len(elig), 'labelled': ks,
                           'per_state': [{'k': r['k'], 'f11': r['f11'], 'f12': r['f12'], 'true': r['true'],
                                          'moving_segments': r['moving_segments']} for r in lr],
                           'fidelity': {'n': len(fd['rows']), 'matches': sum(r['match'] for r in fd['rows'])}}
    else:
        res['pipeline'] = {'seed': CHECK_SEED, 'frames': rep['frames'], 'eligible_states': 0}
    res['decisions'] = dec
    res['all_pass'] = bool(static_ok and res['pipeline'].get('fidelity', {}).get('matches') == 36)
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('seed_scan',)}, indent=1, default=str)[:6000])
    return 0


def cmd_cp1(a):
    from m58_oracle_relabel import read_gz
    import m72_s1_pickup_ppo as m72
    if not preregistered():
        sys.exit('CP1 needs the M77 preregistration')
    out = pathlib.Path(a.out_dir) / 'cp1'
    (out / 'rollouts').mkdir(parents=True, exist_ok=True)
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    budget = {'rollouts': 0, 'replay': 0, 'lookahead': 0, 'failed': []}

    def roll(s):
        pre = out / 'rollouts' / f's3_{s}'
        if not pathlib.Path(f'{pre}.report.jsonl.gz').exists():
            rc, _ = _run(ME + ['rollout', *_lib(a), '--seed', str(s), '--out-prefix', str(pre)],
                         f'{pre}.log', _env(a, False))
            if rc != 0:
                budget['failed'].append(['rollout', s, rc])
    m72.Pool(a.nproc).run([lambda s=s: roll(s) for s in STATE_SEEDS])
    rows = {}
    for s in STATE_SEEDS:
        pre = out / 'rollouts' / f's3_{s}'
        if not pathlib.Path(f'{pre}.report.jsonl.gz').exists():
            sys.exit(f'rollout {s} failed (infrastructure): stop')
        rows[s] = read_gz(f'{pre}.steps.jsonl.gz')
        budget['rollouts'] += int(read_gz(f'{pre}.report.jsonl.gz')[0]['frames'])
    sel, n_elig = select_states(rows)
    _w(out / 'selection.json', {'states': sel, 'eligible': n_elig, 'rule': select_states.__doc__,
                                'rng': 'numpy default_rng(7700)', 'n': N_STATES})
    worst = budget['rollouts'] + sum(max([k for ss, k in sel if ss == s] or [-1]) + 1 for s in STATE_SEEDS) \
        + N_STATES * 18 * HOLD_H
    if worst > CP1_HARD_STOP:
        _w(out / 'budget.json', dict(budget, worst=worst, stopped='hard_stop'))
        sys.exit(f'worst case {worst} > hard stop {CP1_HARD_STOP}')

    def label(s):
        ks = [k for ss, k in sel if ss == s]
        if not ks:
            return
        q = out / 'labels' / f's3_{s}.labels.jsonl.gz'
        if q.exists():
            return
        rc, _ = _run(ME + ['label', *_lib(a), '--seed', str(s), '--rollout-prefix', str(out / 'rollouts' / f's3_{s}'),
                           '--ks', ','.join(map(str, ks)), '--out', str(q)], out / 'labels' / f's3_{s}.log',
                     _env(a, True))
        if rc != 0:
            budget['failed'].append(['label', s, rc])
    m72.Pool(a.nproc).run([lambda s=s: label(s) for s in STATE_SEEDS])
    for s in STATE_SEEDS:
        lg = out / 'labels' / f's3_{s}.log'
        if lg.exists():
            j = [l for l in lg.read_text().splitlines() if l.startswith('{')]
            if j:
                r = json.loads(j[-1])
                budget['replay'] += r['replayed']
                budget['lookahead'] += r['lookahead']
    budget['total'] = budget['rollouts'] + budget['replay'] + budget['lookahead']
    budget['wall_s'] = round(time.time() - t0, 1)
    _w(out / 'budget.json', budget)
    return cp1_finalize(pathlib.Path(a.out_dir))


def cp1_finalize(out):
    from m58_oracle_relabel import read_gz
    rows, g = cp1_compute(out)
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    eps = {}
    for s in STATE_SEEDS:
        q = out / 'cp1' / 'rollouts' / f's3_{s}.report.jsonl.gz'
        if q.exists():
            r = read_gz(q)[0]
            eps[str(s)] = {'frames': r['frames'], 'alive_frames': r['alive_frames'], 'deaths': r['deaths'],
                           'bombs': r.get('bombs_used')}
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'cp1': g, 'episodes': eps, 'decisions_cp1': bud.get('total'),
           'budget': bud}
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({'cp1': g, 'decisions_cp1': bud.get('total')}, indent=1, default=float))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if (out / n).exists() and sha256(out / n) != d]
    res = {'manifest_mismatches': bad, 'fixture_check': fixture_check(out / 'checks' / 'fixture_v1_v11.json'),
           'synthetic': synthetic_check()['pass']}
    if (out / 'cp1' / 'cp1.json').exists():
        _, g = cp1_compute(out)
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        res['cp1_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp1']
        res['cp1_pass'] = g['pass']
    print(json.dumps(res, default=float))
    return 0 if not bad and res.get('cp1_reproduced', True) and res['fixture_check']['pass'] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('fixture')
    s.add_argument('--out', default=str(OUT_DIR / 'checks' / 'fixture_v1_v11.json'))
    for name in ('checks', 'cp1'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('rollout')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out-prefix', required=True)
    s.add_argument('--check', action='store_true')
    s = sub.add_parser('label')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--rollout-prefix', required=True)
    s.add_argument('--ks', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--check', action='store_true')
    s = sub.add_parser('fresh')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--rollout-prefix', required=True)
    s.add_argument('--labels', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('recompute')
    s.add_argument('evidence_dir', nargs='?', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    return {'fixture': cmd_fixture, 'checks': cmd_checks, 'cp1': cmd_cp1, 'rollout': cmd_rollout,
            'label': cmd_label, 'fresh': cmd_fresh, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
