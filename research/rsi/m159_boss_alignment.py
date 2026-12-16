#!/usr/bin/env python3
"""M159 step 0 (d) (lane B): does standing under the boss matter? Report only, for a later task (H160); no hypothesis test, nothing is selected on it.

Brief claude/taisei-rsi-worker-brief-20261217.md, lane B 3, step 0 (d). Open-loop replays (final digest = the committed one, else dropped and listed) of six
committed HOLD1 episodes of M152 CP2: Stage 3 Lunatic, Stage 5 Normal and Stage 6 Easy, for each the two lowest seeds of lineage 48600 (fixed here before any
replay). One native process per episode; no policy runs.
Per decision, from the snapshots before and after the step:
  boss frame   boss active, in an attack that is neither none nor a move, not invulnerable, HP > 0, its damage phase running (phase_start_frame reached, no
               phase_end_frame), and the player alive before and after. The damage is the engine's own count for the step (boss.recent_damage).
  inside       |player x - boss x| <= 30 px before the step; the finer bands 0-15 / 15-30 / 30-60 / 60-120 / > 120 are listed too.
  Shots take some frames to arrive, so the damage of a step belongs to the position of a few frames earlier. The table is therefore also given with the position
  LAG = 12 frames before the step (both lags fixed here).
  Frames with an active Bomb are counted apart: its damage does not depend on the position.
Output: share of boss frames inside, damage per frame inside and outside, by episode, row and lag.
Modes: episode (child), run, recompute.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
OUT_DIR = HERE / 'evidence' / 'm159_stage6_life_20261217'
SRC = HERE / 'evidence' / 'm152_hold_bombs_20261216' / 'cp2'
EPISODES = [(g, 48600, x) for g, s0 in (('s3l', 178400), ('s5n', 178460), ('s6e', 178480)) for x in (s0, s0 + 1)]
BANDS, INSIDE, LAGS = (15, 30, 60, 120), 30.0, (0, 12)
PHASE_NONE, PHASE_MOVE = 0, 2                                                  # exported phase_type = AttackType + 1 (src/boss.h), as in tti_fork_swept


def prefix_of(g, p, x):
    return SRC / g / f'm152_hold1_short143_of_{p}' / 'bomb' / str(x)


def band_of(dx):
    return next((i for i, b in enumerate(BANDS) if dx <= b), len(BANDS))


def boss_open(st):
    """Can the player's shots hurt the boss in this snapshot? (exported state only)"""
    b = st.boss
    return bool(b.active) and int(b.phase_type) not in (PHASE_NONE, PHASE_MOVE) and not b.invulnerable and b.hp > 0 \
        and int(b.phase_end_frame) == 0 and int(st.logical_frame) >= int(b.phase_start_frame)


def tabulate(rows, lag):
    """Pure (tested). rows = [[dx, damage, countable, bomb active]] per decision -> {'inside' / 'outside' / bands: [frames, damage]} without Bomb frames."""
    out = {'inside': [0, 0.0], 'outside': [0, 0.0], 'bands': [[0, 0.0] for _ in range(len(BANDS) + 1)], 'bomb_frames': 0, 'bomb_damage': 0.0}
    for i, (dx, dmg, ok, bomb) in enumerate(rows):
        if not ok:
            continue
        if bomb:
            out['bomb_frames'] += 1
            out['bomb_damage'] += dmg
            continue
        d = rows[i - lag][0] if i >= lag else None
        if d is None:
            continue
        for q in (out['inside' if d <= INSIDE else 'outside'], out['bands'][band_of(d)]):
            q[0] += 1
            q[1] += dmg
    return out


def merge(ts):
    out = {'inside': [0, 0.0], 'outside': [0, 0.0], 'bands': [[0, 0.0] for _ in range(len(BANDS) + 1)], 'bomb_frames': 0, 'bomb_damage': 0.0}
    for t in ts:
        for k in ('inside', 'outside'):
            out[k] = [out[k][0] + t[k][0], out[k][1] + t[k][1]]
        out['bands'] = [[a[0] + b[0], a[1] + b[1]] for a, b in zip(out['bands'], t['bands'])]
        out['bomb_frames'] += t['bomb_frames']
        out['bomb_damage'] += t['bomb_damage']
    return out


def summary(t):
    def per(q):
        return round(q[1] / q[0], 2) if q[0] else None
    n = t['inside'][0] + t['outside'][0]
    return {'boss_frames': n, 'share_inside_30px': round(t['inside'][0] / n, 4) if n else None, 'damage_per_frame_inside': per(t['inside']),
            'damage_per_frame_outside': per(t['outside']), 'ratio_inside_to_outside': round(per(t['inside']) / per(t['outside']), 3)
            if per(t['inside']) and per(t['outside']) else None,
            'bands': {k: {'share': round(q[0] / n, 4) if n else None, 'damage_per_frame': per(q)}
                      for k, q in zip(('0-15', '15-30', '30-60', '60-120', '>120'), t['bands'])},
            'bomb_frames': t['bomb_frames'], 'damage_per_bomb_frame': per([t['bomb_frames'], t['bomb_damage']])}


def cmd_episode(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = prefix_of(a.group, a.lineage, a.seed)
    ep, bomb = (json.loads(pathlib.Path(f'{pre}{s}').read_text()) for s in ('.json', '.bomb.json'))
    with gzip.open(f'{pre}.trace.jsonl.gz', 'rt') as f:
        moves = [int(json.loads(x)[0]) for x in f if x.strip()]
    bs, rows = {int(s) for s in bomb['bomb_steps']}, []
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False,
                    max_frames=int(ep['cap']), **REWARD_PRESETS['v2.1'])
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=int(ep['seed']))
        for i, m in enumerate(moves):
            s0 = env.prev[0]
            dx, ok = abs(s0.player.position.x - s0.boss.position.x), boss_open(s0) and bool(s0.player.alive)
            obs, _, term, trunc, info = env.step((m, 1 if i in bs else 0))
            s1 = env.prev[0]
            rows.append([round(float(dx), 2) if s0.boss.active else 1e9, round(float(s1.boss.recent_damage), 3), int(ok and bool(s1.player.alive)),
                         int(bool(s0.player.bomb_active) or bool(s1.player.bomb_active))])
            if term or trunc:
                break
    with gzip.open(f'{a.out}.rows.jsonl.gz', 'wt') as f:
        f.write('\n'.join(json.dumps(r) for r in rows) + '\n')
    res = {'group': a.group, 'lineage': a.lineage, 'seed': a.seed, 'decisions': len(rows),
           'digest_equal': str(int(info['digest'])) == str(ep['report'].get('digest')) and len(rows) == len(moves)}
    pathlib.Path(f'{a.out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    sys.stdout.flush()
    os._exit(0)


def compute():
    d, eps, by = OUT_DIR / 'alignment', [], {}
    for g, p, x in EPISODES:
        r = json.loads((d / f'{g}_{p}_{x}.json').read_text())
        with gzip.open(d / f'{g}_{p}_{x}.rows.jsonl.gz', 'rt') as f:
            rows = [json.loads(q) for q in f if q.strip()]
        t = {lag: tabulate(rows, lag) for lag in LAGS}
        eps.append({**r, 'lag': {str(k): summary(v) for k, v in t.items()}})
        if r['digest_equal']:
            for lag in LAGS:
                by.setdefault(lag, {}).setdefault(g, []).append(t[lag])
    return {'episodes': eps, 'dropped': [[r['group'], r['lineage'], r['seed']] for r in eps if not r['digest_equal']], 'decisions': sum(r['decisions'] for r in eps),
            'rows': {str(lag): {g: summary(merge(ts)) for g, ts in q.items()} for lag, q in by.items()},
            'all': {str(lag): summary(merge([t for ts in q.values() for t in ts])) for lag, q in by.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('episode', 'run'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if name == 'episode':
            s.add_argument('--group', required=True)
            s.add_argument('--lineage', type=int, required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--out', required=True)
    sub.add_parser('recompute')
    a = ap.parse_args()
    if a.mode == 'episode':
        return cmd_episode(a)
    f, d = OUT_DIR / 'alignment.json', OUT_DIR / 'alignment'
    if a.mode == 'run':
        d.mkdir(parents=True, exist_ok=True)

        def one(e):
            g, p, x = e
            return subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), 'episode', '--library', a.library, '--resource-path', a.resource_path,
                                   '--group', g, '--lineage', str(p), '--seed', str(x), '--out', str(d / f'{g}_{p}_{x}')], capture_output=True).returncode
        with cf.ThreadPoolExecutor(2) as ex:
            rc = list(ex.map(one, EPISODES))
        if any(rc):
            sys.exit(f'replay children rc {rc}')
        r = json.loads(json.dumps(compute()))
        r['driver_sha256'] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
        f.write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    else:
        r, prev = json.loads(json.dumps(compute())), json.loads(f.read_text())
        prev.pop('driver_sha256')
        if r != prev:
            sys.exit('recompute differs')
    print(json.dumps({k: r[k] for k in ('rows', 'all', 'dropped', 'decisions')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
