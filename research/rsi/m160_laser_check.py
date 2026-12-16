#!/usr/bin/env python3
"""M160 step 0 (lane A; brief claude/taisei-rsi-worker-brief-20261217-b.md 1): what do the forks see before a LASER hit, and which member plays?

MEASUREMENT ONLY: no agent plays here and nothing in this file is used by an arm. 24 committed M155 CP1 `body` episodes (S5N 185100-185103, S6E 185200-185203,
three lineages) are re-simulated open loop, each in a fresh process; a replay must end in the committed digest, name the logged killers and reproduce the logged
`body` frames of the policy's own move (recomputed at every 20th alive decision and at the decisions before each hit).
  diag     one episode (child): killers of every hit (m155_contact_check's engine rules), the `body` arm's prediction before each hit, and the raw laser arrays of
           every snapshot -> <out>.json (committed) + <work>/<row>_<lineage>_<seed>.pkl.gz (local only, NOT committed: 24 files, sha256 in the json).
  members  offline on those files (no game): for every laser hit in step k, from the snapshots seen up to decision j = k - d + 1 (d = 1, 5, 15):
             held  the executed action of decision j held: first predicted hit <= d + 2;   path  the positions the player really took: predicted hit <= d
           for `body` and body + each member; alarms (a hit predicted within 30 frames for the policy's own move) per 1,000 alive decisions, report only.
  GATE (brief): held at 1 decision >= 60 % AND path at 5 decisions >= 50 % of the laser hits. Choice = the higher path-at-5 count; within 2 hits -> the member
  with the game's collision radius. --set index: LM-V / LM-C as briefed (attempt 1, missed). --set corrected: the one corrected motion model, same replays.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import pickle
import sys
import time
from fractions import Fraction
from types import SimpleNamespace as NS

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m155_contact_check as cc  # noqa: E402
import tti_fork2 as f2  # noqa: E402
import tti_fork_moving_laser as fm  # noqa: E402
import tti_fork_swept as fs  # noqa: E402
from native_rl import obs_tskill3 as t3  # noqa: E402

D_SET, TOL, ALARM_H = cc.D_SET, cc.TOL, cc.ALARM_H
GATE_HELD1, GATE_PATH5, TIE = Fraction(60, 100), Fraction(50, 100), 2
SEEDS = {'s5n': tuple(range(185100, 185104)), 's6e': tuple(range(185200, 185204))}
RING, CHECK_EVERY = max(D_SET) + f2.DEPTH, 20


def body_frame(snaps, action):
    """The `body` arm's first-hit frame of one held action at the last of these snapshots."""
    h, b = histories(snaps[-f2.DEPTH:])
    return int(fs.first_hit(snaps[-1], h, b, actions=[int(action)])[0][0])


def histories(snaps):
    """The observed-history objects after these snapshots (in order)."""
    h, b = f2.ProjectileHistory(), fs.BodyHistory()
    for s in snaps:
        h.push(s)
        b.push(s)
    return h, b


def cmd_diag(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = pathlib.Path(a.episode_prefix).resolve()
    ep, trace = json.loads(pathlib.Path(f'{pre}.json').read_text()), cc.read_gz(f'{pre}.trace.jsonl.gz')
    shield, bomb = cc.read_gz(f'{pre}.shield.jsonl.gz'), json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    logged = json.loads(pathlib.Path(f'{pre}.contact.json').read_text())['killers']
    bs, t0 = set(int(s) for s in bomb['bomb_steps']), time.time()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False,
                    max_frames=int(ep['cap']), **REWARD_PRESETS['v2.1'])
    ring, rows, hits, n = [], [], [], {'steps': 0, 'alive': 0, 'frames_checked': 0, 'frames_mismatch': 0}

    def check(snaps, i):
        v = body_frame(snaps, shield[i][0])
        n['frames_checked'] += 1
        n['frames_mismatch'] += int((None if v in (0, fs.HORIZON) else v) != shield[i][3])
    with TaiseiEnv(cfg) as env:
        _, info = env.reset(seed=int(ep['seed']))
        for i, row in enumerate(trace):
            before = env.prev
            st, arr = before
            alive = bool(st.player.alive)
            ring.append((before, alive))
            del ring[:-RING]
            n['alive'] += int(alive)
            if alive and i % CHECK_EVERY == 0:
                check([s for s, _ in ring], i)
            rows.append((int(st.logical_frame), int(alive), st.player.position.x, st.player.position.y, int(shield[i][3] or 0), int(shield[i][0]), int(row[0]),
                         bytes(arr['lasers']), bytes(arr['laser_points'])))
            _, _, term, trunc, info = env.step((int(row[0]), 1 if i in bs else 0))
            after = env.prev
            n['steps'] += 1
            if alive and not after[0].player.alive:
                k = cc.killer(cc.projectile_contacts(before, after)[0], cc.body_contacts(before, after), cc.laser_contacts(before, after))
                h = {'step': i, 'killer': k, 'end': [after[0].player.position.x, after[0].player.position.y], 'boss': int(st.boss.active),
                     'phase': int(st.boss.phase_index), 'laser_ids': [x['id'] for x in cc.laser_contacts(before, after)], 'body': {}}
                real = [(s[0].player.position.x, s[0].player.position.y) for s, _ in ring[1:]] + [tuple(h['end'])]
                for d in D_SET:
                    if len(ring) < d or not all(al for _, al in ring[-d:]):
                        continue
                    snaps, j = [s for s, _ in ring[max(0, len(ring) - d + 1 - f2.DEPTH):len(ring) - d + 1]], i - d + 1
                    hj, bj = histories(snaps)
                    check(snaps, j)
                    path = np.asarray(real[len(real) - d:], dtype=np.float64).reshape(1, d, 2)
                    h['body'][str(d)] = [0 < body_frame(snaps, trace[j][0]) <= d + TOL, bool(cc.fork_masks(snaps[-1], hj, bj, path)['body'].any())]
                h['after'] = [bytes(after[1]['lasers']), bytes(after[1]['laser_points'])]
                hits.append(h)
            if term or trunc:
                break
    name = f"{a.row}_{ep['cand'].rsplit('_', 1)[1]}_{ep['seed']}"
    f = pathlib.Path(a.work_dir) / f'{name}.pkl.gz'
    f.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, 'wb', compresslevel=1) as z:
        pickle.dump({'rows': rows, 'hits': hits}, z)
    res = {'episode': str(pre.relative_to(HERE)), 'seed': ep['seed'], 'cand': ep['cand'], 'decisions': n['steps'], 'counts': n,
           'hits': [[h['step'], h['killer']] for h in hits], 'digest_equal': str(int(info['digest'])) == str(ep['report'].get('digest')),
           'killers_equal_logged': [[h['step'], h['killer']] for h in hits] == [[int(q[0]), q[1]] for q in logged],
           'laser_file': f.name, 'laser_file_sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'wall_s': round(time.time() - t0, 1)}
    res['pass'] = bool(res['digest_equal'] and res['killers_equal_logged'] and n['steps'] == len(trace) and n['frames_mismatch'] == 0)
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'digest_equal', 'killers_equal_logged', 'counts', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ offline (tested)
def unpack(frame, x, y, lasers, points):
    """The part of a snapshot that the moving-laser hazard reads, from the raw arrays."""
    import ctypes as C
    from native_rl import taisei_ffi as ff
    return (NS(logical_frame=frame, player=NS(position=NS(x=x, y=y))),
            {'lasers': (ff.Laser * (len(lasers) // C.sizeof(ff.Laser))).from_buffer_copy(lasers) if lasers else [],
             'laser_points': (ff.LaserPoint * (len(points) // C.sizeof(ff.LaserPoint))).from_buffer_copy(points) if points else []})


def snap_at(rows, j):
    r = rows[j]
    return unpack(r[0], r[2], r[3], r[7], r[8])


def laser_history(rows, j):
    h = fm.LaserHistory()
    for q in range(max(0, j - fm.fl.DEPTH + 1), j + 1):
        h.push(snap_at(rows, q))
    return h


def combine1(a, b):
    return min(a, b) if a and b else a or b


def evaluate(job):
    """One pickle -> recall at its laser hits and alarm counts, for body and the members."""
    f, members, alarms = job
    with gzip.open(f, 'rb') as z:
        d = pickle.load(z)
    rows, out = d['rows'], {'file': pathlib.Path(f).name, 'hits': [], 'alive': 0, 'alarm': {w: 0 for w in ('body', *members)}, 'new': {w: 0 for w in members}}
    for h in d['hits']:
        if h['killer'] != 'laser':
            continue
        r = {'step': h['step'], 'boss': h['boss'], 'phase': h['phase'], 'laser_ids': h['laser_ids'], 'd': {}}
        real = [(x[2], x[3]) for x in rows[:h['step'] + 1]] + [tuple(h['end'])]
        for k, (held_b, path_b) in h['body'].items():
            dd = int(k)
            j = h['step'] - dd + 1
            snap, lh = snap_at(rows, j), laser_history(rows, j)
            held, path = t3.player_paths(*real[j])[[rows[j][6]]], np.asarray(real[j + 1:j + 1 + dd], dtype=np.float64).reshape(1, dd, 2)
            r['d'][k] = {'body': [bool(held_b), bool(path_b)]}
            for w in members:
                mh, mp = fm.moving_hits(held, snap, lh, w)[0], fm.moving_hits(path, snap, lh, w)[0]
                r['d'][k][w] = [bool(held_b or 0 < int(fs.first_of(mh)[0]) <= dd + TOL), bool(path_b or mp.any())]
        out['hits'].append(r)
    if alarms:
        lh = fm.LaserHistory()
        for q, r in enumerate(rows):
            s = snap_at(rows, q)
            lh.push(s)
            if not r[1]:
                continue
            out['alive'] += 1
            ab = 0 < r[4] <= ALARM_H
            out['alarm']['body'] += int(ab)
            for w in members:
                if ab:
                    al = True
                elif not any(x.collision_active for x in s[1]['lasers']):
                    al = False
                else:
                    al = bool(fm.moving_hits(t3.player_paths(r[2], r[3], ALARM_H)[[r[5]]], s, lh, w)[0].any())
                out['alarm'][w] += int(al)
                out['new'][w] += int(al and not ab)
    return out


def choose(tab, members):
    """tab = {member: {'held1', 'path5'}}: the higher path-at-5 count; within 2 hits of each other -> LM-C."""
    v, c = members
    return c if abs(tab[v]['path5'] - tab[c]['path5']) <= TIE else max(members, key=lambda w: tab[w]['path5'])


def summarize(per, members):
    """per = {row: [evaluate results]}"""
    out = {'rows': {}, 'recall': {}}
    for g, rs in per.items():
        n = sum(r['alive'] for r in rs)
        out['rows'][g] = {'laser_hits': sum(len(r['hits']) for r in rs), 'alive': n,
                          'alarms_per_1000_alive': {w: round(1000 * sum(r['alarm'][w] for r in rs) / n, 2) for w in ('body', *members)} if n else None,
                          'new_alarms_per_1000_alive': {w: round(1000 * sum(r['new'][w] for r in rs) / n, 2) for w in members} if n else None}
    for g, hs in [*((g, [h for r in rs for h in r['hits']]) for g, rs in per.items()), ('all', [h for rs in per.values() for r in rs for h in r['hits']])]:
        out['recall'][g] = {str(d): {'hits': sum(str(d) in h['d'] for h in hs), **{w: {x: sum(h['d'][str(d)][w][i] for h in hs if str(d) in h['d'])
                                                                                       for i, x in enumerate(('held', 'path'))} for w in ('body', *members)}} for d in D_SET}
    hs = [h for rs in per.values() for r in rs for h in r['hits']]
    tot, al = len(hs), out['recall']['all']
    tab = {w: {'held1': al['1'][w]['held'], 'path5': al['5'][w]['path']} for w in members}
    ok = {w: tot > 0 and tab[w]['held1'] >= GATE_HELD1 * tot and tab[w]['path5'] >= GATE_PATH5 * tot for w in members}
    ch = choose(tab, members)
    out['gate'] = {'laser_hits': tot, 'members': {w: {**tab[w], 'pass': ok[w]} for w in members}, 'chosen': ch if ok[ch] else next((w for w in members if ok[w]), None)}
    out['gate']['pass'] = out['gate']['chosen'] is not None
    return out


def evaluate_all(work_dir, members, alarms=True, nproc=2):
    import multiprocessing as mp
    jobs = {g: [(str(pathlib.Path(work_dir) / f'{g}_{p}_{s}.pkl.gz'), tuple(members), alarms) for p in (48500, 48600, 48700) for s in SEEDS[g]] for g in SEEDS}
    with mp.Pool(nproc) as pool:
        flat = pool.map(evaluate, [x for g in SEEDS for x in jobs[g]], chunksize=1)
    it = iter(flat)
    return {g: [next(it) for _ in jobs[g]] for g in SEEDS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('diag')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix', 'work-dir', 'row'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('members')
    s.add_argument('--work-dir', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--set', choices=('index', 'corrected'), default='corrected')
    s.add_argument('--nproc', type=int, default=2)
    a = ap.parse_args(argv)
    if a.mode == 'diag':
        return cmd_diag(a)
    members = fm.MEMBERS if a.set == 'corrected' else fm.INDEX_MEMBERS
    per = evaluate_all(a.work_dir, members, True, a.nproc)
    res = {'per_episode': per, 'summary': summarize(per, members), 'fork_sha256': hashlib.sha256((HERE / 'tti_fork_moving_laser.py').read_bytes()).hexdigest()}
    pathlib.Path(a.out).write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res['summary'], indent=1))
    return 0 if res['summary']['gate']['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
