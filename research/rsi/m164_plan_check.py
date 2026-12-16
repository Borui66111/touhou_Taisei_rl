#!/usr/bin/env python3
"""M164 step 0 (lane B; brief claude/taisei-rsi-worker-brief-20261217-d.md 1): when the shield says "no way out", does a way out with one turn exist?

MEASUREMENT ONLY: the rule does not act here. The 24 committed M155 CP1 `body` episodes that M160 used (S5N 185100-185103, S6E 185200-185203, three lineages) are
re-simulated open loop, each in a fresh process; a replay must end in the committed digest, name the logged killers and reproduce the logged `body` frames (the
policy's move and the played move) at every decision evaluated and at every 20th alive decision.
  alarm   the logged shield reason is `fallback` and the played held action's first predicted hit is <= 10 frames away (the M98 rule's condition).
  onset   an alarm with no alarm in the 30 decisions before.   pre-hit   an alarm in the last 15 decisions up to and including the decision of a hit.
  diag      at every onset and pre-hit alarm: plan_shield.choose on the snapshots seen so far, under the decision's own wall mask: does a plan that is free for 30
            frames exist, and how late is the best plan's first hit? With --every 1 also: plan_shield's own code on the 18 held paths = the pinned `body`
            frames at EVERY decision of the episode (equality check (a)).
  summary   offline. GATE (brief): such a plan exists in >= 30 % of the alarm onsets. By stock, by killer of the next hit within 30 decisions: report only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m155_contact_check as cc  # noqa: E402
import plan_shield as ps  # noqa: E402
import tti_fork2 as f2  # noqa: E402
import tti_fork_swept as fs  # noqa: E402

GATE, QUIET, PRE_HIT, NEXT, T_ALARM, CHECK_EVERY = Fraction(30, 100), 30, 15, 30, 10, 20
SEEDS = {'s5n': tuple(range(185100, 185104)), 's6e': tuple(range(185200, 185204))}
PARENTS = (48500, 48600, 48700)


def alarms_of(shield):
    """Decisions whose logged guard row [move, played, override, t_chosen, t_new, fallback] is an alarm."""
    return [i for i, r in enumerate(shield) if r[5] and r[4] is not None and int(r[4]) <= T_ALARM]


def onsets_of(alarms):
    return [i for q, i in enumerate(alarms) if q == 0 or i - alarms[q - 1] > QUIET]


def pre_hit_of(alarms, hits):
    return [i for i in alarms if any(0 <= h - i < PRE_HIT for h in hits)]


def cmd_diag(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    from native_rl.ppo_v2 import movement_action_mask
    import tti_shield_bomb as tsb
    pre = pathlib.Path(a.episode_prefix).resolve()
    ep, trace = json.loads(pathlib.Path(f'{pre}.json').read_text()), cc.read_gz(f'{pre}.trace.jsonl.gz')
    shield, bomb = cc.read_gz(f'{pre}.shield.jsonl.gz'), json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    logged = json.loads(pathlib.Path(f'{pre}.contact.json').read_text())['killers']
    bs, t0, hits = set(int(s) for s in bomb['bomb_steps']), time.time(), [int(q[0]) for q in logged]
    al = alarms_of(shield)
    on, ph = set(onsets_of(al)), set(pre_hit_of(al, hits))
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False,
                    max_frames=int(ep['cap']), **REWARD_PRESETS['v2.1'])
    hist, bodies, rows, kills, ms = f2.ProjectileHistory(), fs.BodyHistory(), [], [], []
    n = {'steps': 0, 'frames_checked': 0, 'frames_mismatch': 0, 'held_compared': 0, 'held_mismatch': 0}
    dec = lambda v: None if int(v) in (0, f2.HORIZON) else int(v)  # noqa: E731
    with TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=int(ep['seed']))
        for i, row in enumerate(trace):
            before = env.prev
            hist.push(before)
            bodies.push(before)
            want = i in on or i in ph
            if want or a.every or (before[0].player.alive and i % CHECK_EVERY == 0):
                held = fs.first_hit(before, hist, bodies)[0]
                n['frames_checked'] += 1
                r = shield[i]
                n['frames_mismatch'] += int(dec(held[r[0]]) != r[3] or (r[4] is not None and dec(held[r[1]]) != r[4]))
                if want or a.every:
                    t1 = time.perf_counter()
                    hz = ps.Hazards(before, hist, bodies)
                    n['held_compared'] += 1
                    n['held_mismatch'] += int((ps.held_frames(hz) != held).any())
                if want:
                    t1, lg = time.perf_counter(), [0.0 if ok else -math.inf for ok in movement_action_mask(obs)]
                    q = ps.choose(ps.Hazards(before, hist, bodies), held, lg)
                    ms.append(1000 * (time.perf_counter() - t1))
                    nx = next((h for h in hits if h >= i), None)
                    near = nx is not None and nx - i <= NEXT
                    rows.append({'i': i, 'onset': i in on, 'pre_hit': i in ph, 'alive': int(bool(before[0].player.alive)), 'stock': tsb.obs_stock(obs), 'held': int(r[4]),
                                 'valid': sum(v != -math.inf for v in lg), 'n_free': q['n_free'], 'best_plan': q['best_plan'],
                                 'killer': logged[hits.index(nx)][1] if near else None, 'to_hit': nx - i if near else None})
            obs, _, term, trunc, info = env.step((int(row[0]), 1 if i in bs else 0))
            n['steps'] += 1
            if before[0].player.alive and not env.prev[0].player.alive:
                after = env.prev
                kills.append([i, cc.killer(cc.projectile_contacts(before, after)[0], cc.body_contacts(before, after), cc.laser_contacts(before, after))])
            if term or trunc:
                break
    ms.sort()
    res = {'episode': str(pre.relative_to(HERE)), 'row': a.row, 'seed': ep['seed'], 'cand': ep['cand'], 'decisions': n['steps'], 'counts': n, 'alarms': len(al), 'onsets': len(on),
           'rows': rows, 'every': bool(a.every), 'digest_equal': str(int(info['digest'])) == str(ep['report'].get('digest')),
           'killers_equal_logged': kills == [[int(q[0]), q[1]] for q in logged], 'search_ms': {'n': len(ms), 'mean': round(sum(ms) / max(1, len(ms)), 2), 'max': round(ms[-1], 1) if ms else None},
           'wall_s': round(time.time() - t0, 1)}
    res['pass'] = bool(res['digest_equal'] and res['killers_equal_logged'] and n['steps'] == len(trace) and n['frames_mismatch'] == 0 and n['held_mismatch'] == 0)
    pathlib.Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('episode', 'pass', 'decisions', 'digest_equal', 'killers_equal_logged', 'counts', 'onsets', 'search_ms', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ offline (tested)
def share(rows):
    """Counts of alarms with a plan free for 30 frames, and with a plan that is at least later than the best held action."""
    return {'n': len(rows), 'free30': sum(r['n_free'] > 0 for r in rows), 'later_than_held': sum(r['best_plan'] is None or r['best_plan'] > r['held'] for r in rows),
            'free30_share': round(sum(r['n_free'] > 0 for r in rows) / len(rows), 4) if rows else None}


def summarize(eps):
    out = {}
    for kind in ('onset', 'pre_hit'):
        rs = [{**r, 'row': e['row']} for e in eps for r in e['rows'] if r[kind]]
        cut = {'all': share(rs), 'alive': share([r for r in rs if r['alive']])}
        for name, f in (('row', lambda r: r['row']), ('stock', lambda r: '0' if r['stock'] == 0 else '>0'), ('killer', lambda r: r['killer'] or 'no hit within 30')):
            cut[name] = {k: share([r for r in rs if f(r) == k]) for k in sorted({f(r) for r in rs})}
        out[kind] = cut
    a = out['onset']['all']
    out['gate'] = {'onsets': a['n'], 'free30': a['free30'], 'threshold': str(GATE), 'pass': a['n'] > 0 and a['free30'] >= GATE * a['n']}
    return out


def load(d):
    return [json.loads(f.read_text()) for f in sorted(pathlib.Path(d).glob('*/*.json'))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('diag')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix', 'row'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--every', type=int, default=0)
    s = sub.add_parser('summary')
    s.add_argument('--dir', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.mode == 'diag':
        return cmd_diag(a)
    eps = load(a.dir)
    res = {'episodes': len(eps), 'all_pass': all(e['pass'] for e in eps), 'decisions': sum(e['decisions'] for e in eps), 'summary': summarize(eps),
           'plan_shield_sha256': hashlib.sha256((HERE / 'plan_shield.py').read_bytes()).hexdigest()}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if res['all_pass'] and res['summary']['gate']['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
