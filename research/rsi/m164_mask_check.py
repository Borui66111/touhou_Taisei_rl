#!/usr/bin/env python3
"""M164 step 0, extra look (lane B; MEASUREMENT ONLY, no part of the rule or the gate): can the plans be carried out under the wall mask?

The brief allows any of the 18 actions as a plan's second part. The wall mask may forbid that action when the turn comes; the plan is then dropped and a new one is searched.
An episode is re-simulated open loop and at chosen decisions (`onset`: the alarm onsets of a `body` episode; `pipe`: every search of an M164 episode) this script counts plans that are free for 30
frames, and those whose second action the mask allows at the position of the turn ("executable").
"""
import argparse
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('library', 'resource-path', 'episode-prefix', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--what', choices=('onset', 'pipe'), required=True)
    a = ap.parse_args()
    import numpy as np
    import m155_contact_check as cc
    import m164_plan_check as pc
    import plan_shield as ps
    import tti_fork2 as f2
    import tti_fork_swept as fs
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    from native_rl.ppo_v2 import movement_action_mask, movement_mask_px
    pre = pathlib.Path(a.episode_prefix).resolve()
    ep, trace = json.loads(pathlib.Path(f'{pre}.json').read_text()), cc.read_gz(f'{pre}.trace.jsonl.gz')
    bs = set(json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())['bomb_steps'])
    calls = {c[0]: c for c in json.loads(pathlib.Path(f'{pre}.plan.json').read_text())['calls']} if a.what == 'pipe' else {}
    want = set(calls) if calls else set(pc.onsets_of(pc.alarms_of(cc.read_gz(f'{pre}.shield.jsonl.gz'))))
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False, max_frames=int(ep['cap']),
                    **REWARD_PRESETS['v2.1'])
    hist, bodies, rows, steps = f2.ProjectileHistory(), fs.BodyHistory(), [], 0
    with TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=int(ep['seed']))
        for i, r in enumerate(trace):
            s = env.prev
            hist.push(s)
            bodies.push(s)
            if i in want:
                hz, held, ok = ps.Hazards(s, hist, bodies), fs.first_hit(s, hist, bodies)[0], movement_action_mask(obs)
                a1, k, a2 = ps.plan_list([b for b in range(18) if ok[b]])
                fl, masks = ps.later(ps.first_frames(hz, held, a1, k, a2)), {}

                def allowed(b, q, c):
                    if (b, q) not in masks:
                        p = ps.plan_position(hz.p0, np.array([b]), np.array([q]), np.array([0]), int(q))[0]
                        masks[b, q] = movement_mask_px(float(p[0]), float(p[1]))
                    return masks[b, q][c]
                ex = np.array([allowed(int(b), int(q), int(c)) for b, q, c in zip(a1, k, a2)])
                d = {'i': i, 'free': int((fl > ps.FREE).sum()), 'free_executable': int((fl[ex] > ps.FREE).sum())}
                if calls and calls[i][2]:
                    d['played'] = calls[i][2:6]
                    d['played_executable'] = bool(allowed(*(int(v) for v in calls[i][3:6])))
                rows.append(d)
            obs, _, term, trunc, info = env.step((int(r[0]), 1 if i in bs else 0))
            steps += 1
            if term or trunc:
                break
    pl = [d for d in rows if 'played' in d]
    res = {'episode': str(pre.relative_to(HERE)), 'what': a.what, 'decisions': steps, 'digest_equal': str(int(info['digest'])) == str(ep['report']['digest']), 'evaluated': len(rows),
           'with_free_plan': sum(d['free'] > 0 for d in rows), 'with_free_executable_plan': sum(d['free_executable'] > 0 for d in rows),
           'plans_played': len(pl), 'plans_played_executable': sum(d['played_executable'] for d in pl), 'rows': rows}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}))
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
