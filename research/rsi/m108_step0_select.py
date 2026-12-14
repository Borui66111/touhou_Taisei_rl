#!/usr/bin/env python3
"""M108 step 0 (lane B): choose ONE extra Bomb trigger on SPENT logs only (selection, no counted episode).

Brief claude/taisei-rsi-worker-brief-20261211-d.md task M108 ("Bomb-rule coverage v2"). This file is written and
committed with its declaration BEFORE any member of the family was computed (the selection table is its output).

Pre-declared family (all computed from the S30F shield's existing read-only TTI = tti_shield.predicted_first_hit of
the policy's TSKILL3 v1 observation; t in 1..59 or None = no hit predicted within 60 frames), T in {2, 4, 6, 8, 10}:
  A(T)  policy-chosen TTI <= T   -- the policy's own pick a* (before the shield) is predicted hit within T frames
        (logged: shield row col 3 = t_chosen);
  B(T)  played TTI <= T          -- the action actually played after the shield's pick is predicted hit within T
        (logged: row col 4 = t_new if the shield overrode / fell back, else col 3);
  C(T)  min-valid TTI <= T       -- min over the valid (wall-masked) movement actions of the predicted first hit <= T
        (NOT logged: recomputed by open-loop re-simulation of spent episodes, see SUBSAMPLE; every recomputed
        t_chosen / t_new must equal the logged row, else fail closed).
A member "fires" at a decision iff the player is alive at that decision (trace col 3 = pre-alive) and its condition
holds (stock / Bomb-active gates are not applied here; they only lower firing counts).
Metrics per member:
  coverage = share of life losses (trace pre-alive 1 -> post-alive 0) with stock_before > 0 (bomb.json life_losses)
             at which the member fires on >= 1 decision among the 30 decisions before the fatal step (k-30 .. k-1),
             on the Stage 5 / Stage 6 Easy BOMB logs;
  rate     = firings per 1,000 alive decisions on the M100 Stage 3 Easy BOMB logs.
Selection basis (common to all members, because C needs re-simulation, <= 0.5M decisions):
  SUBSAMPLE = coverage on M105 CP1 S5 + S6 BOMB, lineage 48500 (16 episodes, seeds 126000-126007 / 126100-126107);
              rate on M100 final S3 Easy BOMB, lineage 48500, the 8 lowest seeds (125000-125007).
Rule: eligible iff rate <= 2.0; choose the eligible member with the highest coverage; ties -> lower rate -> family
order A, B, C -> smaller T. No eligible member -> M108 stops: FALSIFIED at step 0 (risk signal not separable).
Report only (not used for the choice): A and B on ALL spent logs (M104 + M105 S5/S6 BOMB, all 3 lineages; M100 S3
BOMB, all 96 episodes); the union with the M98 rule (fallback AND t_new <= 10).
Modes: declare | replay-tti (one episode per process) | run-subsample | select
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
EV = HERE / 'evidence'
OUT = EV / 'm108_bomb2_20261211' / 'step0'
TS = (2, 4, 6, 8, 10)
FAMILY = ('A', 'B', 'C')
WINDOW = 30
RATE_MAX = 2.0
REPLAY_LIMIT = 500_000
SETS = {  # name -> glob of BOMB episode json files (spent; never counted again)
    'm104_s5': 'm104_s56_easy_bomb_20261211/cp1/s5e/*/bomb/*[0-9].json',
    'm104_s6': 'm104_s56_easy_bomb_20261211/cp1/s6e/*/bomb/*[0-9].json',
    'm105_s5': 'm105_s56_cap30_20261211/cp1/s5e/*/bomb/*[0-9].json',
    'm105_s6': 'm105_s56_cap30_20261211/cp1/s6e/*/bomb/*[0-9].json',
    'm100_s3': 'm100_s3_bomb_20261211/final/s3e/*/bomb/*[0-9].json',
}
COVER_SETS = ('m104_s5', 'm104_s6', 'm105_s5', 'm105_s6')
SUB_COVER = [f'm105_s56_cap30_20261211/cp1/{g}/m75_arm_of_48500/bomb/{s}' for g, r in
             (('s5e', range(126000, 126008)), ('s6e', range(126100, 126108))) for s in r]
SUB_RATE = [f'm100_s3_bomb_20261211/final/s3e/m75_arm_of_48500/bomb/{s}' for s in range(125000, 125008)]


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(line) for line in f]


def episode(prefix):
    pre = EV / prefix if not str(prefix).startswith('/') else pathlib.Path(prefix)
    ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
    tr = read_gz(f'{pre}.trace.jsonl.gz')
    rows = read_gz(f'{pre}.shield.jsonl.gz')
    bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    if len(tr) != len(rows) or len(tr) != ep['decisions'] or ep['arm'] != 'bomb':
        raise RuntimeError(f'integrity failure {pre}')
    return pre, ep, tr, rows, bomb


def logged_t(rows):
    """Per decision (A, B) TTI values from the shield rows [move, a, over, t_chosen, t_new, fallback]."""
    a = [r[3] for r in rows]
    b = [(r[4] if (int(r[2]) or int(r[5])) else r[3]) for r in rows]
    m98 = [bool(int(r[5]) and r[4] is not None and int(r[4]) <= 10) for r in rows]
    return a, b, m98


def fires(tv, T, alive):
    return [bool(al and t is not None and int(t) <= T) for t, al in zip(tv, alive)]


def life_losses(tr, bomb):
    stock = {int(x['step']): x.get('stock_before') for x in bomb['life_losses']}
    out = []
    for k, r in enumerate(tr):
        if int(r[3]) == 1 and int(r[4]) == 0:
            if k not in stock:
                raise RuntimeError('life loss missing from bomb.json')
            if stock[k] is not None and int(stock[k]) > 0:
                out.append(k)
    return out


def covered(f, ks):
    return sum(1 for k in ks if any(f[max(0, k - WINDOW):k]))


def member_stats(series, alive, losses_by_ep, rate_eps, T, union=None):
    """series: {ep: tvalues}; returns (covered, losses, firings, alive_decisions)."""
    cov = n = fi = ad = 0
    for e, tv in series.items():
        f = fires(tv, T, alive[e])
        if union is not None:
            f = [x or (u and al) for x, u, al in zip(f, union[e], alive[e])]
        if e in losses_by_ep:
            cov += covered(f, losses_by_ep[e])
            n += len(losses_by_ep[e])
        if e in rate_eps:
            fi += sum(f)
            ad += sum(1 for al in alive[e] if al)
    return cov, n, fi, ad


# ------------------------------------------------------------------ C: re-simulation child (one per process)
def cmd_replay_tti(a):
    import numpy as np  # noqa: F401
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    from native_rl import obs_tskill3 as t3
    from native_rl.ppo_v2 import movement_action_mask
    import tti_shield
    import tti_shield_bomb as tsb
    pre, ep, tr, rows, bomb = episode(a.episode)
    if t3.SCHEMA != 'tskill3_v1':
        raise SystemExit('unexpected TSKILL3 schema')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']),
                    difficulty=int(ep['difficulty']), practice=False, max_frames=int(ep['cap']),
                    **REWARD_PRESETS['v2.1'])
    bs = set(int(s) for s in bomb['bomb_steps'])
    mins, mism, info, steps = [], 0, {}, 0
    t0 = time.time()
    with TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=int(ep['seed']))
        for i, r in enumerate(tr):
            blk = t3.tskill3_block(env.prev)
            x = [0.0] * tti_shield.TTI_OFFSET + list(blk[6:24])
            t = tti_shield.predicted_first_hit(x)
            mask = movement_action_mask(obs)
            valid = [k for k in range(18) if bool(mask[k])]
            vt = [t[k] for k in valid if t[k] is not None]
            mins.append(min(vt) if vt else None)
            row = rows[i]
            if t[int(r[1])] != row[3] or ((int(row[2]) or int(row[5])) and t[int(row[1])] != row[4]):
                mism += 1
            obs, _, term, trunc, info = env.step((int(r[0]), tsb.SKILL_BOMB if i in bs else tsb.SKILL_NONE))
            steps += 1
            if term or trunc:
                break
    rep = ep['report']
    res = {'episode': str(pre.relative_to(EV)), 'steps': steps, 'trace_rows': len(tr), 'tti_mismatches': mism,
           'final_digest': str(int(info['digest'])), 'committed_digest': str(rep.get('digest')),
           'wall_s': round(time.time() - t0, 1)}
    res['pass'] = res['final_digest'] == res['committed_digest'] and steps == len(tr) and mism == 0
    out = OUT / 'tti' / (str(pre.relative_to(EV)).replace('/', '__'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f'{out}.min_valid_tti.jsonl.gz', 'wt') as f:
        for m in mins:
            f.write(json.dumps(m) + '\n')
    pathlib.Path(f'{out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


def cmd_run_subsample(a):
    eps = SUB_COVER + SUB_RATE
    total = sum(json.loads((EV / f'{p}.json').read_text())['decisions'] for p in eps)
    if total > REPLAY_LIMIT:
        sys.exit(f'subsample {total} decisions > {REPLAY_LIMIT}')
    me = [sys.executable, str(pathlib.Path(__file__).resolve()), 'replay-tti', '--library', a.library,
          '--resource-path', a.resource_path]

    def one(p):
        r = subprocess.run(me + ['--episode', p], capture_output=True, text=True)
        return p, r.returncode, r.stdout.strip().splitlines()[-1:] or r.stderr[-500:]
    with ThreadPoolExecutor(a.nproc) as ex:
        res = list(ex.map(one, eps))
    bad = [x for x in res if x[1] != 0]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'subsample_budget.json').write_text(json.dumps({'episodes': len(eps), 'decisions': total,
                                                           'failed': bad}, indent=1) + '\n')
    print(json.dumps({'decisions': total, 'failed': bad}))
    return 1 if bad else 0


# ------------------------------------------------------------------ selection
def load_sets(names, only=None):
    import glob
    out = {}
    for n in names:
        for f in sorted(glob.glob(str(EV / SETS[n]))):
            p = str(pathlib.Path(f).relative_to(EV))[:-5]
            if only is None or p in only:
                out[p] = episode(p)
    return out


def table(cover_eps, rate_eps, with_c):
    allp = dict(cover_eps, **rate_eps)
    alive = {p: [int(r[3]) == 1 for r in v[2]] for p, v in allp.items()}
    losses = {p: life_losses(v[2], v[4]) for p, v in cover_eps.items()}
    ser = {'A': {}, 'B': {}, 'C': {}}
    m98 = {}
    for p, v in allp.items():
        a_, b_, m = logged_t(v[3])
        ser['A'][p], ser['B'][p], m98[p] = a_, b_, m
        if with_c:
            res = json.loads((OUT / 'tti' / f"{p.replace('/', '__')}.json").read_text())
            if not res['pass']:
                raise RuntimeError(f'C re-simulation failed for {p}')
            ser['C'][p] = read_gz(OUT / 'tti' / f"{p.replace('/', '__')}.min_valid_tti.jsonl.gz")
            if len(ser['C'][p]) != len(v[2]):
                raise RuntimeError('C length mismatch')
    rows = []
    for fam in FAMILY:
        if fam == 'C' and not with_c:
            continue
        for T in TS:
            c, n, fi, ad = member_stats(ser[fam], alive, losses, set(rate_eps), T)
            cu, _, fu, _ = member_stats(ser[fam], alive, losses, set(rate_eps), T, union=m98)
            rows.append({'member': f'{fam}({T})', 'family': fam, 'T': T, 'covered': c, 'life_losses': n,
                         'coverage': round(c / n, 4) if n else None, 'firings': fi, 'alive_decisions': ad,
                         'rate_per_1000': round(1000 * fi / ad, 4) if ad else None,
                         'union_m98_coverage': round(cu / n, 4) if n else None,
                         'union_m98_rate_per_1000': round(1000 * fu / ad, 4) if ad else None})
    c0, n0, f0, a0 = 0, 0, 0, 0
    for p in allp:
        f = [m and al for m, al in zip(m98[p], alive[p])]
        if p in losses:
            c0 += covered(f, losses[p])
            n0 += len(losses[p])
        if p in rate_eps:
            f0 += sum(f)
            a0 += sum(1 for al in alive[p] if al)
    base = {'member': 'M98 rule alone', 'covered': c0, 'life_losses': n0, 'coverage': round(c0 / n0, 4) if n0 else None,
            'firings': f0, 'alive_decisions': a0, 'rate_per_1000': round(1000 * f0 / a0, 4) if a0 else None}
    return rows, base


def choose(rows):
    el = [r for r in rows if r['rate_per_1000'] is not None and r['rate_per_1000'] <= RATE_MAX]
    if not el:
        return None
    return sorted(el, key=lambda r: (-r['coverage'], r['rate_per_1000'], FAMILY.index(r['family']), r['T']))[0]


def cmd_select(a):
    sub_c = load_sets(('m105_s5', 'm105_s6'), only=set(SUB_COVER))
    sub_r = load_sets(('m100_s3',), only=set(SUB_RATE))
    if len(sub_c) != 16 or len(sub_r) != 8:
        sys.exit('subsample incomplete')
    rows, base = table(sub_c, sub_r, with_c=True)
    pick = choose(rows)
    full_c = load_sets(COVER_SETS)
    full_r = load_sets(('m100_s3',))
    frows, fbase = table(full_c, full_r, with_c=False)
    res = {'declaration': __doc__, 'rate_max_per_1000': RATE_MAX, 'window': WINDOW, 'selection_basis': {
        'coverage_episodes': SUB_COVER, 'rate_episodes': SUB_RATE}, 'selection_table': rows,
        'm98_rule_alone_on_basis': base, 'choice': pick, 'falsified_at_step0': pick is None,
        'report_full_spent_AB': frows, 'report_full_m98_alone': fbase,
        'full_counts': {'cover_episodes': len(full_c), 'rate_episodes': len(full_r)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'selection.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'choice': pick, 'base': base}, indent=1))
    for r in rows:
        print(r['member'], r['coverage'], r['covered'], r['life_losses'], r['rate_per_1000'], r['union_m98_coverage'])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('declare')
    s = sub.add_parser('replay-tti')
    for k in ('library', 'resource-path', 'episode'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('run-subsample')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('select')
    a = ap.parse_args(argv)
    if a.mode == 'declare':
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'declaration.json').write_text(json.dumps({
            'family': {'A': 'policy-chosen TTI <= T', 'B': 'played TTI <= T', 'C': 'min-valid TTI <= T'},
            'T': list(TS), 'window': WINDOW, 'rate_max_per_1000': RATE_MAX, 'coverage_basis': SUB_COVER,
            'rate_basis': SUB_RATE, 'declared_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'text': __doc__}, indent=1) + '\n')
        return 0
    if a.mode == 'replay-tti':
        return cmd_replay_tti(a)
    if a.mode == 'run-subsample':
        return cmd_run_subsample(a)
    return cmd_select(a)


if __name__ == '__main__':
    sys.exit(main())
