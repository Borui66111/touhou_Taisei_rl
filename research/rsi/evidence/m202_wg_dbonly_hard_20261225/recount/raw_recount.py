#!/usr/bin/env python3
"""M202: an INDEPENDENT recount of this task's GATING set, straight from the raw committed records. Standard library only, no project import (run with -I).

It asserts exactly the driver's gating set, so a disagreement between the driver and this file surfaces at the first collect (the supervisor's Cycle 163
standing rule), and defers to the driver only what needs the pinned loaders: per-episode genuineness, M161's balance, the open-loop replay and --verify-replay.

  GATED here: L = lives lost WGDBH / M192b's MIX Hard (ratio of sums) <= 0.93 (CP0: L(24) <= 0.97); the paired-game bootstrap 95 % upper bound of L < 1.00
    (10,000 resamples, random.Random(176), ratio of sums -- M176's pinned bootstrap, reimplemented); D = one-credit clears WGDB - MIX >= 0 (CP0: 24 of 24);
    no lineage loses more than 1 clear; the per-stage child (every stage's model sha256 is the child the switch names, cross-checked against M192b's OWN
    committed games, not against this task's checks.json); the hand-over GATE at the Stage 5 -> 6 change; the guard GATE on every counted stage.
  DEFERRED to the driver (named, not silently skipped): per-episode and per-game genuineness, M161's balance, the replay and the game's own --verify-replay.

Usage: python3 -I raw_recount.py [cp0|final] [--out-dir DIR] [--m192b DIR]"""
import argparse
import json
import pathlib
import random
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parent                                                              # evidence/m202_wg_dbonly_hard_20261225
RSI = EV.parents[1]                                                           # research/rsi
M192B = RSI / 'evidence' / 'm192b_mix_hard_20261224'
PARENTS = [48500, 48600, 48700]
FIRST = list(range(173096, 173192, 6))                                        # M192b's / M178's HARD starts
STAGES = 6
CARRY = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze', 'deaths', 'bombs_used')
GATE_FALLS = ('lives', 'bombs', 'life_fragments')
EXACT = ('deaths', 'bombs_used')
FRAGMENTS_PER_BOMB = 400
MINE_DIRS = ('cp0/wgdbh', 'cp1/wgdbh', 'rest0/wgdbh', 'rest1/wgdbh')
MINE_PREFIX = 'm202_wgdbh_of_'
M192B_PREFIX = 'm192b_mix6_of_'
CP0_RATIO, MAX_RATIO, MIN_D, GUARD_LOSS = Fraction(97, 100), Fraction(93, 100), 0, 1


def games_of(root, subs, prefix):
    out = {}
    for sub in subs:
        d = pathlib.Path(root) / sub / 'games'
        if not d.exists():
            continue
        for f in sorted(d.glob('*_*.json')):
            if f.name.endswith('.replay.json'):
                continue
            j = json.loads(f.read_text())
            key = (int(j['lineage']), int(j['first_seed']))
            if key in out:
                raise SystemExit(f'duplicate game {key}')
            j['_dir'] = str(d.parent)
            j['_prefix'] = prefix
            out[key] = j
    return out


def lives_lost(j):
    return int(j['stages'][-1]['end']['deaths']) - int(j['stages'][0]['start']['deaths'])


def clear(j):
    return bool(j['one_credit_clear'])


def ep_path(j, r):
    return pathlib.Path(j['_dir']) / r['row'] / f"{j['_prefix']}{j['lineage']}" / 'bomb' / str(r['seed'])


def stage_shas(j):
    return [json.loads(pathlib.Path(f"{ep_path(j, r)}.json").read_text())['model_sha256'] for r in j['stages']]


def bootstrap_upper(pairs, n=10000, seed=176):
    rng, k, rs = random.Random(seed), len(pairs), []
    for _ in range(n):
        s = [pairs[rng.randrange(k)] for _ in range(k)]
        b = sum(x[1] for x in s)
        rs.append(Fraction(sum(x[0] for x in s), b) if b else Fraction(10 ** 9))
    rs.sort()
    return rs[min(n - 1, int(0.975 * n))], rs[int(0.025 * n)]


def handover_gate(j, at=5):
    rows = j['stages']
    if len(rows) <= at:
        return {'reached': False, 'pass': None}
    a, b = rows[at - 1]['end'], rows[at]['start']
    fell = {k: [int(a[k]), int(b[k])] for k in CARRY if int(b[k]) < int(a[k])}
    exact = {k: [int(a[k]), int(b[k])] for k in EXACT if int(a[k]) != int(b[k])}
    v = []
    if exact:
        v.append(f'deaths or bombs_used not carried exactly: {exact}')
    for k in GATE_FALLS:
        if k in fell:
            v.append(f'{k} fell {fell[k]}')
    if 'bomb_fragments' in fell:
        x, y = fell['bomb_fragments']
        if not (y - x == -FRAGMENTS_PER_BOMB and int(b['bombs']) == int(a['bombs']) + 1):
            v.append(f'bomb_fragments fell {fell["bomb_fragments"]} without exactly one Bomb gained')
    return {'reached': True, 'pass': not v, 'violations': v, 'reported_falls': {k: q for k, q in fell.items() if k not in GATE_FALLS + ('bomb_fragments',)}}


def guard_gate(j):
    """The threshold guard's own record on every stage of one game: threshold None, every alive request cancelled, none cancelled while not alive, the executed
    Bombs while alive are exactly the requests that survived (none), and the pinned hold layer is REF with nothing cancelled."""
    v, per = [], []
    for r in j['stages']:
        pre = ep_path(j, r)
        h2, h1 = pathlib.Path(f'{pre}.hold2.json'), pathlib.Path(f'{pre}.hold.json')
        if not h2.exists() or not h1.exists():
            v.append(f"stage {r['stage']}: a hold record is missing")
            continue
        g, p = json.loads(h2.read_text()), json.loads(h1.read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        alive = [int(q[0]) for q in g['alive_requests']]
        can = sorted(int(i) for i in g['cancelled'])
        notalive = [int(q[0]) for q in g['not_alive_requests']]
        executed_alive = sorted(int(b['step']) for b in bomb['bombs'] if b['alive'][0])
        if g.get('threshold') is not None:
            v.append(f"stage {r['stage']}: threshold {g.get('threshold')} is not None")
        if sorted(alive) != can:
            v.append(f"stage {r['stage']}: {len(alive)} alive requests, {len(can)} cancelled")
        if set(notalive) & set(can):
            v.append(f"stage {r['stage']}: a request while not alive was cancelled")
        if executed_alive != sorted(set(alive) - set(can)):
            v.append(f"stage {r['stage']}: Bombs executed while alive are not the surviving requests")
        if p.get('arm') != 'ref' or p.get('cancelled'):
            v.append(f"stage {r['stage']}: the pinned hold record is not REF with nothing cancelled")
        if [q[:3] for q in p.get('alive_requests') or []] != [q[:3] for q in g['alive_requests'] if int(q[0]) not in set(can)]:
            v.append(f"stage {r['stage']}: the pinned record does not hold the requests the guard let through")
        if int(g['decisions']) != int(p['decisions']):
            v.append(f"stage {r['stage']}: decisions {g['decisions']} v {p['decisions']}")
        by_stock = {}
        for q in g['alive_requests']:
            if int(q[0]) in set(can):
                by_stock[str(int(q[2]))] = by_stock.get(str(int(q[2])), 0) + 1
        per.append({'stage': int(r['stage']), 'alive_requests': len(alive), 'cancelled': len(can), 'not_alive_requests': len(notalive),
                    'bombs_while_alive': len(executed_alive), 'cancelled_by_stock': by_stock})
    return {'pass': not v, 'violations': v, 'per_stage': per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', nargs='?', default='final', choices=('cp0', 'final'))
    ap.add_argument('--out-dir', default=str(EV))
    ap.add_argument('--m192b', default=str(M192B))
    a = ap.parse_args()
    mine = games_of(a.out_dir, MINE_DIRS, MINE_PREFIX)
    m192bres = json.loads((pathlib.Path(a.m192b) / 'result.json').read_text())
    theirs = games_of(a.m192b, ('cp1/mix', 'rest/mix'), M192B_PREFIX)      # M192b's two waves; its result.json's `where` names them main / rest
    want = [(p, x) for x in FIRST for p in PARENTS]
    if a.phase == 'cp0':
        want = want[:24]
    missing = [f'{p}_{x}' for p, x in want if (p, x) not in mine]
    if missing:
        print(json.dumps({'verdict': 'INCOMPLETE', 'missing': missing}, indent=1))
        return 1
    pairs, clears, per_lin, hand, guard, switch = [], {'wgdbh': 0, 'm192b_mix': 0}, {}, {}, {}, {}
    for p, x in want:
        g, c = mine[(p, x)], theirs[(p, x)]
        pairs.append((lives_lost(g), lives_lost(c)))
        d = per_lin.setdefault(str(p), {'wgdbh': 0, 'm192b_mix': 0})
        for w, j in (('wgdbh', g), ('m192b_mix', c)):
            if clear(j):
                clears[w] += 1
                d[w] += 1
        hand[f'{p}_{x}'] = handover_gate(g)
        guard[f'{p}_{x}'] = guard_gate(g)
        mine_shas, their_shas = stage_shas(g), stage_shas(c)
        switch[f'{p}_{x}'] = {'equal_to_m192bs_per_stage_models': mine_shas == their_shas, 'stages': len(mine_shas),
                              'two_models': len(set(mine_shas)) == 2, 'stage6_differs_from_stage1': mine_shas[0] != mine_shas[-1]}
    ls, lr = sum(q[0] for q in pairs), sum(q[1] for q in pairs)
    ratio = Fraction(ls, lr)
    up, lo = bootstrap_upper(pairs)
    d = clears['wgdbh'] - clears['m192b_mix']
    guard_d = {k: v['wgdbh'] - v['m192b_mix'] for k, v in per_lin.items()}
    bar = CP0_RATIO if a.phase == 'cp0' else MAX_RATIO
    cond = {'pairs': len(pairs) == (24 if a.phase == 'cp0' else 48), 'ratio': ratio <= bar,
            'D': (clears['wgdbh'] == 24) if a.phase == 'cp0' else (d >= MIN_D),
            'handover_gate': all(h['pass'] for h in hand.values() if h['reached']),
            'guard_gate': all(h['pass'] for h in guard.values()),
            'per_stage_child': all(v['equal_to_m192bs_per_stage_models'] and v['two_models'] for v in switch.values())}
    if a.phase != 'cp0':
        cond['bootstrap_upper'] = up < 1
        cond['lineage_guard'] = all(v >= -GUARD_LOSS for v in guard_d.values())
    out = {'task': 'M202', 'phase': a.phase, 'games': len(pairs), 'lives_lost': {'wgdbh': ls, 'm192b_mix': lr}, 'ratio': str(ratio), 'ratio_float': float(ratio),
           'bootstrap95': [float(lo), float(up)], 'clears': clears, 'D': d, 'per_lineage_clears': per_lin, 'per_lineage_D': guard_d,
           'bar': str(bar), 'conditions': cond, 'gate_pass': all(cond.values()),
           'handover': {'games': len(hand), 'clean': sum(1 for h in hand.values() if h['pass']),
                        'violations': {k: v['violations'] for k, v in hand.items() if v['reached'] and not v['pass']},
                        'reported_falls': {k: sum(1 for v in hand.values() if k in (v.get('reported_falls') or {}))
                                           for k in ('stored_power', 'point_item_value', 'score', 'graze')}},
           'guard': {'violations': {k: v['violations'] for k, v in guard.items() if not v['pass']},
                     'total_cancelled': sum(r['cancelled'] for v in guard.values() for r in v['per_stage']),
                     'total_alive_requests': sum(r['alive_requests'] for v in guard.values() for r in v['per_stage']),
                     'total_bombs_while_alive': sum(r['bombs_while_alive'] for v in guard.values() for r in v['per_stage']),
                     'cancelled_by_stock': {s: sum(r['cancelled_by_stock'].get(s, 0) for v in guard.values() for r in v['per_stage'])
                                            for s in sorted({s for v in guard.values() for r in v['per_stage'] for s in r['cancelled_by_stock']}, key=int)},
                     'cancelled_by_stage': {str(k): sum(r['cancelled'] for v in guard.values() for r in v['per_stage'] if r['stage'] == k)
                                            for k in range(1, STAGES + 1)}},
           'per_stage_child': {'all_equal_to_m192bs': cond['per_stage_child'], 'detail': switch},
           'deferred_to_the_driver': ['per-episode and per-game genuineness', "M161's balance", 'the open-loop replay and the game own --verify-replay'],
           'comparator': {'source': 'M192b committed MIX HARD games (T-20261128-659)', 'result_lives_lost': m192bres['rule']['lives_lost']['mix'],
                          'result_clears': m192bres['rule']['clears']['mix'], 'recounted_lives_lost_on_these_games': lr,
                          'recounted_clears': clears['m192b_mix'], 'comparator_own_verdict_not_re_derived_here': m192bres['verdict']}}
    f = pathlib.Path(a.out_dir) / ('cp0.json' if a.phase == 'cp0' else 'result.json')
    if f.exists():
        r = json.loads(f.read_text())
        out['driver'] = {'verdict': r['verdict'], 'ratio_float': r['rule']['ratio_float'], 'lives_lost': r['rule']['lives_lost'], 'clears': r['rule']['clears'],
                         'agrees_on_lives': r['rule']['lives_lost']['mix'] == ls and r['rule']['lives_lost']['comparator'] == lr,
                         'agrees_on_clears': r['rule']['clears']['mix'] == clears['wgdbh'] and r['rule']['clears']['comparator'] == clears['m192b_mix'],
                         'agrees_on_the_gate': (r['verdict'] in (('PASS',) if a.phase == 'cp0' else ('SUPPORTED',))) == out['gate_pass']}
        out['driver']['agrees'] = all(out['driver'][k] for k in ('agrees_on_lives', 'agrees_on_clears', 'agrees_on_the_gate'))
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out['gate_pass'] or not out['conditions']['pairs'] else 0


if __name__ == '__main__':
    sys.exit(main())
