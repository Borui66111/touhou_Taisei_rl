#!/usr/bin/env python3
"""M192b separate raw recount (stdlib only, no project import; committed before any counted game). Reads the raw game records: MIX's from M192b's runner folders
(fanout/results/m192b-main-20261224/*/main/mix/games, m192b-rest-20261224/*/rest/mix/games) and SAFE-215's from M178's evidence (cp1/safe/games), HARD games
173096-173191 (first seeds step 6) x lineages 48500 / 48600 / 48700. Lives lost = the game's own death counter (last stage end - first stage start).

IT ASSERTS THE DRIVER'S OWN GATING SET AND NOTHING ELSE (the standing rule the supervisor set in Cycle 163 after M192's hand-over disagreement, where this
file's M192 ancestor made a report item a verdict condition and disagreed with the driver at collect):
  gated here, from the raw records: L <= 0.95, the paired bootstrap 95 % upper bound < 1.00, D >= 0, no lineage losing more than 2 clears, the per-stage switch
    (stages 1-5 carry M182's MOVE model sha of that lineage, stage 6 M173's SAFE-215 sha, both taken from the model files themselves), and the HAND-OVER GATE
    (deaths and Bombs used carried exactly; lives, Bombs and life fragments never fall; every bomb_fragments fall is exactly -400 fragments with the Bomb count
    +1, i.e. fragments converting into one Bomb).
  deferred to the driver, as M192's recount deferred them: genuineness of every clear, the lowest-seed clear's replay, and M161's stage-change balance. The
    verdict printed here is therefore 'SUPPORTED-if-genuine-replay-and-balance'.
  REPORTED, never gating: stored_power and the score-like quantities falling at the stage change, beside the same rule's rate on M178's switch-free comparator
    games (one child plays Stages 5 and 6 there). That strict rule is the defective check of the Cycle 163 ruling: it fires on the comparator in 18 of its own
    48 Hard games and 19 of 48 Lunatic games.
Prints L (MIX / SAFE), D (one-credit clears), per lineage, per stage, the switch, the hand-over gate and its reported falls, and the paired bootstrap
(10,000, random.Random(176), 97.5th / 2.5th)."""
import glob
import hashlib
import json
import pathlib
import random
import sys
from fractions import Fraction

RSI = pathlib.Path(__file__).resolve().parents[3]
FIRST = list(range(173096, 173192, 6))
PARENTS = (48500, 48600, 48700)
MOVE_MODEL = 'fanout/results/m182-fit-20261221/fit-{p}/fit/m182_move_of_{p}.pt'
SAFE_MODEL = 'fanout/results/m169-train-20261218/train-safe-{p}/m169_safe_of_{p}/cp1_model_phase215.pt'
CARRY = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze')
GATE_FALLS = ('lives', 'bombs', 'life_fragments')
EXACT = ('deaths', 'bombs_used')
FRAGMENTS_PER_BOMB = 400


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def games(pattern):
    out = {}
    for f in glob.glob(str(RSI / pattern)):
        p, x = (int(v) for v in pathlib.Path(f).stem.split('_'))
        if (p, x) in out:
            sys.exit(f'game delivered twice: {p}_{x}')
        out[(p, x)] = (json.loads(pathlib.Path(f).read_text()), pathlib.Path(f))
    return out


def deaths(g):
    return int(g['stages'][-1]['end']['deaths']) - int(g['stages'][0]['start']['deaths'])


def stage_shas(g, f):
    """The model sha of every stage of one game, from the episode record the stage wrote next to the game file."""
    out = []
    for r in g['stages']:
        ep = f.parents[1] / r['row'] / g['cand'] / 'bomb' / f"{r['seed']}.json"
        out.append((int(r['stage']), json.loads(ep.read_text())['model_sha256'] if ep.exists() else f'MISSING {ep}'))
    return out


def handover(g):
    """(gate_violations, reported_falls) at the Stage 5 -> 6 change of one game, or None if it never reached Stage 6."""
    rows = g['stages']
    if len(rows) < 6:
        return None
    a, b = rows[4]['end'], rows[5]['start']
    fell = {c: [int(a[c]), int(b[c])] for c in CARRY if int(b[c]) < int(a[c])}
    v = [f'{c} not carried exactly' for c in EXACT if int(a[c]) != int(b[c])]
    v += [f'{c} fell {fell[c]}' for c in GATE_FALLS if c in fell]
    if 'bomb_fragments' in fell:
        lo, hi = fell['bomb_fragments']
        if not (hi - lo == -FRAGMENTS_PER_BOMB and int(b['bombs']) == int(a['bombs']) + 1):
            v.append(f'bomb_fragments fell {fell["bomb_fragments"]} without exactly one Bomb gained')
    return v, {c: x for c, x in fell.items() if c not in GATE_FALLS and c != 'bomb_fragments'}


def comparator_strict_rate(diff):
    """The strict rule ('nothing the player holds falls') on M178's committed SAFE games, which contain no stage switch (report only)."""
    n = flagged = 0
    kinds = {}
    for f in sorted(glob.glob(str(RSI / 'evidence/m178_safe_base_fresh_20261219/cp1/safe/games/*_*.json'))):
        j = json.loads(pathlib.Path(f).read_text())
        if j['diff'] != diff or len(j['stages']) < 6:
            continue
        n += 1
        a, b = j['stages'][4]['end'], j['stages'][5]['start']
        fell = [c for c in CARRY if int(b[c]) < int(a[c])]
        if fell:
            flagged += 1
            for c in fell:
                kinds[c] = kinds.get(c, 0) + 1
    return {'games': n, 'flagged_by_the_strict_rule': flagged, 'kinds': kinds}


def main():
    mix = {**games('fanout/results/m192b-main-20261224/*/main/mix/games/*_*.json')}
    for k, v in games('fanout/results/m192b-rest-20261224/*/rest/mix/games/*_*.json').items():
        if k in mix:
            sys.exit(f'game delivered twice: {k}')
        mix[k] = v
    sf = {k: v[0] for k, v in games('evidence/m178_safe_base_fresh_20261219/cp1/safe/games/*_*.json').items() if v[0]['diff'] == 'h'}
    keys = [(p, x) for x in FIRST for p in PARENTS]
    miss = [k for k in keys if k not in mix]
    if miss:
        print(json.dumps({'verdict_by_numbers': 'INCOMPLETE', 'missing': len(miss)}))
        return 1
    want = {p: {'move': sha256(RSI / MOVE_MODEL.format(p=p)), 'safe': sha256(RSI / SAFE_MODEL.format(p=p))} for p in PARENTS}
    switch = {'right': 0, 'wrong': []}
    hand = {'reached': 0, 'gate_pass': 0, 'gate_violations': [], 'reported_falls_by_quantity': {}, 'games_with_reported_falls': 0}
    for p, x in keys:
        g, f = mix[(p, x)]
        for k, h in stage_shas(g, f):
            if h == want[p]['move' if k <= 5 else 'safe']:
                switch['right'] += 1
            else:
                switch['wrong'].append([p, x, k, h[:12]])
        hv = handover(g)
        if hv is None:
            continue
        v, falls = hv
        hand['reached'] += 1
        hand['gate_pass'] += not v
        if v:
            hand['gate_violations'].append([p, x, v])
        if falls:
            hand['games_with_reported_falls'] += 1
            for c in falls:
                hand['reported_falls_by_quantity'][c] = hand['reported_falls_by_quantity'].get(c, 0) + 1
    pairs = [(deaths(mix[k][0]), deaths(sf[k])) for k in keys]
    ls, lr = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    rng, rs = random.Random(176), []
    for _ in range(10_000):
        q = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        b = sum(y[1] for y in q)
        rs.append(Fraction(sum(y[0] for y in q), b) if b else Fraction(10 ** 9))
    rs.sort()
    cl = {'mix': sum(bool(mix[k][0]['one_credit_clear']) for k in keys), 'safe': sum(bool(sf[k]['one_credit_clear']) for k in keys)}
    per = {str(p): {'mix': sum(bool(mix[(p, x)][0]['one_credit_clear']) for x in FIRST), 'safe': sum(bool(sf[(p, x)]['one_credit_clear']) for x in FIRST)}
           for p in PARENTS}
    lost = {str(p): [sum(deaths(mix[(p, x)][0]) for x in FIRST), sum(deaths(sf[(p, x)]) for x in FIRST)] for p in PARENTS}
    by_stage = {}
    for w, d in (('mix', {k: mix[k][0] for k in keys}), ('safe', {k: sf[k] for k in keys})):
        for k in keys:
            for r in d[k]['stages']:
                o = by_stage.setdefault(str(r['stage']), {'mix': [0, 0, 0], 'safe': [0, 0, 0]})[w]      # lives lost, Bombs used, games lost
                o[0] += int(r['end']['deaths']) - int(r['start']['deaths'])
                o[1] += int(r['end']['bombs_used']) - int(r['start']['bombs_used'])
                o[2] += int(not r['cleared'])
    no87 = [pr for pr, k in zip(pairs, keys) if k[0] != 48700]
    ratio = Fraction(ls, lr)
    d = cl['mix'] - cl['safe']
    guard = all(v['mix'] - v['safe'] >= -2 for v in per.values())
    gate_ok = hand['gate_pass'] == hand['reached'] and not hand['gate_violations']
    ok = ratio <= Fraction(95, 100) and d >= 0 and rs[9750] < 1 and guard and not switch['wrong'] and gate_ok
    v = 'FALSIFIED' if ratio >= 1 or d <= -3 else 'SUPPORTED-if-genuine-replay-and-balance' if ok else 'INDETERMINATE'
    print(json.dumps({'games': len(keys), 'difficulty': 'h', 'lives_lost': {'mix': ls, 'safe': lr}, 'L': str(ratio), 'L_float': round(float(ratio), 6),
                      'bootstrap95': [round(float(rs[250]), 6), round(float(rs[9750]), 6)], 'clears': cl, 'D': d, 'per_lineage_clears': per,
                      'per_lineage_lives_lost': lost, 'guard_ok': guard, 'switch_stage_models': switch, 'handover_gate': hand, 'handover_gate_ok': gate_ok,
                      'by_stage_lives_bombs_gameslost': by_stage, 'also_meets_m190_bar_0.93': ratio <= Fraction(93, 100),
                      'without_48700_L': round(float(Fraction(sum(y[0] for y in no87), sum(y[1] for y in no87))), 6),
                      'decisions_mix': sum(mix[k][0]['decisions'] for k in keys),
                      'report_only_strict_rule_on_the_switch_free_comparator': {k: comparator_strict_rate(k) for k in ('h', 'l')},
                      'gated_here': ['L <= 0.95', 'bootstrap 95 % upper < 1.00', 'D >= 0', 'no lineage loses > 2 clears', 'per-stage switch', 'hand-over gate'],
                      'deferred_to_the_driver': ['genuineness of every clear', 'the lowest-seed clear replay', 'M161 stage-change balance'],
                      'verdict_by_numbers': v}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
