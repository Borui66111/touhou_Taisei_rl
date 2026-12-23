#!/usr/bin/env python3
"""M192 separate raw recount (stdlib only, no project import; committed before any counted game). Reads the raw game records: MIX's from M192's runner folders
(fanout/results/m192-main-20261223/*/main/mix/games, m192-rest-20261223/*/rest/mix/games) and SAFE-215's from M178's evidence (cp1/safe/games), Lunatic games
173192-173287 (first seeds step 6) x lineages 48500 / 48600 / 48700. Lives lost = the game's own death counter (last stage end - first stage start).
Also recounts THE SWITCH from the per-stage episode records of every MIX game: stages 1-5 must carry M182's MOVE model sha of that lineage and stage 6 M173's
SAFE-215 sha, with the shas taken from the model files themselves; and the hand-over into Stage 6 (deaths and Bombs used carried exactly, nothing the player holds
falls at the change).
Prints L (MIX / SAFE), D (one-credit clears; genuineness is the driver's), per lineage, per stage, the switch and hand-over counts, and the paired bootstrap
(10,000, random.Random(176), 97.5th / 2.5th)."""
import glob
import hashlib
import json
import pathlib
import random
import sys
from fractions import Fraction

RSI = pathlib.Path(__file__).resolve().parents[3]
FIRST = list(range(173192, 173288, 6))
PARENTS = (48500, 48600, 48700)
MOVE_MODEL = 'fanout/results/m182-fit-20261221/fit-{p}/fit/m182_move_of_{p}.pt'
SAFE_MODEL = 'fanout/results/m169-train-20261218/train-safe-{p}/m169_safe_of_{p}/cp1_model_phase215.pt'
CARRY = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze')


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


def stage_shas(g, f, p):
    """The model sha of every stage of one game, from the episode record the stage wrote next to the game file."""
    out = []
    for r in g['stages']:
        ep = f.parents[1] / r['row'] / g['cand'] / 'bomb' / f"{r['seed']}.json"
        out.append((int(r['stage']), json.loads(ep.read_text())['model_sha256'] if ep.exists() else f'MISSING {ep}'))
    return out


def main():
    mix = {**games('fanout/results/m192-main-20261223/*/main/mix/games/*_*.json')}
    for k, v in games('fanout/results/m192-rest-20261223/*/rest/mix/games/*_*.json').items():
        if k in mix:
            sys.exit(f'game delivered twice: {k}')
        mix[k] = v
    sf = {k: v[0] for k, v in games('evidence/m178_safe_base_fresh_20261219/cp1/safe/games/*_*.json').items()}
    keys = [(p, x) for x in FIRST for p in PARENTS]
    miss = [k for k in keys if k not in mix]
    if miss:
        print(json.dumps({'verdict_by_numbers': 'INCOMPLETE', 'missing': len(miss)}))
        return 1
    want = {p: {'move': sha256(RSI / MOVE_MODEL.format(p=p)), 'safe': sha256(RSI / SAFE_MODEL.format(p=p))} for p in PARENTS}
    switch, hand, hand_bad = {'right': 0, 'wrong': []}, {'reached': 0, 'clean': 0, 'bad': []}, []
    for p, x in keys:
        g, f = mix[(p, x)]
        for k, h in stage_shas(g, f, p):
            if h == want[p]['move' if k <= 5 else 'safe']:
                switch['right'] += 1
            else:
                switch['wrong'].append([p, x, k, h[:12]])
        rows = g['stages']
        if len(rows) >= 6:
            hand['reached'] += 1
            a, b = rows[4]['end'], rows[5]['start']
            bad = [c for c in CARRY if int(b[c]) < int(a[c])] + [c for c in ('deaths', 'bombs_used') if int(a[c]) != int(b[c])]
            hand['clean'] += not bad
            if bad:
                hand_bad.append([p, x, bad])
    hand['bad'] = hand_bad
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
    ok = ratio <= Fraction(95, 100) and d >= 0 and rs[9750] < 1 and guard and not switch['wrong'] and hand['clean'] == hand['reached']
    v = 'FALSIFIED' if ratio >= 1 or d <= -3 else 'SUPPORTED-if-genuine-and-replay' if ok else 'INDETERMINATE'
    print(json.dumps({'games': len(keys), 'lives_lost': {'mix': ls, 'safe': lr}, 'L': str(ratio), 'L_float': round(float(ratio), 6),
                      'bootstrap95': [round(float(rs[250]), 6), round(float(rs[9750]), 6)], 'clears': cl, 'D': d, 'per_lineage_clears': per,
                      'per_lineage_lives_lost': lost, 'guard_ok': guard, 'switch_stage_models': switch, 'handover_into_stage_6': hand,
                      'by_stage_lives_bombs_gameslost': by_stage, 'also_meets_m190_bar_0.93': ratio <= Fraction(93, 100),
                      'without_48700_L': round(float(Fraction(sum(y[0] for y in no87), sum(y[1] for y in no87))), 6),
                      'decisions_mix': sum(mix[k][0]['decisions'] for k in keys), 'verdict_by_numbers': v}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
