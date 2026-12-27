#!/usr/bin/env python3
"""M198 independent raw recount (stdlib only, run with `python3 -I`; it imports NO project module).

It reads only committed files -- M198's observer records and replay records, and M192's own committed games -- and recomputes, from scratch:
  * per game and per stage: spawned / collected / lost / stranded counts for item types 6, 7, 9;
  * the reconciliation identity initial + spawned = collected + lost + stranded, per type and per stage;
  * the collected counts of types 7 and 9 against the pinned Account's `items_gone_at_a_gain` of the same stage of the COMMITTED game;
  * the read-only gate: every stage of every replay digest-equal (the pinned replay's own `equal` rows), the decision count equal to the committed game's and to
    the sum of the observer's per-stage counts, and M161's balance clean;
  * full-Bomb equivalents of the missed (lost) currency per game and their mean, under BOTH unit conventions;
  * the verdict under M198's preregistered reading.
It then ASSERTS exactly the driver's own gating set (GATING in m198_bomb_supply.py) against the driver's committed result.json, and reports -- never gates --
stranded currency, lost + stranded, type 6 (bomb voltage) and the per-stage / per-quartile split.

Unit constants, from the game's own source as quoted in whole_game.py (src/player.c, src/item.h:21-30): 500 fragment units = 1 Bomb; item type 6
(ITEM_BOMB_VOLTAGE) = 1 unit, 7 (ITEM_BOMB_FRAGMENT) = 100 units, 9 (ITEM_BOMB) = 500 units. The brief's 400-unit convention is reported beside them.

Usage: python3 -I evidence/m198_bomb_supply_20261224/recount/raw_recount.py [step0|cp1] > ...
"""
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parent
RSI = EV.parent.parent
M192 = RSI / 'evidence' / 'm192_mix_stage_policy_20261223'
UNITS = {'6': 1, '7': 100, '9': 500}
BOMB = 500
BRIEF_BOMB = 400
GATE = ('7', '9')
TYPES = ('6', '7', '9')
ACCOUNT = {'6': 'bomb_voltage', '7': 'bomb_fragment', '9': 'bomb'}
MIN_MEAN, FALS_MEAN = Fraction(1), Fraction(1, 2)
PANEL = [(p, x) for x in (173192, 173198, 173204, 173210) for p in (48500, 48600, 48700)]


def committed_game(p, first):
    for sub in ('cp1/mix', 'rest/mix'):
        f = M192 / sub / 'games' / f'{p}_{first}.json'
        if f.exists():
            return json.loads(f.read_text())
    raise SystemExit(f'no committed M192 game {p}_{first}')


def one(prefix, p, first):
    supply = json.loads(pathlib.Path(f'{prefix}.supply.json').read_text())
    replay = json.loads(pathlib.Path(f'{prefix}.json').read_text())
    game = committed_game(p, first)
    tot = {k: {t: 0 for t in TYPES} for k in ('initial', 'spawned', 'collected', 'lost', 'stranded')}
    recon, acc_ok, stages = True, True, []
    acc = {int(r['stage']): r['account']['items_gone_at_a_gain'] for r in game['stages']}
    for s in supply['stages']:
        k = int(s['stage'])
        for key in tot:
            for t in TYPES:
                tot[key][t] += int(s[key].get(t, 0))
        ok = {t: int(s['initial'].get(t, 0)) + int(s['spawned'].get(t, 0))
              == int(s['collected'].get(t, 0)) + int(s['lost'].get(t, 0)) + int(s['stranded'].get(t, 0)) for t in TYPES}
        same = {t: int(s['collected'].get(t, 0)) == int(acc.get(k, {}).get(ACCOUNT[t], 0)) for t in GATE}
        recon = recon and all(ok.values())
        acc_ok = acc_ok and all(same.values())
        stages.append({'stage': k, 'seed': int(s['seed']), 'decisions': int(s['decisions']),
                       **{key: {t: int(s[key].get(t, 0)) for t in TYPES} for key in tot},
                       'identity': ok, 'collected_equals_account': same})
    lost_u = sum(UNITS[t] * tot['lost'][t] for t in GATE)
    strand_u = sum(UNITS[t] * tot['stranded'][t] for t in GATE)
    eq = (bool(replay.get('pass')) and len(replay.get('equal', [])) == len(game['stages'])
          and all(all(x) for x in replay.get('equal', [])))
    dec = int(replay.get('decisions', -1)) == int(game['decisions']) == sum(int(s['decisions']) for s in supply['stages'])
    return {'lineage': p, 'first_seed': first, 'stages': stages, 'totals': tot,
            'missed_units': lost_u, 'missed_equivalents': Fraction(lost_u, BOMB), 'missed_equivalents_brief_400': Fraction(lost_u, BRIEF_BOMB),
            'stranded_equivalents': Fraction(strand_u, BOMB), 'lost_plus_stranded_equivalents': Fraction(lost_u + strand_u, BOMB),
            'collected_units': sum(UNITS[t] * tot['collected'][t] for t in GATE),
            'type_6_bomb_voltage': {k: tot[k]['6'] for k in tot},
            'reconciliation': recon, 'collected_equals_account': acc_ok,
            'spawned_nonzero_gate_types': sum(tot['spawned'][t] for t in GATE) > 0,
            'digest_equal': eq, 'decisions_equal': dec, 'balance_clean': not replay.get('balance', {}).get('failures')}


def quartiles(games, supplies):
    out = {str(q): {'spawn': 0, 'collect': 0, 'lost': 0} for q in (1, 2, 3, 4)}
    for s in supplies:
        for st in s['stages']:
            n = int(st['decisions'])
            for row in st['events']:
                q = min(4, 1 + (4 * int(row[0])) // n) if n else 1
                out[str(q)][row[2]] += 1
    return out


def main(phase):
    if phase == 'step0':
        prefixes = [(EV / 'checks' / 'supply' / f'{PANEL[0][0]}_{PANEL[0][1]}', *PANEL[0])]
    else:
        prefixes = [(EV / 'cp1' / 'supply' / f'{p}_{x}', p, x) for p, x in PANEL]
    per, supplies, missing = [], [], []
    for pre, p, x in prefixes:
        if not (pathlib.Path(f'{pre}.supply.json').exists() and pathlib.Path(f'{pre}.json').exists()):
            missing.append([p, x])
            continue
        per.append(one(pre, p, x))
        supplies.append(json.loads(pathlib.Path(f'{pre}.supply.json').read_text()))
    n = len(per)
    gate = {'read_only_digest_equal': all(g['digest_equal'] for g in per), 'decisions_equal': all(g['decisions_equal'] for g in per),
            'balance_clean': all(g['balance_clean'] for g in per), 'reconciliation': all(g['reconciliation'] for g in per),
            'games_complete': n == len(prefixes) and not missing}
    mean = sum((g['missed_equivalents'] for g in per), Fraction(0)) / n if n else Fraction(0)
    clean = all(gate.values())
    verdict = 'INDETERMINATE'
    if clean:
        verdict = 'SUPPORTED' if mean >= MIN_MEAN else 'FALSIFIED' if mean < FALS_MEAN else 'INDETERMINATE'
    out = {'phase': phase, 'games': n, 'missing': missing, 'gate': gate, 'gate_clean': clean,
           'mean_missed_equivalents': str(mean), 'mean_missed_equivalents_float': round(float(mean), 4),
           'mean_missed_equivalents_brief_400': str(sum((g['missed_equivalents_brief_400'] for g in per), Fraction(0)) / n if n else 0),
           'verdict': verdict, 'thresholds': {'supported_at_least': str(MIN_MEAN), 'falsified_below': str(FALS_MEAN), 'units_per_bomb': BOMB},
           'report_only': {
               'mean_stranded_equivalents': str(sum((g['stranded_equivalents'] for g in per), Fraction(0)) / n if n else 0),
               'mean_lost_plus_stranded_equivalents': str(sum((g['lost_plus_stranded_equivalents'] for g in per), Fraction(0)) / n if n else 0),
               'mean_collected_units': str(Fraction(sum(g['collected_units'] for g in per), n) if n else 0),
               'type_6_bomb_voltage_totals': {k: sum(g['type_6_bomb_voltage'][k] for g in per) for k in ('initial', 'spawned', 'collected', 'lost', 'stranded')},
               'type_6_lost_bombs_per_game': str(Fraction(sum(g['type_6_bomb_voltage']['lost'] for g in per), BOMB * n) if n else 0),
               'by_quartile_gate_types': quartiles(per, supplies),
               'collected_equals_account_all_games': all(g['collected_equals_account'] for g in per),
               'per_game_missed_equivalents': {f"{g['lineage']}_{g['first_seed']}": str(g['missed_equivalents']) for g in per}},
           'per_game': [{k: (str(v) if isinstance(v, Fraction) else v) for k, v in g.items() if k != 'stages'} for g in per],
           'per_stage': {f"{g['lineage']}_{g['first_seed']}": g['stages'] for g in per}}
    # assert exactly the driver's gating set against its committed result (cp1) or checks (step0)
    f = EV / ('result.json' if phase == 'cp1' else 'checks/checks.json')
    if f.exists():
        d = json.loads(f.read_text())
        if phase == 'cp1':
            drv = {'verdict': d['verdict'], 'mean': str(d['rule']['mean_missed_equivalents']), 'gating': d['rule']['gating_checks']}
            out['driver_agrees'] = {'verdict': drv['verdict'] == verdict, 'mean': drv['mean'] == str(mean),
                                    'gating_set': sorted(drv['gating']) == sorted(list(gate) + ['mean_missed_equivalents']),
                                    'conditions': all(bool(d['rule']['conditions'][k]) == bool(v) for k, v in gate.items())}
        else:
            c = d['conditions']
            out['driver_agrees'] = {k: bool(c.get(k)) == bool(v) for k, v in gate.items() if k in c}
            out['driver_agrees']['reconciliation'] = bool(c['reconciliation']) == bool(gate['reconciliation'])
            out['driver_agrees']['collected_equals_account'] = bool(c['collected_equals_account']) == all(g['collected_equals_account'] for g in per)
        out['driver_agrees']['all'] = all(out['driver_agrees'].values())
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0 if (not missing and clean) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'cp1'))
