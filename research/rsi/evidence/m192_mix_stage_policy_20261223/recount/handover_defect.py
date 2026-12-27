#!/usr/bin/env python3
"""Independent stdlib check of the supervisor's Cycle 163 ruling that T-20261128-645's hand-over clause is a DEFECTIVE CHECK (run with python3 -I).

It applies the driver's own hand-over rule -- every CARRY quantity that is smaller at the start of Stage 6 than at the end of Stage 5 -- to arms that
contain no stage switch at all (M178's committed SAFE-215 whole games, Lunatic AND Hard), and it checks the arithmetic of every `bomb_fragments` fall.
No project import. Usage: python3 -I recount/handover_defect.py [> checks/handover_defect.json]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.dirname(HERE)
RSI = os.path.dirname(os.path.dirname(EV))
SAFE = os.path.join(RSI, 'evidence', 'm178_safe_base_fresh_20261219', 'cp1', 'safe', 'games')
CARRY = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze', 'deaths', 'bombs_used')
EXACT = ('deaths', 'bombs_used')
FRAGMENTS_PER_BOMB = 400


def scan_arm(games, diff):
    out = {'games_reaching_stage_6': 0, 'flagged': 0, 'kinds': {}, 'stored_power_spans': [], 'bomb_fragment_rows': [], 'not_exact_games': 0,
           'balance_failure_games': None}
    for g in games:
        if diff is not None and g.get('diff') != diff:
            continue
        rows = g['stages']
        if len(rows) <= 5:
            continue
        out['games_reaching_stage_6'] += 1
        a, b = rows[4]['end'], rows[5]['start']
        lost = {k: [int(a[k]), int(b[k])] for k in CARRY if int(b[k]) < int(a[k])}
        if any(int(a[k]) != int(b[k]) for k in EXACT):
            out['not_exact_games'] += 1
        if not lost:
            continue
        out['flagged'] += 1
        for k in lost:
            out['kinds'][k] = out['kinds'].get(k, 0) + 1
        if 'stored_power' in lost:
            out['stored_power_spans'].append(lost['stored_power'][1] - lost['stored_power'][0])
        if 'bomb_fragments' in lost:
            out['bomb_fragment_rows'].append({'fragments': lost['bomb_fragments'], 'fragments_delta': lost['bomb_fragments'][1] - lost['bomb_fragments'][0],
                                              'bombs_before': int(a['bombs']), 'bombs_after': int(b['bombs'])})
    out['stored_power_spans'] = sorted(set(out['stored_power_spans']))
    return out


def main():
    safe = []
    for name in sorted(os.listdir(SAFE)):
        if name.endswith('.json') and not name.endswith('.replay.json'):
            with open(os.path.join(SAFE, name)) as fh:
                safe.append(json.load(fh))
    res = {'source': {'comparator_games': os.path.relpath(SAFE, RSI), 'mix_result': 'result.json'},
           'rule': 'driver handover(): a game is flagged iff any of %s is smaller at the start of Stage 6 than at the end of Stage 5' % (CARRY,),
           'safe215_comparator_lunatic_no_switch': scan_arm(safe, 'l'),
           'safe215_comparator_hard_no_switch': scan_arm(safe, 'h')}

    with open(os.path.join(EV, 'result.json')) as fh:
        mix = json.load(fh)['handover']
    rows, kinds, spans, bad_balance = [], {}, [], 0
    for f in mix['failures']:
        for k in f['fell']:
            kinds[k] = kinds.get(k, 0) + 1
        if f['balance_failures']:
            bad_balance += 1
        if 'stored_power' in f['fell']:
            spans.append(f['fell']['stored_power'][1] - f['fell']['stored_power'][0])
        if 'bomb_fragments' in f['fell']:
            rows.append({'fragments': f['fell']['bomb_fragments'], 'fragments_delta': f['fell']['bomb_fragments'][1] - f['fell']['bomb_fragments'][0],
                         'bombs_before': f['left_by_stage_5']['bombs'], 'bombs_after': f['carried_into_stage_6']['bombs']})
    res['mix'] = {'games_reaching_stage_6': mix['games_reaching_stage_6'], 'flagged': len(mix['failures']), 'kinds': kinds,
                  'stored_power_spans': sorted(set(spans)), 'bomb_fragment_rows': rows,
                  'not_exact_games': sum(1 for f in mix['failures'] if f['not_exact']), 'balance_failure_games': bad_balance}

    frags = res['mix']['bomb_fragment_rows'] + res['safe215_comparator_lunatic_no_switch']['bomb_fragment_rows'] \
        + res['safe215_comparator_hard_no_switch']['bomb_fragment_rows']
    res['every_bomb_fragment_fall_is_one_bomb_gained'] = all(r['fragments_delta'] == -FRAGMENTS_PER_BOMB and r['bombs_after'] == r['bombs_before'] + 1
                                                             for r in frags) and bool(frags)
    res['the_check_does_not_discriminate_the_composition'] = (
        res['safe215_comparator_lunatic_no_switch']['flagged'] > 0
        and res['safe215_comparator_lunatic_no_switch']['kinds'].get('stored_power', 0) >= res['mix']['kinds'].get('stored_power', 0))
    json.dump(res, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
