#!/usr/bin/env python3
"""M179 CP2: separate raw recount (no project imports; committed before any training number or game of M179 was read). From the raw game records cp2/cp1/games/*.json only: one-credit
clears, stages cleared histogram, lives lost by stage (the game's own counter), per lineage."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
GAMES = HERE.parent / 'cp2' / 'cp1' / 'games'
PARENTS = (48500, 48600, 48700)


def main():
    hist, lost, per, n = {}, {}, {str(p): 0 for p in PARENTS}, 0
    for x in range(182680, 182776, 6):
        for p in PARENTS:
            g = json.loads((GAMES / f'{p}_{x}.json').read_text())
            n += bool(g['one_credit_clear'])
            per[str(p)] += bool(g['one_credit_clear'])
            hist[g['stages_cleared']] = hist.get(g['stages_cleared'], 0) + 1
            for r in g['stages']:
                lost[r['stage']] = lost.get(r['stage'], 0) + r['end']['deaths'] - r['start']['deaths']
    print(json.dumps({'one_credit_clears': n, 'per_lineage': per, 'stages_cleared_histogram': dict(sorted(hist.items())), 'lives_lost_by_stage': dict(sorted(lost.items()))},
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
