#!/usr/bin/env python3
"""M185: a separate recount of the swap from the raw committed episode records (stdlib only, no project imports). Committed before the first counted game.

Cells: move / base = M182's committed CP1 games (evidence/m182_late_refit_20261221/cp1/{cp2,rest}/<row>/m182_<w>_of_<p>/learned/<seed>.json);
       hybm / hybl = this task's games (evidence/m185_move_bomb_swap_20261222/{cp2,rest}/<row>/m185_<w>_of_<p>/learned/<seed>.json).
clear = cleared and genuine. rate = 1000 x (killer records + confirmed Bombs - Bombs that saved a hit) / alive frames, over the 192 games of a cell.
MOVES iff hybm - base >= 12 AND rate(hybm) <= 9/10 x rate(base) AND every hybrid clear genuine (the replay condition is not part of this recount);
BOMBS iff hybm - base <= 5 AND hybl - base >= 12; else MIXED.
Usage: python3 raw_recount.py [--m182 DIR] [--evidence DIR]"""
import argparse
import json
import pathlib
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
ROWS = {'s4l': (182680, 20000), 's5n': (182696, 30000), 's5h': (182712, 30000), 's6e': (182728, 40000)}


def one(root, task, w, g, p, s):
    f = [root / ph / g / f'{task}_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')]
    f = [x for x in f if x.exists()]
    if len(f) != 1:
        raise SystemExit(f'missing or twice: {task} {w} {g} {p} {s}')
    e = json.loads(f[0].read_text())
    if e['seed'] != s or e['row'] != g or e['cap'] != ROWS[g][1] or e['cand'] != f'{task}_{w}_of_{p}':
        raise SystemExit(f'record mismatch: {f[0]}')
    saved = sum(1 for a in e['window_anatomy'] if a['saved'])
    return {'clear': bool(e['cleared']) and bool(e['genuine']), 'cleared': bool(e['cleared']), 'genuine': bool(e['genuine']), 'alive': int(e['report']['alive_frames']),
            'hits': len(e['killers']), 'before': int(e['report']['bombs_used']) - saved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--m182', default=str(HERE.parents[2] / 'm182_late_refit_20261221' / 'cp1'))
    ap.add_argument('--evidence', default=str(HERE.parents[1]))
    a = ap.parse_args()
    src = {'move': (pathlib.Path(a.m182), 'm182'), 'base': (pathlib.Path(a.m182), 'm182'),
           'hybm': (pathlib.Path(a.evidence), 'm185'), 'hybl': (pathlib.Path(a.evidence), 'm185')}
    cells = {}
    for w, (root, task) in src.items():
        cells[w] = [one(root, task, w, g, p, s) for g, (first, _) in ROWS.items() for p in P for s in range(first, first + 16)]
    clears = {w: sum(x['clear'] for x in v) for w, v in cells.items()}
    rate = {w: Fraction(1000 * sum(x['hits'] + x['before'] for x in v), sum(x['alive'] for x in v)) for w, v in cells.items()}
    gen = all(x['genuine'] for w in ('hybm', 'hybl') for x in cells[w] if x['cleared'])
    dm, db = clears['hybm'] - clears['base'], clears['hybl'] - clears['base']
    moves = dm >= 12 and rate['hybm'] <= Fraction(9, 10) * rate['base'] and gen
    reading = 'MOVES (replay condition not checked here)' if moves else 'BOMBS' if dm <= 5 and db >= 12 else 'MIXED'
    print(json.dumps({'games': {w: len(v) for w, v in cells.items()}, 'clears': clears, 'D_M': dm, 'D_B': db,
                      'interaction': clears['move'] - clears['hybm'] - clears['hybl'] + clears['base'], 'rate': {w: float(r) for w, r in rate.items()},
                      'rate_hybm_over_base': float(rate['hybm'] / rate['base']), 'all_hybrid_clears_genuine': gen, 'reading': reading}, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
