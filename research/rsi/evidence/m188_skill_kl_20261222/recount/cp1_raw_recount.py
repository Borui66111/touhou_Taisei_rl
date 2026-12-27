#!/usr/bin/env python3
"""M188 CP1: a separate recount from the raw committed episode records (stdlib only, no project imports). Committed before the first counted game.

Games: MOVE-K = evidence/m188_skill_kl_20261222/cp1/{cp2,rest}/<row>/m188_movek_of_<p>/learned/<seed>.json;
       M187's committed MOVE / HYB-M = evidence/m187_fresh_hybrid_20261222/{cp2,rest}/<row>/m187_<move|hybm>_of_<p>/learned/<seed>.json; 16 seeds x 3 lineages per row.
clear = cleared and genuine; value = cap if cleared else alive frames (recomputed here from the record, and checked against the record's own `value`).
D = clears(movek) - clears(move) of 192; R = mean over the four rows of (sum of movek values / sum of move values); lineage guard: movek >= move - 3 clears per lineage.
SUPPORTED iff D >= 18 AND R >= 26/25 AND the guard holds AND every MOVE-K clear genuine (the replay condition is not part of this recount);
FALSIFIED iff D <= 2 OR R < 1; else INDETERMINATE.   Report: MOVE-K v HYB-M, "matches HYB-M" iff D >= -6; S6E clears; rate = 1000 x (killer records + Bombs - Bombs
that saved a hit) / alive frames.
Usage: python3 cp1_raw_recount.py [--evidence DIR] [--m187 DIR]"""
import argparse
import json
import pathlib
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
ROWS = {'s4l': (190620, 20000), 's5n': (190636, 30000), 's5h': (190652, 30000), 's6e': (190668, 40000)}
SOURCE = {'movek': ('M188', 'm188'), 'move': ('M187', 'm187'), 'hybm': ('M187', 'm187')}


def one(root, w, g, p, s):
    task, pre = SOURCE[w]
    c = f'{pre}_{w}_of_{p}'
    f = [x for x in (root / ph / g / c / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
    if len(f) != 1:
        raise SystemExit(f'missing or twice: {w} {g} {p} {s}')
    e = json.loads(f[0].read_text())
    cap = ROWS[g][1]
    if e['task'] != task or e['seed'] != s or e['row'] != g or e['cap'] != cap or e['cand'] != c:
        raise SystemExit(f'record mismatch: {f[0]}')
    value = cap if e['cleared'] else int(e['report']['alive_frames'])
    if int(e['value']) != value:
        raise SystemExit(f'value mismatch: {f[0]}')
    saved = sum(1 for a in e['window_anatomy'] if a['saved'])
    return {'g': g, 'p': p, 's': s, 'clear': bool(e['cleared']) and bool(e['genuine']), 'cleared': bool(e['cleared']), 'genuine': bool(e['genuine']), 'value': value,
            'alive': int(e['report']['alive_frames']), 'hits': len(e['killers']), 'before': int(e['report']['bombs_used']) - saved}


def contrast(games, a, b):
    rows = {}
    for g in ROWS:
        va, vb = (sum(x['value'] for x in games[w] if x['g'] == g) for w in (a, b))
        rows[g] = {'D': sum(x['clear'] for x in games[a] if x['g'] == g) - sum(x['clear'] for x in games[b] if x['g'] == g), 'ratio': Fraction(va, vb)}
    lin = {str(p): sum(x['clear'] for x in games[a] if x['p'] == p) - sum(x['clear'] for x in games[b] if x['p'] == p) for p in P}
    return {'D': sum(r['D'] for r in rows.values()), 'R': sum(r['ratio'] for r in rows.values()) / len(rows), 'D_by_row': {g: r['D'] for g, r in rows.items()},
            'D_by_lineage': lin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evidence', default=str(HERE.parents[1] / 'cp1'))
    ap.add_argument('--m187', default=str(HERE.parents[2] / 'm187_fresh_hybrid_20261222'))
    a = ap.parse_args()
    roots = {'movek': pathlib.Path(a.evidence), 'move': pathlib.Path(a.m187), 'hybm': pathlib.Path(a.m187)}
    games = {w: [one(roots[w], w, g, p, s) for g, (first, _) in ROWS.items() for p in P for s in range(first, first + 16)] for w in SOURCE}
    clears = {w: sum(x['clear'] for x in v) for w, v in games.items()}
    gen = all(x['genuine'] for x in games['movek'] if x['cleared'])
    m = contrast(games, 'movek', 'move')
    guard = all(d >= -3 for d in m['D_by_lineage'].values())
    if m['D'] <= 2 or m['R'] < 1:
        verdict = 'FALSIFIED'
    elif m['D'] >= 18 and m['R'] >= Fraction(26, 25) and guard and gen:
        verdict = 'SUPPORTED (replay condition not checked here)'
    else:
        verdict = 'INDETERMINATE'
    h = contrast(games, 'movek', 'hybm')
    rate = {w: float(Fraction(1000 * sum(x['hits'] + x['before'] for x in v), sum(x['alive'] for x in v))) for w, v in games.items()}
    out = {'games': {w: len(v) for w, v in games.items()}, 'clears': clears, 'primary_movek_v_move': {**m, 'R': float(m['R'])}, 'lineage_guard': guard,
           'all_movek_clears_genuine': gen, 'verdict': verdict, 'report_movek_v_hybm': {**h, 'R': float(h['R'])}, 'matches_hybm': h['D'] >= -6,
           's6e_clears': {w: sum(x['clear'] for x in v if x['g'] == 's6e') for w, v in games.items()}, 'rate': rate}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
