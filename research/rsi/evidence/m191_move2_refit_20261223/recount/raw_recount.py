#!/usr/bin/env python3
"""M191 (copy of M182's recount with M191's seeds, folders, names and bars): separate recounts of G0, G1 and CP1 from the raw committed files (numpy only, no project
imports). Committed before the first data game.

 g0   fanout/results/m191-data-20261223/data-<p>/data/<row>/m191_base_of_<p>/learned/<seed>.{late.npz,json} (MOVE's games), rule of T-20261128-611: unsafe = alive, some free move (wall
      mask; first predicted hit none or > 30 frames, moving-laser times), the played one not free. p_hit = share of the hits at decision >= 10,000 with an unsafe decision among
      the last 30 alive decisions up to the hit; p_base = the same over disjoint blocks of 30 consecutive alive decisions >= 10,000 without a life loss in the block or the 30
      decisions after it, per row, weighted by the rows' share of the hits. PASS iff p_hit >= 0.40 and (p_hit - p_base) / (1 - p_base) >= 0.40.
 g1   + fanout/results/m191-fit-20261223/fit-<p>/fit/held_{base,move2}.npz (base = MOVE): held-out games (4th, 8th of each row and lineage), counting decisions (alive, some but not
      all allowed moves free); unsafe = the model's best move is not free. PASS iff move2 <= 0.75 x MOVE from decision 10,000 on and <= 1.05 x MOVE before.
 cp1  <evidence>/cp1/{cp2,rest}/<row>/m191_{move,move2}_of_<p>/learned/<seed>.json: D, R, guard (MOVE-2 v MOVE). The replay condition is not part of this recount.
Usage: python3 raw_recount.py g0|g1|cp1 [--results DIR] [--evidence DIR]"""
import argparse
import json
import pathlib
from fractions import Fraction

import numpy as np

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
FIRST = {48500: 200620, 48600: 200650, 48700: 200680}
ROWS = ['s5e'] * 5 + ['s5n'] * 8 + ['s5h'] * 5 + ['s6e'] * 8 + ['s6n'] * 4
HELD = [3, 8, 12, 16, 21, 25, 29]                                             # 4th game of every row, 8th of s5n and s6e
CP1 = {'s4l': (200710, 20000), 's5n': (200726, 30000), 's5h': (200742, 30000), 's6e': (200758, 40000)}


def game(res, p, i):
    f = res / 'm191-data-20261223' / f'data-{p}' / 'data' / ROWS[i] / f'm191_base_of_{p}' / 'learned' / str(FIRST[p] + i)
    z = np.load(f'{f}.late.npz')
    wall = np.unpackbits(z['mask'], axis=1)[:, :18] == 1
    ok = {w: wall & ~((z[w] >= 1) & (z[w] <= 30)) for w in ('new', 'old')}
    return z, wall, ok, json.loads(pathlib.Path(f'{f}.json').read_text())


def g0(res):
    out = {}
    for w in ('new', 'old'):
        hit, blk = {r: [] for r in set(ROWS)}, {r: [] for r in set(ROWS)}
        for p in P:
            for i in range(30):
                z, _, ok, e = game(res, p, i)
                alive = [bool(a) for a in z['alive']]
                bad = [a and bool(o.any()) and not o[m] for a, o, m in zip(alive, ok[w], z['move'])]
                loss = [k for k, _ in e['killers']]
                for k in loss:
                    if k >= 10000:
                        last = [j for j in range(k + 1) if alive[j]][-30:]
                        hit[ROWS[i]].append(any(bad[j] for j in last))
                j = 10000
                while j + 30 <= len(alive):
                    stop = [q for q in range(j, j + 30) if not alive[q] or any(q <= k <= q + 30 for k in loss)]
                    if stop:
                        j = stop[-1] + 1
                        continue
                    blk[ROWS[i]].append(any(bad[j:j + 30]))
                    j += 30
        n = sum(map(len, hit.values()))
        ph = Fraction(sum(map(sum, hit.values())), n)
        pb = sum(Fraction(len(hit[r]), n) * Fraction(sum(blk[r]), len(blk[r])) for r in hit if hit[r])
        cor = (ph - pb) / (1 - pb)
        out[w] = {'late_hits': n, 'hits_unsafe': sum(map(sum, hit.values())), 'blocks': sum(map(len, blk.values())), 'blocks_unsafe': sum(map(sum, blk.values())), 'p_hit': round(float(ph), 6),
                  'p_base': round(float(pb), 6), 'corrected': round(float(cor), 6), 'passes': ph >= Fraction(2, 5) and cor >= Fraction(2, 5)}
    print(json.dumps({'gate': 'G0', **out['new'], 'old_times_report': out['old'], 'verdict': 'PASS' if out['new']['passes'] else 'FALSIFIED'}))


def g1(res):
    t = {w: dict(counting=0, base=0, move2=0) for w in ('before', 'from')}
    for p in P:
        held = {a: np.load(res / 'm191-fit-20261223' / f'fit-{p}' / 'fit' / f'held_{a}.npz') for a in ('base', 'move2')}
        for i in HELD:
            z, wall, ok, _ = game(res, p, i)
            free, allowed = ok['new'].sum(1), wall.sum(1)
            c = np.flatnonzero(z['alive'] & (free > 0) & (free < allowed))
            for w, sel in (('before', c[c < 10000]), ('from', c[c >= 10000])):
                t[w]['counting'] += len(sel)
                for a in held:
                    m = held[a][f'move_{FIRST[p] + i}']
                    t[w][a] += sum(1 for j in sel if not ok['new'][j][m[j]])
    r = {w: {a: round(t[w][a] / t[w]['base'], 4) for a in ('move2',)} for w in t}
    good = Fraction(t['from']['move2'], t['from']['base']) <= Fraction(3, 4) and Fraction(t['before']['move2'], t['before']['base']) <= Fraction(21, 20)
    print(json.dumps({'gate': 'G1', 'counts': t, 'ratio_to_base': r, 'verdict': 'PASS' if good else 'FALSIFIED'}))


def cp1(ev):
    x, bad = {}, []
    for g, (s0, cap) in CP1.items():
        for w in ('move', 'move2'):
            for p in P:
                for s in range(s0, s0 + 16):
                    f = [q for q in (ev / 'cp1' / ph / g / f'm191_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if q.exists()]
                    if len(f) != 1:
                        bad.append(f'{g} {w} {p} {s}: {len(f)} files')
                        continue
                    e = json.loads(f[0].read_text())
                    v = cap if e['cleared'] else int(e['report']['alive_frames'])
                    if (e['task'], e['row'], e['seed'], e['cap'], e['value']) != ('M191', g, s, cap, v):
                        bad.append(f'{g} {w} {p} {s}: record')
                    x[(g, w, p, s)] = (bool(e['cleared'] and e['genuine']), v)
    if bad:
        raise SystemExit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
    won = lambda **k: sum(v[0] for q, v in x.items() if all(q[{'g': 0, 'w': 1, 'p': 2}[a]] == b for a, b in k.items()))      # noqa: E731
    val = lambda g, w: Fraction(sum(v[1] for q, v in x.items() if q[:2] == (g, w)), 48)                                       # noqa: E731
    d, r = won(w='move2') - won(w='move'), sum(val(g, 'move2') / val(g, 'move') for g in CP1) / 4
    lin = {p: won(w='move2', p=p) - won(w='move', p=p) for p in P}
    v = 'FALSIFIED' if d <= 2 or r < 1 else 'SUPPORTED (if every clear is genuine and the replays pass)' if d >= 15 and r >= Fraction(26, 25) and min(lin.values()) >= -3 else 'INDETERMINATE'
    print(json.dumps({'cp1_D': d, 'R': round(float(r), 6), 'by_lineage': lin, 'by_row': {g: [won(g=g, w='move2'), won(g=g, w='move'), round(float(val(g, 'move2') / val(g, 'move')), 4)] for g in CP1},
                      's6e_move2_clears': won(g='s6e', w='move2'), 'verdict_by_numbers': v}))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=['g0', 'g1', 'cp1'])
    a.add_argument('--results', type=pathlib.Path, default=HERE.parents[3] / 'fanout' / 'results')
    a.add_argument('--evidence', type=pathlib.Path, default=HERE.parents[1])
    a = a.parse_args()
    {'g0': lambda: g0(a.results), 'g1': lambda: g1(a.results), 'cp1': lambda: cp1(a.evidence)}[a.what]()
