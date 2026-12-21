#!/usr/bin/env python3
"""M179 CP1: a separate recount from the raw episode files (no project imports). Committed before any training number of M179 was read and before any CP1 game.

Reads cp1/{cp2,rest}/<row>/m179_<who>_of_<p>/learned/<seed>.json; value = cap if cleared else report.alive_frames; D = LATE-251 - SAFE-215 genuine clears; R = mean over
the three rows of mean(value LATE) / mean(value SAFE-215); lineage guard: LATE >= SAFE-215 - 3 clears in every lineage; hits per 1,000 decisions before / from decision
10,000 of the game. The replay condition is not part of this recount. Usage: python3 cp1_raw_recount.py [evidence dir]
"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
ROWS = {'s4h': (182632, 20000), 's5n': (182648, 30000), 's6e': (182664, 40000)}
ARM, REF = 'late251', 'safe215'
WHO, PARENTS = (REF, ARM), (48500, 48600, 48700)
clears, value, lin, split, bad, not_genuine = {}, {}, {p: {w: 0 for w in WHO} for p in PARENTS}, {}, [], 0
for g, (s0, cap) in ROWS.items():
    for w in WHO:
        vals, n, t = [], 0, [0, 0, 0, 0]
        for p in PARENTS:
            for s in range(s0, s0 + 16):
                f = [x for x in (D / 'cp1' / ph / g / f'm179_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                if len(f) != 1:
                    bad.append(f'{g} {w} {p} {s}: {len(f)} files')
                    continue
                e = json.loads(f[0].read_text())
                v = cap if e['cleared'] else int(e['report']['alive_frames'])
                if (e['cap'], int(e['value']), e['seed'], e['row'], e['task']) != (cap, v, s, g, 'M179'):
                    bad.append(f'{g} {w} {p} {s}: record')
                vals.append(Fraction(v))
                ok = bool(e['cleared'] and e['genuine'])
                n += ok
                lin[p][w] += ok
                not_genuine += int(bool(e['cleared'] and not e['genuine']))
                t[0] += min(e['decisions'], 10000)
                t[1] += max(0, e['decisions'] - 10000)
                t[2] += sum(1 for i, _ in e['killers'] if i < 10000)
                t[3] += sum(1 for i, _ in e['killers'] if i >= 10000)
        clears[(g, w)], value[(g, w)], split[(g, w)] = n, sum(vals, Fraction(0)) / len(vals) if vals else None, t
if bad:
    sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
d = sum(clears[(g, ARM)] - clears[(g, REF)] for g in ROWS)
r = sum(value[(g, ARM)] / value[(g, REF)] for g in ROWS) / len(ROWS)
guard = all(x[ARM] >= x[REF] - 3 for x in lin.values())
verdict = 'FALSIFIED' if d <= 0 or r <= 1 else 'SUPPORTED (if every clear is genuine and the replays pass)' if d >= 14 and r >= Fraction(104, 100) and guard else 'INDETERMINATE'
for g in ROWS:
    print(g, {w: clears[(g, w)] for w in WHO}, {w: float(value[(g, w)]) for w in WHO},
          {w: [round(1000 * a / b, 4) if b else None for a, b in ((split[(g, w)][2], split[(g, w)][0]), (split[(g, w)][3], split[(g, w)][1]))] for w in WHO})
print(json.dumps({'D': d, 'R': str(r), 'R_float': float(r), 'by_lineage': {str(p): x for p, x in lin.items()}, 'lineage_guard': guard, 'not_genuine_clears': not_genuine,
                  'verdict_by_numbers': verdict}))
