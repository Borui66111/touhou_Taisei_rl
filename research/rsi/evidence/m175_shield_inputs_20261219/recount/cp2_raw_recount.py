#!/usr/bin/env python3
"""M175 CP2: a separate recount from the raw episode files (no project imports). Written and committed before any CP1 number was read and before any CP2 game.

Reads cp2/{cp2,rest}/<row>/m175_<who>_of_<p>/learned/<seed>.json; value = cap if cleared else alive frames (the record's `value`, checked against
`cleared`, `cap` and report.alive_frames); D = SAFE-L-251 - SAFE-251 genuine clears; R = mean over the five rows of mean(value SAFE-L-251) / mean(value SAFE-251).
Rows and seeds as preregistered (T-20261128-584). Prints the counts per row and arm, D, R (exact fraction and float), and the verdict by the preregistered numbers
(the replay condition is not part of this recount). Usage: python3 cp2_raw_recount.py [evidence dir]
"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
ROWS = {'s4h': (182552, 20000), 's5e': (182568, 30000), 's5n': (182584, 30000), 's5h': (182600, 30000), 's6e': (182616, 40000)}
ARM, REF = 'safel251', 'safe251'
WHO, PARENTS = (REF, ARM), (48500, 48600, 48700)
out, bad, not_genuine = {}, [], 0
for g, (s0, cap) in ROWS.items():
    for w in WHO:
        vals, clears = [], 0
        for p in PARENTS:
            for s in range(s0, s0 + 16):
                f = [x for x in (D / 'cp2' / ph / g / f'm175_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                if len(f) != 1:
                    bad.append(f'{g} {w} {p} {s}: {len(f)} files')
                    continue
                e = json.loads(f[0].read_text())
                v = cap if e['cleared'] else int(e['report']['alive_frames'])
                if e['cap'] != cap or int(e['value']) != v or e['seed'] != s or e['row'] != g or e['task'] != 'M175':
                    bad.append(f'{g} {w} {p} {s}: record')
                vals.append(Fraction(v))
                clears += int(bool(e['cleared'] and e['genuine']))
                not_genuine += int(bool(e['cleared'] and not e['genuine']))
        out[(g, w)] = (clears, sum(vals, Fraction(0)) / len(vals) if vals else None)
if bad:
    sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
d = sum(out[(g, ARM)][0] - out[(g, REF)][0] for g in ROWS)
r = sum(out[(g, ARM)][1] / out[(g, REF)][1] for g in ROWS) / len(ROWS)
verdict = 'FALSIFIED' if d <= 2 or r < 1 else 'SUPPORTED (if every clear genuine and the replays pass)' if d >= 16 and r >= Fraction(104, 100) else 'INDETERMINATE'
for g in ROWS:
    print(g, {w: out[(g, w)][0] for w in WHO}, {w: float(out[(g, w)][1]) for w in WHO})
print(json.dumps({'D': d, 'R': str(r), 'R_float': float(r), 'clears': {w: sum(out[(g, w)][0] for g in ROWS) for w in WHO}, 'not_genuine_clears': not_genuine,
                  'verdict_by_numbers': verdict}))
