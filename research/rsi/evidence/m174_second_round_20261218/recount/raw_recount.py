#!/usr/bin/env python3
"""M174 CP2: a separate recount from the raw episode files (no project imports). Written and committed before any CP2 game exists.

Reads cp2/{cp2,rest}/<row>/m174_<who>_of_<p>/learned/<seed>.json; value = cap if cleared else alive frames (the record's `value`, checked against
`cleared`, `cap` and report.alive_frames); D = SAFE-251 - SAFE-215 genuine clears; R = mean over the five rows of mean(value SAFE-251) / mean(value SAFE-215).
Prints the counts per row and arm, D, R (exact fraction and float). Usage: python3 raw_recount.py [evidence dir]
"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
ROWS = {'s3l': (178906, 20000), 's4l': (178922, 20000), 's5n': (178938, 30000), 's5h': (178954, 30000), 's6e': (178970, 40000)}
WHO, PARENTS = ('safe215', 'safe251'), (48500, 48600, 48700)
out, bad = {}, []
for g, (s0, cap) in ROWS.items():
    for w in WHO:
        vals, clears = [], 0
        for p in PARENTS:
            for s in range(s0, s0 + 16):
                f = [x for x in (D / 'cp2' / ph / g / f'm174_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                if len(f) != 1:
                    bad.append(f'{g} {w} {p} {s}: {len(f)} files')
                    continue
                e = json.loads(f[0].read_text())
                v = cap if e['cleared'] else int(e['report']['alive_frames'])
                if e['cap'] != cap or int(e['value']) != v or e['seed'] != s or e['row'] != g:
                    bad.append(f'{g} {w} {p} {s}: record')
                vals.append(Fraction(v))
                clears += int(bool(e['cleared'] and e['genuine']))
        out[(g, w)] = (clears, sum(vals, Fraction(0)) / len(vals) if vals else None)
if bad:
    sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
d = sum(out[(g, 'safe251')][0] - out[(g, 'safe215')][0] for g in ROWS)
r = sum(out[(g, 'safe251')][1] / out[(g, 'safe215')][1] for g in ROWS) / len(ROWS)
for g in ROWS:
    print(g, {w: out[(g, w)][0] for w in WHO}, {w: float(out[(g, w)][1]) for w in WHO})
print(json.dumps({'D': d, 'R': str(r), 'R_float': float(r), 'clears': {w: sum(out[(g, w)][0] for g in ROWS) for w in WHO}}))
