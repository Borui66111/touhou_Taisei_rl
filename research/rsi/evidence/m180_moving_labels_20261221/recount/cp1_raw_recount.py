#!/usr/bin/env python3
"""M180 CP1: a separate recount from the raw episode files (no project imports). Written before any training phase and before any CP1 game of M179 or M180.

ARM = cp1/{cp2,rest}/<row>/m180_safem251_of_<p>/learned/<seed>.json; REF = M179's committed SAFE-215 episodes
fanout/results/m179-{cp1,rest}-20261221/*/{cp2,rest}/<row>/m179_safe215_of_<p>/learned/<seed>.json, or cp1/.../m180_safe215_of_<p> if they were played here.
value = cap if cleared else alive frames; D = genuine clears ARM - REF; R = mean over the three rows of mean(ARM) / mean(REF); guard = clears by lineage.
The replay condition is not part of this recount. Usage: python3 cp1_raw_recount.py [evidence dir]"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(__file__).resolve().parents[3] / 'fanout' / 'results'
ROWS = {'s4h': (182632, 20000), 's5n': (182648, 30000), 's6e': (182664, 40000)}
PARENTS = (48500, 48600, 48700)


def files(w, g, p, s):
    here = [x for x in (D / 'cp1' / ph / g / f'm180_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
    if w == 'safem251' or here:
        return here
    return [x for job in ('m179-cp1-20261221', 'm179-rest-20261221') for ph in ('cp2', 'rest') for x in (RES / job).glob(f'*/{ph}/{g}/m179_safe215_of_{p}/learned/{s}.json')]


bad, not_genuine, cl, val, lin = [], 0, {}, {}, {}
for g, (s0, cap) in ROWS.items():
    for w in ('safe215', 'safem251'):
        for p in PARENTS:
            for s in range(s0, s0 + 16):
                f = files(w, g, p, s)
                if len(f) != 1:
                    bad.append(f'{g} {w} {p} {s}: {len(f)} files')
                    continue
                e = json.loads(f[0].read_text())
                v = cap if e['cleared'] else int(e['report']['alive_frames'])
                if (e['cap'], int(e['value']), e['seed'], e['row']) != (cap, v, s, g):
                    bad.append(f'{g} {w} {p} {s}: record')
                val.setdefault((g, w), []).append(Fraction(v))
                k = int(bool(e['cleared'] and e['genuine']))
                cl[(g, w)] = cl.get((g, w), 0) + k
                lin[(p, w)] = lin.get((p, w), 0) + k
                not_genuine += int(bool(e['cleared'] and not e['genuine']))
if bad:
    sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
mean = {k: sum(v) / len(v) for k, v in val.items()}
d = sum(cl[(g, 'safem251')] - cl[(g, 'safe215')] for g in ROWS)
r = sum(mean[(g, 'safem251')] / mean[(g, 'safe215')] for g in ROWS) / len(ROWS)
guard = {str(p): lin[(p, 'safem251')] - lin[(p, 'safe215')] for p in PARENTS}
v = 'FALSIFIED' if d <= 0 or r <= 1 else 'SUPPORTED (if the replays pass)' if d >= 14 and r >= Fraction(104, 100) and min(guard.values()) >= -3 and not not_genuine else 'INDETERMINATE'
print(json.dumps({'clears': {f'{g}/{w}': n for (g, w), n in cl.items()}, 'D': d, 'R': float(r), 'guard': guard, 'not_genuine': not_genuine, 'verdict': v}, indent=1))
