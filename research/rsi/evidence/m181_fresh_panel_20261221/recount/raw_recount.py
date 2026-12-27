#!/usr/bin/env python3
"""M181: a separate recount from the raw episode files (no project imports). Committed before any counted game of M181.

Reads games/{cp2,rest}/<row>/m181_<who>_of_<p>/learned/<seed>.json. value = cap if cleared else report.alive_frames; genuine clear = cleared and genuine;
D = arm - SAFE-215 genuine clears; R = mean over the five rows of mean(value arm) / mean(value SAFE-215); lineage guard: arm >= SAFE-215 - 3 clears in every lineage.
Primary LATE-251: D >= 18, R >= 1.04, guard, D > 0 over 48600 + 48700; FALSIFIED D <= 2 or R < 1. Secondary SAFE-251: D >= 22, no clean-lineage condition.
The replay condition is not part of this recount. Usage: python3 raw_recount.py [evidence dir]
"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
ROWS = {'s3l': (182776, 20000), 's4l': (182792, 20000), 's5e': (182808, 30000), 's5n': (182824, 30000), 's5h': (182840, 30000)}
REF, LATE, S251 = 'safe215', 'late251', 'safe251'
PARENTS = (48500, 48600, 48700)
E, bad = {}, []


def read(g, w, p, s, cap):
    f = [x for x in (D / 'games' / ph / g / f'm181_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
    if len(f) != 1:
        bad.append(f'{g} {w} {p} {s}: {len(f)} files')
        return
    e = json.loads(f[0].read_text())
    v = cap if e['cleared'] else int(e['report']['alive_frames'])
    if (e['cap'], int(e['value']), e['seed'], e['row'], e['task']) != (cap, v, s, g, 'M181'):
        bad.append(f'{g} {w} {p} {s}: record')
    E[(g, w, p, s)] = (bool(e['cleared'] and e['genuine']), v, bool(e['cleared'] and not e['genuine']), e['decisions'], e['killers'], int(e['report']['alive_frames']))


for g, (s0, cap) in ROWS.items():
    for w in (REF, LATE, S251):
        for p in PARENTS:
            for s in range(s0, s0 + 16):
                read(g, w, p, s, cap)
for p in PARENTS:
    for s in range(182664, 182680):
        read('s6e', S251, p, s, 40000)
if bad:
    sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))


def clears(w, rows=ROWS, ps=PARENTS):
    return sum(x[0] for k, x in E.items() if k[1] == w and k[0] in rows and k[2] in ps)


def mean(w, g, ps=PARENTS):
    v = [x[1] for k, x in E.items() if k[0] == g and k[1] == w and k[2] in ps]
    return Fraction(sum(v), len(v))


def versus(a, b, ps=PARENTS):
    return clears(a, ps=ps) - clears(b, ps=ps), sum(mean(a, g, ps) / mean(b, g, ps) for g in ROWS) / len(ROWS)


verdicts = {}
for name, arm, bar in (('primary', LATE, 18), ('secondary', S251, 22)):
    d, r = versus(arm, REF)
    lin = {p: clears(arm, ps=(p,)) - clears(REF, ps=(p,)) for p in PARENTS}
    clean, rclean = versus(arm, REF, PARENTS[1:])
    ok = d >= bar and r >= Fraction(104, 100) and min(lin.values()) >= -3 and (arm != LATE or clean > 0)
    verdicts[name] = 'FALSIFIED' if d <= 2 or r < 1 else 'SUPPORTED (if every clear is genuine and the replays pass)' if ok else 'INDETERMINATE'
    print(name, arm, json.dumps({'clears': [clears(arm), clears(REF)], 'D': d, 'R': str(r), 'R_float': round(float(r), 6), 'by_lineage': lin, 'without_48500': [clean, round(float(rclean), 6)],
                                 'by_row': {g: [clears(arm, (g,)), clears(REF, (g,)), round(float(mean(arm, g) / mean(REF, g)), 4)] for g in ROWS}, 'verdict_by_numbers': verdicts[name]}))
d, r = versus(LATE, S251)
print('attribution LATE-251 v SAFE-251 (report)', json.dumps({'D': d, 'R_float': round(float(r), 6)}))
for w in (REF, LATE, S251):
    xs = [x for k, x in E.items() if k[1] == w and k[0] in ROWS]
    print(w, json.dumps({'games': len(xs), 'hits_per_1000_alive': round(1000 * sum(len(x[4]) for x in xs) / sum(x[5] for x in xs), 4), 'not_genuine_clears': sum(x[2] for x in xs)}))
xs = [x for k, x in E.items() if k[0] == 's6e']
n = [sum(min(x[3], 10000) for x in xs), sum(max(0, x[3] - 10000) for x in xs)]
h = [sum(1 for x in xs for i, _ in x[4] if (i >= 10000) == late) for late in (False, True)]
print('s6e safe251 (report)', json.dumps({'clears': sum(x[0] for x in xs), 'hits_before_from_10k': h, 'per_1000': [round(1000 * a / b, 4) if b else None for a, b in zip(h, n)]}))
print('decisions', sum(x[3] for x in E.values()), 'games', len(E))
