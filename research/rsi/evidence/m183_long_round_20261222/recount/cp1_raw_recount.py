#!/usr/bin/env python3
"""M183 CP1: a separate recount from the raw episode files (no project imports). Committed before any counted game of M183.

Reads cp1/{cp2,rest}/<row>/m183_<who>_of_<p>/learned/<seed>.json, who = base251 (X) | last287 | avg287. value = cap if cleared else report.alive_frames; genuine clear = cleared
and genuine; D = arm - X genuine clears; R = mean over the four panel rows of mean(value arm) / mean(value X); guard: arm >= X - 3 clears in every lineage; clean = D over the
lineages without a held-key label (counted here from train.json's per-lineage records and the base's own).
Primary last287: D >= 18, R >= 1.04, guard, clean > 0. Secondary avg287: the same with D >= 22. FALSIFIED D <= 2 or R < 1. The replay condition is not part of this recount.
Usage: python3 cp1_raw_recount.py [evidence dir]"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
RSI = pathlib.Path(__file__).resolve().parents[3]
PANEL = {'s3l': (173888, 20, 20000), 's4l': (173908, 20, 20000), 's5n': (173928, 20, 30000), 's5h': (173948, 20, 30000)}
ROWS = {**PANEL, 's6e': (173968, 16, 40000)}
X, LAST, AVG = 'base251', 'last287', 'avg287'
PARENTS = (48500, 48600, 48700)


def verdict(d, r, bar, lin, clean, not_genuine):
    if d <= 2 or r < 1:
        return 'FALSIFIED'
    ok = d >= bar and r >= Fraction(104, 100) and min(lin.values()) >= -3 and clean > 0 and not not_genuine
    return 'SUPPORTED (if the replays pass)' if ok else 'INDETERMINATE'


def main():
    E, bad = {}, []
    for g, (s0, n, cap) in ROWS.items():
        for w in (X, LAST, AVG):
            for p in PARENTS:
                for s in range(s0, s0 + n):
                    f = [x for x in (D / 'cp1' / ph / g / f'm183_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                    if len(f) != 1:
                        bad.append(f'{g} {w} {p} {s}: {len(f)} files')
                        continue
                    e = json.loads(f[0].read_text())
                    v = cap if e['cleared'] else int(e['report']['alive_frames'])
                    if (e['cap'], int(e['value']), e['seed'], e['row'], e['task'], e['cand']) != (cap, v, s, g, 'M183', f'm183_{w}_of_{p}'):
                        bad.append(f'{g} {w} {p} {s}: record')
                    E[(g, w, p, s)] = (bool(e['cleared'] and e['genuine']), v, bool(e['cleared'] and not e['genuine']), e['decisions'], e['killers'], int(e['report']['alive_frames']))
    if bad:
        sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
    held = {p for p in PARENTS if json.loads((D / 'train' / 'train.json').read_text())['per_lineage'][str(p)]['held_key']['held_key_labels']}
    base = json.loads((RSI / 'm183_base.json').read_text())['base']
    task = {'late251': 'm179_late_caps_20261221', 'safem251': 'm180_moving_labels_20261221'}[base]
    b = json.loads((RSI / 'evidence' / task / 'train' / 'train.json').read_text())
    per = b['amendment_a']['per_lineage'] if base == 'late251' else {p: r['held_key'] for p, r in b['per_lineage'].items()}
    held |= {int(p) for p, r in per.items() if r['held_key_labels']}
    cln = [p for p in PARENTS if p not in held]

    def clears(w, rows=PANEL, ps=PARENTS):
        return sum(x[0] for k, x in E.items() if k[1] == w and k[0] in rows and k[2] in ps)

    def mean(w, g, ps=PARENTS):
        v = [x[1] for k, x in E.items() if k[0] == g and k[1] == w and k[2] in ps]
        return Fraction(sum(v), len(v))

    def versus(a, c, ps=PARENTS):
        return clears(a, ps=ps) - clears(c, ps=ps), sum(mean(a, g, ps) / mean(c, g, ps) for g in PANEL) / len(PANEL)
    for name, arm, bar in (('primary', LAST, 18), ('secondary', AVG, 22)):
        d, r = versus(arm, X)
        lin = {p: clears(arm, ps=(p,)) - clears(X, ps=(p,)) for p in PARENTS}
        cd = versus(arm, X, cln)[0] if cln else 0
        ng = sum(x[2] for k, x in E.items() if k[1] in (arm, X) and k[0] in PANEL)
        print(name, arm, json.dumps({'clears': [clears(arm), clears(X)], 'D': d, 'R': str(r), 'R_float': round(float(r), 6), 'by_lineage': lin, 'clean_lineages': cln, 'clean_D': cd,
                                     'not_genuine': ng, 'by_row': {g: [clears(arm, (g,)), clears(X, (g,)), round(float(mean(arm, g) / mean(X, g)), 4)] for g in PANEL},
                                     'verdict_by_numbers': verdict(d, r, bar, lin, cd, ng)}))
    d, r = versus(AVG, LAST)
    print('AVG v LAST (report)', json.dumps({'D': d, 'R_float': round(float(r), 6)}))
    for w in (X, LAST, AVG):
        xs = [x for k, x in E.items() if k[1] == w and k[0] in PANEL]
        six = [x for k, x in E.items() if k[1] == w and k[0] == 's6e']
        n = [sum(min(x[3], 10000) for x in six), sum(max(0, x[3] - 10000) for x in six)]
        h = [sum(1 for x in six for i, _ in x[4] if (int(i) >= 10000) == late) for late in (False, True)]
        print(w, json.dumps({'games': len(xs), 'hits_per_1000_alive': round(1000 * sum(len(x[4]) for x in xs) / sum(x[5] for x in xs), 4), 's6e_clears': sum(x[0] for x in six),
                             's6e_hits_before_from_10k': h, 's6e_per_1000': [round(1000 * a / b, 4) if b else None for a, b in zip(h, n)]}))
    print('decisions', sum(x[3] for x in E.values()), 'games', len(E))


if __name__ == '__main__':
    main()
