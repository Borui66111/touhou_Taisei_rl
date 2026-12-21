#!/usr/bin/env python3
"""M180 CP1: a separate recount from the raw episode files (no project imports). Rewritten for the supervisor's amendment B (T-20261128-608) before any game of
SAFE-M-251; the first version (T-20261128-599's rows) is in the git history.

ARM = cp1/{cp2,rest}/<row>/m180_safem251_of_<p>/learned/<seed>.json; REF = SAFE-215's episodes played by lane B: fanout/results/m181-*/*/{cp2,rest}/<row>/m181_safe215_of_<p>/learned/
on the five panel rows, m179-*/.../m179_safe215_of_<p> on the report row S6E.
value = cap if cleared else alive frames; D = genuine clears ARM - REF; R = mean over the five panel rows of mean(ARM) / mean(REF); guard = clears by lineage; clean = D over the
lineages without a held-key label, counted here from train.json's per-lineage records. The replay condition is not part of this recount.
Usage: python3 cp1_raw_recount.py [evidence dir]"""
import json
import pathlib
import sys
from fractions import Fraction

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(__file__).resolve().parents[3] / 'fanout' / 'results'
PANEL = {'s3l': (182776, 20000), 's4l': (182792, 20000), 's5e': (182808, 30000), 's5n': (182824, 30000), 's5h': (182840, 30000)}
ROWS = {**PANEL, 's6e': (182664, 40000)}
PARENTS = (48500, 48600, 48700)


def files(w, g, p, s):
    if w == 'safem251':
        return [x for x in (D / 'cp1' / ph / g / f'm180_{w}_of_{p}' / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
    t = 'm181' if g in PANEL else 'm179'
    return [x for ph in ('cp2', 'rest') for x in RES.glob(f'{t}-*/*/{ph}/{g}/{t}_{w}_of_{p}/learned/{s}.json')]


def verdict(d, r, guard, clean_d, not_genuine):
    if d <= 2 or r < 1:
        return 'FALSIFIED'
    ok = d >= 18 and r >= Fraction(104, 100) and min(guard.values()) >= -3 and clean_d > 0 and not not_genuine
    return 'SUPPORTED (if the replays pass)' if ok else 'INDETERMINATE'


def main():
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
                    if g in PANEL:
                        lin[(p, w)] = lin.get((p, w), 0) + k
                    not_genuine += int(bool(e['cleared'] and not e['genuine']))
    if bad:
        sys.exit('INCOMPLETE / mismatch:\n' + '\n'.join(bad[:20]))
    per = json.loads((D / 'train' / 'train.json').read_text())['per_lineage']
    clean = [p for p in PARENTS if per[str(p)]['held_key']['held_key_labels'] == 0]
    if not clean:
        sys.exit('no lineage without a held-key label')
    mean = {k: sum(v) / len(v) for k, v in val.items()}
    d = sum(cl[(g, 'safem251')] - cl[(g, 'safe215')] for g in PANEL)
    r = sum(mean[(g, 'safem251')] / mean[(g, 'safe215')] for g in PANEL) / len(PANEL)
    guard = {str(p): lin[(p, 'safem251')] - lin[(p, 'safe215')] for p in PARENTS}
    clean_d = sum(guard[str(p)] for p in clean)
    print(json.dumps({'clears': {f'{g}/{w}': n for (g, w), n in cl.items()}, 'D': d, 'R': float(r), 'guard': guard, 'clean_lineages': clean, 'clean_D': clean_d,
                      'not_genuine': not_genuine, 'verdict': verdict(d, r, guard, clean_d, not_genuine)}, indent=1))


if __name__ == '__main__':
    main()
