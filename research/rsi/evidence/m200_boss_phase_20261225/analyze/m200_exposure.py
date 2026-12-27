#!/usr/bin/env python3
"""M200 per-cell EXPOSURE table (stdlib only, run with `python3 -I`; it imports NO project module). REPORT ONLY -- no gating quantity is computed here.

T-20261128-661's `limits` promise that the per-cell exposure in frames is reported beside every count so a RATE can be computed later. The verdict
(result.json, under the frozen reading) counts fatal hits per cell; this file divides those counts by the frames the arm actually spent in each cell, so a long
spell card that kills often because it is simply on screen for a long time can be told apart from a short attack that kills disproportionately.

Inputs, all committed: M200's own twelve observer records (cp1/phase/*.phase.json, the per-stage run-length boss timeline and its attack spans) and M200's
committed result.json (the attributed fatal and saved hits per cell). Nothing is re-replayed and no decision is spent.

Usage: python3 -I evidence/m200_boss_phase_20261225/analyze/m200_exposure.py > ../exposure.json
"""
import collections
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parent
TYPE_NAME = {0: 'none', 1: 'normal', 2: 'move', 3: 'spellcard', 4: 'survival_spell', 5: 'extra_spell'}
SPELL_TYPES = (3, 4, 5)
PANEL = [(p, x) for x in (173192, 173198, 173204, 173210) for p in (48500, 48600, 48700)]


def role_of(k):
    return 'midboss' if k == 0 else 'boss' if k == 1 else f'boss{k}'


def main():
    frames = collections.Counter()
    meta, none_frames = {}, collections.Counter()
    games = 0
    for p, x in PANEL:
        f = EV / 'cp1' / 'phase' / f'{p}_{x}.phase.json'
        if not f.exists():
            continue
        games += 1
        for s in json.loads(f.read_text())['stages']:
            stage, k, prev = int(s['stage']), -1, False
            for r in s['runs']:
                start, end, active, idx, ptype, sid, sact = (int(z) for z in r[:7])
                n = end - start + 1
                if active and not prev:
                    k += 1
                prev = bool(active)
                if not active:
                    none_frames[f's{stage}:none:a-1'] += n
                    continue
                key = f's{stage}:{role_of(k)}:a{idx}'
                frames[key] += n
                meta.setdefault(key, {'stage': stage, 'role': role_of(k), 'attack_index': idx, 'phase_type': ptype,
                                      'phase_type_name': TYPE_NAME.get(ptype, str(ptype)), 'spell': ptype in SPELL_TYPES,
                                      'spell_id': sid, 'spell_active_frames': 0})
                meta[key]['spell_active_frames'] += n if sact else 0
    res = json.loads((EV / 'result.json').read_text())
    fatal, saved = collections.Counter(), collections.Counter()
    for g in res['per_game']:
        for key, v in g['all_cells'].items():
            fatal[key] += int(v)
        for key, v in g['saved_cells'].items():
            saved[key] += int(v)
    rows = []
    for key in sorted(set(frames) | set(fatal) | set(saved) | set(none_frames)):
        n = int(frames.get(key, none_frames.get(key, 0)))
        fh = int(fatal.get(key, 0))
        rows.append({'cell': key, **meta.get(key, {'stage': int(key.split(':')[0][1:]), 'role': 'none', 'attack_index': -1, 'phase_type': 0,
                                                   'phase_type_name': 'none', 'spell': False, 'spell_id': -1, 'spell_active_frames': 0}),
                     'frames_over_12_games': n, 'fatal_hits': fh, 'saved_hits': int(saved.get(key, 0)),
                     'fatal_per_10k_frames': (round(float(Fraction(fh * 10000, n)), 2) if n else None),
                     'frames_per_fatal_hit': (round(float(Fraction(n, fh)), 1) if fh else None)})
    late = [r for r in rows if r['stage'] in (5, 6) and r['role'] != 'none']
    out = {'note': 'REPORT ONLY: exposure in frames beside the attributed hits. No gating quantity is computed here; the verdict is in result.json.',
           'games': games, 'cells': len(rows),
           'totals': {'boss_side_frames': sum(r['frames_over_12_games'] for r in rows if r['role'] != 'none'),
                      'none_frames': sum(r['frames_over_12_games'] for r in rows if r['role'] == 'none'),
                      'spell_frames': sum(r['frames_over_12_games'] for r in rows if r['spell']),
                      'fatal_hits': sum(r['fatal_hits'] for r in rows),
                      'fatal_hits_on_spells': sum(r['fatal_hits'] for r in rows if r['spell'])},
           'late_cells_by_fatal_hits': sorted(late, key=lambda r: (-r['fatal_hits'], r['cell']))[:15],
           'late_cells_by_rate_min_5000_frames': sorted([r for r in late if r['frames_over_12_games'] >= 5000 and r['fatal_hits']],
                                                        key=lambda r: (-(r['fatal_per_10k_frames'] or 0), r['cell']))[:15],
           'rows': rows}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
