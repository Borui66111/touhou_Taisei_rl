#!/usr/bin/env python3
"""M203 independent raw recount (stdlib only, run with `python3 -I`; it imports NO project module).

It reads only committed files and recomputes, from scratch, everything M203's gating set and its verdict rest on, over
M195's **36 HELD-OUT** committed WGDB games -- the panel M199's three target cells were NOT fitted on:

  * the boss timeline of every stage from the committed run-length record, its coverage of [0, decisions], the boss
    activation RUNS and so the role of every boss-active stretch (run 0 = midboss, run 1 = boss, run k >= 2 = boss<k>),
    and the attack spans inside each run;
  * M196's hit model over M195's own committed `bomb.json` (HIT = an alive->not-alive transition, SAVED = a death bomb
    confirmed inside the 12-frame window, FREE = the closing-tail excess over `end.deaths - start.deaths`, FATAL = the
    rest);
  * the cell and the exposure in frames of every cell, the cell of every fatal and every saved hit, and whether every
    fatal hit lands in exactly one cell;
  * the read-only gate (every stage digest-equal by the pinned replay's own `equal` rows, the decision count equal to the
    committed game's and to the sum of the observer's per-stage counts, M161's balance clean, `unexplained` empty, the
    observed first boss-active frame equal to the committed `m97obs.boss_first_active_frame`);
  * THE FROZEN READING, applied from scratch: the share of Stage 5 + Stage 6 BOSS-SIDE fatal hits that falls in the three
    cells of the committed T-20261128-666 event, as an EXACT Fraction, against the 25 % and 10 % bars;
  * and, REPORT ONLY, the cells M199's own frozen selection rule would pick on these 36 games.

It then ASSERTS exactly the driver's gating set and verdict against the committed result.json.

Constants, from the game's own source and the pinned drivers: the death-bomb window is 12 frames (m150.WINDOW, M196's own
value); `phase_type` is the game's `AttackType + 1` (src/boss.h:42-50, patch 0001 snapshot_boss), so 3 / 4 / 5 are the
spell types and 0 means no current attack; 65535 (UINT16_MAX) is "this attack carries no spell info".

Usage: python3 -I evidence/m203_cells_oos_20261225/recount/raw_recount.py > evidence/m203_cells_oos_20261225/recount/raw_recount.json
"""
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parent
RSI = EV.parent.parent
M195 = RSI / 'evidence' / 'm195_wg_dbonly_20261224'
WINDOW = 12
SPELL_TYPES = (3, 4, 5)
TYPE_NAME = {0: 'none', 1: 'normal', 2: 'move', 3: 'spellcard', 4: 'survival_spell', 5: 'extra_spell'}
LATE = (5, 6)
TOP_N, MIN_FATAL, MIN_FRAMES, MIN_STOCK = 3, 3, 5_000, 2
PARENTS = (48500, 48600, 48700)
FIRSTS = list(range(173192, 173288, 6))
FIT_FIRSTS = (173192, 173198, 173204, 173210)


def read(p):
    return json.loads(pathlib.Path(p).read_text())


def queue():
    """M192's / M195's own queue: seed-group-major, the lineage order rotating every four groups."""
    return [(PARENTS[(i // 4 + k) % 3], FIRSTS[i]) for i in range(16) for k in range(3)]


def fitting():
    want = {(p, x) for x in FIT_FIRSTS for p in PARENTS}
    return [g for g in queue() if g in want]


def heldout():
    want = {(p, x) for x in FIT_FIRSTS for p in PARENTS}
    return [g for g in queue() if g not in want]


def m195_dir(p, first):
    """The committed sub-directory of M195's evidence that holds the WGDB game."""
    for sub in ('cp0/wgdb', 'cp1/wgdb', 'rest0/wgdb', 'rest1/wgdb'):
        f = M195 / sub / 'games' / f'{p}_{first}.json'
        if f.exists():
            return f, M195 / sub
    raise SystemExit(f'no committed M195 WGDB game {p}_{first}')


def side(base, game, row, ext):
    f = base / row['row'] / game['cand'] / 'bomb' / f"{row['seed']}.{ext}"
    return read(f) if f.exists() else None


# ----------------------------------------------------------------- the timeline, from a committed run-length record
def spans_of(runs, stage):
    out, k, prev = [], -1, False
    for r in runs:
        start, end, active, idx, ptype, sid, sact = (int(x) for x in r[:7])
        if active and not prev:
            k += 1
        prev = bool(active)
        if active:
            role = 'midboss' if k == 0 else 'boss' if k == 1 else f'boss{k}'
            out.append((start, end, {'key': f's{stage}:{role}:a{idx}', 'stage': stage, 'role': role, 'attack_index': idx, 'phase_type': ptype,
                                     'phase_type_name': TYPE_NAME.get(ptype, str(ptype)), 'spell_id': sid, 'spell': ptype in SPELL_TYPES,
                                     'boss_side': True}))
        else:
            out.append((start, end, {'key': f's{stage}:none:a-1', 'stage': stage, 'role': 'none', 'attack_index': -1, 'phase_type': 0,
                                     'phase_type_name': 'none', 'spell_id': -1, 'spell': False, 'boss_side': False}))
    return out


def covers(runs, decisions):
    at = 0
    for r in runs:
        if int(r[0]) != at or int(r[1]) < int(r[0]):
            return False
        at = int(r[1]) + 1
    return bool(runs) and at == int(decisions) + 1


def cell_at(spans, step):
    for s, e, c in spans:
        if s <= int(step) <= e:
            return c
    return None


def runs_count(runs):
    n, prev = 0, False
    for r in runs:
        if int(r[2]) and not prev:
            n += 1
        prev = bool(int(r[2]))
    return n


# ----------------------------------------------------------------- M196's hit model
def hits_of(bomb):
    out = []
    for q in bomb['life_losses']:
        i = int(q['step'])
        sv = [b for b in bomb['bombs']
              if i < int(b['step']) <= i + WINDOW and not b['alive'][0] and b['alive'][1] and int(b['bombs_used_delta']) > 0]
        out.append({'step': i, 'stock': int(q['stock_before']), 'saved': bool(sv)})
    return out


def split(unsaved, deaths):
    k = len(unsaved) - int(deaths)
    return (list(unsaved), []) if k <= 0 else (list(unsaved[:-k]), list(unsaved[-k:]))


# ----------------------------------------------------------------- the frozen rule
def rate(fatal, frames):
    return Fraction(int(fatal) * 10_000, int(frames)) if int(frames) else Fraction(0)


def select(cells):
    q = [dict(c, key=k, rate=rate(c['fatal'], c['frames'])) for k, c in cells.items()
         if int(c['fatal']) >= MIN_FATAL and int(c['frames']) >= MIN_FRAMES and c['role'] != 'none' and int(c['attack_index']) >= 0
         and int(c['stage']) in LATE]
    q.sort(key=lambda c: (-c['rate'], -int(c['fatal']), int(c['stage']), int(c['attack_index'])))
    return (tuple(c['key'] for c in q[:TOP_N]) if len(q) >= TOP_N else ()), q, len(q) >= TOP_N




# ----------------------------------------------------------------- M203: the held-out panel
TARGETS_EVENT = 'M203 target cells read from T-20261128-666'
SHARE_SUPPORTED, SHARE_FALSIFIED = Fraction(25, 100), Fraction(10, 100)


def target_cells_from_the_ledger():
    """The three cells under test, read from the committed ledger itself (the FIRST 'M199 target cells' event)."""
    for line in (RSI / 'trajectory' / 'events.jsonl').read_text().strip().split('\n'):
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith('M199 target cells'):
            return tuple(e['metrics']['target_cells']), e['event_id']
    raise SystemExit('no M199 target cells event in the committed ledger')


def recount():
    out = {'task': 'M203', 'games': [], 'problems': []}
    cells, gate = {}, {'digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True,
                       'unexplained_empty': True, 'timeline_partitions': True, 'm97obs_first_frame_equal': True}
    fatal_total = saved_total = free_total = 0
    for p, first in heldout():
        pre = EV / 'cp' / 'phase' / f'{p}_{first}'
        gf, base = m195_dir(p, first)
        if not pathlib.Path(f'{pre}.phase.json').exists() or not pathlib.Path(f'{pre}.json').exists():
            out['problems'].append(f'{p}_{first}: no committed observer record')
            continue
        game, phase, replay = read(gf), read(f'{pre}.phase.json'), read(f'{pre}.json')
        row = {'game': f'{p}_{first}', 'stages': [], 'fatal': 0, 'saved': 0, 'free': 0, 'unattributed': 0}
        eq = bool(replay.get('pass')) and all(all(x) for x in replay.get('equal', [])) and len(replay.get('equal', [])) == len(game['stages'])
        dec = int(replay.get('decisions', -1)) == int(game['decisions']) == sum(int(s['decisions']) for s in phase['stages'])
        gate['digest_equal'] &= eq
        gate['balance_clean'] &= not replay.get('balance', {}).get('failures')
        per_stage_ok = True
        for r in game['stages']:
            k = int(r['stage'])
            s = next((q for q in phase['stages'] if int(q['stage']) == k), None)
            if s is None:
                out['problems'].append(f'{p}_{first} stage {k}: no observer record')
                continue
            spans = spans_of(s['runs'], k)
            if not covers(s['runs'], int(s['decisions'])):
                gate['timeline_partitions'] = False
            if int(s['decisions']) != int(r['decisions']):
                per_stage_ok = False
            obs97 = side(base, game, r, 'm97obs.json') or {}
            if obs97.get('boss_first_active_frame') is not None and s.get('first_boss_active_logical_frame') is not None:
                gate['m97obs_first_frame_equal'] &= int(obs97['boss_first_active_frame']) == int(s['first_boss_active_logical_frame'])
            if r['account'].get('unexplained'):
                gate['unexplained_empty'] = False
            for a, b, c in spans:
                t = cells.setdefault(c['key'], {'stage': c['stage'], 'role': c['role'], 'attack_index': c['attack_index'], 'fatal': 0, 'saved': 0,
                                                'frames': 0, 'phase_type': c['phase_type'], 'phase_type_name': c['phase_type_name'],
                                                'spell_id': c['spell_id'], 'spell': c['spell']})
                t['frames'] += int(b) - int(a) + 1
            bomb = side(base, game, r, 'bomb.json')
            deaths = int(r['end']['deaths']) - int(r['start']['deaths'])
            hh = hits_of(bomb)
            unsaved = [x for x in hh if not x['saved']]
            saved = [x for x in hh if x['saved']]
            fatal, free = split(unsaved, deaths)
            if len(fatal) != deaths:
                out['problems'].append(f'{p}_{first} stage {k}: {len(unsaved)} unsaved hits, the engine charged {deaths}')
            if int(bomb['decisions']) != int(r['decisions']) or int(bomb['steps']) != int(r['decisions']):
                out['problems'].append(f'{p}_{first} stage {k}: bomb record decisions != stage decisions')
            fatal_total += len(fatal)
            saved_total += len(saved)
            free_total += len(free)
            row['fatal'] += len(fatal)
            row['saved'] += len(saved)
            row['free'] += len(free)
            for x in fatal:
                c = cell_at(spans, int(x['step']))
                if c is None or not 0 <= int(x['step']) < int(s['decisions']):
                    row['unattributed'] += 1
                    gate['every_fatal_hit_attributed'] = False
                    continue
                cells[c['key']]['fatal'] += 1
            for x in saved:
                c = cell_at(spans, int(x['step']))
                if c is not None and 0 <= int(x['step']) < int(s['decisions']):
                    cells[c['key']]['saved'] += 1
            row['stages'].append({'stage': k, 'decisions': int(s['decisions']), 'deaths': deaths, 'fatal': len(fatal), 'saved': len(saved),
                                  'free': len(free), 'boss_active_frames': int(s['boss_active_frames']), 'runs': runs_count(s['runs'])})
        gate['decisions_equal'] &= bool(dec and per_stage_ok)
        row['decisions'] = int(game['decisions'])
        out['games'].append(row)
    targets, ev = target_cells_from_the_ledger()
    late = {k: v for k, v in cells.items() if int(v['stage']) in LATE and v['role'] != 'none' and int(v['attack_index']) >= 0}
    tot = sum(int(v['fatal']) for v in late.values())
    got = sum(int(v['fatal']) for k, v in late.items() if k in set(targets))
    share = Fraction(got, tot) if tot else Fraction(0)
    would, ranked, enough = select(cells)
    complete = len(out['games']) == 36 and not out['problems']
    gate_ok = all(gate.values()) and complete and tot > 0
    verdict = ('INCOMPLETE' if not complete else
               'INDETERMINATE' if not gate_ok else
               'SUPPORTED' if share >= SHARE_SUPPORTED else
               'FALSIFIED' if share < SHARE_FALSIFIED else 'INDETERMINATE')
    out.update({'gate': gate, 'target_cells': list(targets), 'target_cells_event': ev,
                'in_target_fatal_hits': got, 'late_boss_side_fatal_hits': tot, 'share': str(share), 'share_float': float(share),
                'cells': {k: {**v, 'rate_per_10k': str(rate(v['fatal'], v['frames']))} for k, v in sorted(cells.items())},
                'would_select_out_of_sample': list(would), 'enough_cells_out_of_sample': enough,
                'ranked_qualifying': [{**{k: v for k, v in c.items() if k != 'rate'}, 'rate_per_10k': str(c['rate'])} for c in ranked],
                'fatal_hits': fatal_total, 'saved_hits': saved_total, 'free_tail_hits': free_total,
                'panel': [list(g) for g in heldout()], 'games_complete': complete, 'verdict': verdict})
    res = read(EV / 'result.json')
    out['driver_agrees'] = {
        'verdict': res['verdict'] == verdict,
        'share': str(res['share']) == str(share),
        'in_target_fatal_hits': int(res['in_target_fatal_hits']) == got,
        'late_boss_side_fatal_hits': int(res['late_boss_side_fatal_hits']) == tot,
        'target_cells': list(res['target_cells']) == list(targets),
        'fatal_hits': int(res['fatal_hits']) == fatal_total,
        'saved_hits': int(res['saved_hits']) == saved_total,
        'free_tail_hits': int(res['free_tail_hits']) == free_total,
        'cells_fatal': {k: int(v['fatal']) for k, v in res['cells'].items()} == {k: int(v['fatal']) for k, v in cells.items()},
        'cells_frames': {k: int(v['frames']) for k, v in res['cells'].items()} == {k: int(v['frames']) for k, v in cells.items()},
        'gate': {k: bool(v) for k, v in res['gate'].items()} == {k: bool(v) for k, v in gate.items()},
        'would_select_out_of_sample': list(res['would_select_out_of_sample']) == list(would),
        'panel': [list(g) for g in res['panel']] == [list(g) for g in heldout()]}
    out['driver_agrees']['all'] = all(v for k, v in out['driver_agrees'].items() if k != 'all')
    out['pass'] = bool(gate_ok and not out['problems'] and out['driver_agrees']['all'])
    return out


def main():
    print(json.dumps(recount(), indent=1, sort_keys=True, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
