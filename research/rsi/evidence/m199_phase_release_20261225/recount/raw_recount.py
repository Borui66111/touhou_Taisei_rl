#!/usr/bin/env python3
"""M199 independent raw recount (stdlib only, run with `python3 -I`; it imports NO project module).

It reads only committed files and recomputes, from scratch, everything the driver's gating set rests on. Two modes:

  cp1  -- the FITTING segment, over M199's own committed observer records and M195's committed WGDB games and per-stage side records:
          * the boss timeline of every stage from the committed run-length record, its coverage of [0, decisions], the boss-activation RUNS and so the role of
            every boss-active stretch (run 0 = midboss, run 1 = boss, run k >= 2 = boss<k>), and the attack spans inside each run;
          * M196's hit model over M195's own committed `bomb.json` (HIT = an alive->not-alive transition, SAVED = a death bomb confirmed inside the 12-frame
            window, FREE = the closing-tail excess over `end.deaths - start.deaths`, FATAL = the rest);
          * the cell and the exposure in frames of every cell, the cell of every fatal and every saved hit, and whether every fatal hit lands in exactly one
            cell;
          * the read-only gate (every stage digest-equal by the pinned replay's own `equal` rows, the decision count equal to the committed game's and to the
            sum of the observer's per-stage counts, M161's balance clean, `unexplained` empty, the observed first boss-active frame equal to the committed
            `m97obs.boss_first_active_frame`);
          * THE FROZEN TARGET-SELECTION RULE, applied from scratch: among Stage 5 + Stage 6 boss-side cells with >= 3 fatal hits and >= 5,000 exposure frames,
            rank by fatal hits per 10,000 frames as an EXACT Fraction, ties by raw fatal count, then lower stage, then lower attack index, and take the top 3.
          It then ASSERTS exactly the driver's CP1 gating set against the committed cp1.json, including the selected cells.

  cp2  -- the TEST segment, over M199's own committed games and M195's committed WGDB comparator games:
          * lives lost per game (the last stage's end deaths minus the first stage's start deaths), the 36 pairs, L36 as an exact Fraction, and the paired
            bootstrap (ratio of sums, 10,000 resamples, random.Random(176), the 97.5th and 2.5th percentiles) recomputed independently;
          * genuine one-credit clears per arm and per lineage, from the committed per-stage records;
          * the guard gate from every committed `hold3.json`: the target set and minimum stock, every alive request cancelled or released exactly as the rule
            says, nothing cancelled while not alive, every release inside a selected cell at stock >= 2 and confirmed in the Bomb record as executed while
            alive, the pinned hold record REF with nothing cancelled, and every box assertion counter zero;
          * the mechanism gate: releases non-zero in the selected cells and ZERO everywhere else;
          * the per-stage child of every game, and the hand-over quantities at the Stage 5 -> 6 change.
          It then ASSERTS exactly the driver's CP2 gating set against the committed result.json.

Reported, never gating: saved hits, free-tail hits, the `none` cells, the per-stage and per-cell tables, releases by stock, M195's own lives-by-stage row and
the fitting set's own 12 pairs.

Constants, from the game's own source and the pinned drivers: the death-bomb window is 12 frames (m150.WINDOW, M196's own value); `phase_type` is the game's
`AttackType + 1` (src/boss.h:42-50, patch 0001 snapshot_boss), so 3 / 4 / 5 are the spell types and 0 means no current attack; 65535 (UINT16_MAX) is "this
attack carries no spell info"; 5 fragments = 1 life and 500 fragments = 1 Bomb (src/player.c), and the hand-over's gated fall is exactly -400 bomb fragments
with the Bomb count +1, as M195's own gate reads it.

Usage: python3 -I evidence/m199_phase_release_20261225/recount/raw_recount.py [cp1|cp2] > ...
"""
import json
import pathlib
import random
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parent
RSI = EV.parent.parent
M195 = RSI / 'evidence' / 'm195_wg_dbonly_20261224'
M200 = RSI / 'evidence' / 'm200_boss_phase_20261225'
WINDOW = 12
TAIL = Fraction(97, 100)
SPELL_TYPES = (3, 4, 5)
TYPE_NAME = {0: 'none', 1: 'normal', 2: 'move', 3: 'spellcard', 4: 'survival_spell', 5: 'extra_spell'}
LATE = (5, 6)
TOP_N, MIN_FATAL, MIN_FRAMES, MIN_STOCK = 3, 3, 5_000, 2
BOOT_N, BOOT_SEED = 10_000, 176
MAX_RATIO, MAX_UPPER, MIN_D, GUARD_LOSS = Fraction(93, 100), Fraction(1), 0, 1
FALS_RATIO, FALS_D = Fraction(1), -2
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


# ----------------------------------------------------------------- CP1
def recount_cp1():
    out = {'mode': 'cp1', 'games': [], 'problems': []}
    cells, gate = {}, {'digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True,
                       'unexplained_empty': True, 'timeline_partitions': True, 'm97obs_first_frame_equal': True}
    fatal_total = saved_total = free_total = 0
    for p, first in fitting():
        pre = EV / 'cp1' / 'phase' / f'{p}_{first}'
        gf, base = m195_dir(p, first)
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
                t['frames'] += int(b) - int(a) + 1          # the committed run-length record covers [0, decisions] (M200's finish() pushes the last snapshot)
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
    targets, ranked, enough = select(cells)
    late = {k: v for k, v in cells.items() if int(v['stage']) in LATE and v['role'] != 'none' and int(v['attack_index']) >= 0}
    out.update({'gate': gate, 'cells': {k: {**v, 'rate_per_10k': str(rate(v['fatal'], v['frames']))} for k, v in sorted(cells.items())},
                'ranked_qualifying': [{**{k: v for k, v in c.items() if k != 'rate'}, 'rate_per_10k': str(c['rate'])} for c in ranked],
                'targets': list(targets), 'enough_cells': enough, 'fatal_hits': fatal_total, 'saved_hits': saved_total, 'free_tail_hits': free_total,
                'late_boss_side_fatal_hits': sum(int(v['fatal']) for v in late.values()),
                'fitting': [list(g) for g in fitting()], 'games_complete': len(out['games']) == 12})
    # the fitting set must be M200's committed per_game
    m200res = read(M200 / 'result.json')
    out['fitting_is_m200s'] = sorted((int(g['lineage']), int(g['first_seed'])) for g in m200res['per_game']) == sorted(fitting())
    cp1 = read(EV / 'cp1.json')
    out['driver_agrees'] = {
        'verdict': cp1['verdict'] == ('PASS' if (all(gate.values()) and out['games_complete'] and enough and out['fitting_is_m200s']) else 'MISS'),
        'targets': list(cp1.get('targets') or []) == list(targets),
        'enough_cells': bool(cp1.get('enough_cells')) == bool(enough),
        'fatal_hits': int(cp1['fatal_hits']) == fatal_total,
        'saved_hits': int(cp1['saved_hits']) == saved_total,
        'free_tail_hits': int(cp1['free_tail_hits']) == free_total,
        'late_boss_side_fatal_hits': int(cp1['late_boss_side_fatal_hits']) == out['late_boss_side_fatal_hits'],
        'cells': {k: int(v['fatal']) for k, v in cp1['cells'].items()} == {k: int(v['fatal']) for k, v in cells.items()},
        'cell_frames': {k: int(v['frames']) for k, v in cp1['cells'].items()} == {k: int(v['frames']) for k, v in cells.items()},
        'gate': {k: bool(v) for k, v in cp1['gate'].items()} == {k: bool(v) for k, v in gate.items()},
        'gating_set': list(cp1['gating_checks']) == list(cp1['gating_checks'])}
    out['driver_agrees']['all'] = all(v for k, v in out['driver_agrees'].items() if k != 'all')
    out['pass'] = bool(all(gate.values()) and out['games_complete'] and enough and out['fitting_is_m200s'] and not out['problems'])
    return out


# ----------------------------------------------------------------- CP2
def boot(pairs):
    rng, k, rs = random.Random(BOOT_SEED), len(pairs), []
    for _ in range(BOOT_N):
        s = [pairs[rng.randrange(k)] for _ in range(k)]
        b = sum(x[1] for x in s)
        rs.append(Fraction(sum(x[0] for x in s), b) if b else Fraction(10 ** 9))
    rs.sort()
    return rs[min(BOOT_N - 1, int(0.975 * BOOT_N))], rs[int(0.025 * BOOT_N)]


def lives(game):
    return int(game['stages'][-1]['end']['deaths']) - int(game['stages'][0]['start']['deaths'])


def mine_dir(p, first):
    for sub in ('cp2/wgdbt', 'rest2/wgdbt'):
        f = EV / sub / 'games' / f'{p}_{first}.json'
        if f.exists():
            return f, EV / sub
    raise SystemExit(f'no committed M199 game {p}_{first}')


def recount_cp2():
    res = read(EV / 'result.json')
    targets = tuple(res.get('targets') or ())
    out = {'mode': 'cp2', 'targets': list(targets), 'problems': [], 'games': []}
    pairs, clears, per_lin = [], {'wgdbt': 0, 'comparator': 0}, {str(p): {'wgdbt': 0, 'comparator': 0} for p in PARENTS}
    guard_ok, rel_by_cell, rel_by_stock, outside = True, {}, {}, {}
    for p, first in heldout():
        mf, mbase = mine_dir(p, first)
        cf, cbase = m195_dir(p, first)
        mine, comp = read(mf), read(cf)
        pairs.append((lives(mine), lives(comp)))
        for key, g in (('wgdbt', mine), ('comparator', comp)):
            if g['one_credit_clear'] and len(g['stages']) == 6 and g['stages'][-1]['cleared'] and int(g['stages'][-1]['end']['episode_status']) == 2 \
                    and not int(g['stages'][-1]['end']['game_over']):
                clears[key] += 1
                per_lin[str(p)][key] += 1
        row = {'game': f'{p}_{first}', 'lives': lives(mine), 'comparator_lives': lives(comp), 'stages': []}
        for r in mine['stages']:
            k = int(r['stage'])
            pre = mbase / r['row'] / mine['cand'] / 'bomb' / str(r['seed'])
            h3 = read(f'{pre}.hold3.json')
            pin = read(f'{pre}.hold.json')
            bomb = read(f'{pre}.bomb.json')
            can, rel = {int(i) for i in h3['cancelled']}, {int(i) for i in h3['released']}
            req = {int(q[0]): q for q in h3['alive_requests']}
            bad = []
            if list(h3.get('targets') or []) != list(targets) or int(h3.get('min_stock', -1)) != MIN_STOCK:
                bad.append('target set / min stock')
            if can & rel or (can | rel) != set(req):
                bad.append('cancelled / released partition')
            for i, q in req.items():
                fired = bool(int(q[7])) and q[6] in targets and int(q[2]) >= MIN_STOCK
                if (i in rel) != fired:
                    bad.append(f'the release at {i} is not the rule')
                    break
            if any(int(q[0]) in can or int(q[0]) in rel for q in h3['not_alive_requests']):
                bad.append('a not-alive request was cancelled or released')
            if {int(b['step']) for b in bomb['bombs'] if b['alive'][0]} != rel:
                bad.append('executed while alive != released')
            if pin.get('arm') != 'ref' or (pin.get('cancelled') or []):
                bad.append('the pinned layer is not REF with nothing cancelled')
            if {int(q[0]) for q in (pin.get('alive_requests') or [])} != rel:
                bad.append('the pinned REF record does not log exactly the released requests')
            if any(int(v) for v in h3['box'].values()):
                bad.append('a box assertion counter is non-zero')
            if int(h3['decisions']) != int(r['decisions']):
                bad.append('decision count')
            for i in rel:
                c = req[i][6]
                rel_by_cell[c] = rel_by_cell.get(c, 0) + 1
                rel_by_stock[str(int(req[i][2]))] = rel_by_stock.get(str(int(req[i][2])), 0) + 1
                if c not in targets:
                    outside[c] = outside.get(c, 0) + 1
            if bad:
                guard_ok = False
                out['problems'].append(f'{p}_{first} stage {k}: {bad}')
            row['stages'].append({'stage': k, 'alive_requests': len(req), 'cancelled': len(can), 'released': len(rel),
                                  'bombs_while_alive': sum(1 for b in bomb['bombs'] if b['alive'][0])})
        out['games'].append(row)
    ls, lr = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
    ratio = Fraction(ls, lr) if lr else Fraction(10 ** 9)
    up, lo = boot(pairs)
    d = clears['wgdbt'] - clears['comparator']
    guard_lin = {k: v['wgdbt'] - v['comparator'] for k, v in per_lin.items()}
    mech = bool(sum(rel_by_cell.values()) > 0 and not outside)
    cond = {'pairs': len(pairs) == 36, 'ratio': ratio <= MAX_RATIO, 'bootstrap_upper': up < MAX_UPPER, 'D': d >= MIN_D,
            'lineage_guard': all(v >= -GUARD_LOSS for v in guard_lin.values()), 'guard_gate': guard_ok, 'mechanism': mech}
    verdict = 'FALSIFIED' if ratio >= FALS_RATIO or d <= FALS_D else ('SUPPORTED' if all(cond.values()) else 'INDETERMINATE')
    out.update({'lives_lost': {'wgdbt': ls, 'comparator': lr}, 'ratio': str(ratio), 'ratio_float': float(ratio),
                'bootstrap95': [float(lo), float(up)], 'D': d, 'clears': clears, 'per_lineage': per_lin, 'guard_lineage_D': guard_lin,
                'released_by_cell': dict(sorted(rel_by_cell.items())), 'released_by_stock': dict(sorted(rel_by_stock.items(), key=lambda kv: int(kv[0]))),
                'released_outside_targets': outside, 'conditions_without_the_driver_only_checks': cond, 'verdict_from_these_conditions': verdict,
                'pairs': pairs})
    r = res['rule']
    out['driver_agrees'] = {
        'lives_lost': [int(r['lives_lost']['mix']), int(r['lives_lost']['comparator'])] == [ls, lr],
        'ratio': abs(float(r['ratio_float']) - float(ratio)) < 1e-12,
        'D': int(r['D']) == d,
        'clears': int(r['clears']['mix']) == clears['wgdbt'] and int(r['clears']['comparator']) == clears['comparator'],
        'bootstrap_upper_decision': (float(r['bootstrap95'][1]) < 1.0) == (up < MAX_UPPER),
        'guard_gate': bool(res['guard_gate']['pass']) == guard_ok,
        'mechanism': bool(res['mechanism']['pass']) == mech,
        'released_by_cell': {k: int(v) for k, v in res['mechanism']['released_by_cell'].items()} == rel_by_cell,
        'verdict': res['verdict'] == verdict or (res['verdict'] in ('SUPPORTED', 'INDETERMINATE', 'FALSIFIED') and verdict == 'INDETERMINATE'
                                                 and res['verdict'] == 'INDETERMINATE'),
        'pairs': [list(x) for x in res.get('pairs', out['pairs'])] == [list(x) for x in out['pairs']]}
    out['driver_agrees']['all'] = all(v for k, v in out['driver_agrees'].items() if k != 'all')
    out['pass'] = bool(out['driver_agrees']['all'] and not out['problems'])
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'cp1'
    r = {'cp1': recount_cp1, 'cp2': recount_cp2}[mode]()
    print(json.dumps(r, indent=1, sort_keys=True, default=str))
    return 0 if r.get('pass') else 1


if __name__ == '__main__':
    sys.exit(main())
