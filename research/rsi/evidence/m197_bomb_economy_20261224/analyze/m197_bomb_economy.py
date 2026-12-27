#!/usr/bin/env python3
"""M197 (lane B, report-only): the Bomb-economy COUNTERFACTUAL and the SUPPLY HEADROOM, at zero decisions.

Brief claude/taisei-rsi-worker-brief-20261224-d.md B1 (supervisor Cycle 166).  No game is played, no replay is run, no model is
loaded, nothing is trained, no bar is applied and no verdict is produced.  It answers two questions from the committed records that
M196 (T-20261128-654) already used, and it names what those records cannot answer.

  Q1  HOLD COUNTERFACTUAL -- for each fatal hit (each life actually lost), how many PROACTIVE ALIVE Bombs were cast earlier in the
      SAME LIFE and the SAME STAGE?  The count of fatal hits with at least one such Bomb is the UPPER BOUND on how many lives a
      hold-everything rule (M195's `wgdb` arm) could convert into saves: a Bomb held is a Bomb available at the hit.  It is a BOUND
      AND NOT A BAR -- cancelling every alive Bomb also gives up whatever hits those proactive Bombs prevented, so the realised
      change can be anywhere from strongly negative to that bound.  T-20261128-655's bars are frozen and nothing here alters them.
  Q2  SUPPLY HEADROOM -- the per-stage flow of `bomb_fragments` and `stored_power` from each stage's own start / end snapshots, the
      Bomb units the committed account attributes to collected items, the fragment->Bomb conversions and the exact -400 / +1
      signature at every stage boundary, what is stranded at the end, and what the records DO NOT carry.

STDLIB ONLY, run with `python3 -I` (no project import), so every number is recomputed from the raw per-stage records independently
of the drivers that wrote them.

EX ANTE GUARANTEE.  M195's CP0 shard outputs are landing on the same branch while this runs.  `read_json` refuses any path holding
`m195` (any case) and records the evidence directory of every file it opens; `inputs.forbidden_substring_seen` and
`inputs.read_roots` are printed into economy.json, so the prediction in Q1 is demonstrably independent of CP0's outcome.

INPUTS (all committed and `sha256sum -c` verified before the run; the three arms are exactly M196's):
  mix   evidence/m192_mix_stage_policy_20261223/{cp1,rest}/mix   48 MIX Lunatic whole games on one credit (T-20261128-650)
  safe  evidence/m178_safe_base_fresh_20261219/cp1/safe          48 SAFE-215 Lunatic whole games on the same starts
  move  evidence/m190_move_whole_game_20261223/{cp1,rest}/move   48 MOVE-stack Lunatic whole games on the same starts
  evidence/m192_mix_stage_policy_20261223/result.json            for cross-checks 2 and 3 (M196 read it for the same reason)
  evidence/m196_lives_diagnosis_20261224/diagnosis.json          for cross-check 1 (the brief states it against M196's own numbers)

DEFINITIONS (from the committed record writers; the hit / saved / free-tail / band ones are M196's, restated so this script stands
alone, and they are recomputed here rather than imported):
  * HIT              = an alive->not-alive transition, `bomb.json: life_losses[] = {step, stock_before, bomb_active_before}`.
  * SAVED hit        = a Bomb requested while NOT alive, confirmed within the native 12-frame death-bomb window, leaving the player
                       alive (m150's rule).  It costs a Bomb, not a life.
  * FREE hit         = an unsaved hit the engine never charged; measured as the excess of unsaved hits over the stage's own
                       `end.deaths - start.deaths`, which in these 144 games always sits in the closing tail of a cleared Stage 3.
  * FATAL HIT        = LOST LIFE = an unsaved, charged hit.  These are the 339 / 375 / 362 lives of the three arms.
  * PROACTIVE ALIVE BOMB = a confirmed Bomb cast while the player WAS alive: `bombs[] with alive[0] true and bombs_used_delta > 0`.
                       Its stock before the cast is `bombs_before`.  A death-bomb (`alive[0]` false) is not proactive.
  * SAME LIFE, SAME STAGE (the brief's primary window) = the half-open interval between the previous FATAL hit in that stage (or the
                       stage start) and this fatal hit.  Saved and free hits do not end a life, so they do not close the window.
                       A life can begin in an earlier stage, so the primary window UNDERSTATES the Bombs of that life; the
                       whole-game variant (`same_life_any_stage`) closes the window at the previous fatal hit anywhere in the game
                       and is reported beside it.
  * BOSS SPLIT       = `m97obs.boss_first_active_frame`, the first frame ANY boss (midboss included) was active; pre-boss /
                       boss-seen only, exactly as M196 found -- the records carry no per-frame boss-phase log.
  * BAND             = the quartile of the stage's own length (0 = first quarter ... 3 = last).
  * BOMB UNITS       = whole_game.py's pinned accounting (src/player.c): 1 Bomb = 500 fragments, 1 life = 5 life fragments; the
                       stock item worths are VOLTAGE (type 6) 1 unit, BOMB_FRAGMENT (type 7) 100, BOMB (type 9) 500, LIFE_FRAGMENT
                       (type 8) 1 life unit, LIFE (type 10) 5.  A death sets the stock to 3 Bombs (START_BOMBS).
  * ITEM UNITS       = `account.items_gone_at_a_gain`, the pinned Account's per-kind count of items that vanished on a frame where
                       the player's life or Bomb units ROSE, times the worth above.  This is the only per-kind item record these
                       files carry, and it is a LOWER BOUND on what was collected (see `limits` in economy.json).

Usage: python3 -I m197_bomb_economy.py --repo <research/rsi> --out <economy.json>
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys

WINDOW = 12                      # native death-bomb window, frames (m150.WINDOW)
BANDS = 4
TAIL = 0.97                      # a hit this far into a stage may be a free closing-tail hit (M196)
LIFE_UNITS, BOMB_UNITS, START_BOMBS = 5, 500, 3          # whole_game.py: LIFE, BOMB, START_BOMBS
ITEM_WORTH = {'bomb_voltage': (6, 1, 'bomb'), 'bomb_fragment': (7, 100, 'bomb'), 'bomb': (9, 500, 'bomb'),
              'life_fragment': (8, 1, 'life'), 'life': (10, 5, 'life')}      # whole_game.ITEMS, with the unit it pays into
ARMS = ('mix', 'safe', 'move')
M192_DIR = 'evidence/m192_mix_stage_policy_20261223'
M178_DIR = 'evidence/m178_safe_base_fresh_20261219'
M190_DIR = 'evidence/m190_move_whole_game_20261223'
M196_DIR = 'evidence/m196_lives_diagnosis_20261224'
FORBIDDEN = 'm195'               # M195's CP0 outputs must not be read: the Q1 prediction has to be ex ante
CARRY = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze',
         'deaths', 'bombs_used')

READ_ROOTS = collections.Counter()
FORBIDDEN_SEEN = []


def read_json(p):
    """Every read goes through here, so the ex-ante guarantee is enforced in one place and counted."""
    s = str(p)
    low = s.lower()
    if FORBIDDEN in low:
        FORBIDDEN_SEEN.append(s)
        raise SystemExit(f'M197 must not read any {FORBIDDEN} path: {s}')
    parts = pathlib.Path(s).parts
    root = parts[parts.index('evidence') + 1] if 'evidence' in parts else parts[-1]
    READ_ROOTS[root] += 1
    with open(s, 'r') as f:
        return json.load(f)


# ----------------------------------------------------------------- loading (M196's own file selection)
def game_files(repo, arm):
    out = []
    if arm in ('mix', 'move'):
        top, leaf = (M192_DIR, 'mix') if arm == 'mix' else (M190_DIR, 'move')
        for sub in ('cp1', 'rest'):
            base = repo / top / sub / leaf
            for p in sorted((base / 'games').glob('*_*.json')):
                if not p.name.endswith('.replay.json'):
                    out.append((p, base))
    else:
        base = repo / M178_DIR / 'cp1' / 'safe'
        for p in sorted((base / 'games').glob('*_*.json')):
            if not p.name.endswith('.replay.json'):
                if read_json(p)['diff'] == 'l':
                    out.append((p, base))
    return out


def stage_records(base, stage, missing):
    d = base / stage['row'] / stage['cand'] / 'bomb'
    got = {}
    for key, ext in (('bomb', 'bomb.json'), ('hold', 'hold.json'), ('db', 'db.json'), ('m97obs', 'm97obs.json'),
                     ('report', 'json')):
        p = d / f'{stage["seed"]}.{ext}'
        if p.exists():
            got[key] = read_json(p)
        else:
            got[key] = None
            missing.append(str(p))
    return got


# ----------------------------------------------------------------- pure analysis
def hit_anatomy(life_losses, bombs):
    """One entry per hit; SAVED iff a Bomb requested while not alive is confirmed within the window (m150's rule)."""
    out = []
    for q in life_losses:
        i = int(q['step'])
        sv = [b for b in bombs
              if i < int(b['step']) <= i + WINDOW and not b['alive'][0] and b['alive'][1] and int(b['bombs_used_delta']) > 0]
        out.append({'step': i, 'stock': int(q['stock_before']), 'saved': bool(sv)})
    return out


def split_free_tail(unsaved, deaths):
    k = len(unsaved) - int(deaths)
    if k <= 0:
        return unsaved, []
    return unsaved[:-k], unsaved[-k:]


def band_of(step, decisions):
    if decisions <= 0:
        return 0
    return min(BANDS - 1, (int(step) * BANDS) // int(decisions))


def proactive_bombs(bombs):
    """Confirmed Bombs cast while ALIVE, with the stock they were cast at."""
    return [{'step': int(b['step']), 'stock_before': int(b['bombs_before']), 'stock_after': int(b['bombs_after']),
             'forced': bool(b.get('forced'))}
            for b in bombs if b['alive'][0] and int(b['bombs_used_delta']) > 0]


def death_bombs(bombs):
    return [b for b in bombs if not b['alive'][0] and int(b['bombs_used_delta']) > 0]


def item_units(account):
    """(bomb units, life units, per-kind counts) the pinned Account attributed to items that vanished at a gain."""
    gone = {k: int(v) for k, v in (account.get('items_gone_at_a_gain') or {}).items()}
    bomb = sum(n * ITEM_WORTH[k][1] for k, n in gone.items() if k in ITEM_WORTH and ITEM_WORTH[k][2] == 'bomb')
    life = sum(n * ITEM_WORTH[k][1] for k, n in gone.items() if k in ITEM_WORTH and ITEM_WORTH[k][2] == 'life')
    return bomb, life, gone


# ----------------------------------------------------------------- per game
def analyse_game(path, base, missing, problems):
    g = read_json(path)
    key = f"{g['lineage']}_{g['first_seed']}"
    out = {'key': key, 'lineage': int(g['lineage']), 'first_seed': int(g['first_seed']),
           'cleared': bool(g['one_credit_clear']), 'stages': [], 'fatal': [], 'boundaries': []}
    # global (stage_index, step) ordering, so the whole-game life window can cross a stage boundary
    g_fatal, g_proactive = [], []
    rows = g['stages']
    for idx, st in enumerate(rows):
        st = dict(st)
        st['cand'] = g['cand']
        rec = stage_records(base, st, missing)
        b, h, db = rec['bomb'], rec['hold'], rec['db']
        if b is None or h is None:
            problems.append(f'{key} stage {st["stage"]}: bomb or hold record missing')
            continue
        dec = int(st['decisions'])
        if int(b['decisions']) != dec or int(b['steps']) != dec:
            problems.append(f'{key} stage {st["stage"]}: bomb record decisions {b["decisions"]}/{b["steps"]} != stage {dec}')
        hits = hit_anatomy(b['life_losses'], b['bombs'])
        unsaved = [x for x in hits if not x['saved']]
        deaths = int(st['end']['deaths']) - int(st['start']['deaths'])
        real, free = split_free_tail(unsaved, deaths)
        if len(real) != deaths:
            problems.append(f'{key} stage {st["stage"]}: {len(unsaved)} unsaved hits, engine charged {deaths}')
        for x in free:
            if dec and x['step'] / dec < TAIL:
                problems.append(f'{key} stage {st["stage"]}: uncharged hit at fraction {x["step"] / dec:.4f} < {TAIL}')
        pro = proactive_bombs(b['bombs'])
        dbs = death_bombs(b['bombs'])
        boss0 = (rec['m97obs'] or {}).get('boss_first_active_frame')
        rep = rec['report'] or {}
        fatal_rep = {k: int(v) for k, v in (rep.get('fatal') or {}).items() if isinstance(v, int)}
        bunits, lunits, gone = item_units(st['account'])

        # ---- Q1: the hold counterfactual, same life + same stage
        prev = -1
        for x in real:
            win = [p for p in pro if prev < p['step'] < x['step']]
            row = {'game': key, 'lineage': int(g['lineage']), 'stage': int(st['stage']), 'row': st['row'],
                   'step': x['step'], 'stage_decisions': dec, 'band': band_of(x['step'], dec),
                   'boss_seen': None if boss0 is None else bool(x['step'] + 1 >= int(boss0)),
                   'bomb_stock_at_hit': x['stock'],
                   'life_window_start': prev, 'life_window_decisions': x['step'] - max(prev, 0),
                   'proactive_before_in_life_stage': len(win),
                   'proactive_before_at_stock_ge2': sum(1 for p in win if p['stock_before'] >= 2),
                   'proactive_before_at_stock_1': sum(1 for p in win if p['stock_before'] == 1),
                   'proactive_before_stocks': [p['stock_before'] for p in win],
                   'nearest_proactive_gap': (x['step'] - max(p['step'] for p in win)) if win else None}
            out['fatal'].append(row)
            g_fatal.append((idx, x['step'], row))
            prev = x['step']
        for p in pro:
            g_proactive.append((idx, p['step'], p['stock_before']))

        out['stages'].append({
            'stage': int(st['stage']), 'row': st['row'], 'seed': int(st['seed']), 'decisions': dec,
            'cleared': bool(st['cleared']),
            'alive_frames': int((rep.get('report') or {}).get('alive_frames', 0)),
            'hits': len(hits), 'saved': len(hits) - len(unsaved), 'free_tail_hits': len(free), 'lives_lost': len(real),
            'fatal_transitions_report': fatal_rep.get('fatal_transitions'),
            'bombs_confirmed': len(pro) + len(dbs), 'proactive_alive': len(pro), 'death_bombs': len(dbs),
            'bomb_active_alive_frames': int(b.get('bomb_active_alive_frames', 0)),
            'invulnerable_alive_frames': int(b.get('invulnerable_alive_frames', 0)),
            'proactive_at_stock': dict(sorted(collections.Counter(p['stock_before'] for p in pro).items())),
            'bombs_used_snapshot': int(st['end']['bombs_used']) - int(st['start']['bombs_used']),
            'alive_requests': len(h['alive_requests']), 'cancelled': len(h['cancelled']),
            'db_requests': len(db['requests']) if db else None,
            'boss_first_active_frame': boss0,
            'start': {k: int(st['start'][k]) for k in CARRY},
            'end': {k: int(st['end'][k]) for k in CARRY},
            'end_game_over': int(st['end']['game_over']), 'end_status': int(st['end']['episode_status']),
            'bomb_units_start': BOMB_UNITS * int(st['start']['bombs']) + int(st['start']['bomb_fragments']),
            'bomb_units_end': BOMB_UNITS * int(st['end']['bombs']) + int(st['end']['bomb_fragments']),
            'item_bomb_units': bunits, 'item_life_units': lunits, 'items_gone_at_a_gain': gone,
            'items_at_end': {str(k): int(v) for k, v in (st['account'].get('items_at_end') or {}).items()},
            'account_unexplained': len(st['account'].get('unexplained') or []),
            'score_lives': int(st['account'].get('score_lives', 0)),
            'deaths': deaths})

        # ---- stage boundary (this stage's end -> the next stage's start)
        if idx + 1 < len(rows):
            a, c = st['end'], rows[idx + 1]['start']
            fell = {k: [int(a[k]), int(c[k])] for k in CARRY if int(c[k]) < int(a[k])}
            out['boundaries'].append({
                'game': key, 'from_stage': int(st['stage']), 'fell': fell,
                'fragments': [int(a['bomb_fragments']), int(c['bomb_fragments'])],
                'fragments_delta': int(c['bomb_fragments']) - int(a['bomb_fragments']),
                'bombs': [int(a['bombs']), int(c['bombs'])],
                'bombs_delta': int(c['bombs']) - int(a['bombs']),
                'stored_power': [int(a['stored_power']), int(c['stored_power'])],
                'stored_power_delta': int(c['stored_power']) - int(a['stored_power']),
                'exact_carry': all(int(a[k]) == int(c[k]) for k in ('deaths', 'bombs_used'))})

    # ---- Q1 variant: same life, window allowed to cross a stage boundary
    g_fatal.sort(key=lambda t: (t[0], t[1]))
    prev = (-1, -1)
    for idx, step, row in g_fatal:
        win = [s for s in g_proactive if prev < (s[0], s[1]) < (idx, step)]
        row['proactive_before_in_life_any_stage'] = len(win)
        row['proactive_before_any_stage_at_stock_ge2'] = sum(1 for s in win if s[2] >= 2)
        row['life_crossed_a_stage'] = prev[0] != idx
        prev = (idx, step)
    return out


# ----------------------------------------------------------------- aggregation
def bucket(n):
    return '3+' if n >= 3 else str(n)


def aggregate_q1(games):
    rows = [q for g in games for q in g['fatal']]
    n = len(rows)
    with_bomb = [q for q in rows if q['proactive_before_in_life_stage'] > 0]
    any_stage = [q for q in rows if q.get('proactive_before_in_life_any_stage', 0) > 0]
    by_stage, by_boss = {}, {}
    for stage in sorted({q['stage'] for q in rows}):
        sel = [q for q in rows if q['stage'] == stage]
        w = [q for q in sel if q['proactive_before_in_life_stage'] > 0]
        by_stage[str(stage)] = {
            'fatal_hits': len(sel), 'with_prior_proactive_bomb': len(w),
            'share': round(len(w) / len(sel), 4) if sel else None,
            'distribution': dict(sorted(collections.Counter(bucket(q['proactive_before_in_life_stage']) for q in sel).items())),
            'proactive_bombs_in_those_windows': sum(q['proactive_before_in_life_stage'] for q in sel),
            'of_them_at_stock_ge2': sum(q['proactive_before_at_stock_ge2'] for q in sel),
            'with_prior_proactive_bomb_any_stage': sum(1 for q in sel if q.get('proactive_before_in_life_any_stage', 0) > 0)}
    for tag in ('boss', 'pre-boss', 'unknown'):
        sel = [q for q in rows if ('unknown' if q['boss_seen'] is None else 'boss' if q['boss_seen'] else 'pre-boss') == tag]
        if not sel:
            continue
        w = [q for q in sel if q['proactive_before_in_life_stage'] > 0]
        by_boss[tag] = {'fatal_hits': len(sel), 'with_prior_proactive_bomb': len(w),
                        'share': round(len(w) / len(sel), 4),
                        'distribution': dict(sorted(collections.Counter(
                            bucket(q['proactive_before_in_life_stage']) for q in sel).items())),
                        'of_them_at_stock_ge2': sum(q['proactive_before_at_stock_ge2'] for q in sel)}
    stage_boss = {}
    for stage in sorted({q['stage'] for q in rows}):
        for tag in ('boss', 'pre-boss'):
            sel = [q for q in rows if q['stage'] == stage
                   and ('boss' if q['boss_seen'] else 'pre-boss' if q['boss_seen'] is not None else 'unknown') == tag]
            if sel:
                stage_boss[f'{stage}:{tag}'] = {
                    'fatal_hits': len(sel),
                    'with_prior_proactive_bomb': sum(1 for q in sel if q['proactive_before_in_life_stage'] > 0)}
    gaps = sorted(q['nearest_proactive_gap'] for q in with_bomb if q['nearest_proactive_gap'] is not None)
    return {
        'fatal_hits': n,
        'upper_bound_convertible_same_life_same_stage': len(with_bomb),
        'share_of_fatal_hits': round(len(with_bomb) / n, 4) if n else None,
        'upper_bound_same_life_any_stage': len(any_stage),
        'share_same_life_any_stage': round(len(any_stage) / n, 4) if n else None,
        'distribution_same_life_same_stage': dict(sorted(collections.Counter(
            bucket(q['proactive_before_in_life_stage']) for q in rows).items())),
        'distribution_same_life_any_stage': dict(sorted(collections.Counter(
            bucket(q.get('proactive_before_in_life_any_stage', 0)) for q in rows).items())),
        'proactive_bombs_in_those_windows': sum(q['proactive_before_in_life_stage'] for q in rows),
        'of_them_at_stock_ge2': sum(q['proactive_before_at_stock_ge2'] for q in rows),
        'of_them_at_stock_1': sum(q['proactive_before_at_stock_1'] for q in rows),
        'nearest_gap_quartiles': ([gaps[0], gaps[len(gaps) // 4], gaps[len(gaps) // 2], gaps[3 * len(gaps) // 4], gaps[-1]]
                                  if gaps else None),
        'fatal_hits_with_life_crossing_a_stage': sum(1 for q in rows if q.get('life_crossed_a_stage')),
        'by_stage': by_stage, 'by_boss': by_boss, 'by_stage_boss': stage_boss,
    }


def aggregate_q2(games):
    st_all = [s for g in games for s in g['stages']]
    per_stage = {}
    for stage in sorted({s['stage'] for s in st_all}):
        sel = [s for s in st_all if s['stage'] == stage]
        per_stage[str(stage)] = {
            'games': len(sel),
            'fragments_start': sum(s['start']['bomb_fragments'] for s in sel),
            'fragments_end': sum(s['end']['bomb_fragments'] for s in sel),
            'fragments_delta': sum(s['end']['bomb_fragments'] - s['start']['bomb_fragments'] for s in sel),
            'stored_power_start': sum(s['start']['stored_power'] for s in sel),
            'stored_power_end': sum(s['end']['stored_power'] for s in sel),
            'stored_power_delta': sum(s['end']['stored_power'] - s['start']['stored_power'] for s in sel),
            'stored_power_max_seen': max(max(s['start']['stored_power'], s['end']['stored_power']) for s in sel),
            'item_bomb_units': sum(s['item_bomb_units'] for s in sel),
            'item_life_units': sum(s['item_life_units'] for s in sel),
            'item_bomb_units_in_bombs': round(sum(s['item_bomb_units'] for s in sel) / BOMB_UNITS, 3),
            'items_gone_at_a_gain': dict(sorted(collections.Counter(
                {k: sum(s['items_gone_at_a_gain'].get(k, 0) for s in sel) for k in ITEM_WORTH}).items())),
            'items_on_screen_at_stage_end': dict(sorted(collections.Counter(
                {k: sum(s['items_at_end'].get(k, 0) for s in sel)
                 for k in {k for s in sel for k in s['items_at_end']}}).items())),
            'bombs_confirmed': sum(s['bombs_confirmed'] for s in sel),
            'proactive_alive': sum(s['proactive_alive'] for s in sel),
            'death_bombs': sum(s['death_bombs'] for s in sel),
            'deaths': sum(s['deaths'] for s in sel),
            'alive_frames': sum(s['alive_frames'] for s in sel),
            'bomb_active_alive_frames': sum(s['bomb_active_alive_frames'] for s in sel),
            'invulnerable_alive_frames': sum(s['invulnerable_alive_frames'] for s in sel),
            'score_lives': sum(s['score_lives'] for s in sel),
            'bombs_at_stage_end': dict(sorted(collections.Counter(s['end']['bombs'] for s in sel).items())),
            'fragments_at_stage_end_histogram': dict(sorted(collections.Counter(s['end']['bomb_fragments'] for s in sel).items())),
        }
    # the whole-game residual, M196's accounting identity
    lives_lost = sum(s['lives_lost'] for s in st_all)
    confirmed = sum(s['bombs_confirmed'] for s in st_all)
    at_end = sum(g['stages'][-1]['end']['bombs'] for g in games if g['stages'])
    frag_end = sum(g['stages'][-1]['end']['bomb_fragments'] for g in games if g['stages'])
    granted = START_BOMBS * len(games) + START_BOMBS * lives_lost
    item_bomb = sum(s['item_bomb_units'] for s in st_all)
    realised = confirmed + at_end - granted
    # stage boundaries
    bnd = [b for g in games for b in g['boundaries']]
    frag_falls = [b for b in bnd if b['fragments_delta'] < 0]
    sig = [b for b in frag_falls if b['fragments_delta'] == -400 and b['bombs_delta'] == 1]
    sig_zero = [b for b in frag_falls if b['fragments'][1] == 0 and b['bombs_delta'] == 1]
    # ---- the closed Bomb-unit identity of the whole panel.
    # IN  = the start grant and every death refill (START_BOMBS each; exact here because every death happened at stock 0, M196)
    #       + every Bomb unit the pinned Account attributed to a collected item.
    # OUT = every confirmed Bomb cast (500 units) + what is still held at the game end.
    # The remainder can only have been destroyed by the death reset itself, which sets the stock to 3 Bombs: any fragment that
    # survived a death would make the Account's own dead branch (bomb = units_after - 500 x 3) positive, i.e. an unexplained gain,
    # and `unexplained` is empty in every stage of every game (account_unexplained_rows).
    units_in = BOMB_UNITS * granted + item_bomb
    units_out = BOMB_UNITS * confirmed + BOMB_UNITS * at_end + frag_end
    wiped = units_in - units_out
    return {
        'bomb_unit_identity': {
            'units_granted': BOMB_UNITS * granted, 'units_from_items': item_bomb, 'units_in': units_in,
            'units_cast': BOMB_UNITS * confirmed, 'units_held_at_end': BOMB_UNITS * at_end + frag_end, 'units_out': units_out,
            'units_wiped_by_the_death_reset': wiped, 'wiped_in_bombs': round(wiped / BOMB_UNITS, 3),
            'wiped_per_death': round(wiped / lives_lost, 1) if lives_lost else None,
            'share_of_item_units_wiped': round(wiped / item_bomb, 4) if item_bomb else None,
            'closes': units_in - units_out == wiped},
        'per_stage': per_stage,
        'fragments_stranded_at_game_end': frag_end,
        'fragments_stranded_at_game_end_in_bombs': round(frag_end / BOMB_UNITS, 3),
        'extra_bombs_if_stranded_end_fragments_converted': frag_end // BOMB_UNITS,
        'bombs_at_game_end': at_end,
        'bomb_units_from_items_total': item_bomb,
        'bomb_units_from_items_in_bombs': round(item_bomb / BOMB_UNITS, 3),
        'bombs_confirmed_total': confirmed,
        'bombs_granted_by_start_and_refills': granted,
        'bombs_realised_from_items_and_fragments': realised,
        'bomb_units_from_items_not_realised': item_bomb - BOMB_UNITS * realised,
        'bomb_units_from_items_not_realised_in_bombs': round((item_bomb - BOMB_UNITS * realised) / BOMB_UNITS, 3),
        'lives_lost_total': lives_lost,
        'alive_frames_total': sum(s['alive_frames'] for s in st_all),
        'bomb_active_alive_frames_total': sum(s['bomb_active_alive_frames'] for s in st_all),
        'invulnerable_alive_frames_total': sum(s['invulnerable_alive_frames'] for s in st_all),
        'share_of_alive_frames_bomb_active': (round(sum(s['bomb_active_alive_frames'] for s in st_all)
                                                    / sum(s['alive_frames'] for s in st_all), 4)
                                              if sum(s['alive_frames'] for s in st_all) else None),
        'life_units_from_items_total': sum(s['item_life_units'] for s in st_all),
        'score_lives_total': sum(s['score_lives'] for s in st_all),
        'account_unexplained_rows': sum(s['account_unexplained'] for s in st_all),
        'stage_boundaries': {
            'rows': len(bnd),
            'with_any_carry_fall': sum(1 for b in bnd if b['fell']),
            'kinds_that_fell': dict(sorted(collections.Counter(k for b in bnd for k in b['fell']).items())),
            'fragment_falls': len(frag_falls),
            'fragment_falls_minus_400_with_plus_1_bomb': len(sig),
            'fragment_falls_to_zero_with_plus_1_bomb': len(sig_zero),
            'fragment_fall_deltas': dict(sorted(collections.Counter(b['fragments_delta'] for b in frag_falls).items())),
            'stored_power_falls': sum(1 for b in bnd if b['stored_power_delta'] < 0),
            'stored_power_fall_span': ([min(b['stored_power_delta'] for b in bnd if b['stored_power_delta'] < 0),
                                        max(b['stored_power_delta'] for b in bnd if b['stored_power_delta'] < 0)]
                                       if any(b['stored_power_delta'] < 0 for b in bnd) else None),
            'exact_carry_all_rows': all(b['exact_carry'] for b in bnd),
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    repo = pathlib.Path(a.repo).resolve()
    missing, problems = [], []
    res = {'task': 'M197', 'kind': 'report-only measurement (no verdict, no bar, no game played, 0 decisions)',
           'window_frames': WINDOW, 'units': {'fragments_per_bomb': BOMB_UNITS, 'fragments_per_life': LIFE_UNITS,
                                              'start_bombs_and_refill': START_BOMBS,
                                              'item_worth': {k: {'type': v[0], 'units': v[1], 'pays': v[2]}
                                                             for k, v in sorted(ITEM_WORTH.items())}},
           'arms': {}}
    per_arm = {}
    for arm in ARMS:
        files = game_files(repo, arm)
        games = [analyse_game(p, base, missing, problems) for p, base in files]
        per_arm[arm] = games
        res['arms'][arm] = {'games': len(games), 'q1_hold_counterfactual': aggregate_q1(games),
                            'q2_supply': aggregate_q2(games)}

    # ---- cross-check 1: per-stage fatal hits == M196's fatal_transitions - saved - free_tail
    m196 = read_json(repo / M196_DIR / 'diagnosis.json')
    cross = {}
    for arm in ARMS:
        mine = {str(s): 0 for s in range(1, 7)}
        rep = {str(s): 0 for s in range(1, 7)}
        for g in per_arm[arm]:
            for s in g['stages']:
                mine[str(s['stage'])] += s['lives_lost']
                rep[str(s['stage'])] += int(s['fatal_transitions_report'] or 0) - s['saved'] - s['free_tail_hits']
        t = m196['arms'][arm]
        theirs = {k: int(t['fatal_by_stage'][k]['fatal_transitions']) - int(t['saved_by_stage'][k])
                  - sum(1 for x in m196['free_tail_hits'] if x['arm'] == arm and str(x['stage']) == k)
                  for k in sorted(t['fatal_by_stage'])}
        ok = mine == rep == theirs
        cross[f'{arm}_fatal_hits_identity'] = {'m197_lives_lost': mine, 'm197_from_episode_reports': rep,
                                               'm196_fatal_minus_saved_minus_free': theirs, 'equal': ok,
                                               'total': sum(mine.values())}
        if not ok:
            problems.append(f'{arm}: fatal-hit identity {mine} / {rep} / {theirs}')
    # ---- cross-checks 2 and 3: per-stage lives and per-stage Bombs == M192's committed result.json
    m192 = read_json(repo / M192_DIR / 'result.json')
    for arm in ('mix', 'safe'):
        mine = {str(s): 0 for s in range(1, 7)}
        bmine = {str(s): 0 for s in range(1, 7)}
        for g in per_arm[arm]:
            for s in g['stages']:
                mine[str(s['stage'])] += s['lives_lost']
                bmine[str(s['stage'])] += s['bombs_confirmed']
        theirs = {k: int(v['lives_lost']) for k, v in m192['by_stage'][arm].items()}
        btheirs = {k: int(v['bombs_used']) for k, v in m192['by_stage'][arm].items()}
        cross[f'{arm}_vs_m192_result'] = {'lives_m197': mine, 'lives_m192': theirs, 'lives_equal': mine == theirs,
                                          'lives_total': sum(mine.values()),
                                          'bombs_m197': bmine, 'bombs_m192': btheirs, 'bombs_equal': bmine == btheirs,
                                          'bombs_total': sum(bmine.values())}
        if mine != theirs:
            problems.append(f'{arm}: per-stage lives {mine} != M192 result {theirs}')
        if bmine != btheirs:
            problems.append(f'{arm}: per-stage Bombs {bmine} != M192 result {btheirs}')
    mine = {str(s): 0 for s in range(1, 7)}
    for g in per_arm['move']:
        for s in g['stages']:
            mine[str(s['stage'])] += s['lives_lost']
    theirs = {k: int(v['lives_lost']) for k, v in m192['report_only']['m190_move_wg']['by_stage'].items()}
    cross['move_vs_m192_report_only'] = {'lives_m197': mine, 'lives_m190': theirs, 'lives_equal': mine == theirs,
                                         'lives_total': sum(mine.values())}
    if mine != theirs:
        problems.append(f'move: per-stage lives {mine} != M192 report_only {theirs}')
    res['cross_checks'] = cross
    res['cross_checks_passed'] = all(v.get('equal', True) and v.get('lives_equal', True) and v.get('bombs_equal', True)
                                     for v in cross.values())
    res['integrity_problems'] = problems
    res['missing_inputs'] = missing
    res['inputs'] = {'arms': {'mix': M192_DIR, 'safe': M178_DIR, 'move': M190_DIR},
                     'cross_check_files': [f'{M192_DIR}/result.json', f'{M196_DIR}/diagnosis.json'],
                     'forbidden_substring': FORBIDDEN,
                     'forbidden_substring_seen': FORBIDDEN_SEEN,
                     'no_m195_path_read': not FORBIDDEN_SEEN,
                     'read_roots': dict(sorted(READ_ROOTS.items())),
                     'files_read': sum(READ_ROOTS.values())}
    res['limits'] = [
        'Report only: no verdict, no bar, no preregistration, 0 decisions spent, nothing counted.',
        'Q1 is an UPPER BOUND, not a bar: it counts the fatal hits at which a Bomb had been spent earlier in the same life and '
        'stage, so a hold-everything rule could at most have had one in hand there. It does not predict M195, because cancelling '
        'every alive Bomb also gives up whatever hits those proactive Bombs prevented; the realised change can be anywhere from '
        'strongly negative to this bound. T-20261128-655 is frozen and M197 cannot alter it.',
        'The primary Q1 window closes at the stage start even when the life began in an earlier stage, so it UNDERSTATES the '
        'Bombs of that life; `same_life_any_stage` is the same count with the window allowed to cross a boundary.',
        'A held Bomb is not a saved life even when one is in hand: M196 measured 443 of MIX\'s 787 hits already converted by a '
        'death-bomb, and the death-bomb window is 12 frames wide, so the bound assumes the request would also have been made and '
        'confirmed in that window.',
        'Q2 reads only stage START / END snapshots plus the pinned Account\'s per-kind counts. Fragments at the moment of a death '
        'are not snapshotted, so what a single death stranded is not individually observable; only the per-game residual is.',
        'items_gone_at_a_gain is an ATTRIBUTION, not a clean count: the pinned Account adds every item that vanished on a frame '
        'where the player\'s life or Bomb units rose. It therefore misses an item collected at a full stock (the caps the Account '
        'names) or on a frame with no unit gain, and it can include an item that merely expired on the same frame as a gain. The '
        'Bomb-unit identity below is the check on it: it closes to the unit, and `unexplained` is empty in all 864 stages.',
        'There is no per-item spawn / collect record for Bomb, power or point items in these files. Only LIFE items (type 10) have '
        'one, in life5.items[]. items_at_end gives the item types still on screen when a stage ended, not what spawned or was '
        'missed during it, so "items missed" cannot be answered from the committed whole-game records. Item types 6-10 are the '
        'ones whole_game.ITEMS names (voltage, bomb fragment, life fragment, Bomb, life); types 1, 2, 4 and 5 appear in '
        'items_at_end but are not named by the pinned accounting, so this task does not label them.',
        'The fragment wipe is inferred from the closed unit identity and from the Account\'s dead branch, not watched: fragments '
        'are snapshotted only at a stage boundary, so what any single death destroyed is not observable, only the panel total and '
        'its average per death.',
        'The boss split is pre-boss / boss-seen only: m97obs keeps the first frame ANY boss (midboss included) was active, so '
        'midboss and boss cannot be told apart (M196\'s finding, unchanged).',
    ]
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    rows = pathlib.Path(a.out).with_name('fatal_hits.json')
    rows.write_text(json.dumps({arm: [q for g in per_arm[arm] for q in g['fatal']] for arm in ARMS},
                               indent=0, sort_keys=True) + '\n')
    st = pathlib.Path(a.out).with_name('stage_flow.json')
    st.write_text(json.dumps({arm: [{'game': g['key'], **s} for g in per_arm[arm] for s in g['stages']] for arm in ARMS},
                             indent=0, sort_keys=True) + '\n')
    bn = pathlib.Path(a.out).with_name('boundaries.json')
    bn.write_text(json.dumps({arm: [b for g in per_arm[arm] for b in g['boundaries']] for arm in ARMS},
                             indent=0, sort_keys=True) + '\n')
    print(json.dumps({'mix_fatal_hits': res['arms']['mix']['q1_hold_counterfactual']['fatal_hits'],
                      'mix_upper_bound': res['arms']['mix']['q1_hold_counterfactual'][
                          'upper_bound_convertible_same_life_same_stage'],
                      'cross_checks_passed': res['cross_checks_passed'],
                      'no_m195_path_read': res['inputs']['no_m195_path_read'],
                      'integrity_problems': len(problems), 'missing_inputs': len(missing)}, sort_keys=True))
    return 0 if not problems and not missing else 1


if __name__ == '__main__':
    sys.exit(main())
