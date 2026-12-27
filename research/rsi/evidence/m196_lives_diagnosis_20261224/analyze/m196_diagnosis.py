#!/usr/bin/env python3
"""M196 (lane A, report-only diagnosis; brief claude/taisei-rsi-worker-brief-20261224-c.md § 1).

WHERE the whole-game lives go and WHETHER A BOMB WAS IN HAND when they went, read straight from the committed records of
  * M192's 48 MIX Lunatic whole games on one credit (evidence/m192_mix_stage_policy_20261223/{cp1,rest}/mix), verdict SUPPORTED, T-20261128-650;
  * M178's 48 SAFE-215 Lunatic whole games on the same starts (evidence/m178_safe_base_fresh_20261219/cp1/safe), the contrast arm.
No game is played, no replay is run, no model is loaded, nothing is trained, no bar is applied and no verdict is produced.

STDLIB ONLY and run with `python3 -I`: no project import, so every number here is recomputed from the raw per-stage records
(<seed>.bomb.json, .hold.json, .db.json, .life5.json, .m97obs.json and the episode report <seed>.json) and from each game's own
stage start / end snapshots, independently of the drivers that wrote them.

Definitions used (all from the committed record writers, quoted in the README):
  * HIT          = an alive->not-alive transition, `bomb.json: life_losses[] = {step, stock_before (= bombs_before), bomb_active_before}`.
  * SAVED hit    = a Bomb requested while NOT alive is confirmed within the native death-bomb window (12 frames) and leaves the player
                   alive (m150.hit_anatomy's rule, reimplemented here). A saved hit costs a Bomb, not a life.
  * LOST LIFE    = a hit that is neither saved nor FREE, counted per stage against the stage's own `end.deaths - start.deaths`.
  * FREE hit     = an unsaved hit the engine never charged: the stage's unsaved hits exceed its `end.deaths - start.deaths` by k, and the
                   last k of them sit in the stage's closing tail (fraction >= 0.97 of its length). Measured, not assumed: every such hit
                   in these 96 games is the LAST unsaved hit of a cleared STAGE 3 at fraction 0.9827-0.9851, 5 in MIX and 9 in SAFE, and
                   dropping them is exactly what reconciles the hit count with the engine's own death count (344 -> 339, 384 -> 375). A hit
                   outside the tail that the engine did not charge would be recorded as an integrity problem instead, and none occurred.
                   The pinned per-episode records count these as `mechanism.hits` / `fatal.fatal_transitions`, so hit-based measurements
                   of "life losses" in earlier tasks overcount Stage 3 by one per affected game; death-count-based ones (M192's own
                   `by_stage.lives_lost`) do not. This is a finding, reported, not a correction of anything committed.
  * step == decision index == logical_frame - 1 (action_repeat 1; asserted per stage against the record's own decision count).
  * BAND         = the quartile of the stage's own length the hit falls in (0 = first quarter ... 3 = last); the records carry no
                   per-frame boss-phase log, only `m97obs.boss_first_active_frame` (the first frame ANY boss -- midboss included -- was
                   active), so the boss split here is pre-boss / boss-seen, and midboss and boss cannot be told apart. That is a finding.
  * SOURCE of a Bomb: executed at step i while alive -> `hold.json: alive_requests[i][1]` ('rule' = M98's rule, 'learned' = the learned
                   head, 'both'); executed while not alive -> death-bomb layer iff `db.json: requests` holds a step in [i-12, i].
Usage: python3 -I m196_diagnosis.py --repo <research/rsi> --out <diagnosis.json>
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

WINDOW = 12                       # native death-bomb window, frames (m150.WINDOW)
BANDS = 4                         # quartiles of the stage's own length
TAIL = 0.97                       # a hit this far into a stage may be a free closing-tail hit (see the docstring)
ARMS = ('mix', 'safe', 'move')
M192_DIR = 'evidence/m192_mix_stage_policy_20261223'
M178_DIR = 'evidence/m178_safe_base_fresh_20261219'
M190_DIR = 'evidence/m190_move_whole_game_20261223'
LUNATIC_ROWS = ('s1l', 's2l', 's3l', 's4l', 's5l', 's6l')


# ----------------------------------------------------------------- loading
def read_json(p):
    with open(p, 'r') as f:
        return json.load(f)


def game_files(repo, arm):
    """The 48 committed whole-game JSONs of one arm, with the directory their per-stage records live in."""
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
                g = read_json(p)
                if g['diff'] == 'l':
                    out.append((p, base))
    return out


def stage_records(base, stage, missing):
    """The per-stage side records: bomb / hold / db / life5 / m97obs / episode report."""
    d = base / stage['row'] / stage['cand'] / 'bomb'
    seed = stage['seed']
    got = {}
    for key, ext in (('bomb', 'bomb.json'), ('hold', 'hold.json'), ('db', 'db.json'),
                     ('life5', 'life5.json'), ('m97obs', 'm97obs.json'), ('report', 'json')):
        p = d / f'{seed}.{ext}'
        if p.exists():
            got[key] = read_json(p)
        else:
            got[key] = None
            missing.append(str(p))
    return got


# ----------------------------------------------------------------- pure analysis
def hit_anatomy(life_losses, bombs):
    """m150.hit_anatomy, reimplemented: one entry per hit; SAVED iff a Bomb requested while not alive is confirmed in the window."""
    out = []
    for q in life_losses:
        i = int(q['step'])
        sv = [b for b in bombs
              if i < int(b['step']) <= i + WINDOW and not b['alive'][0] and b['alive'][1] and int(b['bombs_used_delta']) > 0]
        out.append({'step': i, 'stock': int(q['stock_before']), 'saved': bool(sv),
                    'bomb_step': int(sv[0]['step']) if sv else None})
    return out


def band_of(step, decisions):
    """Quartile of the stage's own length (0..3)."""
    if decisions <= 0:
        return 0
    return min(BANDS - 1, (int(step) * BANDS) // int(decisions))


def split_free_tail(unsaved, deaths, decisions):
    """(charged hits, free closing-tail hits). The engine charged `deaths` of the `unsaved` hits; the excess must be in the closing tail."""
    k = len(unsaved) - int(deaths)
    if k <= 0:
        return unsaved, []
    return unsaved[:-k], unsaved[-k:]


def requests_before(alive_requests, cancelled, step, w):
    """(any alive request in [step-w, step], any of them cancelled by the hold layer)."""
    hit = [q for q in alive_requests if step - w <= int(q[0]) <= step]
    return bool(hit), any(int(q[0]) in cancelled for q in hit)


def bomb_sources(bombs, alive_requests, db_requests, rule_requests):
    """Confirmed Bomb casts by source.

    While ALIVE the hold layer's own record names the source of the pending request at that decision ('rule' = M98's shield rule,
    'learned' = the learned Bomb head, 'both'). While NOT alive (a death-bomb) no such record exists, so the source is identified by
    elimination over the three layers the stack actually has: the M150 death-bomb layer logs its own requests (`db.json: requests`),
    the M98 rule logs its own (`bomb.json: requests` = BombState.requests), and what is left can only be the learned head, because the
    pinned hold guard fails closed on a pending Bomb with no known source.
    """
    req = {int(q[0]): str(q[1]) for q in alive_requests}
    dbr = set(int(i) for i in db_requests)
    rule = set(int(q[0]) for q in rule_requests)
    c = collections.Counter()
    for b in bombs:
        if int(b['bombs_used_delta']) <= 0:
            continue
        i = int(b['step'])
        if b['alive'][0]:
            c['alive_' + req.get(i, 'unattributed')] += 1
        elif i in dbr:
            c['db_layer_not_alive'] += 1
        elif i in rule:
            c['rule_not_alive'] += 1
        else:
            c['learned_not_alive'] += 1
    return c


def life_items(life5):
    """(spawned, collected, missed) LIFE items (type 10) in the stage, from life5.items[] = [id, first_step, x, y, alive, last_step, collected]."""
    if not life5:
        return (0, 0, 0)
    it = life5.get('items', [])
    col = sum(1 for x in it if x[6])
    return (len(it), col, len(it) - col)


def timed_extends(life5):
    """Steps at which a LIFE item was collected (lives rose): life5.items[] = [id, first_step, x, y, alive, last_step, collected]."""
    if not life5:
        return []
    return sorted(int(it[5]) for it in life5.get('items', []) if it[5] is not None and it[6])


# ----------------------------------------------------------------- per game
def analyse_game(path, base, missing, problems, free_tail, arm=''):
    g = read_json(path)
    key = f"{g['lineage']}_{g['first_seed']}"
    out = {'key': key, 'lineage': int(g['lineage']), 'first_seed': int(g['first_seed']),
           'cleared': bool(g['one_credit_clear']), 'stages_cleared': int(g['stages_cleared']),
           'decisions': int(g['decisions']), 'stages': [], 'losses': []}
    for st in g['stages']:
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
        if int(st['end']['logical_frame']) != dec + 1 and not int(st['end']['game_over']):
            problems.append(f'{key} stage {st["stage"]}: logical_frame {st["end"]["logical_frame"]} != decisions+1 {dec + 1}')
        hits = hit_anatomy(b['life_losses'], b['bombs'])
        unsaved = [x for x in hits if not x['saved']]
        deaths = int(st['end']['deaths']) - int(st['start']['deaths'])
        real, free = split_free_tail(unsaved, deaths, dec)
        if len(real) != deaths:
            problems.append(f'{key} stage {st["stage"]}: {len(unsaved)} unsaved hits, engine charged {deaths}')
        for x in free:
            frac = x['step'] / dec if dec else 0
            if frac < TAIL:
                problems.append(f'{key} stage {st["stage"]}: uncharged hit at {x["step"]} is at fraction {frac:.4f} < {TAIL} of the stage')
            free_tail.append({'arm': arm, 'game': key, 'stage': int(st['stage']), 'row': st['row'], 'step': x['step'],
                              'stage_decisions': dec, 'frac': round(frac, 4), 'bomb_stock': x['stock'],
                              'stage_cleared': bool(st['cleared'])})
        rep = rec['report'] or {}
        alive = int((rep.get('report') or {}).get('alive_frames', 0))
        fatal = {k: int(v) for k, v in (rep.get('fatal') or {}).items() if isinstance(v, int)}
        mech = {k: int(v) for k, v in (rep.get('mechanism') or {}).items() if isinstance(v, int)}
        src = bomb_sources(b['bombs'], h['alive_requests'], db['requests'] if db else [], b['requests'])
        stock_hist = collections.Counter(int(q[2]) for q in h['alive_requests'])
        boss0 = (rec['m97obs'] or {}).get('boss_first_active_frame')
        # lives held at each hit: start.lives, minus the real losses already taken, plus the extends already collected.
        ext = timed_extends(rec['life5'])
        gains = int(st['end']['lives']) - int(st['start']['lives']) + deaths
        untimed = gains - len(ext)
        if untimed < 0:
            problems.append(f'{key} stage {st["stage"]}: {len(ext)} timed extends exceed the {gains} the snapshots imply')
            untimed = 0
        cancelled = set(int(i) for i in h['cancelled'])
        taken = 0
        for x in real:
            lives_lower = int(st['start']['lives']) - taken + sum(1 for e in ext if e <= x['step'])
            taken += 1
            row = {'game': key, 'lineage': int(g['lineage']), 'stage': int(st['stage']), 'row': st['row'],
                   'step': x['step'], 'stage_decisions': dec, 'band': band_of(x['step'], dec),
                   'frac': round(x['step'] / dec, 4) if dec else None,
                   'boss_seen': None if boss0 is None else bool(x['step'] + 1 >= int(boss0)),
                   'bomb_stock': x['stock'], 'bomb_active_before': bool(
                       [q for q in b['life_losses'] if int(q['step']) == x['step']][0].get('bomb_active_before')),
                   'lives_lower': lives_lower, 'lives_untimed_extends': untimed,
                   'lives_exact': untimed == 0}
            for w in (30, 60, 120):
                any_req, any_cancelled = requests_before(h['alive_requests'], cancelled, x['step'], w)
                row[f'req_{w}'] = any_req
                row[f'req_{w}_cancelled'] = any_cancelled
            # the death-bomb layer's own window at this hit
            wnd = [q for q in (db['window'] if db else []) if x['step'] <= int(q[0]) <= x['step'] + WINDOW]
            dbq = [i for i in (db['requests'] if db else []) if x['step'] <= int(i) <= x['step'] + WINDOW]
            row['db_window_frames'] = len(wnd)
            row['db_fired'] = bool(dbq)
            row['db_allowed_in_window'] = any(int(q[3]) for q in wnd)
            row['db_pending_in_window'] = any(int(q[4]) for q in wnd)
            out['losses'].append(row)
        out['stages'].append({
            'stage': int(st['stage']), 'row': st['row'], 'seed': int(st['seed']), 'decisions': dec,
            'alive_frames': alive, 'cleared': bool(st['cleared']), 'hits': len(hits),
            'saved': len(hits) - len(unsaved), 'free_tail_hits': len(free),
            'lives_lost': len(real), 'deaths_snapshot': deaths, 'bombs_used': int(st['end']['bombs_used']) - int(st['start']['bombs_used']),
            'bomb_sources': dict(src), 'boss_first_active_frame': boss0,
            'alive_requests': len(h['alive_requests']), 'cancelled': len(h['cancelled']),
            'db_requests': len(db['requests']) if db else None, 'db_window': len(db['window']) if db else None,
            'start': {k: st['start'][k] for k in ('lives', 'bombs', 'bomb_fragments', 'life_fragments', 'stored_power', 'bombs_used', 'deaths')},
            'end': {k: st['end'][k] for k in ('lives', 'bombs', 'bomb_fragments', 'life_fragments', 'stored_power', 'bombs_used', 'deaths',
                                              'game_over', 'episode_status')},
            'score_lives': int(st['account']['score_lives']), 'timed_extends': len(ext), 'untimed_extends': untimed,
            'fatal': fatal, 'mechanism': mech, 'graze': int((rep.get('report') or {}).get('graze', 0)),
            'life_items': list(life_items(rec['life5'])),
            'stock_at_alive_requests': dict(sorted(stock_hist.items()))})
    return out


# ----------------------------------------------------------------- aggregation
def aggregate(games):
    total = sum(len(g['losses']) for g in games)
    by_stage = collections.Counter()
    by_cell = collections.Counter()
    by_cell_boss = collections.Counter()
    alive_by_stage = collections.Counter()
    bombs_by_stage = collections.defaultdict(collections.Counter)
    saved = sum(s['saved'] for g in games for s in g['stages'])
    hits = sum(s['hits'] for g in games for s in g['stages'])
    free_hits = sum(s['free_tail_hits'] for g in games for s in g['stages'])
    saved_by_stage, hits_by_stage, req_by_stage, canc_by_stage = (collections.Counter() for _ in range(4))
    fatal_by_stage = collections.defaultdict(collections.Counter)
    mech_by_stage = collections.defaultdict(collections.Counter)
    items_by_stage = collections.defaultdict(collections.Counter)
    stock_req = collections.Counter()
    for g in games:
        for s in g['stages']:
            by_stage[s['stage']] += s['lives_lost']
            alive_by_stage[s['stage']] += s['alive_frames']
            saved_by_stage[s['stage']] += s['saved']
            hits_by_stage[s['stage']] += s['hits']
            req_by_stage[s['stage']] += s['alive_requests']
            canc_by_stage[s['stage']] += s['cancelled']
            li = s['life_items']
            items_by_stage[s['stage']]['spawned'] += li[0]
            items_by_stage[s['stage']]['collected'] += li[1]
            items_by_stage[s['stage']]['missed'] += li[2]
            for k, v in s['stock_at_alive_requests'].items():
                stock_req[int(k)] += v
            for k, v in s['fatal'].items():
                fatal_by_stage[s['stage']][k] += v
            for k, v in s['mechanism'].items():
                mech_by_stage[s['stage']][k] += v
            for k, v in s['bomb_sources'].items():
                bombs_by_stage[s['stage']][k] += v
        for q in g['losses']:
            by_cell[(q['stage'], q['band'])] += 1
            by_cell_boss[(q['stage'], 'boss' if q['boss_seen'] else 'pre-boss' if q['boss_seen'] is not None else '?')] += 1
    cells = sorted(by_cell.items(), key=lambda kv: (-kv[1], kv[0]))
    cover, smallest = 0, []
    for (stage, band), n in cells:
        if cover * 2 >= total:
            break
        smallest.append({'stage': stage, 'band': band, 'lives': n})
        cover += n
    # Bomb-in-hand anatomy
    anat = {}
    losses = [q for g in games for q in g['losses']]
    for name, sel in (('all', lambda q: True), ('stage5', lambda q: q['stage'] == 5), ('stage6', lambda q: q['stage'] == 6),
                      ('stages1_4', lambda q: q['stage'] <= 4)):
        ls = [q for q in losses if sel(q)]
        n = len(ls)
        stock_pos = [q for q in ls if q['bomb_stock'] > 0]
        anat[name] = {
            'lives_lost': n,
            'with_bomb_in_stock': len(stock_pos),
            'share_with_bomb_in_stock': round(len(stock_pos) / n, 4) if n else None,
            'stock_0': n - len(stock_pos),
            'stock_histogram': dict(sorted(collections.Counter(q['bomb_stock'] for q in ls).items())),
            'bomb_active_at_hit': sum(1 for q in ls if q['bomb_active_before']),
            'db_fired_and_life_lost_anyway': sum(1 for q in ls if q['db_fired']),
            'db_window_seen': sum(1 for q in ls if q['db_window_frames'] > 0),
            'db_allowed_in_window': sum(1 for q in ls if q['db_allowed_in_window']),
            'db_pending_in_window': sum(1 for q in ls if q['db_pending_in_window']),
            'lives_exact_share': round(sum(1 for q in ls if q['lives_exact']) / n, 4) if n else None,
            'lives_lower_histogram': dict(sorted(collections.Counter(q['lives_lower'] for q in ls).items())),
            'lives_histogram_exact_only': dict(sorted(collections.Counter(q['lives_lower'] for q in ls if q['lives_exact']).items())),
        }
        for w in (30, 60, 120):
            req = [q for q in ls if q[f'req_{w}']]
            anat[name][f'request_in_prev_{w}'] = len(req)
            anat[name][f'request_in_prev_{w}_cancelled'] = sum(1 for q in req if q[f'req_{w}_cancelled'])
            no_req = [q for q in stock_pos if not q[f'req_{w}']]
            anat[name][f'bomb_in_stock_and_no_request_in_prev_{w}'] = len(no_req)
            anat[name][f'share_bomb_in_stock_and_no_request_in_prev_{w}'] = round(len(no_req) / n, 4) if n else None
    # what is left over at the end of the game
    left = []
    for g in games:
        if not g['stages']:
            continue
        last = g['stages'][-1]
        left.append({'game': g['key'], 'cleared': g['cleared'], 'stage': last['stage'], 'game_over': int(last['end']['game_over']),
                     'lives': int(last['end']['lives']), 'bombs': int(last['end']['bombs']),
                     'life_fragments': int(last['end']['life_fragments']), 'bomb_fragments': int(last['end']['bomb_fragments']),
                     'stored_power': int(last['end']['stored_power'])})
    leftover = {
        'games': len(left),
        'cleared': sum(1 for x in left if x['cleared']),
        'game_over': sum(1 for x in left if x['game_over']),
        'bombs_at_end_total': sum(x['bombs'] for x in left),
        'bombs_at_end_histogram': dict(sorted(collections.Counter(x['bombs'] for x in left).items())),
        'lives_at_end_total': sum(x['lives'] for x in left),
        'lives_at_end_histogram': dict(sorted(collections.Counter(x['lives'] for x in left).items())),
        'life_fragments_at_end_total': sum(x['life_fragments'] for x in left),
        'bomb_fragments_at_end_total': sum(x['bomb_fragments'] for x in left),
        'per_game': left,
    }
    # Bombs per 1,000 alive frames, by source and stage
    rate = {}
    for stage in sorted(alive_by_stage):
        a = alive_by_stage[stage]
        c = bombs_by_stage[stage]
        rate[str(stage)] = {'alive_frames': a, 'bombs_confirmed': sum(c.values()),
                            'per_1000_alive': round(sum(c.values()) * 1000 / a, 4) if a else None,
                            'by_source': dict(sorted(c.items())),
                            'by_source_per_1000_alive': {k: round(v * 1000 / a, 4) for k, v in sorted(c.items())} if a else None}
    # Bomb economy. START_BOMBS = 3 (whole_game.START_BOMBS): a game starts with 3 and the stock is refilled to 3 after every death,
    # so each life pays for up to 3 Bombs. Items and fragments are the residual of the accounting identity.
    spent = sum(sum(c.values()) for c in bombs_by_stage.values())
    saves = sum(v for c in bombs_by_stage.values() for k, v in c.items() if k.endswith('not_alive'))
    left = sum(int(g['stages'][-1]['end']['bombs']) for g in games if g['stages'])
    granted = 3 * len(games) + 3 * total
    economy = {'bombs_confirmed': spent, 'death_bombs': saves, 'proactive_while_alive': spent - saves,
               'bombs_at_end': left, 'granted_by_start_and_refills': granted,
               'residual_from_items_and_fragments': spent + left - granted,
               'saves_per_life_lost': round(saves / total, 4) if total else None,
               'proactive_per_life_lost': round((spent - saves) / total, 4) if total else None,
               'hits_per_life_lost': round(hits / total, 4) if total else None,
               'alive_frames': sum(alive_by_stage.values()),
               'hits_per_1000_alive': round(hits * 1000 / sum(alive_by_stage.values()), 4) if alive_by_stage else None,
               'lives_lost_per_1000_alive': round(total * 1000 / sum(alive_by_stage.values()), 4) if alive_by_stage else None}
    return {
        'economy': economy,
        'lives_lost_total': total,
        'hits_total': hits,
        'saved_by_death_bomb': saved,
        'free_tail_hits': free_hits,
        'lives_lost_by_stage': {str(k): by_stage[k] for k in sorted(by_stage)},
        'hits_by_stage': {str(k): hits_by_stage[k] for k in sorted(hits_by_stage)},
        'saved_by_stage': {str(k): saved_by_stage[k] for k in sorted(saved_by_stage)},
        'alive_requests_by_stage': {str(k): req_by_stage[k] for k in sorted(req_by_stage)},
        'cancelled_by_stage': {str(k): canc_by_stage[k] for k in sorted(canc_by_stage)},
        'share_of_hits_saved': round(saved / hits, 4) if hits else None,
        'fatal_by_stage': {str(k): dict(sorted(fatal_by_stage[k].items())) for k in sorted(fatal_by_stage)},
        'mechanism_by_stage': {str(k): dict(sorted(mech_by_stage[k].items())) for k in sorted(mech_by_stage)},
        'life_items_by_stage': {str(k): dict(sorted(items_by_stage[k].items())) for k in sorted(items_by_stage)},
        'stock_at_alive_requests': {str(k): stock_req[k] for k in sorted(stock_req)},
        'life_items_total': {k: sum(items_by_stage[s][k] for s in items_by_stage) for k in ('spawned', 'collected', 'missed')},
        'lives_lost_by_stage_band': {f'{s}:{b}': n for (s, b), n in sorted(by_cell.items())},
        'lives_lost_by_stage_boss': {f'{s}:{t}': n for (s, t), n in sorted(by_cell_boss.items())},
        'smallest_cells_over_half': {'cells': smallest, 'lives_covered': sum(c['lives'] for c in smallest),
                                     'share': round(sum(c['lives'] for c in smallest) / total, 4) if total else None},
        'bomb_in_hand': anat,
        'leftover': leftover,
        'bomb_rate_by_stage': rate,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    repo = pathlib.Path(a.repo).resolve()
    res = {'task': 'M196', 'kind': 'diagnosis (report only; no verdict, no bar, no game played)', 'window_frames': WINDOW,
           'inputs': {'mix': M192_DIR, 'safe': M178_DIR, 'move': M190_DIR}, 'arms': {}}
    missing, problems, free_tail = [], [], []
    per_arm_games = {}
    for arm in ARMS:
        files = game_files(repo, arm)
        games = [analyse_game(p, base, missing, problems, free_tail, arm) for p, base in files]
        per_arm_games[arm] = games
        res['arms'][arm] = {'games': len(games), 'rows': sorted({s['row'] for g in games for s in g['stages']}),
                            **aggregate(games)}
    res['missing_inputs'] = missing
    res['free_tail_hits'] = free_tail
    # Cross-check against M192's own committed result: its by_stage lives_lost for both arms must equal what this script counts.
    m192 = read_json(repo / M192_DIR / 'result.json')
    cross = {}
    for arm in ('mix', 'safe'):
        mine = res['arms'][arm]['lives_lost_by_stage']
        theirs = {k: int(v['lives_lost']) for k, v in m192['by_stage'][arm].items()}
        bmine = {k: v['bombs_confirmed'] for k, v in res['arms'][arm]['bomb_rate_by_stage'].items()}
        btheirs = {k: int(v['bombs_used']) for k, v in m192['by_stage'][arm].items()}
        cross[arm] = {'m196': mine, 'm192_result': theirs, 'equal': mine == theirs,
                      'm196_total': sum(mine.values()), 'm192_total': sum(theirs.values()),
                      'bombs_m196': bmine, 'bombs_m192_result': btheirs, 'bombs_equal': bmine == btheirs,
                      'bombs_m196_total': sum(bmine.values()), 'bombs_m192_total': sum(btheirs.values())}
        if mine != theirs:
            problems.append(f'{arm}: per-stage lives lost {mine} != M192 result {theirs}')
        if bmine != btheirs:
            problems.append(f'{arm}: per-stage Bombs confirmed {bmine} != M192 result bombs_used {btheirs}')
    # the MOVE whole-game arm is cross-checked against the same result's report-only copy of M190
    mine = res['arms']['move']['lives_lost_by_stage']
    theirs = {k: int(v['lives_lost']) for k, v in m192['report_only']['m190_move_wg']['by_stage'].items()}
    cross['move'] = {'m196': mine, 'm192_report_only_m190': theirs, 'equal': mine == theirs,
                     'm196_total': sum(mine.values()), 'm190_total': sum(theirs.values())}
    if mine != theirs:
        problems.append(f'move: per-stage lives lost {mine} != M192 report_only m190_move_wg {theirs}')
    res['cross_check_m192_by_stage'] = cross
    res['integrity_problems'] = problems
    # side-by-side headline
    m, s = res['arms']['mix'], res['arms']['safe']
    res['side_by_side'] = {
        'lives_lost': {'mix': m['lives_lost_total'], 'safe': s['lives_lost_total']},
        'hits': {'mix': m['hits_total'], 'safe': s['hits_total']},
        'saved_by_death_bomb': {'mix': m['saved_by_death_bomb'], 'safe': s['saved_by_death_bomb']},
        'by_stage': {'mix': m['lives_lost_by_stage'], 'safe': s['lives_lost_by_stage']},
        'share_bomb_in_stock': {'mix': m['bomb_in_hand']['all']['share_with_bomb_in_stock'],
                                'safe': s['bomb_in_hand']['all']['share_with_bomb_in_stock']},
        'share_bomb_in_stock_no_request_120': {'mix': m['bomb_in_hand']['all']['share_bomb_in_stock_and_no_request_in_prev_120'],
                                               'safe': s['bomb_in_hand']['all']['share_bomb_in_stock_and_no_request_in_prev_120']},
        'bombs_at_end_total': {'mix': m['leftover']['bombs_at_end_total'], 'safe': s['leftover']['bombs_at_end_total']},
    }
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    per = pathlib.Path(a.out).with_name('losses.json')
    per.write_text(json.dumps({arm: [q for g in per_arm_games[arm] for q in g['losses']] for arm in ARMS},
                              indent=0, sort_keys=True) + '\n')
    stages = pathlib.Path(a.out).with_name('stages.json')
    stages.write_text(json.dumps({arm: [{'game': g['key'], **s} for g in per_arm_games[arm] for s in g['stages']] for arm in ARMS},
                                 indent=0, sort_keys=True) + '\n')
    print(json.dumps({'mix_lives': m['lives_lost_total'], 'safe_lives': s['lives_lost_total'],
                      'missing_inputs': len(missing), 'integrity_problems': len(problems)}, sort_keys=True))
    return 0 if not problems and not missing else 1


if __name__ == '__main__':
    sys.exit(main())
