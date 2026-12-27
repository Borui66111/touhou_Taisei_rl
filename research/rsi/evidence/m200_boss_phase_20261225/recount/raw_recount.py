#!/usr/bin/env python3
"""M200 independent raw recount (stdlib only, run with `python3 -I`; it imports NO project module).

It reads only committed files -- M200's observer records and replay records, and M192's own committed games and per-stage side records -- and recomputes, from
scratch:
  * the boss timeline of every stage from the committed run-length record, its coverage of [0, decisions], the boss-activation RUNS and so the role of every
    boss-active stretch (run 0 = midboss, run 1 = boss, run k >= 2 = boss<k>), and the attack spans inside each run;
  * M196's hit model over M192's own committed `bomb.json`: HIT = an alive->not-alive transition, SAVED = a death bomb confirmed inside the 12-frame window,
    FREE = the closing-tail excess over `end.deaths - start.deaths`, FATAL = the rest;
  * the cell of every fatal and every saved hit, and whether every fatal hit lands in exactly one cell;
  * the read-only gate: every stage of every replay digest-equal (the pinned replay's own `equal` rows), the decision count equal to the committed game's and to
    the sum of the observer's per-stage counts, and M161's balance clean;
  * the top-3 share of the Stage 5 + Stage 6 boss-side fatal hits, and the verdict under M200's preregistered reading.
It then ASSERTS exactly the driver's own gating set (GATING in m200_boss_phase.py) against the driver's committed result.json, and reports -- never gates -- the
saved hits, the free-tail hits, the `none` cells, the per-stage / per-role / per-phase-type tables, the segment counts, the boss-side share, and the agreement
with M192's own committed per-stage life counts.

Constants, from the game's own source: the death-bomb window is 12 frames (m150.WINDOW, M196's own value); `phase_type` is the game's `AttackType + 1`
(src/boss.h:42-50, patch 0001 snapshot_boss), so 3 / 4 / 5 are the spell types (Spellcard / SurvivalSpell / ExtraSpell) and 0 means no current attack; 65535
(UINT16_MAX) is "this attack carries no spell info".

Usage: python3 -I evidence/m200_boss_phase_20261225/recount/raw_recount.py [step0|cp1] > ...
"""
import collections
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parent
RSI = EV.parent.parent
M192 = RSI / 'evidence' / 'm192_mix_stage_policy_20261223'
WINDOW = 12
TAIL = Fraction(97, 100)
SPELL_TYPES = (3, 4, 5)
TYPE_NAME = {0: 'none', 1: 'normal', 2: 'move', 3: 'spellcard', 4: 'survival_spell', 5: 'extra_spell'}
LATE = (5, 6)
TOP_N = 3
MIN_SHARE, FALS_SHARE = Fraction(1, 4), Fraction(1, 10)
PANEL = [(p, x) for x in (173192, 173198, 173204, 173210) for p in (48500, 48600, 48700)]


def read(p):
    return json.loads(pathlib.Path(p).read_text())


def game_dir(p, first):
    for sub in ('cp1/mix', 'rest/mix'):
        f = M192 / sub / 'games' / f'{p}_{first}.json'
        if f.exists():
            return f, M192 / sub
    raise SystemExit(f'no committed M192 game {p}_{first}')


def side(base, game, row, ext):
    f = base / row['row'] / game['cand'] / 'bomb' / f"{row['seed']}.{ext}"
    return read(f) if f.exists() else None


# ----------------------------------------------------------------- the timeline, from the committed run-length record
def spans_of(runs, stage):
    """[(start, end, cell)] over the stage, naming the role from the boss-activation run index."""
    out, k, prev = [], -1, False
    for r in runs:
        start, end, active, idx, ptype, sid, sact = (int(x) for x in r[:7])
        if active and not prev:
            k += 1
        prev = bool(active)
        if active:
            role = 'midboss' if k == 0 else 'boss' if k == 1 else f'boss{k}'
            out.append((start, end, {'key': f's{stage}:{role}:a{idx}', 'role': role, 'attack_index': idx, 'phase_type': ptype,
                                     'phase_type_name': TYPE_NAME.get(ptype, str(ptype)), 'spell_id': sid,
                                     'spell': ptype in SPELL_TYPES, 'spell_active': bool(sact), 'boss_side': True}))
        else:
            out.append((start, end, {'key': f's{stage}:none:a-1', 'role': 'none', 'attack_index': -1, 'phase_type': 0,
                                     'phase_type_name': 'none', 'spell_id': -1, 'spell': False, 'spell_active': False, 'boss_side': False}))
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


# ----------------------------------------------------------------- one game
def one(prefix, p, first):
    phase = read(f'{prefix}.phase.json')
    replay = read(f'{prefix}.json')
    gf, base = game_dir(p, first)
    game = read(gf)
    obs = {int(s['stage']): s for s in phase['stages']}
    fatal_cells, late_cells, saved_cells = collections.Counter(), collections.Counter(), collections.Counter()
    per_stage, problems = {}, []
    roles, ptypes = collections.Counter(), collections.Counter()
    fatal_n = saved_n = free_n = boss_side = unattributed = 0
    cover_all = first_frame_all = True
    for row in game['stages']:
        k = int(row['stage'])
        s = obs.get(k)
        if s is None:
            problems.append(f'stage {k}: no observer record')
            continue
        dec = int(row['decisions'])
        if int(s['decisions']) != dec:
            problems.append(f"stage {k}: observer {s['decisions']} decisions != committed {dec}")
        cover_all = cover_all and covers(s['runs'], int(s['decisions']))
        o97 = side(base, game, row, 'm97obs.json')
        if o97 is not None:
            first_frame_all = first_frame_all and o97.get('boss_first_active_frame') == s.get('first_boss_active_logical_frame')
        bomb = side(base, game, row, 'bomb.json')
        if bomb is None:
            problems.append(f'stage {k}: bomb record missing')
            continue
        if int(bomb['decisions']) != dec or int(bomb['steps']) != dec:
            problems.append(f"stage {k}: bomb record decisions {bomb['decisions']}/{bomb['steps']} != stage {dec}")
        deaths = int(row['end']['deaths']) - int(row['start']['deaths'])
        hits = hits_of(bomb)
        unsaved = [x for x in hits if not x['saved']]
        saved = [x for x in hits if x['saved']]
        fatal, free = split(unsaved, deaths)
        if len(fatal) != deaths:
            problems.append(f"stage {k}: {len(unsaved)} unsaved hits, the engine charged {deaths}")
        for x in free:
            if dec and Fraction(int(x['step']), dec) < TAIL:
                problems.append(f"stage {k}: uncharged hit at {x['step']} at fraction {float(x['step']) / dec:.4f}")
        spans = spans_of(s['runs'], k)
        fatal_n += len(fatal)
        saved_n += len(saved)
        free_n += len(free)
        st = {'fatal': len(fatal), 'saved': len(saved), 'free_tail': len(free), 'hits': len(hits), 'deaths': deaths,
              'decisions': dec, 'boss_active_frames': int(s['boss_active_frames']), 'segments': runs_count(s['runs']),
              'fatal_boss_side': 0, 'fatal_spell': 0,
              'first_boss_active_logical_frame': s.get('first_boss_active_logical_frame'),
              'm97obs_boss_first_active_frame': (o97 or {}).get('boss_first_active_frame')}
        for x in fatal:
            c = cell_at(spans, x['step'])
            if c is None or not 0 <= int(x['step']) < int(s['decisions']):
                unattributed += 1
                problems.append(f"stage {k}: fatal hit at step {x['step']} unattributed")
                continue
            fatal_cells[c['key']] += 1
            roles[f"s{k}:{c['role']}"] += 1
            ptypes[c['phase_type_name']] += 1
            if c['boss_side']:
                boss_side += 1
                st['fatal_boss_side'] += 1
                if k in LATE:
                    late_cells[c['key']] += 1
            if c['spell']:
                st['fatal_spell'] += 1
        for x in saved:
            c = cell_at(spans, x['step'])
            if c is not None:
                saved_cells[c['key']] += 1
        per_stage[str(k)] = st
    eq = (bool(replay.get('pass')) and len(replay.get('equal', [])) == len(game['stages'])
          and all(all(z) for z in replay.get('equal', [])))
    dec_ok = int(replay.get('decisions', -1)) == int(game['decisions']) == sum(int(s['decisions']) for s in phase['stages'])
    return {'lineage': p, 'first_seed': first, 'cleared': bool(game['one_credit_clear']), 'decisions': int(game['decisions']),
            'fatal_hits': fatal_n, 'saved_hits': saved_n, 'free_tail_hits': free_n, 'fatal_boss_side': boss_side,
            'unattributed': unattributed, 'attributed': sum(fatal_cells.values()),
            'every_fatal_hit_attributed': unattributed == 0 and sum(fatal_cells.values()) == fatal_n,
            'fatal_cells': dict(fatal_cells), 'late_boss_side_cells': dict(late_cells), 'saved_cells': dict(saved_cells),
            'by_stage': per_stage, 'by_stage_role': dict(roles), 'fatal_by_phase_type': dict(ptypes),
            'cover_ok': cover_all, 'm97obs_first_frame_equal': first_frame_all,
            'digest_equal': eq, 'decisions_equal': dec_ok, 'balance_clean': not replay.get('balance', {}).get('failures'),
            'problems': problems}


def top_share(counter, n=TOP_N):
    total = sum(int(v) for v in counter.values())
    rows = sorted(((str(k), int(v)) for k, v in counter.items()), key=lambda kv: (-kv[1], kv[0]))[:n]
    return (Fraction(sum(v for _k, v in rows), total) if total else Fraction(0)), rows, total


def m192_restricted_per_stage():
    """M192's OWN committed per-stage life counts, restricted to the twelve panel games (recomputed from `end.deaths - start.deaths`)."""
    out = collections.Counter()
    for p, x in PANEL:
        gf, _base = game_dir(p, x)
        for row in read(gf)['stages']:
            out[str(int(row['stage']))] += int(row['end']['deaths']) - int(row['start']['deaths'])
    return dict(sorted(out.items()))


def main(phase):
    if phase == 'step0':
        prefixes = [(EV / 'checks' / 'phase' / f'{PANEL[0][0]}_{PANEL[0][1]}', *PANEL[0])]
    else:
        prefixes = [(EV / 'cp1' / 'phase' / f'{p}_{x}', p, x) for p, x in PANEL]
    per, missing = [], []
    for pre, p, x in prefixes:
        if not (pathlib.Path(f'{pre}.phase.json').exists() and pathlib.Path(f'{pre}.json').exists()):
            missing.append([p, x])
            continue
        per.append(one(pre, p, x))
    n = len(per)
    gate = {'read_only_digest_equal': all(g['digest_equal'] for g in per) and bool(per),
            'decisions_equal': all(g['decisions_equal'] for g in per) and bool(per),
            'balance_clean': all(g['balance_clean'] for g in per) and bool(per),
            'every_fatal_hit_attributed': all(g['every_fatal_hit_attributed'] for g in per) and bool(per),
            'games_complete': n == len(prefixes) and not missing}
    late = collections.Counter()
    allc = collections.Counter()
    saved = collections.Counter()
    by_stage, roles, ptypes, segs = {}, collections.Counter(), collections.Counter(), collections.Counter()
    for g in per:
        for k, v in g['late_boss_side_cells'].items():
            late[k] += int(v)
        for k, v in g['fatal_cells'].items():
            allc[k] += int(v)
        for k, v in g['saved_cells'].items():
            saved[k] += int(v)
        for k, v in g['by_stage'].items():
            d = by_stage.setdefault(k, {f: 0 for f in ('fatal', 'saved', 'free_tail', 'hits', 'deaths', 'fatal_boss_side', 'fatal_spell',
                                                       'boss_active_frames', 'decisions')})
            for f in d:
                d[f] += int(v.get(f, 0))
            segs[f"s{k}:{int(v.get('segments', 0))}"] += 1
        for k, v in g['by_stage_role'].items():
            roles[k] += int(v)
        for k, v in g['fatal_by_phase_type'].items():
            ptypes[k] += int(v)
    share, rows, total = top_share(late)
    share_all, rows_all, total_all = top_share(allc)
    clean = all(gate.values())
    verdict = 'INDETERMINATE'
    if clean:
        verdict = 'SUPPORTED' if share >= MIN_SHARE else 'FALSIFIED' if share < FALS_SHARE else 'INDETERMINATE'
    fatal = sum(g['fatal_hits'] for g in per)
    boss_side = sum(g['fatal_boss_side'] for g in per)
    m192_stage = m192_restricted_per_stage() if phase == 'cp1' else None
    out = {'phase': phase, 'games': n, 'missing': missing, 'gate': gate, 'gate_clean': clean, 'verdict': verdict,
           'late_boss_side_fatal_hits': total, 'top3_share': str(share), 'top3_share_float': round(float(share), 4), 'top_cells': rows,
           'thresholds': {'supported_share_at_least': str(MIN_SHARE), 'falsified_share_below': str(FALS_SHARE), 'top_n': TOP_N,
                          'late_stages': list(LATE)},
           'report_only': {
               'fatal_hits': fatal, 'saved_hits': sum(g['saved_hits'] for g in per), 'free_tail_hits': sum(g['free_tail_hits'] for g in per),
               'fatal_boss_side': boss_side, 'boss_side_share': str(Fraction(boss_side, fatal) if fatal else 0),
               'boss_side_share_float': round(float(Fraction(boss_side, fatal)), 4) if fatal else None,
               'top_cells_all_stages': rows_all, 'top3_share_all_stages': str(share_all), 'all_stage_cells_total': total_all,
               'cells_ranked_late': sorted(((k, int(v)) for k, v in late.items()), key=lambda kv: (-kv[1], kv[0]))[:20],
               'cells_ranked_all': sorted(((k, int(v)) for k, v in allc.items()), key=lambda kv: (-kv[1], kv[0]))[:20],
               'saved_cells_ranked': sorted(((k, int(v)) for k, v in saved.items()), key=lambda kv: (-kv[1], kv[0]))[:20],
               'by_stage': by_stage, 'by_stage_role': dict(sorted(roles.items())), 'fatal_by_phase_type': dict(sorted(ptypes.items())),
               'segments_per_stage': dict(sorted(segs.items())),
               'cover_ok_all_games': all(g['cover_ok'] for g in per),
               'm97obs_first_frame_equal_all_games': all(g['m97obs_first_frame_equal'] for g in per),
               'm192_committed_per_stage_lives_restricted': m192_stage,
               'per_stage_agrees_with_m192': (None if m192_stage is None else
                                              {k: int(by_stage.get(k, {}).get('fatal', 0)) == int(v) for k, v in m192_stage.items()}),
               'problems': [q for g in per for q in g['problems']],
               'per_game_fatal': {f"{g['lineage']}_{g['first_seed']}": g['fatal_hits'] for g in per}},
           'per_game': [{k: v for k, v in g.items() if k not in ('by_stage', 'fatal_cells', 'saved_cells', 'by_stage_role',
                                                                 'fatal_by_phase_type')} for g in per],
           'per_stage': {f"{g['lineage']}_{g['first_seed']}": g['by_stage'] for g in per}}
    # assert exactly the driver's gating set against its committed result (cp1) or checks (step0)
    f = EV / ('result.json' if phase == 'cp1' else 'checks/checks.json')
    if f.exists():
        d = read(f)
        if phase == 'cp1':
            out['driver_agrees'] = {
                'verdict': d['verdict'] == verdict,
                'share': str(d['rule']['top3_share']) == str(share),
                'late_total': int(d['rule']['late_boss_side_fatal_hits']) == total,
                'top_cells': [[str(k), int(v)] for k, v in d['rule']['top_cells']] == [[k, v] for k, v in rows],
                'gating_set': sorted(d['rule']['gating_checks']) == sorted(list(gate) + ['top3_share_late_boss_side']),
                'conditions': all(bool(d['rule']['conditions'][k]) == bool(v) for k, v in gate.items())}
        else:
            c = d['conditions']
            out['driver_agrees'] = {
                'read_only_digest_equal': bool(c['read_only_digest_equal']) == bool(gate['read_only_digest_equal']),
                'decisions_equal': bool(c['g1_decisions_and_per_stage_equal']) == bool(gate['decisions_equal']),
                'balance_clean': bool(c['g2_unexplained_empty_and_balance_clean']) == bool(gate['balance_clean']),
                'every_fatal_hit_attributed': bool(c['g5_every_fatal_hit_attributed']) == bool(gate['every_fatal_hit_attributed']),
                'm97obs_first_frame_equal': bool(c['g7_m97obs_first_boss_frame_equal']) == all(g['m97obs_first_frame_equal'] for g in per),
                'cover_ok': bool(c['g8_timeline_partitions_the_stage']) == all(g['cover_ok'] for g in per),
                'fatal_hits': int(d['measure']['fatal_hits']) == fatal,
                'saved_hits': int(d['measure']['saved_hits']) == sum(g['saved_hits'] for g in per),
                'fatal_boss_side': int(d['measure']['fatal_boss_side']) == boss_side}
        out['driver_agrees']['all'] = all(out['driver_agrees'].values())
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0 if (not missing and clean) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'cp1'))
