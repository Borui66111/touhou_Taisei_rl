#!/usr/bin/env python3
"""M161 (lane A, LONG, eval only): play the whole game on one credit.

Brief claude/taisei-rsi-worker-brief-20261217-b.md, lane A 2 (supervisor Cycle 115).
H161: the standard stack clears all six stages of Taisei in one game, without a continue, on Easy.

ONE GAME = one process, one native player. Stage 1 starts as every episode so far (3 lives in all, 3 Bombs, power 100); every later stage is entered by
taisei_sim_next_stage (my_test/sim_rebuild/0003-sim-next-stage.patch, a SEPARATE library) with the player as the game hands it over. The policy (SHORT-143),
the observation, the fork histories and the layers start afresh at each stage, as at every episode start (whole_game.RepoState). A game ends when it is
lost, when a stage reaches its cap, or after Stage 6.
Stack (full_stack.py): SWITCHES below, fixed by the brief: DB + LIFE5 + HOLD1 (off on Stage 5 only if M158 is FALSIFIED) + SWEPT+BODY if M155 CP2 is SUPPORTED;
M160's member only if it is final and SUPPORTED by the preregistration.
TEST (final; not open before its preregistration): 16 games x three lineages per difficulty; Easy seeds 178700-178795, Normal 178800-178895, six consecutive
seeds per game, one per stage. Caps 20k / 20k / 20k / 20k / 30k / 40k.
  SUPPORTED (Easy, first capability) iff >= 5 of 48 games are cleared on one credit (Stage 6 won, continues 0, never game over, no unexplained invulnerability)
  AND the lowest-seed cleared game replays digest-equal from its single replay file. Normal: the same bar, a separate claim. 0 of 48 = NOT SHOWN.
STEP 0 (<= 1M): `identity` = committed episodes of Stages 3, 5 and 6 and of every switch, played one after another in ONE process with the new library
  (fresh resets): library, stack and restart between stages are exact; `pipeline` = one whole game (48600, Easy, 175970-175975) + its open-loop replay.
BUDGET: <= 16M decisions, hard 19M; 24 shards of 4 games (0-11 Easy, 12-23 Normal; brief 20261217-c), a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. A game cut by a
  stop makes the test INCOMPLETE. A crashed game follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: game / identity / replay (children), step0, m161-cp1 (runner entry, --shard i; builds the game library first), shard-stops, collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import full_stack as full  # noqa: E402  (pins std_stack; binds M160 / M155 / M156)
import whole_game as wg  # noqa: E402

m150, m155, m152, m156, m112, m104, m98, e9, fec = (full.m150, full.m155, full.m152, full.m156, full.m112, full.m104, full.m98, full.e9, full.fec)
import cap40  # noqa: E402

cap40.install(e9)                                                             # Stage 6 at 40,000 frames with the pinned drivers (M159)
m144, m136 = m150.m144, m155.m136
TASK_ID, PREREG_MARK = 'M161', 'M161 preregistration'
OUT_DIR = HERE / 'evidence' / 'm161_one_credit_20261217'
SIM = HERE.parents[1] / 'my_test' / 'sim_rebuild'
PARENTS, BOMB, RESULTS, P0 = list(m150.PARENTS), m150.BOMB, m150.RESULTS, 48600
CAP20, CAP30, CAP40 = m150.CAP20, m150.CAP30, cap40.CAP40
DIFFS, CAPS = {'e': 1, 'n': 2}, {1: CAP20, 2: CAP20, 3: CAP20, 4: CAP20, 5: CAP30, 6: CAP40}
FIRST = {'e': list(range(178700, 178796, 6)), 'n': list(range(178800, 178896, 6))}             # first seed of each game
PIPE_FIRST = {'e': 175970, 'n': 175976}
ROWS = GROUPS = tuple(f's{k}{d}' for d in DIFFS for k in CAPS)
STAGES = {f's{k}{d}': (k, v, CAPS[k], [f + k - 1 for f in FIRST[d]]) for d, v in DIFFS.items() for k in CAPS}
CONTACT, HOLD1_STAGE5 = m155.BODY, True                                       # the step-0 stack; the preregistration fixes the counted one (brief's rule)
SHARDS, GAMES_PER_SHARD = {'cp1': 24}, 4
BUDGET, TOTAL_HARD_STOP, MIN_GAMES = 16_000_000, 19_000_000, 5
JOBS = {'cp1': 'm161-cp1-20261217'}
PREFIX = 'm161_game_short143_of_'
SCAN_BLOCKS = ((178700, 178795), (178800, 178895), (175970, 175981))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 175223), (175300, 175333), (175900, 175969), (175982, 178575), (178600, 178695), (179000, 181999), (183000, 187519),
        (188000, 188455), (42152, 42167), (43000, 43099)]
CHECKS_LIMIT, GAME_TIMEOUT_S = 1_000_000, 5 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# step 0 (b): (row, lineage, seed, switches, committed episode). Stages 3, 5 and 6 of M155 CP1's `body` arm; HOLD1 and LIFE5 as std_stack's identity test.
E155 = 'evidence/m155_swept_contact_20261216/cp1'
IDENTITY = (('s3l', 48600, 180201, dict(db=True, hold1=False, life5=False, contact='body'), f'{E155}/s3l/m155_body_short143_of_48600/bomb/180201'),
            ('s5n', 48600, 185111, dict(db=True, hold1=False, life5=False, contact='body'), f'{E155}/s5n/m155_body_short143_of_48600/bomb/185111'),
            ('s6e', 48700, 185202, dict(db=True, hold1=False, life5=False, contact='body'), f'{E155}/s6e/m155_body_short143_of_48700/bomb/185202'),
            *((g, p, x, {**full.std.PLAYED[w], 'contact': None}, f'fanout/results/{ref}') for w, (g, p, x, ref) in full.std.IDENTITY.items() if w != 'db'))
ID_ROWS = {'s3l': (3, 4, CAP20), 's5n': (5, 2, CAP30), 's6e': (6, 1, CAP30), 's5l': (5, 4, CAP30)}


def switches(stage):
    return dict(db=True, hold1=bool(int(stage) != 5 or HOLD1_STAGE5), life5=True, contact=CONTACT)


def cand(p, who=None):
    return f'{PREFIX}{p}'


ALL_CANDS = [cand(p) for p in PARENTS]
lineage_of = e9.lineage_of


def _c150(c):
    if c not in ALL_CANDS:
        raise ValueError(c)
    return m150.cand(lineage_of(c), m150.ARM)


def game_stages(diff, first):
    """[(row, stage, seed, cap)] of one game."""
    return [(f's{k}{diff}', k, int(first) + k - 1, CAPS[k]) for k in CAPS]


def seed_allowed(a, events=None):
    """A stage of a pipeline game (--check) or, after the preregistration, of a counted game."""
    if a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or int(a.seed) in m144.SEALED:
        return False
    if a.identity:
        return not a.check and (int(a.stage), int(a.difficulty), lineage_of(a.cand), int(a.seed)) in {(*ID_ROWS[g][:2], p, x) for g, p, x, _, _ in IDENTITY}
    d = {v: k for k, v in DIFFS.items()}.get(int(a.difficulty))
    if d is None or int(a.stage) not in CAPS:
        return False
    first = int(a.seed) - int(a.stage) + 1
    if a.check:
        return first == PIPE_FIRST[d] and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and first in FIRST[d]


NOT_SEED = {}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


REBIND = {**m156.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, PIPE={}, PIPELINE_SEEDS=[], SCAN_BLOCK=SCAN_BLOCK,
                                LANE_A=LANE_A, USED=USED, IDENTITIES={}, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, ME=ME, WHO=('game',), ALL_CANDS=ALL_CANDS, cand=cand,
                                who_of_arm=lambda c: 'game', model_path=lambda c: m150.model_path(_c150(c)),
                                committed_model_sha=lambda c: m150.committed_model_sha(_c150(c)), seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind(stages=None):
    for k, v in {**REBIND, **({} if stages is None else dict(STAGES=stages, GROUPS=tuple(stages)))}.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ one stage, as a pinned episode child
def stage_argv(a, p, stage, diff, seed, prefix, flag):
    c = cand(p)
    return ['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', c, '--model', str(m150.model_path(_c150(c))), '--stage', str(stage),
            '--difficulty', str(diff), '--seed', str(seed), '--arm', BOMB, '--out-prefix', str(prefix), *([flag] if flag else [])]


def play_stage(argv, row, switches):
    """Returns only through os._exit (caught by whole_game.run_child)."""
    a = m112._ns(argv[1:])
    e9.bind()
    m112.apply(row, 'cp1')
    if not m112.seed_allowed(a):
        raise RuntimeError('M161: seed / model / gate refused')
    full.install(a.stage, a.out_prefix, **switches)
    return m98.cmd_episode(argv)


def stage_prefix(out_dir, cp, row, p, seed):
    return pathlib.Path(out_dir) / cp / row / cand(p) / BOMB / str(seed)


def cmd_game(a):
    """Child: one whole game. Writes the pinned drivers' files for every stage and <out>/<cp>/games/<lineage>_<first seed>.{json,tsr}."""
    t0, d = time.time(), DIFFS[a.diff]
    out, f = pathlib.Path(a.out_dir), pathlib.Path(a.out_dir) / a.cp / 'games' / f'{a.lineage}_{a.first}'
    f.parent.mkdir(parents=True, exist_ok=True)
    game, rows = wg.GameNative(a.library, a.resource_path), []
    with wg.shared_native(game):
        state = wg.RepoState()
        for row, k, seed, cap in game_stages(a.diff, a.first):
            pre = stage_prefix(out, a.cp, row, a.lineage, seed)
            wg.run_child(lambda argv: play_stage(argv, row, switches(k)), stage_argv(a, a.lineage, k, d, seed, pre, '--check' if a.check else None))
            state.restore()
            rep = json.loads(pathlib.Path(f'{pre}.json').read_text())
            won = bool(rep['report'].get('cleared'))
            rows.append({'row': row, 'stage': k, 'seed': seed, 'cap': cap, 'switches': switches(k), 'decisions': rep['decisions'], 'cleared': won, 'start': game.starts[-1], 'account': game.accounts[-1].rec,
                         'end': game.ends[-1] if len(game.ends) == len(game.starts) else wg.state_row(game.get_state()[0])})
            if not won:
                break
    try:
        game.save_replay(f'{f}.tsr')
        tsr = fec.sha256(f'{f}.tsr')
    except RuntimeError as e:                                                 # the game's own format limit (65,535 events per stage)
        tsr = f'not written: {e}'
    res = {'task': TASK_ID, 'cand': cand(a.lineage), 'lineage': a.lineage, 'diff': a.diff, 'first_seed': a.first, 'stages': rows,
           'stages_cleared': sum(r['cleared'] for r in rows), 'one_credit_clear': len(rows) == 6 and rows[-1]['cleared'] and rows[-1]['end']['continues_used'] == 0,
           'decisions': sum(r['decisions'] for r in rows), 'tsr_sha256': tsr, 'library_sha256': fec.sha256(a.library), 'wall_s': round(time.time() - t0, 1)}
    write_actions(f, out, a.cp, a.lineage, rows)
    pathlib.Path(f'{f}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('lineage', 'first_seed', 'stages_cleared', 'one_credit_clear', 'decisions', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


def write_actions(f, out, cp, p, rows):
    """The single replay file: every executed movement action and Bomb step of the whole game."""
    js = []
    for r in rows:
        pre = stage_prefix(out, cp, r['row'], p, r['seed'])
        with gzip.open(f'{pre}.trace.jsonl.gz', 'rt') as z:
            moves = [json.loads(x)[0] for x in z]
        js.append({'stage': r['stage'], 'seed': r['seed'], 'moves': moves, 'bomb_steps': json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())['bomb_steps'],
                   'start': r['start'], 'end': r['end']})
    with gzip.GzipFile(f'{f}.replay.json.gz', 'wb', mtime=0) as z:
        z.write(json.dumps(js, sort_keys=True).encode())


def cmd_replay(a):
    """Child: the whole game open loop from its single replay file, on a fresh native process: equal state at every stage's start and end."""
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    f = pathlib.Path(a.game)
    g = json.loads(pathlib.Path(f'{f}.json').read_text())
    with gzip.open(f'{f}.replay.json.gz', 'rt') as z:
        js = json.loads(z.read())
    game, eq, n, tail = wg.GameNative(a.library, a.resource_path), [], 0, []
    with wg.shared_native(game):
        for r, s in zip(js, g['stages']):
            cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=r['stage'], difficulty=DIFFS[g['diff']], practice=False,
                            max_frames=s['cap'], **REWARD_PRESETS['v2.1'])
            bombs = set(r['bomb_steps'])
            with TaiseiEnv(cfg) as env:
                env.reset(seed=r['seed'])
                for i, mv in enumerate(r['moves']):
                    _, _, term, trunc, _ = env.step((mv, 1 if i in bombs else 0))
                    n += 1
                    if term or trunc:
                        break
            end = game.ends[-1] if len(game.ends) == len(game.starts) else wg.state_row(game.get_state()[0])
            eq.append([game.starts[-1] == r['start'] == s['start'], end == r['end'] == s['end'], i + 1 == len(r['moves'])])
            tail.append({**s, 'start': game.starts[-1], 'end': end, 'account': game.accounts[-1].rec})
    bal = balance(tail)
    res = {'game': f.name, 'stages': len(eq), 'equal': eq, 'decisions': n, 'steps': n, 'balance': bal, 'accounts': [x['account'] for x in tail],
           'pass': len(eq) == len(g['stages']) and all(all(x) for x in eq) and not bal['failures'],
           'library_sha256': fec.sha256(a.library)}
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


def cmd_identity(a):
    """Child: the committed episodes of IDENTITY one after another in this one process, with the new library and fresh resets."""
    stages = {g: (*ID_ROWS[g], [x for h, _, x, _, _ in IDENTITY if h == g]) for g in ID_ROWS}
    bind(stages)
    out, res, n = pathlib.Path(a.out_dir) / 'checks' / 'identity', [], 0
    game = wg.GameNative(a.library, a.resource_path, 'fresh')
    with wg.shared_native(game):
        state = wg.RepoState()
        for g, p, x, sw, ref in IDENTITY:
            pre = out / g / cand(p) / BOMB / str(x)
            wg.run_child(lambda argv: play_stage(argv, g, sw), stage_argv(a, p, *ID_ROWS[g][:2], x, pre, '--identity'))
            state.restore()
            ep = full.attach(m150._load(out.parent, 'identity', g, TASK_ID, [cand(p)], [x]), **sw)[0]
            eq = full.std.compare(pre, HERE / ref)
            if sw['contact']:
                eq['contact_record'] = ep['contact'] == json.loads((HERE / f'{ref}.contact.json').read_text())
            n += ep['ep']['decisions']
            res.append({'row': g, 'lineage': p, 'seed': x, 'switches': sw, 'ref': ref, 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values())})
            print(json.dumps(res[-1]), flush=True)
    j = {'episodes': res, 'decisions': n, 'pass': all(r['pass'] for r in res) and len(res) == len(IDENTITY), 'library_sha256': fec.sha256(a.library)}
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(j, indent=1, sort_keys=True) + '\n')
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ load (tested on the pipeline)
def load_game(out_dir, cp, p, first, diff):
    """One game: its record + every stage through the pinned loaders (all their integrity checks)."""
    j = json.loads((pathlib.Path(out_dir) / cp / 'games' / f'{p}_{first}.json').read_text())
    eps = []
    for r in j['stages']:
        x = full.attach(m150._load(out_dir, cp, r['row'], TASK_ID, [cand(p)], [r['seed']]), **r['switches'])[0]
        m112.apply(r['row'], 'cp1')
        x['stage_record'], x['genuine'] = r, m112.genuine(x, r['row'])
        eps.append(x)
    return {**j, 'eps': eps}


def chain_ok(j):
    """Pure (tested). The stages of a game follow each other: consecutive stages and seeds, each entered only after a win, the counters of the whole game carried
    over, no continue, no practice mode, never game over before the last stage."""
    bad, rs = [], j['stages']
    for i, r in enumerate(rs):
        s, e = r['start'], r['end']
        if (r['stage'], r['seed']) != (i + 1, j['first_seed'] + i) or s['stage_id'] != i + 1 or e['stage_id'] != i + 1 or s['logical_frame'] != 1:
            bad.append(f'order {i + 1}')
        if any(v['continues_used'] or v['practice_mode'] or v['difficulty'] != DIFFS[j['diff']] for v in (s, e)):
            bad.append(f'settings {i + 1}')
        if i + 1 < len(rs) and not (r['cleared'] and e['episode_status'] == wg.STATUS_WON and not e['game_over']):
            bad.append(f'stage {i + 2} entered without a win')
        if i:
            q = rs[i - 1]['end']
            if any(s[k] != q[k] for k in ('deaths', 'bombs_used')) or s['score'] < q['score'] or s['graze'] < q['graze'] \
                    or s['lives'] < q['lives'] or s['point_item_value'] < q['point_item_value']:
                bad.append(f'carry-over {i + 1}')
    return bad


def balance(stages):
    """Pure (tested; QA-19). Where the lives and Bombs of one game came from. Inside a stage every step's gain must be covered by a score threshold, items that
    vanished in that step, or the refill after a death (whole_game.Account). Between two stages the player may gain what score thresholds and the items still on
    the screen at the clear can give, nothing more. Failures break the game's genuineness; every other change at a stage change is listed."""
    bad, moves = [], []
    for i, r in enumerate(stages):
        q = r.get('account')
        if not q or q['steps'] != r['decisions'] or q['deaths'] != r['end']['deaths'] - r['start']['deaths']:
            bad.append(f'stage {i + 1}: no complete account')
            continue
        if q['unexplained']:
            bad.append(f"stage {i + 1}: unexplained gain {q['unexplained'][:3]}")
        if i + 1 < len(stages):
            a, b = r['end'], stages[i + 1]['start']
            left = {int(t): n for t, n in q['items_at_end'].items()}
            life, bomb, t = wg.gain(a, b, [t for t, n in left.items() for _ in range(n)])
            if life > 0 or bomb > 0 or b['deaths'] != a['deaths']:
                bad.append(f'stage change {i + 1}-{i + 2}: gain not covered (life units {life}, Bomb units {bomb})')
            bonus = r['stage'] * 1_000_000 + a['voltage'] * (b['point_item_value'] // 25) + a['lives'] * b['point_item_value'] * 5
            over = b['score'] - a['score'] - bonus
            worth = left.get(2, 0) * b['point_item_value'] + 25 * (left.get(4, 0) + left.get(5, 0)) + 5 * left.get(3, 0)          # point, power, surge, small power items
            moves.append({'from': i + 1, 'score_lives': t, 'lives': b['lives'] - a['lives'], 'life_fragments': b['life_fragments'] - a['life_fragments'],
                          'bombs': b['bombs'] - a['bombs'], 'bomb_fragments': b['bomb_fragments'] - a['bomb_fragments'], 'power': b['stored_power'] - a['stored_power'],
                          'point_item_value': b['point_item_value'] - a['point_item_value'], 'score_beyond_clear_bonus': over, 'score_beyond_bonus_and_items': max(0, over - worth),              # a surge that ends on the score screen also pays
                          'items_on_screen_at_the_clear': q['items_at_end']})
    return {'failures': bad, 'stage_changes': moves}


def genuine_game(g):
    """(ok, reasons) for a game reported as cleared on one credit."""
    bad = chain_ok(g) + balance(g['stages'])['failures'] + [f"stage {x['stage_record']['stage']}: {x['genuine'][1]}" for x in g['eps'] if not x['genuine'][0]]
    bad += [f"stage {x['stage_record']['stage']}: unexplained invulnerability" for x in g['eps'] if x['obs']['invulnerable_unexplained_alive_frames']]
    last = g['stages'][-1]
    if len(g['stages']) != 6 or not last['cleared'] or last['end']['episode_status'] != wg.STATUS_WON or last['end']['game_over']:
        bad.append('not six cleared stages')
    return not bad, bad


# ------------------------------------------------------------------ the test: queue, rule, map (tested)
def game_worst():
    return sum(c + 15 for c in CAPS.values())


def run_specs(diff):
    """One difficulty, seed-major [(diff, lineage, first seed)]; the lineage order rotates every four seeds, so that every shard mixes lineages."""
    return [(diff, PARENTS[(i // 4 + k) % 3], FIRST[diff][i]) for i in range(16) for k in range(3)]


def shard_specs(i):
    """Shards 0-11 = Easy, 12-23 = Normal: 4 games each."""
    if not 0 <= int(i) < SHARDS['cp1']:
        raise ValueError('shard out of range')
    n = SHARDS['cp1'] // len(DIFFS)
    return fec.shard_of(run_specs(list(DIFFS)[int(i) // n]), int(i) % n, n)


def shard_worst(i):
    return len(shard_specs(i)) * game_worst()


def shard_stops(used):
    reserve = 2 * game_worst()
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS['cp1']
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS['cp1'])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


def rule(cleared, genuine_ok, replay_ok):
    """One difficulty: games cleared on one credit of 48."""
    cond = {'games': cleared >= MIN_GAMES, 'all_genuine': bool(genuine_ok), 'lowest_game_replays': bool(replay_ok)}
    return {'one_credit_clears': int(cleared), 'conditions': cond, 'verdict': 'NOT_SHOWN' if cleared == 0 else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE',
            'threshold': MIN_GAMES}


def game_map(games):
    """Report only: where the lives go."""
    out, n = {}, len(games)
    for k in CAPS:
        rs = [(g, i) for g in games for i, r in enumerate(g['stages']) if r['stage'] == k]
        x = {'entered': len(rs), 'cleared': sum(g['stages'][i]['cleared'] for g, i in rs), 'ended_by_cap': 0, 'ended_lost': 0, 'hits': 0, 'real_losses': 0,
             'saved_by_death_bomb': 0, 'proactive_bombs': 0, 'real_losses_by_killer': {}, 'hits_by_killer': {}}
        for g, i in rs:
            r, e = g['stages'][i], g['eps'][i]
            if not r['cleared']:
                x['ended_lost' if r['end']['game_over'] else 'ended_by_cap'] += 1
            by = {int(a): b for a, b in (e['contact'] or {}).get('killers', [])}
            for h in m150.hit_anatomy(e['bomb']['life_losses'], e['bomb']['bombs']):
                kl = by.get(h['step'], 'not logged')
                x['hits'] += 1
                x['real_losses'] += int(not h['saved'])
                x['saved_by_death_bomb'] += int(h['saved'])
                x['hits_by_killer'][kl] = x['hits_by_killer'].get(kl, 0) + 1
                if not h['saved']:
                    x['real_losses_by_killer'][kl] = x['real_losses_by_killer'].get(kl, 0) + 1
            x['proactive_bombs'] += sum(int(b['bombs_used_delta']) > 0 and bool(b['alive'][0]) for b in e['bomb']['bombs'])
        x['share_of_games_cleared_up_to_here'] = round(x['cleared'] / n, 4) if n else None
        for f in ('lives', 'bombs', 'stored_power'):
            v = [g['stages'][i]['start'][f] for g, i in rs]
            x[f'mean_start_{f}'] = round(sum(v) / len(v), 3) if v else None
        out[str(k)] = x
    return {'stages': out, 'games': n, 'mean_stages_cleared': round(sum(g['stages_cleared'] for g in games) / n, 3) if n else None,
            'stages_cleared_histogram': {str(k): sum(g['stages_cleared'] == k for g in games) for k in range(7)}}


# ------------------------------------------------------------------ runner
def game_library(a):
    """The separate library, built next to the workflow's pinned one from the same checkout (no download)."""
    src = pathlib.Path(a.library).resolve()
    src = next(p.parent for p in src.parents if p.name == 'install')
    root = pathlib.Path(a.work_dir).resolve() / 'taisei-sim-game'
    if not (root / 'rebuilt_sim.env').exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['bash', str(SIM / 'build_whole_game_sim.sh'), str(root), str(src)], check=True, stdout=subprocess.DEVNULL)
    env = dict(x.split('=', 1) for x in (root / 'rebuilt_sim.env').read_text().split())
    return env['TAISEI_SIM_LIBRARY'], env['TAISEI_SIM_RESOURCES']


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M161 needs its preregistration and passing step-0 checks')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    lib, res = game_library(a)
    out, specs, cut = pathlib.Path(a.out_dir) / 'cp1', shard_specs(a.shard), []
    (out / 'games').mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{a.shard}.json', int(a.hard_stop))

    def job(d, p, first):
        key, f = f'{d}_{p}_{first}', out / 'games' / f'{p}_{first}'
        if pathlib.Path(f'{f}.json').exists():
            return
        if not bud.reserve(key, game_worst()):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        rc, wall = m93._run(ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(a.out_dir), '--cp', 'cp1', '--lineage', str(p), '--diff', d,
                                  '--first', str(first)], f'{f}.log', timeout=GAME_TIMEOUT_S)
        bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'] if rc == 0 else game_worst(), {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{f}.log').unlink(missing_ok=True)
    errs = m93.pool_run([lambda s=s: job(*s) for s in specs], a.nproc)
    (pathlib.Path(a.out_dir) / 'cp1_summary.json').write_text(json.dumps(
        {'shard': a.shard, 'games': len(specs), 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop), 'library_sha256': fec.sha256(lib)}, default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ compute
def compute(out_dir):
    out_dir, out = pathlib.Path(out_dir), {'difficulties': {}}
    for d in DIFFS:
        if any(not (out_dir / 'cp1' / 'games' / f'{p}_{x}.json').exists() for p in PARENTS for x in FIRST[d]):
            out['difficulties'][d] = {'verdict': 'INCOMPLETE', 'lowest_cleared_game': None}                     # the two claims are separate
            continue
        games = [load_game(out_dir, 'cp1', p, x, d) for x in FIRST[d] for p in PARENTS]
        bad = {f"{g['lineage']}/{g['first_seed']}": x for g in games if (x := chain_ok(g) + balance(g['stages'])['failures'])}
        won = [g for g in games if g['one_credit_clear']]
        gen = {f"{g['lineage']}/{g['first_seed']}": genuine_game(g) for g in won}
        low = min(((g['first_seed'], g['lineage']) for g in won), default=None)
        f = out_dir / f'replay_{d}.json'
        rp = json.loads(f.read_text()) if f.exists() else None
        rp_ok = low is None or bool(rp and rp['pass'] and rp['game'] == f'{low[1]}_{low[0]}' and rp['stages'] == 6)
        stages_ok = all(x['genuine'][0] for g in games for x in g['eps'] if x['stage_record']['cleared'])
        out['difficulties'][d] = {**rule(len(won), not bad and stages_ok and all(v[0] for v in gen.values()), rp_ok), 'games': len(games), 'chain_failures': bad,
                                  'genuine': gen, 'lowest_cleared_game': low, 'replay': rp, 'per_lineage': {str(p): sum(g['lineage'] == p for g in won) for p in PARENTS},
                                  'map': game_map(games), 'stage_changes_of_the_cleared_games': {f"{g['lineage']}/{g['first_seed']}": balance(g['stages'])['stage_changes'] for g in won},
                                  'decisions': sum(g['decisions'] for g in games)}
    out['verdict'] = {d: x['verdict'] for d, x in out['difficulties'].items()}
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay the lowest-seed cleared game of each difficulty in a fresh process; cp1.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r = compute(od)
    if all(v == 'INCOMPLETE' for v in r['verdict'].values()):
        sys.exit('M161 games incomplete')
    for d, x in r['difficulties'].items():
        if x['lowest_cleared_game'] is not None and not (od / f'replay_{d}.json').exists():
            first, p = x['lowest_cleared_game']
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--game', str(od / 'cp1' / 'games' / f'{p}_{first}'),
                                   '--out-prefix', str(od / f'replay_{d}')], str(od / f'replay_{d}.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (od / f'replay_{d}.log').unlink(missing_ok=True)
    r = compute(od)
    for d, x in r['difficulties'].items():
        if a.taisei_exe and x['lowest_cleared_game'] is not None:
            first, p = x['lowest_cleared_game']
            x['verify_replay_by_the_game'] = verify_tsr(a.taisei_exe, od / 'cp1' / 'games' / f'{p}_{first}.tsr', a.resource_path, od / 'storage.tmp')
    r['runners'] = runners
    (od / 'cp1.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({d: {k: v for k, v in x.items() if k not in ('genuine',)} for d, x in r['difficulties'].items()}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def verify_tsr(exe, tsr, resources, storage):
    """The unmodified game code's own replay check (--verify-replay: it stops at the first desync) on the one .tsr file that holds the whole game. The stages it
    really entered are read from its resource log (each stage asks for its own music). Control: without instant dialogue the same file must desync."""
    out = {}
    for skip in ('1', '0'):
        env = dict(os.environ, TAISEI_SIM_SKIP_DIALOG_WAITS=skip, TAISEI_RES_PATH=str(resources), TAISEI_STORAGE_PATH=f'{storage}{skip}', SDL_AUDIODRIVER='dummy',
                   SDL_VIDEODRIVER='dummy', TAISEI_RENDERER='null', TAISEI_AUDIO_BACKEND='null')
        p = subprocess.run([str(exe), '--verify-replay', str(tsr)], env=env, capture_output=True, text=True, timeout=3600)
        log = p.stdout + p.stderr
        out[skip] = {'returncode': p.returncode, 'desync': [x for x in log.splitlines() if 'desync detected' in x][:2],
                     'stages_entered': sorted({int(x) for x in re.findall(r"locate bgm 'stage(\d)", log)})}
        shutil.rmtree(f'{storage}{skip}', ignore_errors=True)
    return {**out['1'], 'control_without_instant_dialogue': out['0'],
            'pass': out['1']['returncode'] == 0 and not out['1']['desync'] and out['0']['returncode'] != 0}


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'driver': {f: fec.sha256(HERE / f) for f in ('m161_one_credit.py', 'full_stack.py', 'whole_game.py', 'std_stack.py', 'm160_moving_lasers.py', 'cap40.py')},
           'patch': {f: fec.sha256(SIM / f) for f in ('0001-libtaisei_sim-taisei-sim-ABI-v1-reconstruction.patch', '0003-sim-next-stage.patch', 'build_whole_game_sim.sh')},
           'library_sha256': fec.sha256(a.library), 'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'seed_scan': seed_scan(), 'models': {c: m150.committed_model_sha(_c150(c)) for c in ALL_CANDS}, 'switches': {k: switches(k) for k in CAPS}}
    lib = ['--library', a.library, '--resource-path', a.resource_path]
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    jobs = []
    if not (out / 'identity.json').exists():
        jobs.append(lambda: ck.run('identity', ME + ['identity', *lib, '--out-dir', str(a.out_dir), '--out-prefix', str(out / 'identity')], out / 'identity',
                                   sum(ID_ROWS[g][2] + 15 for g, *_ in IDENTITY)))
    game = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST['e']}"
    if not pathlib.Path(f'{game}.json').exists():
        jobs.append(lambda: ck.run('pipeline', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0), '--diff', 'e', '--first',
                                                     str(PIPE_FIRST['e']), '--check'], game, sum(c + 15 for c in CAPS.values())))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'M161 step 0 failed: {errs}')
    if not (out / 'replay.json').exists():
        ck.run('replay', ME + ['replay', *lib, '--game', str(game), '--out-prefix', str(out / 'replay')], out / 'replay', sum(c + 15 for c in CAPS.values()))
    g = load_game(out, 'pipeline', P0, PIPE_FIRST['e'], 'e')
    res['identity'], res['replay'] = (json.loads((out / f'{n}.json').read_text()) for n in ('identity', 'replay'))
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': chain_ok(g),
                       'genuine': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']]}
    if a.taisei_exe:
        res['verify_replay_by_the_game'] = verify_tsr(a.taisei_exe, f'{game}.tsr', a.resource_path, out.parent / 'storage.tmp')
    ch = json.loads((out / 'budget.json').read_text())['charged']
    res['decisions'] = sum(ch.values()) + (0 if 'identity' in ch else res['identity']['decisions'])              # the identity child may have run on its own
    v = res.get('verify_replay_by_the_game')
    res['pass'] = bool(res['seed_scan']['free'] and all(res['models'].values()) and res['identity']['pass'] and res['replay']['pass'] and not res['pipeline']['chain']
                       and len(g['stages']) >= 2 and all(x[0] for x in res['pipeline']['genuine']) and v and v['pass']
                       and v['stages_entered'] == [r['stage'] for r in g['stages']] and res['decisions'] <= CHECKS_LIMIT)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('pass', 'decisions', 'seed_scan', 'pipeline', 'replay', 'verify_replay_by_the_game')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('m161-cp1'))
    s = {n: sub.add_parser(n) for n in ('game', 'identity', 'replay', 'step0', 'collect', 'recompute', 'shard-stops', 'seed-scan')}
    for n in ('game', 'identity', 'replay', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('game', 'identity', 'step0', 'collect', 'recompute', 'shard-stops'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    for n in ('identity', 'replay'):
        s[n].add_argument('--out-prefix', required=True)
    s['game'].add_argument('--cp', default='cp1')
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--check', action='store_true')
    s['replay'].add_argument('--game', required=True)
    s['step0'].add_argument('--nproc', type=int, default=2)
    for n in ('step0', 'collect'):
        s[n].add_argument('--taisei-exe')
    s['collect'].add_argument('--results-dir', default=str(RESULTS))
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'shard-stops':
        r = shard_stops(json.loads((pathlib.Path(a.out_dir) / 'checks' / 'checks.json').read_text())['decisions'])
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        keys = ('verdict', 'one_credit_clears', 'conditions', 'map', 'per_lineage', 'decisions')
        same = all(json.dumps(r['difficulties'][d][k], sort_keys=True, default=str) == json.dumps(prev['difficulties'][d][k], sort_keys=True, default=str) for d in DIFFS for k in keys)
        print(json.dumps({'verdict': r['verdict'], 'cp1_reproduced': same}))
        return 0 if same else 1
    return {'game': cmd_game, 'identity': cmd_identity, 'replay': cmd_replay, 'step0': cmd_step0, 'collect': cmd_collect, 'm161-cp1': cmd_runner}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
