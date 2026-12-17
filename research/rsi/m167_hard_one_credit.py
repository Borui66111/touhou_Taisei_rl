#!/usr/bin/env python3
"""M167 (lane A, LONG, eval only): the whole game on one credit, on Hard and, as a separate claim, on Lunatic, with the final stack.

Brief claude/taisei-rsi-worker-brief-20261218.md, lane A 1 (supervisor Cycle 122).
H167: the final stack clears all six stages in one game, without a continue, on Hard.

THIN WRAPPER, no new rule and no copy of one. The games are M161's (m161_one_credit.py, pinned: one process and one native player per game, its library, the QA-19
account, its genuineness test, its replay, its rule and bar); the stack is M166's (m166_full_lasers.install / attach, pinned). This file only gives M161's module
new names (difficulties, seeds, folders) and swaps its installer.
  FULL  = DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM.     LASER = FULL with M160's moving-laser member as the contact layer (and M166's read-only comparison record).
  COUNTED below is the stack of the counted games. The brief fixes the rule: LASER if M166's result event says SUPPORTED, else FULL. stack_ok() checks it in the
  ledger, in the runner and on collection (fail closed).
TEST: 16 games x three lineages per difficulty; Hard seeds 175500-175595, Lunatic 175600-175695, six consecutive seeds per game, one per stage. Caps 20k x 4 / 30k /
  40k; a stage that hits its cap ends the game as not cleared (reported apart).
  SUPPORTED (Hard) iff >= 5 of 48 games are cleared on one credit, every one genuine with a complete account, AND the lowest-seed cleared game replays digest-equal.
  Lunatic: the same bar, a separate claim. 0 of 48 = NOT_SHOWN; 1-4 = INDETERMINATE. Checkpoint 1 = all 48 Hard games.
STEP 0 (<= 700,000): `local` = (a) one committed M161 Normal game reproduced with AIM and LASER off, every stage on every field and record; (b) one committed M166
  episode per contact switch, fresh start on Stage 6 Hard; `m167-step0` (runner entry) = (c) one Hard pipeline game per contact switch (48600, 175440-175445) and its
  replay; `step0` = all conditions together, incl. the game's own --verify-replay on both pipeline files.
BUDGET: <= 12M decisions, hard 15M; 24 shards of 4 games (0-11 Hard, 12-23 Lunatic). Jobs <= 330 min. A crashed game follows T-20261128-470.
Modes: game / episodes / replay (children), local, m167-step0 and m167-cp1 (runner entries), step0, shard-stops, collect, recompute, seed-scan."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m161_one_credit.py': '0df24aa7e321267566bc07dcf3644b1cd1d487706cd59c692d2227cf6918ca40', 'whole_game.py': '7f9f08579156653211e68cbdb776146eb4d0590b2e104d41974847e15689d785',
       'm166_full_lasers.py': '3bc68facd2d78847afae055078b7548de92740e084a558202845dda06678a7de'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M167: the pinned {f} differs')


check_pins()
import m166_full_lasers as m166  # noqa: E402  (pinned; pins full_stack, M160, M159, aim_layer, cap40; must come before m161, whose bind() is the later one)
import m161_one_credit as g61  # noqa: E402  (pinned)

wg, full, fec, m112, m150, m155, e9 = g61.wg, g61.full, g61.fec, g61.m112, g61.m150, g61.m155, g61.e9
TASK_ID, PREREG_MARK = 'M167', 'M167 preregistration'
OUT_DIR = HERE / 'evidence' / 'm167_hard_one_credit_20261218'
RESULTS, PARENTS, BOMB, P0, CAPS = m150.RESULTS, list(m150.PARENTS), m150.BOMB, 48600, g61.CAPS
FULL, LASER, M161 = 'full', 'laser', 'm161'
COUNTED = LASER                                                               # M166 SUPPORTED (T-20261128-555): the brief's rule, decision 3
SWITCHES = {FULL: m166.SWITCHES[m166.REF], LASER: m166.SWITCHES[m166.ARM], M161: {**m166.SWITCHES[m166.REF], 'aim': False}}
DIFFS = {'h': 3, 'l': 4}
FIRST = {'h': list(range(175500, 175596, 6)), 'l': list(range(175600, 175696, 6))}
PIPE_FIRST = {'h': 175440, 'l': 175446}                                       # 175446-175451 stays unplayed unless a crash asks for a Lunatic pipeline
SCAN_BLOCKS = ((175500, 175595), (175600, 175695), (175440, 175451))
USED = [(104000, 109999), (120000, 175435), (175900, 181999), (182000, 182423), (183000, 187549), (187980, 187999), (188000, 188455), (42152, 42167), (43000, 43099)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 12_000_000, 15_000_000, 700_000
JOBS = {'cp1': 'm167-cp1-20261218', 'step0': 'm167-step0-20261218'}
SHARDS = {'cp1': 24}
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]    # UTF-8 although the simulator sets the C locale (T-20261128-537)
# step 0 (a): a committed Normal game of M161 made on an Intel runner; (b): short committed M166 Stage 6 episodes made on Intel runners
ID_GAME = ('n', 48600, 178800, 'fanout/results/m161-cp1-20261217/cp1-s13/cp1')
ID_EPS = ((LASER, 's6h', 48500, 182103, 'fanout/results/m166-main-20261217/main-s2/main/s6h/m166_laser_short143_of_48500/bomb/182103'),
          (FULL, 's6h', 48700, 182107, 'fanout/results/m166-main-20261217/main-s14/main/s6h/m166_full_short143_of_48700/bomb/182107'))
RECORDS = ('db', 'hold', 'life5', 'contact', 'aim', 'moving', 'compare')
GAME_WORST = sum(c + 15 for c in CAPS.values())


# ------------------------------------------------------------------ M161's module under M167's names
def install(stage, prefix, **sw):
    return m166.install(stage, prefix, sw)


def attach(eps, **sw):
    return m166.attach(eps, sw)


def stack_of(events):
    """Pure (tested). The stack the brief fixes: (LASER or FULL, event id) from M166's result event (a single-run task: its only event with a final verdict), or (None, None)."""
    r = [e for e in events if e.get('kind') != 'experiment_plan' and (m := e.get('metrics') or {}).get('task') == 'M166'
         and m.get('verdict') in ('SUPPORTED', 'INDETERMINATE', 'FALSIFIED')]
    return (None, None) if not r else (LASER if r[-1]['metrics']['verdict'] == 'SUPPORTED' else FULL, r[-1]['event_id'])


def stack_ok(events=None):
    return COUNTED is not None and stack_of(m112._events() if events is None else events)[0] == COUNTED


def seed_allowed(a, events=None):
    """A stage of the reproduced M161 game or an M166 episode (--identity), of the Hard / Lunatic pipeline (--check) or, after the preregistration and with the
    stack the brief fixes, of a counted game."""
    if a.arm != BOMB or a.cand not in g61.ALL_CANDS or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    p, k, d, x = g61.lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if a.identity:
        return not a.check and ((d, p, x - k + 1) == (2, ID_GAME[1], ID_GAME[2]) and k in CAPS or (k, d, p, x) in {(6, 3, p_, s) for _, _, p_, s, _ in ID_EPS})
    name = {v: n for n, v in DIFFS.items()}.get(d)
    if name is None or k not in CAPS:
        return False
    if a.check:
        return x - k + 1 == PIPE_FIRST[name] and p == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and stack_ok(evs) and x - k + 1 in FIRST[name]


def rebind(who=None, diffs=None):
    """Every name M161's functions read at run time. who = the stack; diffs = the difficulties ({'n': 2} only for the reproduced M161 game)."""
    d = diffs or DIFFS
    sw = SWITCHES[who or COUNTED or FULL]
    first = {**FIRST, 'n': [ID_GAME[2]]}
    stages = {f's{k}{x}': (k, v, CAPS[k], [f + k - 1 for f in first[x]]) for x, v in d.items() for k in CAPS}
    new = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=d, FIRST={x: first[x] for x in d}, PIPE_FIRST=PIPE_FIRST, ROWS=tuple(stages),
               GROUPS=tuple(stages), STAGES=stages, SHARDS=SHARDS, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, PREFIX='m167_game_short143_of_',
               SCAN_BLOCKS=SCAN_BLOCKS, SCAN_BLOCK=SCAN_BLOCKS[0], USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, ME=ME, seed_allowed=seed_allowed, switches=lambda stage: dict(sw),
               full=SimpleNamespace(install=install, attach=attach, std=full.std))
    vars(g61).update(new)
    g61.ALL_CANDS = [g61.cand(p) for p in PARENTS]
    g61.REBIND = {**g61.REBIND, **{k: new[k] for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'STAGES', 'GROUPS', 'SCAN_BLOCK', 'USED', 'CHECKS_LIMIT', 'JOBS', 'ME',
                                                       'seed_allowed')}, 'ALL_CANDS': g61.ALL_CANDS}
    return g61.bind()


rebind()


# ------------------------------------------------------------------ children
def cmd_game(a):
    """Child: one whole game (M161's, unchanged) with the named stack."""
    rebind(a.who, {'n': 2} if a.identity else None)
    if a.identity:                                                            # M161's child knows only --check; the reproduced game passes --identity instead
        argv = g61.stage_argv
        g61.stage_argv = lambda *x: argv(*x[:-1], '--identity')
    elif not a.check and a.who != COUNTED:
        sys.exit('M167: a counted game is played with the preregistered stack only')
    return g61.cmd_game(a)


def cmd_episodes(a):
    """Child: the committed M166 episodes of ID_EPS one after another in this one process, with the whole-game library and fresh resets."""
    stages = {'s6h': (6, 3, g61.CAP40, [x for _, _, _, x, _ in ID_EPS])}
    g61.bind(stages)
    out, game, n = pathlib.Path(a.out_dir) / 'checks' / 'episodes', wg.GameNative(a.library, a.resource_path, 'fresh'), 0
    with wg.shared_native(game):
        state = wg.RepoState()
        for who, g, p, x, _ in ID_EPS:
            pre = out / g / g61.cand(p) / BOMB / str(x)
            wg.run_child(lambda argv: g61.play_stage(argv, g, SWITCHES[who]), g61.stage_argv(a, p, 6, 3, x, pre, '--identity'))
            state.restore()
            n += json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions']
    (out / 'run.json').write_text(json.dumps({'decisions': n}) + '\n')
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ step 0
def same_records(pre, ref):
    """Every field of M136's comparison and every record the committed episode has."""
    eq = g61.m136.k2_identity_compare(pre, ref)
    for s in RECORDS:
        a, b = pathlib.Path(f'{pre}.{s}.json'), pathlib.Path(f'{ref}.{s}.json')
        if b.exists():
            eq[f'{s}_record'] = a.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


def game_equal(new, ref):
    """Pure (tested). The two game records, without what must differ (names, times, switches' spelling, library build, and the .tsr's sha256: the file holds the wall clock
    of every stage start; same_tsr compares its content)."""
    def core(j):
        return [{k: v for k, v in r.items() if k != 'switches'} for r in j['stages']], {k: j[k] for k in ('lineage', 'diff', 'first_seed', 'stages_cleared', 'one_credit_clear', 'decisions')}
    (a, x), (b, y) = core(new), core(ref)
    return {**{k: x[k] == y[k] for k in x}, 'stage_records_incl_account': a == b}


EV_FPS = 6                                                                    # src/replay/eventcodes.h: the measured frames per second, "replay-only"


def same_tsr(a, b):
    """The two replay files are equal in every stage record and event (the game's own desync checksums included), except what records the wall clock: the start
    time and the EV_FPS readings, with the event count and the checksum that follow from them."""
    import human_demo_convert as hdc
    x, y = (hdc.parse_tsr(pathlib.Path(f).read_bytes()) for f in (a, b))
    for j in (x, y):
        for s in j['stages']:
            for k in ('start_time', 'num_events', 'checksum'):
                s.pop(k)
            s['events'] = [e for e in s['events'] if e[1] != EV_FPS]
    return x == y


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def cmd_local(a):
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    ck, (d, p, first, _) = fec.Checks(m93, out / 'budget_local.json', 220_000), ID_GAME
    game, ep = out / 'identity' / 'games' / f'{p}_{first}', out / 'episodes' / 's6h' / g61.cand(ID_EPS[-1][2]) / BOMB / str(ID_EPS[-1][3])
    jobs = []
    if not pathlib.Path(f'{game}.json').exists():
        jobs.append(lambda: ck.run('identity_game', ME + ['game', *_lib(a), '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d, '--first', str(first),
                                                          '--who', M161, '--identity'], game, 120_000))
    if not pathlib.Path(f'{ep}.json').exists():
        jobs.append(lambda: ck.run('episodes', ME + ['episodes', *_lib(a), '--out-dir', str(a.out_dir)], out / 'episodes' / 'run', 2 * (g61.CAP40 + 15)))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'M167 local checks failed: {errs}')
    return 0


def cmd_step0_runner(a):
    """Runner entry: shard 0 = LASER, 1 = FULL. One Hard pipeline game and its replay."""
    m93, who = m112.apply(g61.ROWS[0], 'cp1'), (LASER, FULL)[a.shard]
    lib, res = g61.game_library(a)
    out = pathlib.Path(a.out_dir) / 'step0' / who
    ck, f = fec.Checks(m93, out / f'budget_{a.shard}.json', min(int(a.hard_stop), 2 * GAME_WORST)), out / 'games' / f"{P0}_{PIPE_FIRST['h']}"
    args = ['--library', lib, '--resource-path', res]
    ck.run(f'pipeline_{who}', ME + ['game', *args, '--out-dir', str(out.parent), '--cp', who, '--lineage', str(P0), '--diff', 'h', '--first', str(PIPE_FIRST['h']), '--who', who,
                                    '--check'], f, GAME_WORST)
    ck.run(f'replay_{who}', ME + ['replay', *args, '--game', str(f), '--out-prefix', str(out / 'replay')], out / 'replay', GAME_WORST)
    return 0


def layer_restarts(j, pre_of):
    """Report: what AIM and LASER do at a stage change. Per stage: the first observation index each layer saw (always 0: they start afresh), how often each acted."""
    out = []
    for r in j['stages']:
        pre = pre_of(r)
        g = {k: json.loads(pathlib.Path(f'{pre}.{k}.json').read_text()) for k in ('aim', 'contact', 'life5', 'moving') if pathlib.Path(f'{pre}.{k}.json').exists()}
        out.append({'stage': r['stage'], 'decisions': r['decisions'], 'aim_observations': g['aim']['observations'], 'aim_active_runs': len(g['aim']['active']),
                    'aim_changed': len(g['aim']['changed']), 'aim_big_enemies': len(g['aim']['enemies']), 'contact_changed': len(g['contact']['changed']),
                    'laser_frames': (g.get('moving') or {}).get('with_moving_laser')})
    return out


def cmd_step0(a):
    """(a) + (b) from `local`, (c) from the committed runner outputs -> checks.json."""
    od, res = pathlib.Path(a.out_dir), {}
    out = od / 'checks'
    for who in (LASER, FULL):                                                 # committed runner outputs, manifests checked
        src = pathlib.Path(a.results_dir) / JOBS['step0'] / f'step0-{who}'
        fec_dst = out / 'pipeline'
        for line in (src / 'SHA256SUMS').read_text().splitlines():
            h, _, rel = line.partition('  ')
            if fec.sha256(src / rel) != h:
                sys.exit(f'manifest mismatch {src}/{rel}')
        for f in (src / 'step0').rglob('*'):
            if f.is_file() and not f.name.endswith('.log'):
                dst = fec_dst / f.relative_to(src / 'step0')
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(f.read_bytes())
    res['pins'] = {**PIN, **m166.PIN}
    res['driver'] = {'m167_hard_one_credit.py': fec.sha256(__file__)}
    res['library_sha256'], res['seed_scan'] = fec.sha256(a.library), g61.seed_scan()
    res['models'] = {c: m150.committed_model_sha(g61._c150(c)) for c in g61.ALL_CANDS}
    d, p, first, ref = ID_GAME
    rebind(M161, {'n': 2})
    g = g61.load_game(out, 'identity', p, first, d)
    r0 = json.loads((HERE / ref / 'games' / f'{p}_{first}.json').read_text())
    eq = {'game': {**game_equal({k: v for k, v in g.items() if k != 'eps'}, r0), 'replay_file': same_tsr(out / 'identity' / 'games' / f'{p}_{first}.tsr', HERE / ref / 'games' / f'{p}_{first}.tsr')}}
    for r in g['stages']:
        eq[r['row']] = same_records(g61.stage_prefix(out, 'identity', r['row'], p, r['seed']), HERE / ref / r['row'] / f'm161_game_short143_of_{p}' / BOMB / str(r['seed']))
    res['identity_game'] = {'ref': ref, 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'pass': len(g['stages']) == 6 and all(all(v.values()) for v in eq.values())}
    rebind()
    res['episodes'] = []
    g61.bind({'s6h': (6, 3, g61.CAP40, [x for _, _, _, x, _ in ID_EPS])})
    for who, row, p, x, ref in ID_EPS:
        ep = attach(m150._load(out, 'episodes', row, TASK_ID, [g61.cand(p)], [x]), **SWITCHES[who])[0]
        q = same_records(out / 'episodes' / row / g61.cand(p) / BOMB / str(x), HERE / ref)
        res['episodes'].append({'who': who, 'row': row, 'lineage': p, 'seed': x, 'ref': ref, 'equal': q, 'decisions': ep['ep']['decisions'], 'pass': all(q.values()),
                                'acted': {k: len(ep[k]['changed']) for k in ('aim', 'contact', 'compare') if ep[k]}})
    res['pipeline'] = {}
    for who in (LASER, FULL):
        rebind(who)
        g, rp = g61.load_game(out / 'pipeline', who, P0, PIPE_FIRST['h'], 'h'), json.loads((out / 'pipeline' / who / 'replay.json').read_text())
        f = out / 'pipeline' / who / 'games' / f"{P0}_{PIPE_FIRST['h']}"
        res['pipeline'][who] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok(g),
                                'balance': g61.balance(g['stages']), 'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                                'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                                'layers': layer_restarts(g, lambda r: g61.stage_prefix(out / 'pipeline', who, r['row'], P0, r['seed'])),
                                'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.resource_path, od / 'storage.tmp')}
    rebind()
    res['decisions'] = {k: sum(json.loads(f.read_text())['charged'].values()) for k, f in {'local': out / 'budget_local.json', LASER: out / 'pipeline' / LASER / 'budget_0.json',
                                                                                            FULL: out / 'pipeline' / FULL / 'budget_1.json'}.items()}
    res['total_decisions'] = sum(res['decisions'].values())
    ok_pipe = all(not x['chain'] and not x['balance']['failures'] and all(q[0] for q in x['genuine_clears']) and x['replay']['pass'] and x['verify_replay_by_the_game']['pass']
                  and x['verify_replay_by_the_game']['stages_entered'] == [r['stage'] for r in x['stages']] and not any(x['unexplained_invulnerability']) and len(x['stages']) >= 2
                  and all(q['aim_observations'] == q['decisions'] + 1 for q in x['layers']) for x in res['pipeline'].values())
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(res['models'].values()), 'identity_game': res['identity_game']['pass'],
                         'episodes': all(x['pass'] for x in res['episodes']), 'pipelines': ok_pipe, 'budget': res['total_decisions'] <= CHECKS_LIMIT}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions', 'identity_game', 'episodes')}, default=str, indent=1))
    for who, x in res['pipeline'].items():
        print(who, json.dumps({k: x[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'layers', 'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the test
def cmd_cp1(a):
    if not stack_ok():
        sys.exit("M167: COUNTED is not the stack that M166's result event fixes")
    return g61.cmd_runner(a)


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


def shard_stops(used):
    """Pure (tested). Every shard gets its own worst case: four games start side by side and each reserves one worst case, so a smaller stop (M161's equal share after
    the replays are set aside) would refuse the fourth game at once. All shards at their stop stay inside the hard stop; replays_fit() holds the replays to what is
    really left."""
    stops = {i: g61.shard_worst(i) for i in range(SHARDS['cp1'])}
    total = int(used) + sum(stops.values())
    return {'ok': total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'total_if_all_stop': total, 'left_for_replays_then': TOTAL_HARD_STOP - total}


def replays_fit(used, charged, replays):
    """Pure (tested)."""
    return int(used) + int(charged) + sum(replays) <= TOTAL_HARD_STOP


def lives_report(games):
    """Report only, by the game's own counters (M161's table counts bonus-spell hits as lost lives). Lives lost, hits that cost nothing, where the lost games end."""
    out = {'per_stage': {}, 'games_ended_at': {}, 'lives_in_reserve_at_the_end_of_cleared_games': {}, 'alive_after_stage': {}}
    for k in CAPS:
        rs = [(g['stages'][i], g['eps'][i]) for g in games for i, r in enumerate(g['stages']) if r['stage'] == k]
        lost = sum(r['end']['deaths'] - r['start']['deaths'] for r, _ in rs)
        unsaved = sum(not h['saved'] for _, e in rs for h in m150.hit_anatomy(e['bomb']['life_losses'], e['bomb']['bombs']))
        out['per_stage'][str(k)] = {'lives_lost': lost, 'unsaved_hits_that_cost_no_life': unsaved - lost}
        out['alive_after_stage'][str(k)] = sum(g['stages_cleared'] >= k for g in games)
    for g in games:
        if g['one_credit_clear']:
            b, x = out['lives_in_reserve_at_the_end_of_cleared_games'], str(g['stages'][-1]['end']['lives'])
        else:
            b, x = out['games_ended_at'], f"stage {g['stages'][-1]['stage']} {'lost' if g['stages'][-1]['end']['game_over'] else 'cap'}"
        b[x] = b.get(x, 0) + 1
    return out


def cmd_collect(a):
    if not stack_ok():
        sys.exit("M167: COUNTED is not the stack that M166's result event fixes")
    root = pathlib.Path(a.results_dir) / JOBS['cp1']
    charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in root.glob('*/cp1/budget_*.json'))
    if not replays_fit(used_before(a.out_dir), charged, [GAME_WORST] * len(DIFFS)):
        sys.exit('M167: the replays could pass the hard stop')
    rc = g61.cmd_collect(a)
    f = pathlib.Path(a.out_dir) / 'cp1.json'
    r = json.loads(f.read_text())
    for d in DIFFS:
        if r['difficulties'][d]['verdict'] != 'INCOMPLETE':
            r['difficulties'][d]['lives'] = lives_report([g61.load_game(a.out_dir, 'cp1', p, x, d) for x in FIRST[d] for p in PARENTS])
            print(d, json.dumps(r['difficulties'][d]['lives']))
    r['stack'] = {'name': COUNTED, 'switches': SWITCHES[COUNTED], 'by_event': stack_of(m112._events())[1]}
    f.write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    return rc


def cmd_recompute(a):
    r, prev = g61.compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
    keys = ('verdict', 'one_credit_clears', 'conditions', 'map', 'per_lineage', 'decisions')
    same = all(json.dumps(r['difficulties'][d].get(k), sort_keys=True, default=str) == json.dumps(prev['difficulties'][d].get(k), sort_keys=True, default=str) for d in DIFFS for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'cp1_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m167-step0', 'm167-cp1'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'episodes', 'replay', 'local', 'step0', 'collect', 'recompute', 'shard-stops', 'seed-scan')}
    for n in ('game', 'episodes', 'replay', 'local', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('game', 'episodes', 'local', 'step0', 'collect', 'recompute', 'shard-stops'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    s['game'].add_argument('--cp', default='cp1')
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=['n', *DIFFS])
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=COUNTED, choices=sorted(SWITCHES))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    s['local'].add_argument('--nproc', type=int, default=2)
    for n in ('step0', 'collect'):
        s[n].add_argument('--taisei-exe', required=True)
        s[n].add_argument('--results-dir', default=str(RESULTS))
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = g61.seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    return {'game': cmd_game, 'episodes': cmd_episodes, 'replay': g61.cmd_replay, 'local': cmd_local, 'step0': cmd_step0, 'm167-step0': cmd_step0_runner, 'm167-cp1': cmd_cp1,
            'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
