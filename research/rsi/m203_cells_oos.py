#!/usr/bin/env python3
"""M203 (lane A, report-only, eval only): are M199's three target cells a 12-GAME ARTEFACT?

Brief claude/taisei-rsi-worker-brief-20261225-c.md, "LANE A - A2". M199's three target cells (T-20261128-666:
s6:midboss:a4, s6:midboss:a11, s5:boss:a3) were derived by the frozen rule of T-20261128-664 from the TWELVE games of
M200's fitting set, on M195's own committed WGDB arm (M199 CP1, T-20261128-665). If that selection is an artefact of
those twelve games, M199's CP2 verdict is a test of the wrong cells. This task answers that, and ONLY that.

HOW, and it is deliberately the cheapest instrument the project owns:
  * M200's COMMITTED read-only boss observer, UNCHANGED and with no new observer code -- the pinned
    `pickup_meter.make_meter_env` over `native_rl.env.TaiseiEnv`, whose path is already proven twice (M200's own CP1 and
    M199's CP1), attached to the OPEN-LOOP REPLAY of M195's own committed WGDB games;
  * the panel is M195's **36 HELD-OUT** committed games -- the same starts M199's CP2 plays, DISJOINT from the 12 the
    cells were fitted on -- so nothing here is in the fitting set;
  * NO new game, NO new seed, NO model, NO training, NO counted play, NO pinned file edited: the games cannot change,
    and DIGEST-EQUALITY of each replay to its committed game at every stage start and end is a GATE;
  * fatal hits come from M195's OWN committed per-stage `bomb.json` records under M196's definitions; the observer
    supplies only the boss cell of each decision, read from the PRE snapshot of that decision.

THE FROZEN READING, fixed by the brief BEFORE any game and not this file's to move: the three T-666 cells hold
  >= 25 % of the Stage 5 + Stage 6 BOSS-SIDE fatal hits of those 36 games -> SUPPORTED (the selection generalises);
  < 10 %                                                                  -> FALSIFIED (a 12-game artefact, and
                                                                             M199's verdict must be read that way);
  10-25 %                                                                 -> INDETERMINATE, the supervisor's ruling;
  any game not digest-equal                                               -> INDETERMINATE whatever the counts say.

Budget: soft 4,000,000 / hard 4,600,000; phase cap 4,000,000 charged and a phase whose charged total would pass its cap
is INCOMPLETE rather than cut; step 0 is ONE local replay (<= 150,000). The 36 committed games' own decision counts are
known exactly ex ante, so the CP charge is known before a shard is launched and is GATED against them.

Modes: step0 (one local replay + its gate), m203-cp (the runner, one game a shard), collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m200_boss_phase.py': 'b761223b07e253b5e55f1276fccb6fba85cd54b5c1d97ac94117ba69b66d2a9e'}   # the OBSERVER, pinned: this task adds none of its own
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M203: the pinned {_f} differs')
import m199_phase_release as m199  # noqa: E402  (the panel, the replay child, the cell algebra and the read-only gates, all unchanged)

m200, m195, m192 = m199.m200, m199.m195, m199.m192
g61, fec, m112, m150 = m199.g61, m199.fec, m199.m112, m199.m150
GAME_WORST, LATE_STAGES = m199.GAME_WORST, m199.LATE_STAGES
MIX = m199.MIX

TASK_ID, PREREG_MARK = 'M203', 'M203 preregistration'
OUT_DIR = HERE / 'evidence' / 'm203_cells_oos_20261225'
JOB, CP = 'm203-cp-20261225', 'cp/phase'
PANEL = tuple(m199.heldout())                                                 # the 36 HELD-OUT starts, disjoint from M199's fitting set
N_PANEL = 36
BUDGET, TOTAL_HARD_STOP = 4_000_000, 4_600_000
PHASE_CAP = {'cp': 4_000_000}
CHECKS_LIMIT = GAME_WORST            # = 150,090, the step-0 replay's own worst case. DISCLOSED DEVIATION, +90 (0.06 %) on the brief's rounded 0.15M and
#                                    # not a number I chose: m199.replay_one reserves GAME_WORST before it runs, by standing rule 2 (the stop stays the
#                                    # game's own worst case so a replay can never be refused mid-flight), so 150,000 refuses the reserve outright. The
#                                    # ACTUAL charge is the committed game's own count, 105,974. T-20261128-669's reading, panel, bars, phase cap and
#                                    # 4,600,000 hard stop are all untouched; the deviation is reported in the result event and in the README.
ID_GAME = m199.ID_GAME                                                        # 48500 / 173192: M195's own lowest-seed clear, a FITTING game, so no panel game
#                                                                             # is charged twice by the local step-0 replay
SCAN_BLOCKS, LANE, USED = m199.SCAN_BLOCKS, m199.LANE, m199.USED
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
SHARE_SUPPORTED, SHARE_FALSIFIED = Fraction(25, 100), Fraction(10, 100)
GATING = ('all 36 replays digest-equal to the committed WGDB game at every stage start and end',
          'every replay at the committed decision count, and every per-stage death and step count equal',
          "M161's balance clean and every committed stage Account's `unexplained` empty",
          'every fatal hit attributed to exactly one cell (`none` is a legitimate cell; no hit left unattributed)',
          'the per-stage boss timeline partitions [0, decisions] exactly once',
          'the observed first boss-active logical frame equals the committed m97obs.boss_first_active_frame',
          'the measured cells are compared against EXACTLY the three cells of the committed T-20261128-666 event, which '
          'must agree with M199 committed cp1.json selection (fail closed: no event, no agreement -> nothing is read)',
          'all 36 games complete, and the panel is exactly M195 own committed held-out starts (never the fitting 12)',
          'the CP charge equals the 36 committed games own decision counts and is inside the phase cap')
REPORTING = ('the full cells table with exposure beside every count, and the ranked qualifying list under M199 own frozen rule applied to THESE 36 games',
             'the cells the frozen rule WOULD select out of sample, beside the three it selected in sample (report only: this task re-aims nothing)',
             'per-stage and per-game fatal, saved and free-tail hits; the boss-side share under M196 own rule and under "a boss was actually active"',
             'the fitting set own 12-game numbers from M199 committed cp1.json, for comparison only, never pooled')


def assert_whole_game_library(path):
    """FAIL FAST, before a single decision is reserved: a whole-game REPLAY child builds whole_game.GameNative, which needs
    `taisei_sim_next_stage` -- patch 0003's call, present only in the WHOLE-GAME library. M198's CP1 run 1 lost a whole wave
    to handing a replay child the workflow's normal library, and attempt 0 of this task's own step 0 lost 1.0 s to the same
    mistake locally (charged ZERO: it died in the constructor, before an episode was initialised and before a frame)."""
    import ctypes
    try:
        ctypes.CDLL(str(path)).taisei_sim_next_stage
    except AttributeError:
        raise SystemExit(f'M203: {path} has no taisei_sim_next_stage -- this is the NORMAL rebuilt library; a whole-game replay needs the WHOLE-GAME one '
                         '(build_whole_game_sim.sh), exactly as g61.game_library(a) gives the runner')
    return True


def target_cells():
    """The three cells to test, read FAIL-CLOSED from M199's own committed ledger event and its committed cp1.json."""
    t, why = m199.counted_targets()
    return (tuple(t) if t else None), why


def seed_scan():
    """This lane's own pipeline block, read under RULING 2's NO-USE conditions (T-20261128-668). M203 claims no new
    evaluation block at all: every counted game is a REPLAY of M195's own committed games and no pipeline seed is played.

    The booleans are returned WITHOUT the raw per-block integers, and that is deliberate. `fec.seed_scan` skips only the
    SCANNING task's own evidence directories, so when this task embedded M195's scan output verbatim its own checks.json
    became four value hits in its own next scan -- the evidence-file twin of the ledger-prose artefact that cost lane A a
    red CI and produced standing rule 6. Fixing it at source (never write a pipeline block as DIGITS into an evidence file
    either) is cheaper and safer than excusing it in a gate, so nothing here is relaxed: every NO-USE condition still
    gates, computed over the full scan."""
    r = m199.seed_scan()
    return {'no_use': r['no_use'], 'free': r['free'], 'no_use_all_blocks': all(r['no_use_by_block'].values()),
            'blocks_scanned': len(r['no_use_by_block']), 'free_is_report_only': r['free_is_report_only'],
            'note': "M203 plays no new game and claims no new evaluation block: every counted start is one of M195's own committed held-out games and the "
                    "only local use is the step-0 replay of a FITTING game, which consumes no pipeline seed. The block scanned is lane A's own pipeline block "
                    "this cycle and is NOT written here in digits, so this task's own evidence cannot become a value hit in anybody's later scan (standing "
                    "rule 6, applied to evidence files and not only to ledger events). The NO-USE conditions gate exactly as RULING 2 sets them out."}


# ------------------------------------------------------------------ the measurement (pure where it can be)
def share_of(cells, targets):
    """Pure. (fatal hits in the target cells, Stage 5+6 boss-side fatal hits, the exact Fraction share)."""
    late = {k: v for k, v in cells.items() if int(v['stage']) in LATE_STAGES and v['role'] != 'none' and int(v['attack_index']) >= 0}
    tot = sum(int(v['fatal']) for v in late.values())
    got = sum(int(v['fatal']) for k, v in late.items() if k in set(targets or ()))
    return got, tot, (Fraction(got, tot) if tot else Fraction(0))


def read_verdict(share, tot, gate_ok, complete):
    """Pure. The brief's frozen reading, and nothing else."""
    if not complete:
        return 'INCOMPLETE'
    if not gate_ok or tot == 0:
        return 'INDETERMINATE'
    if share >= SHARE_SUPPORTED:
        return 'SUPPORTED'
    if share < SHARE_FALSIFIED:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def measure(out_dir):
    """The 36 observed replays -> the read-only gate, the per-game rows, the pooled cells table and the frozen reading."""
    od, per, missing = pathlib.Path(out_dir), [], []
    gate = {'digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True, 'unexplained_empty': True,
            'timeline_partitions': True, 'm97obs_first_frame_equal': True}
    for p, first in PANEL:
        pre = od / CP / f'{p}_{first}'
        if not (pathlib.Path(f'{pre}.json').exists() and pathlib.Path(f'{pre}.phase.json').exists()):
            missing.append([p, first])
            continue
        phase = json.loads(pathlib.Path(f'{pre}.phase.json').read_text())
        replay = json.loads(pathlib.Path(f'{pre}.json').read_text())
        game = m199.m195_committed_game(p, first)
        bombs, obs97 = m199.read_bombs(p, first)
        r = m200.replay_gates(replay, game, phase)
        c = m199.game_cells(phase, game, bombs)
        unexplained = m200.unexplained_of(game)
        per_stage = all(int(s['decisions']) == int(x['decisions']) for s, x in
                        zip(sorted(phase['stages'], key=lambda z: int(z['stage'])), sorted(game['stages'], key=lambda z: int(z['stage']))))
        deaths_ok = all(int(m200.stage_hits(x, bombs[int(x['stage'])])['deaths']) == int(x['end']['deaths']) - int(x['start']['deaths'])
                        for x in game['stages'])
        first_frame = all(int(s['first_boss_active_logical_frame']) == int((obs97.get(int(s['stage'])) or {}).get('boss_first_active_frame'))
                          for s in phase['stages']
                          if s.get('first_boss_active_logical_frame') is not None
                          and (obs97.get(int(s['stage'])) or {}).get('boss_first_active_frame') is not None)
        cover = all(bool(s.get('cover_ok')) and bool(s.get('frame_offset_ok', True)) for s in phase['stages'])
        gate['digest_equal'] &= bool(r['digest_equal'])
        gate['decisions_equal'] &= bool(r['decisions_equal'] and per_stage and deaths_ok)
        gate['balance_clean'] &= bool(r['balance_clean'])
        gate['every_fatal_hit_attributed'] &= bool(c['every_fatal_hit_attributed']) and not c['problems']
        gate['unexplained_empty'] &= not unexplained
        gate['timeline_partitions'] &= bool(cover)
        gate['m97obs_first_frame_equal'] &= bool(first_frame)
        per.append({'lineage': p, 'first_seed': first, 'cleared': bool(game['one_credit_clear']), 'decisions': int(game['decisions']),
                    'replay_gate': r, 'per_stage_decisions_equal': bool(per_stage), 'unexplained': unexplained, 'cover_ok': bool(cover),
                    'm97obs_first_frame_equal': bool(first_frame), **c})
    cells = m199.cells_from_games(per) if per else {}
    targets, why = target_cells()
    got, tot, share = share_of(cells, targets)
    would, ranked, enough = m199.select_targets(cells)                        # REPORT ONLY: what the frozen rule would pick out of sample
    complete = not missing and len(per) == N_PANEL
    cond = {**gate, 'games_complete': complete, 'panel_is_the_held_out_36': tuple(PANEL) == tuple(m199.heldout()) and len(PANEL) == N_PANEL,
            'target_cells_event_agrees_with_cp1': targets is not None, 'late_boss_side_hits_nonzero': tot > 0}
    out = {'task': TASK_ID, 'phase': 'cp', 'missing': missing, 'gate': gate, 'conditions': cond,
           'target_cells': list(targets or ()), 'target_cells_source': why,
           'in_target_fatal_hits': got, 'late_boss_side_fatal_hits': tot, 'share': str(share), 'share_float': float(share),
           'bars': {'supported_at_or_above': str(SHARE_SUPPORTED), 'falsified_below': str(SHARE_FALSIFIED)},
           'per_game': [{k: v for k, v in g.items() if k != 'cell_table'} for g in per],
           'cells': {k: {**v, 'rate_per_10k': str(m199.rate(v['fatal'], v['frames'])), 'rate_float': float(m199.rate(v['fatal'], v['frames']))}
                     for k, v in sorted(cells.items())},
           'would_select_out_of_sample': list(would), 'would_select_is_report_only': True, 'enough_cells_out_of_sample': bool(enough),
           'ranked_qualifying': [{k: (str(v) if isinstance(v, Fraction) else v) for k, v in c.items()} for c in ranked],
           'fatal_hits': sum(g['fatal_hits'] for g in per), 'saved_hits': sum(g['saved_hits'] for g in per),
           'free_tail_hits': sum(g['free_tail_hits'] for g in per), 'games': len(per), 'panel': [list(g) for g in PANEL],
           'gating_checks': list(GATING), 'reporting_checks': list(REPORTING),
           'driver': {'m203_cells_oos.py': fec.sha256(__file__), 'm199_phase_release.py': fec.sha256(str(HERE / 'm199_phase_release.py')),
                      'm200_boss_phase.py': fec.sha256(str(HERE / 'm200_boss_phase.py'))}}
    out['verdict'] = read_verdict(share, tot, all(cond.values()), complete)
    return out


# ------------------------------------------------------------------ the exact ex-ante charge
def cp_exact_committed():
    """The 36 committed games' own decision counts: an open-loop replay cannot charge anything else."""
    n, each = 0, {}
    for p, first in PANEL:
        g = m199.m195_committed_game(p, first)
        each[f'{p}_{first}'] = int(g['decisions'])
        n += int(g['decisions'])
    return {'total': n, 'each': each, 'inside_phase_cap': n <= PHASE_CAP['cp'], 'cap': PHASE_CAP['cp'], 'games': len(each)}


def charged(results_dir=None):
    root = pathlib.Path(results_dir or m192.RESULTS) / JOB
    tot = 0
    if root.exists():
        for d in sorted(x for x in root.iterdir() if x.is_dir()):
            for f in d.glob('**/budget_cp_*.json'):
                tot += sum(int(v) for v in json.loads(f.read_text())['charged'].values())
    return tot


def phase_fits(charged_now):
    return {'ok': int(charged_now) <= PHASE_CAP['cp'], 'charged': int(charged_now), 'cap': PHASE_CAP['cp'],
            'note': 'a phase whose charged total would pass its cap is INCOMPLETE rather than cut'}


def local_charged(out_dir=None):
    c = {}
    for f in sorted((pathlib.Path(out_dir or OUT_DIR) / 'checks').glob('budget_local*.json')):
        for k, v in json.loads(f.read_text())['charged'].items():
            if k in c:
                raise SystemExit(f'M203: {k} charged twice')
            c[k] = int(v)
    return c


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


# ------------------------------------------------------------------ step 0: ONE local replay
def cmd_local(a):
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    tag = f'_{a.budget_tag}' if a.budget_tag else ''
    assert_whole_game_library(a.game_library)
    bud = m93.Budget(out / f'budget_local{tag}.json', CHECKS_LIMIT)
    _, p, first = ID_GAME
    m199.replay_one(bud, m93, f'step0_replay_{p}_{first}{tag}', p, first, out / 'replay', a.game_library, a.game_resource_path, g61.GAME_TIMEOUT_S)
    return 0


def cmd_step0(a):
    """The step-0 gate -> checks/checks.json. Every condition gates the CP waves."""
    od = pathlib.Path(a.out_dir)
    out = od / 'checks'
    _, p, first = ID_GAME
    pre = out / 'replay' / f'{p}_{first}'
    res = {'task': TASK_ID, 'driver': {'m203_cells_oos.py': fec.sha256(__file__), 'm199_phase_release.py': fec.sha256(str(HERE / 'm199_phase_release.py')),
                                       'm200_boss_phase.py': fec.sha256(str(HERE / 'm200_boss_phase.py'))},
           'game_library_sha256': fec.sha256(a.game_library), 'step0_game': [p, first],
           'step0_game_is_a_fitting_game': (p, first) not in set(PANEL)}
    phase = json.loads(pathlib.Path(f'{pre}.phase.json').read_text())
    replay = json.loads(pathlib.Path(f'{pre}.json').read_text())
    game = m199.m195_committed_game(p, first)
    bombs, obs97 = m199.read_bombs(p, first)
    res['replay_gate'] = m200.replay_gates(replay, game, phase)
    c = m199.game_cells(phase, game, bombs)
    res['measure'] = {k: v for k, v in c.items() if k != 'cell_table'}
    res['unexplained'] = m200.unexplained_of(game)
    res['seed_scan'] = seed_scan()
    res['panel'] = {'held_out': [list(g) for g in PANEL], 'n': len(PANEL), 'disjoint_from_fitting': not (set(PANEL) & set(m199.fitting()))}
    res['manifest'] = {f'{q}_{x}': m199.m195_manifest_ok(q, x) for q, x in PANEL}
    res['cp_exact'] = cp_exact_committed()
    targets, why = target_cells()
    res['target_cells'] = {'cells': list(targets or ()), 'source': why}
    res['charged'] = local_charged(a.out_dir)
    res['total_decisions'] = sum(res['charged'].values())
    res['phase_caps'] = {'step0': {'ok': res['total_decisions'] <= CHECKS_LIMIT, 'charged': res['total_decisions'], 'cap': CHECKS_LIMIT},
                         'cp': phase_fits(res['cp_exact']['total'])}
    per_stage = all(int(s['decisions']) == int(r['decisions']) for s, r in
                    zip(sorted(phase['stages'], key=lambda z: int(z['stage'])), sorted(game['stages'], key=lambda z: int(z['stage']))))
    per_deaths = all(int(m200.stage_hits(r, bombs[int(r['stage'])])['deaths']) == int(r['end']['deaths']) - int(r['start']['deaths'])
                     for r in game['stages'])
    first_frame = all(int(s['first_boss_active_logical_frame']) == int(obs97[int(s['stage'])]['boss_first_active_frame']) for s in phase['stages'])
    res['first_boss_active_frames'] = {str(int(s['stage'])): [s['first_boss_active_logical_frame'], obs97[int(s['stage'])]['boss_first_active_frame']]
                                       for s in phase['stages']}
    res['conditions'] = {
        's1_digest_equal': bool(res['replay_gate']['digest_equal']),
        's2_decisions_and_per_stage_equal': bool(res['replay_gate']['decisions_equal'] and per_stage and per_deaths),
        's3_unexplained_empty_and_balance_clean': bool(not res['unexplained'] and res['replay_gate']['balance_clean']),
        's4_boss_active_frames_every_stage': all(int(s['boss_active_frames']) > 0 for s in phase['stages']) and len(phase['stages']) == len(game['stages']),
        's5_every_fatal_hit_attributed': bool(c['every_fatal_hit_attributed']) and not c['problems'],
        's6_timeline_partitions_the_stage': all(bool(s.get('cover_ok')) and bool(s.get('frame_offset_ok', True)) for s in phase['stages']),
        's7_m97obs_first_boss_frame_equal': bool(first_frame),
        's8_seed_scan_no_use': bool(res['seed_scan']['no_use']),
        's9_panel_is_the_held_out_36': bool(res['panel']['disjoint_from_fitting']) and len(PANEL) == N_PANEL
                                       and tuple(PANEL) == tuple(m199.heldout()),
        's10_every_panel_game_verifies_against_m195s_manifest': all(v['pass'] for v in res['manifest'].values()),
        's11_target_cells_event_agrees_with_cp1': targets is not None and len(targets) == 3,
        's12_budget': res['total_decisions'] <= CHECKS_LIMIT and res['phase_caps']['cp']['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'conditions': res['conditions'], 'decisions': res['total_decisions'], 'measure': res['measure'],
                      'target_cells': res['target_cells'], 'cp_exact_total': res['cp_exact']['total'],
                      'first_boss_active_frames': res['first_boss_active_frames']}, default=str, indent=1))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the runner (one committed game a shard)
def shard_games(i):
    if not 0 <= int(i) < len(PANEL):
        raise ValueError('shard out of range')
    return [PANEL[int(i)]]


def cmd_runner(a):
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None:
        sys.exit('M203 needs its preregistration')
    if int(a.hard_stop) != GAME_WORST:
        sys.exit("M203: every shard replays one game and its stop is that game's own worst case")
    if not checks_passed():
        sys.exit('M203 needs passing step-0 checks')
    if target_cells()[0] is None:
        sys.exit(f'M203: {target_cells()[1]}')
    games = shard_games(a.shard)
    for p, first in games:
        if (p, first) not in set(PANEL):
            sys.exit(f'M203: {p}_{first} is not a held-out panel game')
        if not m199.m195_manifest_ok(p, first)['pass']:
            sys.exit(f'M203: the committed WGDB game {p}_{first} does not verify against M195 SHA256SUMS')
    out = pathlib.Path(a.out_dir) / 'cp'
    lib, res = g61.game_library(a)                                            # the WHOLE-GAME library (M198's pinned lesson, standing rule 3)
    bud = m93.Budget(out / f'budget_cp_{a.shard}.json', int(a.hard_stop))
    t0 = time.time()
    m199.rebind(MIX)
    errs = m93.pool_run([lambda s=s: m199.replay_one(bud, m93, f'replay_{s[0]}_{s[1]}', s[0], s[1], pathlib.Path(a.out_dir) / CP, lib, res,
                                                     g61.GAME_TIMEOUT_S) for s in games], a.nproc)
    (pathlib.Path(a.out_dir) / 'cp_summary.json').write_text(json.dumps(
        {'shard': int(a.shard), 'games': [list(s) for s in games], 'errors': errs, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop),
         'library_sha256': fec.sha256(lib), 'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    if errs:
        sys.exit(f'M203 shard {a.shard}: {errs}')
    return 0


# ------------------------------------------------------------------ collect / recompute
def cmd_collect(a):
    od = pathlib.Path(a.out_dir)
    root = pathlib.Path(a.results_dir) / JOB
    runners = {}
    if root.exists():
        _, runners = fec.collect_outputs(root, 'cp', od / 'cp')
        if (od / 'cp' / 'budget.json').exists():
            (od / 'cp' / 'budget.json').replace(od / 'budget_cp.json')
    r = measure(od)
    r['runners'] = runners
    r['cp_exact'] = cp_exact_committed()
    r['phase_charged'] = {'cp': charged(a.results_dir)}
    r['phase_fits'] = {'cp': phase_fits(r['phase_charged']['cp'])}
    r['conditions']['cp_charge_is_the_committed_counts'] = (r['phase_charged']['cp'] == r['cp_exact']['total'] and r['cp_exact']['inside_phase_cap']) \
        if not r['missing'] else False
    r['verdict'] = read_verdict(Fraction(r['share']), r['late_boss_side_fatal_hits'], all(r['conditions'].values()), not r['missing']
                                and r['games'] == N_PANEL)
    r['total_decisions'] = sum(local_charged(a.out_dir).values()) + r['phase_charged']['cp']
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'conditions', 'share', 'in_target_fatal_hits', 'late_boss_side_fatal_hits', 'target_cells',
                                            'would_select_out_of_sample', 'fatal_hits', 'missing', 'total_decisions', 'phase_charged')},
                     default=str, indent=1))
    return 0


def cmd_recompute(a):
    od = pathlib.Path(a.out_dir)
    r, prev = measure(od), json.loads((od / 'result.json').read_text())
    r['conditions']['cp_charge_is_the_committed_counts'] = prev['conditions'].get('cp_charge_is_the_committed_counts')
    r['verdict'] = read_verdict(Fraction(r['share']), r['late_boss_side_fatal_hits'], all(r['conditions'].values()),
                                not r['missing'] and r['games'] == N_PANEL)
    keys = ('verdict', 'share', 'in_target_fatal_hits', 'late_boss_side_fatal_hits', 'target_cells', 'cells', 'per_game', 'gate', 'conditions',
            'would_select_out_of_sample', 'ranked_qualifying', 'fatal_hits', 'saved_hits', 'free_tail_hits')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r.get('verdict'), 'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('m203-cp'))
    s = {n: sub.add_parser(n) for n in ('local', 'step0', 'collect', 'recompute', 'seed-scan', 'charge')}
    for n in ('local', 'step0'):                                              # the WHOLE-GAME library: a whole-game replay child needs patch 0003's
        s[n].add_argument('--game-library', required=True)                    # taisei_sim_next_stage, which the workflow's normal library does not export
        s[n].add_argument('--game-resource-path', required=True)
    s['local'].add_argument('--nproc', type=int, default=1)
    s['local'].add_argument('--budget-tag', default='')
    for n in ('local', 'step0', 'collect', 'recompute', 'charge'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    s['collect'].add_argument('--results-dir', default=str(m192.RESULTS))
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['no_use'] else 1
    if a.mode == 'charge':
        print(json.dumps(cp_exact_committed(), indent=1))
        return 0
    return {'local': cmd_local, 'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute, 'm203-cp': cmd_runner}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
