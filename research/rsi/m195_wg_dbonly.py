#!/usr/bin/env python3
"""M195 (lane B, LONG, eval only): hold every Bomb for the hit -- DBONLY over the whole LUNATIC game on one credit, on M192's verified composition.

Brief claude/taisei-rsi-worker-brief-20261224-b.md, lane B 3 (supervisor Cycle 164).
H195: in the verified best whole-game composition (MIX, M192: MOVE's stack child on Stages 1-5, SAFE-215's on Stage 6), cancelling EVERY alive Bomb request
  -- M194's threshold guard at threshold `None`, M152's DBONLY rule, M150's death-bomb layer still firing while not alive -- loses FEWER LIVES over the whole
  Lunatic game on one credit than the shipped HOLD1 rule, without losing a clear.
  The mechanism is measured, not argued: on M186's S6H row with everything else equal, M194's `dbonly` died 151 times against HOLD1's 201 over 72 games (-25 %,
  0.0705 v 0.0952 lives lost per 1,000 alive) while clearing 61 v 62 (T-20261128-651 / -652) -- it was screened out on a CLEARS bar, and the whole-game
  one-credit metric is lives (M192 already clears 48 of 48, T-20261128-650).

THIN DRIVER over two pinned files, neither edited:
  * the composition: the pinned m192_mix_stage_policy.py (which pins m190_move_whole_game.py -> m178 -> M176 -> M167 -> M161 and M190's probe files). As M192b
    does, this file only puts its own constants and four names over M192's module and calls M192's own rebind, so the switch, the children, the models, the
    per-stage checks, the queue, the shards, the loader, M176's pinned bootstrap and M161's whole game are M192's, unchanged.
  * the Bomb rule: the pinned m194_hold_threshold.py guard. The pinned hold layer is installed as M152's REF (hold1=False: it logs, it cancels nothing) and
    M194's own guard (install_threshold, under install_hold_wrapper) cancels by a threshold, reading only the agent's own observation (Bomb stock player[6]
    through tsb.obs_stock, alive skill_state[0]).
  REACHABILITY, the first thing step 0 proves (the brief's one stopping condition): the composition installs a stack PER STAGE and PER CHILD, but every stage of
    both children goes through the one pinned call `full_stack.install -> m152.install_hold` (MOVE: m190.play_stage -> g61.full.install; SAFE: M176's
    play_stage -> g61.full.install; both = m167.install -> m166.install -> full_stack.install). This file therefore installs M194's wrapper on that one call in
    its own play_stage, per stage, so the guard reaches both children on all six stages. NO PINNED FILE IS EDITED. M161's whole game runs its six stages in ONE
    process (wg.run_child is not a fork) and restores every repo module between them (wg.RepoState), so one wrapper per stage is exactly one guard per stage.
ARMS: `mix` = WGDB, the counted arm (threshold None, M194's DBONLY). `idwg` = the step-0 identity only (threshold 1 = M152's HOLD1 exactly), never counted.
  Both play the same composition (child_of below is M192's with the identity arm added). SAFE / MOVE are never played whole here.
COMPARATOR: M192's OWN 48 committed MIX games (T-20261128-650, evidence/m192_mix_stage_policy_20261223) -- the same 48 starts, the same children, the same
  models, HOLD1. Paired, manifest-checked, its result reproduced (339 lives lost, 48 clears), NEVER replayed. No arm of this task needs playing twice.
SEEDS: the shared Lunatic whole-game evaluation panel 173192-173287 (M178 / M190 / M192's starts; evaluation only, re-used on purpose, same caps, Stage 6 at
  40,000) + pipelines 187762-187767 (lane B's own range, strict scan first). 173xxx is listed as lane A's block, but this is a shared EVALUATION panel that
  M178, M190 and M192 all played, and lane A is playing 173096-173191 (Hard, M192b) this cycle, so there is no collision (supervisor, Cycle 164 item 5). No
  dev seed, no sealed seed.

WHICH CHECKS GATE AND WHICH ONLY REPORT (the standing rule of Cycle 163; recount/raw_recount.py asserts exactly this gating set and defers the rest):
  CP0 GATE (24 of the 48 games = the first 8 starts of each lineage, the first 24 of M192's own queue): L(24) = lives lost WGDB / MIX on those 24 pairs <= 0.97
    AND genuine one-credit clears 24 of 24 (M192's MIX cleared all 24) AND integrity clean (chain / account / M161 balance, every cleared stage genuine, the
    per-stage switch, the hand-over gate, the guard records). CP0 CHOOSES NOTHING -- there is one arm -- and its 24 games are RE-USED in CP1's 48, not replayed.
  CP1 / FINAL GATE (the other 24 games; the verdict is over all 48): L <= 0.93 AND the paired-game bootstrap 95 % upper bound of L < 1.00 (M176's pinned
    bootstrap, random.Random(176), 10,000 resamples, ratio of sums) AND D = genuine one-credit clears WGDB - MIX >= 0 (MIX = 48 of 48, so WGDB must clear all
    48) AND every clear genuine AND no lineage loses more than 1 clear AND the lowest-seed WGDB clear replays digest-equal and passes the game's own
    --verify-replay AND the hand-over GATE holds in every counted game AND the guard records hold in every counted stage (below).
  GUARD GATE (per counted stage, M194's own record check): check_hold2 passes, the record's threshold is None, EVERY alive request was cancelled, NO request
    while not alive was cancelled, and the pinned record is REF with nothing cancelled.
  HAND-OVER GATE (per game, at the Stage 5 -> 6 change; M192b's integrity version, not the strict rule the supervisor ruled defective in Cycle 163): deaths and
    Bombs used carry exactly; lives, Bombs and life fragments never fall; every bomb_fragments fall is exactly -400 with the Bomb count +1; no M161 balance
    failure at the change.
  SUPPORTED iff every final GATE condition holds. FALSIFIED iff L >= 1.00 OR D <= -2. Else INDETERMINATE -- in particular D = -1 with a large lives gain is
    INDETERMINATE and goes to the supervisor for a ruling, not decided here.
  REPORT, never gating: L <= 0.88 (the mechanism's prediction if Stage 6 alone improves by 25 %); per-lineage L and clears; without 48700; the strict
    hand-over rule and `stored_power` falls; the mechanism table below; M192's lives-by-stage row beside this arm's.
MECHANISM (report, decides nothing): per 1,000 alive and per stage, WGDB v M192's MIX -- hits (lasers separately), lives lost, Bombs cast by source
  (rule / learned / death-bomb), death-bombs per hit, alive frames; the guard's cancellations by stock and by stage; Bombs held at each stage change and at the
  end of the game; and whether the lives saved sit on the stages where the extra cancellations happened.
STEP 0 (<= 600,000, raised from 450,000; see the second written deviation below; local, `local` then `step0`; a whole Lunatic game is ~ 105,000 decisions and ~ 2.5 h on 2 cores, so the identity and the pipeline game run
  in parallel): (a) REACHABILITY + IDENTITY in one game, the decisive check -- the guard at threshold 1 (= HOLD1) replays M192's committed MIX game
  48500 / 173192 (105,078 decisions, cleared, the lowest-seed clear M192 itself replayed) on every field, stage record, side record and replay-file event and on
  its decision count, with the hold layer compared by M194's derived equivalence identity_hold_equal (byte equality of that one record is expected false: the
  pinned layer is REF here and logs only the survivors); (b) one WGDB pipeline whole game 48600 / 187762 (--check: independent swept recomputation) -- chain /
  account / M161 balance clean, no unexplained invulnerability, the per-stage child / committed sha / side records right on all six stages, the hand-over GATE
  clean, its open-loop replay digest-equal and the game's own --verify-replay passing; (c) the guard's record PER STAGE AND PER CHILD on that game: every alive
  request cancelled, none while not alive, the pinned record REF with nothing cancelled -- the reachability proof on both children; (d) seeds 187762-187767 free
  (strict scan); (e) the model gates equal on all six stages; (f) report only: the comparator's manifest and its reproduced result.
WRITTEN DOWN BEFORE THE PREREGISTRATION AND BEFORE ANY COUNTED GAME (disclosed in the preregistration's limits): attempt 0 of step 0 crashed in 0.2 s with a
  Python NameError in this file's CLI dispatch (`THRESHOLD` after a rename), BEFORE the simulator was initialised -- rc 1, no game file, no stage record, no
  library load, ZERO decisions played. Its budget file and both logs are committed unchanged under checks/crashed-attempt0/ as the evidence for that, and it is
  charged ZERO. Every attempt that reaches the simulator keeps being charged its own worst case (T-20261128-538 / the budget rule for a failed child), as
  M192's and M194's attempt 1 were; the pinned run_checked charges worst case for any non-zero rc, which is why attempt 0's own budget file reads 2 x 150,090
  and is kept beside the logs rather than carried into step 0's own budget. One line of this file changed between attempt 0 and attempt 1 (`THRESHOLD` ->
  `ARM_OF`, the rename itself); no rule, bar, seed, threshold or budget changed, and nothing had been preregistered or played.
SECOND WRITTEN DEVIATION, also before the preregistration and before any counted game (disclosed in the preregistration's limits): ATTEMPT 1 OF THE IDENTITY
  GAME played Stages 1-5 with MOVE's child (76,189 decisions over five stage records) and was REFUSED at the Stage 6 switch with "model / arm mismatch (M75
  index-107 committed models only)" -- exactly M192's own attempt-1 failure (T-20261128-645): the pinned episode gate compares the model's PATH and its
  COMMITTED SHA, both for the stage being played, and M192's committed_model_sha answers `committed_sha_of(p, who)` for any arm that is not MIX, so for the new
  identity arm `idwg` it returned MOVE's sha on Stage 6 while model_path returned SAFE-215's path. FIX, one function: this file's committed_model_sha answers
  for the stage being played for BOTH of its arms (M192's `_STAGE`, its AnySha in the parent's loaders, its check_mix_stages still the strict per-stage gate).
  The failed attempt is charged its own worst case 150,090 (T-20261128-538, the budget rule for a failed child) and its five stage records are kept unchanged
  under checks/identity-failed-attempt1/; attempt 2 runs in its own budget file (`--budget-tag`, since the pipeline game was still playing in the first
  process, and step 0 sums every checks/budget_local*.json and refuses a key charged twice). For that charge the step-0 limit goes 450,000 -> 600,000, exactly
  as M192's went 400,000 -> 600,000 for the same failure; expected total ~ 465,000 and the hard stop still holds (600,000 + 48 x 150,090 + 150,090 = 7,954,410
  <= 8,000,000, and at the expected spend 7,819,410). No pinned file was edited, no rule, bar, seed, threshold or panel changed, nothing was preregistered and
  no counted game was played or read.
BUDGET: step 0 <= 600,000 + CP0 <= 2,700,000 charged + CP1 <= 2,700,000 charged + one replay <= 150,090; soft 7,000,000, hard 8,000,000. Every shard plays ONE
  whole game with a stop equal to that game's OWN worst case (150,090) and label_procs 1 -- M194's sizing lesson, now the default: with stop = n x own worst a
  game can never be refused by the fan-out budget's worst-case reserve, so there is no rest wave. 600,000 + 48 x 150,090 + 150,090 = 7,954,410 <= 8,000,000.
  A phase whose CHARGED total would pass its cap is INCOMPLETE rather than cut (M192's games ran 99,028-110,735 decisions, so 24 games charge ~ 2.52M).
Modes: game / replay (children, M192's), local, step0, m195-cp0 / m195-cp1 (runner entries), stops, rest-stops, seed-scan, collect, recompute.
NOTE FOR TESTS AND CI: importing this module imports M194 (which rebinds M186's and M173's names) and restores M192's wiring afterwards; test_m195_wg_dbonly.py
  must run in its own process, like test_m192_mix_stage_policy.py and test_m194_hold_threshold.py."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m192_mix_stage_policy.py': 'ecd735343ee9e35d8c79fa4b811a902f7e8f3ae26eb6da661645fb6e5caf2428',
       'm194_hold_threshold.py': '48d1b3e97cc06d080412929b3766bfe213160001755e44ff9e92d889b2a37368'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M195: the pinned {_f} differs')
import m192_mix_stage_policy as m192  # noqa: E402  (pins M190 / M186's probe / M178 / M176 / M167 / M161 itself)

m176, m178, m167, m173, g61, m190 = m192.m176, m192.m178, m192.m167, m192.m173, m192.g61, m192.m190
m112, m150, m170, m166, wg, fec = m192.m112, m192.m150, m192.m170, m192.m166, m192.wg, m192.fec
SAFE, MOVE, MIX = m192.SAFE, m192.MOVE, m192.MIX
BOMB, PARENTS, CAPS = m192.BOMB, list(m192.PARENTS), m192.CAPS
GAME_WORST, LANE_A = m192.GAME_WORST, m192.LANE
MOVE_STAGES, SAFE_STAGES = m192.MOVE_STAGES, m192.SAFE_STAGES
M192_OUT = m192.OUT_DIR


# ------------------------------------------------------------------ M194's guard, imported without disturbing M192's wiring
def _snapshot():
    """Every repo module's namespace as it stands now (wg.RepoState's own rule, without the module deletions): M194's import rebinds M186's and M173's names,
    and M173 / M139 are shared with M192's whole-game chain."""
    out = {}
    for n, m in wg.RepoState.modules().items():
        d = dict(vars(m))
        out[n] = (m, d, {k: copy.copy(v) for k, v in d.items() if type(v) in (dict, list, set) and not k.startswith('__')})
    return out


def _restore(snap):
    for _n, (m, d, boxes) in snap.items():
        cur = vars(m)
        cur.update(d)
        for k, v in boxes.items():                                            # containers rebound or changed in place
            box = d[k]
            box.clear()
            box.extend(v) if isinstance(box, list) else box.update(v)


_WIRING_BEFORE = (m173.TASK_ID, m173.cand, m173.check_side_records, m173.REBIND, g61.TASK_ID, g61.play_stage, g61.cand, m176.TASK_ID, m167.TASK_ID)
_SNAP = _snapshot()
import m194_hold_threshold as m194  # noqa: E402  (pinned; its import rebinds M186 / M173 -- restored on the next line)

_restore(_SNAP)
m192.rebind(MIX)
if (m173.TASK_ID, m173.cand, m173.check_side_records, m173.REBIND, g61.TASK_ID, g61.play_stage, g61.cand, m176.TASK_ID, m167.TASK_ID) != _WIRING_BEFORE:
    raise SystemExit("M195: importing M194 changed M192's wiring and the restore did not put it back")
m152, tsb = m194.m152, m194.tsb                                               # the pinned hold layer and the Bomb-guard module (M194's own references)

IDWG = 'idwg'                                                                 # the identity arm (threshold 1); the counted arm is MIX (= WGDB)
TASK_ID, PREREG_MARK, CP0_MARK, RESULT_MARK = 'M195', 'M195 preregistration', 'M195 CP0', 'M195 result'
OUT_DIR = HERE / 'evidence' / 'm195_wg_dbonly_20261224'
PREFIX = {SAFE: 'm195_safe215_of_', MOVE: 'm195_move_of_', MIX: 'm195_wgdb_of_', IDWG: 'm195_idwg_of_'}
ARM_OF = {MIX: m194.DBONLY, IDWG: m194.ID}                                    # this task's arm -> M194's own arm label, whose threshold M194 holds in THRESH


def threshold_of(who):
    """The numeric threshold M194's guard is installed with: None (cancel every alive request, M152's DBONLY) for the counted arm, 1 (= M152's HOLD1) for the
    identity arm."""
    return m194.THRESH[ARM_OF[who]]
DIFF, DIFFS = 'l', {'l': 4}
FIRST = {'l': list(range(173192, 173288, 6))}                                 # = M178's / M190's / M192's Lunatic games
P0, PIPE_FIRST = 48600, {'l': 187762}                                        # pipelines 187762-187767
ID_GAME = ('l', 48500, 173192)                                               # M192's committed MIX game: the lowest-seed clear, 105,078 decisions
PROBE, PROBE_REF = (-1, -1, -1), ()                                          # no probe game: this file's MOVE branch IS M192's, pinned by sha here
SCAN_BLOCKS, LANE = ((187762, 187767),), m194.LANE_B
USED = [(187500, 187761), (187768, 187999), (42152, 42167), (43000, 43099)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 7_000_000, 8_000_000, 600_000     # 450,000 -> 600,000: see the written deviation in the header
PHASE_CAP = {'cp0': 2_700_000, 'cp1': 2_700_000}
REPLAY_RESERVE = GAME_WORST
JOBS = {'cp0': 'm195-cp0-20261224', 'cp1': 'm195-cp1-20261224', 'rest0': 'm195-rest0-20261224', 'rest1': 'm195-rest1-20261224'}
REST_OF = {'rest0': 'cp0', 'rest1': 'cp1'}
CP = {'cp0': 'cp0/wgdb', 'cp1': 'cp1/wgdb', 'rest0': 'rest0/wgdb', 'rest1': 'rest1/wgdb'}
EV = dict(CP)
N_CP0, N_GAMES = 24, 48
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
FRAGMENTS_PER_BOMB = 400
GATE_FALLS = ('lives', 'bombs', 'life_fragments')
GATED_FALLS = GATE_FALLS + ('bomb_fragments',)
CP0_RATIO, MAX_RATIO, MAX_UPPER, MIN_D = Fraction(97, 100), Fraction(93, 100), Fraction(1), 0
FALS_RATIO, FALS_D, GUARD_LOSS = Fraction(1), -2, 1
REPORT_RATIO = Fraction(88, 100)                                             # report only: the mechanism's prediction
CP0_GATING = ('L(24) = lives lost WGDB / MIX on the first 24 pairs <= 0.97',
              'genuine one-credit clears 24 of 24',
              'integrity clean on all 24 games: chain / account / M161 balance, every cleared stage genuine, the per-stage switch, the hand-over gate, the '
              'guard records',
              'CP0 chooses nothing (one arm) and its 24 games are re-used in CP1, not replayed')
GATING = ('L <= 0.93',
          'paired bootstrap 95 % upper bound of L < 1.00 (10,000 resamples, random.Random(176), ratio of sums)',
          'D >= 0 genuine one-credit clears (MIX = 48 of 48)',
          'every clear genuine',
          'no lineage loses more than 1 clear',
          'the lowest-seed WGDB clear replays digest-equal and passes --verify-replay',
          'handover_gate in every counted game: deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every bomb_fragments fall is '
          'exactly -400 fragments with the Bomb count +1; M161 balance reports no failure at the stage change',
          'guard_gate in every counted stage: check_hold2 passes, threshold None, every alive request cancelled, none cancelled while not alive, the pinned '
          'hold record REF with nothing cancelled')
REPORTING = ('L <= 0.88 (the mechanism prediction if Stage 6 alone improves by 25 %)',
             'per-lineage L and clears; without 48700',
             'the strict hand-over rule and stored_power / score-like falls at the stage change (the engine own stage-change accounting; defective check, '
             'Cycle 163)',
             'the mechanism table: hits and lives per 1,000 alive by stage, Bombs by source, death-bombs per hit, the guard cancellations by stock and stage, '
             'Bombs held at each stage change and at the end',
             "M192's lives-by-stage row beside this arm's")
lineage_of = m192.lineage_of


# ------------------------------------------------------------------ this file's four names over M192's (M192's own rebind pushes them down)
def child_of(who, stage):
    """M192's switch, with the identity arm added: both arms play MOVE's child on Stages 1-5 and SAFE-215's on Stage 6."""
    if who in (MIX, IDWG):
        return MOVE if int(stage) in MOVE_STAGES else SAFE
    return who


def committed_model_sha(c):
    """M192's per-stage answer, with the identity arm added. M192's own version returns `committed_sha_of(p, who)` for any arm that is not MIX, and
    `committed_sha_of(p, 'idwg')` is MOVE's sha for every stage, so the pinned episode gate (which compares the model's PATH and its committed sha, both for the
    stage being played -- M192's own step-0 lesson, T-20261128-645) refused the identity game at the Stage 6 switch. The identity arm plays the same two
    children as the counted arm, so it answers the same way: the stage's child inside a stage child (`_STAGE` set by M192's play_stage), either committed sha in
    the parent's loaders (m144._tag compares one sha per lineage; check_mix_stages is the strict per-stage gate)."""
    p, w = lineage_of(c), who_of(c)
    if w not in (MIX, IDWG):
        return committed_sha_of(p, w)
    k = m192._STAGE['k']
    if k is not None:
        return committed_sha_of(p, child_of(w, k))
    return m192.AnySha([committed_sha_of(p, MOVE), committed_sha_of(p, SAFE)])


def switches(stage=None):
    """M192's stack with the pinned hold layer installed as M152's REF (hold1=False: it logs, it cancels nothing); the threshold guard does the cancelling."""
    return dict(m176.STACK, hold1=False)


def play_stage(argv, row, sw):
    """M192's stage, with M194's guard installed on the ONE pinned call both children reach (m152.install_hold, called by full_stack.install after
    install_learned and install_db). Per stage: M161's whole game restores every repo module between stages (wg.RepoState), so this is one guard per stage."""
    a = m112._ns(argv[1:])
    if sw.get('hold1'):
        sys.exit('M195: the pinned hold layer must be installed as REF (hold1=False)')
    who = m192.who_of(a.cand)
    if who not in ARM_OF:
        sys.exit(f'M195: {who} is not an arm of this task')
    m194.install_hold_wrapper(ARM_OF[who])                                    # fails closed unless the pinned layer is installed as REF
    return _M192_PLAY(argv, row, sw)


def seed_allowed(a, events=None):
    """(a) the identity arm with --identity: the stages of M192's committed MIX game ID_GAME only; (b) the counted arm with --check: the pipeline game
    48600 / 187762 only; (c) after the preregistration: a stage of a counted game of the panel. Lunatic only; never a sealed or dev seed."""
    if a.arm != BOMB or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    try:
        w = m192.who_of(a.cand)
    except ValueError:
        return False
    p, k, d, x = lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if k not in CAPS or d != DIFFS[DIFF]:
        return False
    first = x - k + 1
    if a.identity:
        return not a.check and w == IDWG and (DIFF, p, first) == ID_GAME
    if w != MIX:
        return False
    if a.check:
        return p == P0 and first == PIPE_FIRST[DIFF]
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and first in FIRST[DIFF]


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'counted_seeds_are_the_shared_panel': [FIRST[DIFF][0], FIRST[DIFF][-1] + 5],
            'shared_evaluation_panel': 'M178 / M190 / M192 played 173192-173287; lane A plays 173096-173191 this cycle (supervisor Cycle 164 item 5)',
            'reused_for_identity_only': {'m192_game': list(ID_GAME)}}


_M192_PLAY, _M192_REBIND = m192.play_stage, m192.rebind
_M192_OWN = {k: vars(m192)[k] for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'PREFIX', 'DIFF', 'DIFFS', 'FIRST', 'P0', 'PIPE_FIRST', 'ID_GAME', 'PROBE',
                                        'PROBE_REF', 'SCAN_BLOCKS', 'USED', 'BUDGET', 'TOTAL_HARD_STOP', 'CHECKS_LIMIT', 'JOBS', 'CP', 'EV', 'ME', 'N_MAIN',
                                        'N_GAMES', 'child_of', 'play_stage', 'rebind', 'seed_allowed', 'seed_scan', 'committed_model_sha', 'NAMES')}


def rebind(who=MIX):
    """M192's rebind (its names over M176's, then M176's own over M167's / M161's), then THIS task's switch dict: M176's rebind builds `switches` inline, so the
    hold1-off dict is put on M161's module after it, at every rebind. M192's own functions call this one (m192.rebind is replaced below)."""
    r = _M192_REBIND(who)
    vars(g61).update(switches=switches)
    return r


OVER = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, PREFIX=PREFIX, DIFF=DIFF, DIFFS=DIFFS, FIRST=FIRST, P0=P0, PIPE_FIRST=PIPE_FIRST,
            ID_GAME=ID_GAME, PROBE=PROBE, PROBE_REF=PROBE_REF, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
            CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, CP=CP, EV=EV, ME=ME, N_MAIN=N_CP0, N_GAMES=N_GAMES, child_of=child_of, play_stage=play_stage,
            rebind=rebind, seed_allowed=seed_allowed, seed_scan=seed_scan, committed_model_sha=committed_model_sha)
vars(m192).update(OVER)
m192.NAMES = dict(m192.NAMES, TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST,
                  SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX,
                  ME=ME, seed_allowed=seed_allowed, seed_scan=seed_scan, play_stage=play_stage, committed_model_sha=committed_model_sha)
rebind(MIX)

cand, who_of = m192.cand, m192.who_of
model_path_of, committed_sha_of = m192.model_path_of, m192.committed_sha_of
load_mix_game, stage_argv = m192.load_mix_game, m192.stage_argv
ALL_CANDS = [cand(p, w) for w in (MIX, IDWG) for p in PARENTS]


@contextlib.contextmanager
def as_m192():
    """M192's own names over its module (its committed MIX games are loaded with them: its candidate prefix, its task id), then this file's again."""
    vars(m192).update(_M192_OWN)
    _M192_REBIND(MIX)
    try:
        yield
    finally:
        vars(m192).update(OVER)
        m192.NAMES = _M195_NAMES
        rebind(MIX)


_M195_NAMES = dict(m192.NAMES)


# ------------------------------------------------------------------ the guard's records on a counted game (pure given the files)
def check_hold_stages(g, who=MIX):
    """M194's own record check per stage, plus THIS task's gate: threshold None, every alive request cancelled, none cancelled while not alive, the pinned
    record REF with nothing cancelled. Returns (failures, per-stage table). The table carries the reachability facts (stage, child, cancellations by stock)."""
    th, arm, bad, per = threshold_of(who), ARM_OF[who], [], []
    for x in g['eps']:
        k = int(x['stage_record']['stage'])
        c = child_of(who, k)
        f = pathlib.Path(f"{x['prefix']}.hold2.json")
        if not f.exists():
            bad.append(f'stage {k}: no threshold-guard record')
            continue
        r = json.loads(f.read_text())
        pin = x.get('hold')
        if pin is None:
            pf = pathlib.Path(f"{x['prefix']}.hold.json")
            pin = json.loads(pf.read_text()) if pf.exists() else None
        bad += [f'stage {k}: {s}' for s in m194.check_hold2(r, arm, x['ep']['decisions'],
                                                            {int(q[0]) for q in x['bomb']['requests']},
                                                            {int(i) for i in x['learned']['learned_bomb_decisions']}, x['bomb']['bombs'], pin)]
        if r.get('threshold') != th:
            bad.append(f"stage {k}: the record's threshold is {r.get('threshold')}, not {th}")
        alive, can = [int(q[0]) for q in r['alive_requests']], {int(i) for i in r['cancelled']}
        if th is None and set(alive) != can:
            bad.append(f'stage {k}: not every alive request was cancelled ({len(alive)} requests, {len(can)} cancelled)')
        if any(int(q[0]) in can for q in r['not_alive_requests']):
            bad.append(f'stage {k}: a request while not alive was cancelled')
        by_stock = {}
        for q in r['alive_requests']:
            if int(q[0]) in can:
                by_stock[str(int(q[2]))] = by_stock.get(str(int(q[2])), 0) + 1
        per.append({'stage': k, 'child': c, 'threshold': r.get('threshold'), 'decisions': int(r['decisions']), 'alive_requests': len(alive),
                    'cancelled': len(can), 'cancelled_by_stock': by_stock, 'not_alive_requests': len(r['not_alive_requests']),
                    'bombs_executed_while_alive': sum(1 for b in x['bomb']['bombs'] if b['alive'][0]),
                    'pinned_arm': (pin or {}).get('arm'), 'pinned_cancelled': len((pin or {}).get('cancelled') or [])})
        x['hold2'] = r
    if [r['stage'] for r in per] != list(range(1, len(g['eps']) + 1)):
        bad.append('the stages are not 1..n in order')
    if not bad and {r['child'] for r in per} != {MOVE, SAFE}:
        bad.append('the guard did not reach both children in this game')
    return bad, per


def load_wg_game(out_dir, cp, p, first, who=MIX):
    """M192's loader (every pinned integrity check, both committed shas, the per-stage switch and side records), then the guard's records."""
    g = load_mix_game(out_dir, cp, p, first, who)
    bad, per = check_hold_stages(g, who)
    if bad:
        raise RuntimeError(f'threshold-guard record failure in {p}_{first}: {bad}')
    g['per_stage_hold'] = per
    return g


# ------------------------------------------------------------------ the hand-over gate (M192b's integrity version; pure over M192's record)
def handover(g, at=5):
    h = m192.handover(g, at)
    if not h.get('reached'):
        return h
    h['game'] = f"{g['lineage']}_{g['first_seed']}"
    fell, v = h['fell'], []
    if h['not_exact']:
        v.append(f"deaths or Bombs used not carried exactly: {h['not_exact']}")
    if h['balance_failures']:
        v.append(f"M161 balance failure at the stage change: {h['balance_failures']}")
    for k in GATE_FALLS:
        if k in fell:
            v.append(f'{k} fell {fell[k]}')
    if 'bomb_fragments' in fell:
        a, b = fell['bomb_fragments']
        bombs = (h[f'left_by_stage_{at}']['bombs'], h[f'carried_into_stage_{at + 1}']['bombs'])
        if not (int(b) - int(a) == -FRAGMENTS_PER_BOMB and bombs[1] == bombs[0] + 1):
            v.append(f'bomb_fragments fell {fell["bomb_fragments"]} without exactly one Bomb gained (bombs {bombs[0]} -> {bombs[1]})')
    h['gate'] = {'pass': not v, 'violations': v}
    h['reported_falls'] = {k: x for k, x in fell.items() if k not in GATED_FALLS}
    return h


# ------------------------------------------------------------------ the comparator: M192's own committed MIX games
def m192_reference(games=None):
    """M192's committed MIX games through M192's own loader (every pinned check), with the files it reads sha-checked against M192's manifest and its result
    reproduced (lives lost 339, clears 48 over all 48 games). Never replayed."""
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M192_OUT / 'SHA256SUMS').read_text().splitlines())}
    res = json.loads((M192_OUT / 'result.json').read_text())
    if man.get('result.json') != fec.sha256(M192_OUT / 'result.json'):
        raise RuntimeError('M192 manifest mismatch result.json')
    loc = {f'{p}_{x}': res['where'][f'{p}_{x}'] for x in FIRST[DIFF] for p in PARENTS}
    want = list(reference_order()) if games is None else list(games)
    out = []
    with as_m192():
        for p, x in want:
            sub = m192.EV[loc[f'{p}_{x}']]
            rel = f'{sub}/games/{p}_{x}.json'
            if man.get(rel) != fec.sha256(M192_OUT / rel):
                raise RuntimeError(f'M192 manifest mismatch {rel}')
            out.append(m192.load_mix_game(M192_OUT, sub, p, x))
    if games is None:
        if (sum(m176.deaths(g) for g in out), sum(g['one_credit_clear'] for g in out)) != (res['rule']['lives_lost'][MIX], res['rule']['clears'][MIX]):
            raise RuntimeError('M192 reference does not reproduce its result.json')
    return out


def m192_result():
    """M192's committed result, manifest-checked (report only: its lives by stage, Bombs by source and clears)."""
    res = json.loads((M192_OUT / 'result.json').read_text())
    return {'verdict': res['verdict'], 'lives_lost': res['rule']['lives_lost'], 'clears': res['rule']['clears'], 'ratio_v_safe': res['rule']['ratio_float'],
            'by_stage': res['by_stage'][MIX], 'bombs_by_source': res['bombs_by_source'][MIX], 'per_lineage_clears': {p: v[MIX] for p, v in
                                                                                                                     res['per_lineage_clears'].items()}}


# ------------------------------------------------------------------ queue, phases, shards, stops (pure)
def queue():
    return m192.queue()


def reference_order():
    """The order m192_reference() uses when no subset is named: exactly queue().

    M192's own queue is seed-group-major with the lineage order rotating every four groups, so the plain
    [(p, x) for x in FIRST[DIFF] for p in PARENTS] list holds the same 48 starts in a DIFFERENT order from
    index 12 on. compute() pairs `mine` against the comparator with zip() and raises 'unpaired games' on the
    first mismatch, which is exactly what the final phase hit on 2026-12-25 (CP0 passed only because it names
    its own subset). Pairing is by (lineage, first seed) identity either way: no bar, panel or arm changes."""
    return queue()


def phase_games(phase):
    """CP0 = the first 8 starts of each lineage = the first 24 of M192's own queue; CP1 = the other 24. The verdict is over all 48."""
    q = queue()
    return q[:N_CP0] if phase == 'cp0' else q[N_CP0:]


def shard_games(phase, i, delivered_games=None):
    base = REST_OF.get(phase, phase)
    if phase in REST_OF:
        have = set(delivered_games or ())
        miss = [g for g in phase_games(base) if g not in have]
        if not 0 <= int(i) < len(miss):
            raise ValueError(f'rest shard {i} of {len(miss)} missing games')
        return [miss[int(i)]]
    g = phase_games(base)
    if not 0 <= int(i) < len(g):
        raise ValueError('shard out of range')
    return [g[int(i)]]


def fits(used):
    """Pure. step 0 + 48 own-worst stops + the replay reserve inside the hard stop."""
    total = int(used) + N_GAMES * GAME_WORST + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'stop_each': GAME_WORST, 'hard_stop': TOTAL_HARD_STOP}


def phase_fits(phase, charged_now):
    """Pure. A phase is INCOMPLETE rather than cut: its charged total must stay inside its cap."""
    return {'ok': int(charged_now) <= PHASE_CAP[phase], 'charged': int(charged_now), 'cap': PHASE_CAP[phase]}


def delivered(phase, results=None):
    root, out = pathlib.Path(results or m192.RESULTS) / JOBS[phase], set()
    if root.exists():
        for d in sorted(x for x in root.iterdir() if x.is_dir() and (x / 'SHA256SUMS').exists()):
            for f in d.glob(f"{CP[phase]}/games/*_*.json"):
                p, x = f.stem.split('_')
                out.add((int(p), int(x)))
    return out


def charged(phase, results=None):
    root, n = pathlib.Path(results or m192.RESULTS) / JOBS[phase], 0
    if root.exists():
        for f in root.glob(f'*/{phase}/budget_*.json'):
            n += sum(json.loads(f.read_text())['charged'].values())
    return n


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


def cp0_event(events):
    """Pure. The FIRST 'M195 CP0' measurement event (only the first counts)."""
    return next((e for e in events if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP0_MARK)), None)


def cp0_passed(events):
    """Pure. True iff the first CP0 event is an unambiguous PASS -- the gate CP1's shards read."""
    e = cp0_event(events)
    return bool(e is not None and e.get('status') == 'succeeded' and (e.get('metrics') or {}).get('verdict') == 'PASS')


# ------------------------------------------------------------------ the rules (pure)
def cp0_rule(pairs, clears, integrity_ok):
    """pairs = [(WGDB lives lost, MIX lives lost)] of the 24 CP0 pairs; clears = {MIX: n, 'comparator': n}."""
    ls, lr = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
    ratio = Fraction(ls, lr) if lr else Fraction(10 ** 9)
    cond = {'pairs': len(pairs) == N_CP0, 'ratio': ratio <= CP0_RATIO, 'clears': int(clears[MIX]) == N_CP0, 'integrity': bool(integrity_ok)}
    return {'lives_lost': {MIX: ls, 'comparator': lr}, 'ratio': ratio, 'ratio_float': float(ratio), 'clears': dict(clears), 'conditions': cond,
            'verdict': 'PASS' if all(cond.values()) else 'MISS', 'thresholds': {'ratio': str(CP0_RATIO), 'clears': N_CP0, 'pairs': N_CP0},
            'gating_checks': list(CP0_GATING), 'chooses_nothing': 'one arm; these 24 games are re-used in CP1, not replayed'}


def final_rule(pairs, clears, all_genuine, replays_ok, per_lineage, handover_ok, guard_ok):
    """pairs = [(WGDB lives lost, MIX lives lost)] over all 48; clears = {MIX: n, 'comparator': n}; per_lineage = {lineage: {MIX: n, 'comparator': n}}.
    M176's pinned bootstrap (10,000 resamples, random.Random(176), ratio of sums); the brief's bars."""
    ls, lr = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
    ratio = Fraction(ls, lr) if lr else Fraction(10 ** 9)
    up, lo = m176.bootstrap_upper(pairs)
    d = int(clears[MIX]) - int(clears['comparator'])
    guard = {str(p): int(v[MIX]) - int(v['comparator']) for p, v in per_lineage.items()}
    cond = {'pairs': len(pairs) == N_GAMES, 'ratio': ratio <= MAX_RATIO, 'bootstrap_upper': up < MAX_UPPER, 'D': d >= MIN_D,
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok), 'lineage_guard': all(v >= -GUARD_LOSS for v in guard.values()),
            'handover_gate': bool(handover_ok), 'guard_gate': bool(guard_ok)}
    v = ('FALSIFIED' if ratio >= FALS_RATIO or d <= FALS_D else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE')
    return {'lives_lost': {MIX: ls, 'comparator': lr}, 'ratio': ratio, 'ratio_float': float(ratio), 'bootstrap95': [float(lo), float(up)], 'D': d,
            'clears': dict(clears), 'guard_lineage_D': guard, 'conditions': cond, 'verdict': v, 'also_meets_the_report_bar_0.88': ratio <= REPORT_RATIO,
            'thresholds': {'ratio': str(MAX_RATIO), 'bootstrap_upper': '< 1', 'D': MIN_D, 'lineage_guard': 'no lineage loses > 1 clear',
                           'falsified': 'ratio >= 1 or D <= -2',
                           'indeterminate_note': 'D = -1 with a large lives gain is INDETERMINATE and goes to the supervisor'},
            'gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}


# ------------------------------------------------------------------ the mechanism (report only)
def hold_report(games):
    """The guard's own records over a set of games: cancellations by stock and by stage, Bombs held at each stage change and at the end."""
    by_stage, by_stock, held = {}, {}, {'at_stage_change': {}, 'at_the_end': []}
    for g in games:
        for r in g.get('per_stage_hold', []):
            k = str(r['stage'])
            t = by_stage.setdefault(k, {'child': r['child'], 'alive_requests': 0, 'cancelled': 0, 'not_alive_requests': 0, 'bombs_while_alive': 0})
            t['alive_requests'] += r['alive_requests']
            t['cancelled'] += r['cancelled']
            t['not_alive_requests'] += r['not_alive_requests']
            t['bombs_while_alive'] += r['bombs_executed_while_alive']
            for s, n in r['cancelled_by_stock'].items():
                by_stock[s] = by_stock.get(s, 0) + n
        for i, row in enumerate(g['stages'][:-1]):
            by = held['at_stage_change'].setdefault(f"{row['stage']}->{row['stage'] + 1}", {'games': 0, 'bombs': 0})
            by['games'] += 1
            by['bombs'] += int(row['end']['bombs'])
        held['at_the_end'].append(int(g['stages'][-1]['end']['bombs']))
    return {'by_stage': by_stage, 'cancelled_by_stock': dict(sorted(by_stock.items(), key=lambda kv: int(kv[0]))), 'bombs_held': held,
            'total_cancelled': sum(t['cancelled'] for t in by_stage.values()),
            'total_bombs_cast_while_alive': sum(t['bombs_while_alive'] for t in by_stage.values())}


def per_1000_alive(games, rep):
    """Report only: per stage and over the whole panel, hits (lasers separately), lives lost, death-bombs and proactive Bombs per 1,000 alive frames.
    `rep` = m176.game_report(games) for the same games -- M161's own game_map holds the hits, their killers and the death-bomb anatomy."""
    alive, out = {}, {}
    for g in games:
        for x in g['eps']:
            k = str(x['stage_record']['stage'])
            alive[k] = alive.get(k, 0) + int(x['ep']['report']['alive_frames'])
    tot = {'alive_frames': sum(alive.values()), 'hits': 0, 'laser_hits': 0, 'real_losses': 0, 'saved_by_death_bomb': 0, 'proactive_bombs': 0}
    for k, m in (rep.get('map') or {}).get('stages', {}).items():
        kil = m.get('hits_by_killer') or {}
        laser = sum(v for q, v in kil.items() if 'laser' in str(q).lower())
        al = alive.get(k, 0)
        f = (lambda n: round(1000 * n / al, 4) if al else None)
        out[k] = {'alive_frames': al, 'hits': m['hits'], 'laser_hits': laser, 'real_losses': m['real_losses'],
                  'saved_by_death_bomb': m['saved_by_death_bomb'], 'proactive_bombs': m['proactive_bombs'], 'mean_start_bombs': m.get('mean_start_bombs'),
                  'hits_per_1000_alive': f(m['hits']), 'laser_hits_per_1000_alive': f(laser), 'lives_lost_per_1000_alive': f(m['real_losses']),
                  'death_bombs_per_hit': round(m['saved_by_death_bomb'] / m['hits'], 4) if m['hits'] else None, 'hits_by_killer': kil}
        for q, v in (('hits', m['hits']), ('laser_hits', laser), ('real_losses', m['real_losses']), ('saved_by_death_bomb', m['saved_by_death_bomb']),
                     ('proactive_bombs', m['proactive_bombs'])):
            tot[q] += int(v)
    al = tot['alive_frames']
    tot.update({'hits_per_1000_alive': round(1000 * tot['hits'] / al, 4) if al else None,
                'laser_hits_per_1000_alive': round(1000 * tot['laser_hits'] / al, 4) if al else None,
                'lives_lost_per_1000_alive': round(1000 * tot['real_losses'] / al, 4) if al else None,
                'death_bombs_per_hit': round(tot['saved_by_death_bomb'] / tot['hits'], 4) if tot['hits'] else None})
    return {'per_stage': out, 'total': tot}


# ------------------------------------------------------------------ compute
def where(out_dir, p, first):
    f = [ph for ph in ('cp0', 'cp1', 'rest0', 'rest1') if (pathlib.Path(out_dir) / EV[ph] / 'games' / f'{p}_{first}.json').exists()]
    return f[0] if len(f) == 1 else None if not f else 'twice'


def _integrity(games, comparator):
    bad, gen, clears, per = {}, {}, {MIX: 0, 'comparator': 0}, {str(p): {MIX: 0, 'comparator': 0} for p in PARENTS}
    for w, gs in ((MIX, games), ('comparator', comparator)):
        for g in gs:
            key = f"{w}/{g['lineage']}/{g['first_seed']}"
            if x := g61.chain_ok(g) + g61.balance(g['stages'])['failures']:
                bad[key] = x
            if g['one_credit_clear']:
                ok = g61.genuine_game(g)
                gen[key] = ok
                if ok[0]:
                    clears[w] += 1
                    per[str(g['lineage'])][w] += 1
    stages_ok = all(x['genuine'][0] for gs in (games, comparator) for g in gs for x in g['eps'] if x['stage_record']['cleared'])
    return bad, gen, clears, per, (not bad and stages_ok and all(v[0] for v in gen.values()))


def compute(out_dir, phase='final'):
    """phase 'cp0' -> the CP0 gate over the first 24 pairs; 'final' -> the verdict over all 48."""
    od = pathlib.Path(out_dir)
    want = phase_games('cp0') if phase == 'cp0' else queue()
    loc = {(p, x): where(od, p, x) for p, x in want}
    if any(v in (None, 'twice') for v in loc.values()):
        return {'task': TASK_ID, 'phase': phase, 'verdict': 'INCOMPLETE', 'missing': [f'{p}_{x}' for (p, x), v in loc.items() if v is None],
                'twice': [f'{p}_{x}' for (p, x), v in loc.items() if v == 'twice']}
    mine = [load_wg_game(od, EV[loc[(p, x)]], p, x) for p, x in want]
    comparator = m192_reference(want if phase == 'cp0' else None)
    pairs = []
    for a, b in zip(mine, comparator):
        if (a['lineage'], a['first_seed']) != (b['lineage'], b['first_seed']):
            raise RuntimeError('unpaired games')
        pairs.append((m176.deaths(a), m176.deaths(b)))
    bad, gen, clears, per, all_gen = _integrity(mine, comparator)
    hand = [handover(g) for g in mine]
    hand_bad = [{'game': h.get('game'), 'violations': h['gate']['violations']} for h in hand if h.get('reached') and not h['gate']['pass']]
    guard_tab = {f"{g['lineage']}_{g['first_seed']}": g['per_stage_hold'] for g in mine}
    guard_ok = all(all(r['threshold'] is None and (r['alive_requests'] == r['cancelled']) and r['not_alive_requests'] >= 0 and r['pinned_arm'] == m152.REF
                       and r['pinned_cancelled'] == 0 for r in t) for t in guard_tab.values())
    won = [g for g in mine if g['one_credit_clear']]
    low = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    f = od / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    v = j.get('verify_replay_by_the_game') if j else None
    rp = {'lowest_cleared_game': low, 'replay': j,
          'ok': low is None or bool(j and j['pass'] and j['game'] == f'{low[1]}_{low[0]}' and j['stages'] == len(CAPS) and v and v.get('pass'))}
    integrity_ok = all_gen and not hand_bad and guard_ok
    rule = (cp0_rule(pairs, clears, integrity_ok) if phase == 'cp0'
            else final_rule(pairs, clears, all_gen, rp['ok'], per, not hand_bad, guard_ok))
    by_lin = {str(p): [pr for pr, g in zip(pairs, mine) if g['lineage'] == p] for p in PARENTS}
    no87 = [pr for pr, g in zip(pairs, mine) if g['lineage'] != 48700]
    out = {'task': TASK_ID, 'phase': phase, 'verdict': rule['verdict'], 'rule': rule, 'pairs': pairs, 'chain_or_account_failures': bad, 'genuine': gen,
           'replay': rp, 'per_lineage_clears': per, 'where': {f'{p}_{x}': v for (p, x), v in loc.items()},
           'per_stage_child': {f"{g['lineage']}_{g['first_seed']}": [r['child'] for r in g['per_stage_child']] for g in mine},
           'gating_checks': list(CP0_GATING if phase == 'cp0' else GATING), 'reporting_checks': list(REPORTING),
           'handover_gate': {'pass': not hand_bad, 'violations': hand_bad, 'games_reaching_stage_6': sum(h['reached'] for h in hand),
                             'flagged_by_the_strict_rule_report_only': sum(1 for h in hand if h.get('reached') and not h['pass']),
                             'reported_falls_by_quantity': {k: sum(1 for h in hand if h.get('reached') and k in (h.get('reported_falls') or {}))
                                                            for k in ('stored_power', 'point_item_value', 'score', 'graze')}},
           'guard_gate': {'pass': guard_ok, 'per_game': guard_tab},
           'report': {MIX: m176.game_report(mine), 'comparator': m176.game_report(comparator)},
           'by_stage': {MIX: m190.stage_report(mine), 'comparator': m190.stage_report(comparator)},
           'bombs_by_source': {MIX: m190.bombs_by_source(mine), 'comparator': m190.bombs_by_source(comparator)},
           'decisions': {MIX: sum(g['decisions'] for g in mine), 'comparator_m192': sum(g['decisions'] for g in comparator)}}
    out['report_only'] = {'per_lineage_ratio': m178.per_lineage_ratios(by_lin),
                          'without_48700': {'pairs': len(no87), 'ratio': float(Fraction(sum(x[0] for x in no87), sum(x[1] for x in no87))) if no87 else None,
                                            'clears': {w: sum(per[str(p)][w] for p in PARENTS if p != 48700) for w in (MIX, 'comparator')}},
                          'mechanism': {'hold': hold_report(mine), 'guard_cancellations': m194.hold_mechanism([x for g in mine for x in g['eps']]),
                                        MIX: per_1000_alive(mine, out['report'][MIX]), 'comparator': per_1000_alive(comparator, out['report']['comparator'])},
                          'm192_committed_result': m192_result()}
    return out


SHOW = ('verdict', 'rule', 'per_lineage_clears', 'chain_or_account_failures', 'decisions', 'handover_gate', 'by_stage')


# ------------------------------------------------------------------ children and step 0
def cmd_game(a):
    """Child: one whole game of this task's composition, with the guard at this arm's threshold."""
    if a.who not in ARM_OF:
        sys.exit('M195: only the counted arm and the identity arm play')
    if a.identity and a.who != IDWG:
        sys.exit('M195: --identity is the identity arm only')
    rebind(a.who)
    if a.identity:
        argv = g61.stage_argv
        g61.stage_argv = lambda *x: argv(*x[:-1], '--identity')
    return g61.cmd_game(a)


def cmd_local(a):
    """(a) the identity game (threshold 1) and (b) the WGDB pipeline game + its open-loop replay, in parallel. `--only` and `--budget-tag` let one of the two be
    re-played in its own budget file while the other is still playing in another process (step0 sums every checks/budget_local*.json)."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_local{a.budget_tag}.json', CHECKS_LIMIT)
    d, p, first = ID_GAME
    gid = out / 'identity' / 'games' / f'{p}_{first}'
    gpi = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    lib = ['--library', a.game_library, '--resource-path', a.game_resource_path]
    T = g61.GAME_TIMEOUT_S

    def pipeline():
        if not pathlib.Path(f'{gpi}.json').exists():
            m190.run_checked(bud, m93, 'pipeline_wgdb', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0), '--diff', DIFF,
                                                              '--first', str(PIPE_FIRST[DIFF]), '--who', MIX, '--check'], gpi, GAME_WORST, T)
        if not (out / 'replay.json').exists():
            n = json.loads(pathlib.Path(f'{gpi}.json').read_text())['decisions']
            m190.run_checked(bud, m93, 'replay_wgdb', ME + ['replay', *lib, '--game', str(gpi), '--out-prefix', str(out / 'replay')], out / 'replay', n, T)

    def identity():
        if not pathlib.Path(f'{gid}.json').exists():
            m190.run_checked(bud, m93, 'identity_game', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d,
                                                              '--first', str(first), '--who', IDWG, '--identity'], gid, GAME_WORST, T)
    jobs = {'identity': identity, 'pipeline': pipeline}
    errs = m93.pool_run([jobs[k] for k in (('identity', 'pipeline') if a.only == 'both' else (a.only,))], a.nproc)
    if errs:
        sys.exit(f'M195 local checks failed: {errs}')
    return 0


def identity_check(out):
    """(a) the identity game against M192's committed MIX game: every field, stage record, side record and replay-file event, its decision count, and the hold
    layer by M194's derived equivalence (byte equality of that one record is expected false and reported as such)."""
    d, p, first = ID_GAME
    res = json.loads((M192_OUT / 'result.json').read_text())
    with as_m192():
        ref_dir = M192_OUT / m192.EV[res['where'][f'{p}_{first}']]
    r0 = json.loads((ref_dir / 'games' / f'{p}_{first}.json').read_text())
    g = load_wg_game(out, 'identity', p, first, IDWG)
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, r0),
                   'replay_file': m167.same_tsr(out / 'identity' / 'games' / f'{p}_{first}.tsr', ref_dir / 'games' / f'{p}_{first}.tsr')}}
    raw = {}
    for r in g['stages']:
        pre = g61.stage_prefix(out, 'identity', r['row'], p, r['seed'])
        rp = ref_dir / r['row'] / f'm192_mix6_of_{p}' / BOMB / str(r['seed'])
        q = {**m167.same_records(pre, rp),
             **{f'{s}_side_record': json.loads(pathlib.Path(f'{pre}.{s}.json').read_text()) == json.loads(pathlib.Path(f'{rp}.{s}.json').read_text())
                for s in ('skip', 'swept', 'm186') if pathlib.Path(f'{rp}.{s}.json').exists()}}
        byte = q.pop('hold_record', None)
        he = m194.identity_hold_equal(pre, rp)
        q.update({f'hold_{k}': v for k, v in he.items() if k != 'cancelled_count'})
        raw[r['row']] = {'hold_record_byte_equal_expected_false': byte, **he}
        eq[r['row']] = q
    children_ok = [r['child'] for r in g['per_stage_child']] == [child_of(IDWG, k) for k in sorted(CAPS)]
    holds_ok = all(r['threshold'] == threshold_of(IDWG) and r['pinned_arm'] == m152.REF and r['pinned_cancelled'] == 0 for r in g['per_stage_hold'])
    return {'ref': str(ref_dir.relative_to(HERE)), 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'stages': len(g['stages']),
            'decisions': g['decisions'], 'committed_decisions': r0['decisions'], 'hold_records': raw, 'per_stage_hold': g['per_stage_hold'],
            'per_stage_child': g['per_stage_child'], 'children_are_the_switch': children_ok, 'guard_records_ok': holds_ok,
            'cancellations': sum(r['cancelled'] for r in g['per_stage_hold']),
            'pass': (len(g['stages']) == len(r0['stages']) and g['decisions'] == r0['decisions'] and all(all(v.values()) for v in eq.values())
                     and children_ok and holds_ok)}


def cmd_step0(a):
    od, res = pathlib.Path(a.out_dir), {'task': TASK_ID}
    out = od / 'checks'
    res['pins'] = {**PIN, **m192.PIN, **m194.PIN, **m190.PIN, **m178.PIN, **m176.PIN, **m167.PIN, **m173.PIN}
    res['driver'] = {'m195_wg_dbonly.py': fec.sha256(__file__), 'm192_mix_stage_policy.py': fec.sha256(HERE / 'm192_mix_stage_policy.py'),
                     'm194_hold_threshold.py': fec.sha256(HERE / 'm194_hold_threshold.py')}
    res['library_sha256'], res['game_library_sha256'], res['seed_scan'] = fec.sha256(a.library), fec.sha256(a.game_library), seed_scan()
    res['models'] = {cand(p, w): {'sha256': fec.sha256(model_path_of(p, w)), 'committed': committed_sha_of(p, w)} for w in (SAFE, MOVE) for p in PARENTS}
    res['switch'] = {'move_stages': list(MOVE_STAGES), 'safe_stages': list(SAFE_STAGES), 'switches': switches(),
                     'argv_models': {str(k): str(pathlib.Path(stage_argv(a, P0, k, DIFFS[DIFF], 0, 'x', None)[8]).relative_to(HERE)) for k in sorted(CAPS)}}
    res['gating_checks'], res['cp0_gating_checks'], res['reporting_checks'] = list(GATING), list(CP0_GATING), list(REPORTING)
    res['reachability'] = {'one_pinned_call': 'full_stack.install -> m152.install_hold, reached by both children on every stage '
                                              '(MOVE: m190.play_stage -> g61.full.install; SAFE: M176 play_stage -> g61.full.install)',
                           'installed_in': 'm195_wg_dbonly.play_stage, per stage, through the pinned m194.install_hold_wrapper',
                           'pinned_files_edited': []}
    # (a) identity + reachability on a committed game
    res['identity_game'] = identity_check(out)
    # (b) + (c) the pipeline game, the hand-over gate and the guard's record per stage and per child
    rebind(MIX)
    g = load_wg_game(out, 'pipeline', P0, PIPE_FIRST[DIFF], MIX)
    rp = json.loads((out / 'replay.json').read_text())
    f = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok(g),
                       'balance': g61.balance(g['stages']), 'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                       'genuine_game': g61.genuine_game(g) if g['one_credit_clear'] else None, 'switches': [r['switches'] for r in g['stages']],
                       'per_stage_child': g['per_stage_child'], 'per_stage_hold': g['per_stage_hold'], 'handover': handover(g),
                       'layers': m167.layer_restarts(g, lambda r: g61.stage_prefix(out, 'pipeline', r['row'], P0, r['seed'])),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    res['comparator'] = {'games': len(m192_reference()), 'result': m192_result(), 'replayed': False}
    res['decisions'] = {}
    for f in sorted(out.glob('budget_local*.json')):                          # one file per `local` process (an attempt replayed beside a running game)
        for k, v in json.loads(f.read_text())['charged'].items():
            if k in res['decisions']:
                sys.exit(f'M195: the budget key {k} is charged twice')
            res['decisions'][f'{k}@{f.stem}'] = v
    res['total_decisions'] = sum(res['decisions'].values())
    stack = switches()
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q[0] for q in pl['genuine_clears']) and pl['replay']['pass']
               and pl['verify_replay_by_the_game']['pass'] and not any(pl['unexplained_invulnerability']) and len(pl['stages']) == len(CAPS)
               and all(s == stack for s in pl['switches']) and all(r['model_is_committed'] for r in pl['per_stage_child'])
               and [r['child'] for r in pl['per_stage_child']] == [child_of(MIX, k) for k in sorted(CAPS)]
               and all(q['aim_observations'] == q['decisions'] + 1 for q in pl['layers']))
    guard = all(r['threshold'] is None and r['alive_requests'] == r['cancelled'] and r['pinned_arm'] == m152.REF and r['pinned_cancelled'] == 0
                for r in pl['per_stage_hold'])
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity_game': res['identity_game']['pass'], 'pipeline': bool(ok_pipe), 'handover_gate': pl['handover']['gate']['pass'] is True,
                         'guard_reaches_both_children': bool(guard) and {r['child'] for r in pl['per_stage_hold']} == {MOVE, SAFE},
                         'guard_cancelled_everything_alive': sum(r['cancelled'] for r in pl['per_stage_hold']) > 0,
                         'comparator': res['comparator']['games'] == N_GAMES,
                         'budget': res['total_decisions'] <= CHECKS_LIMIT, 'fits': fits(res['total_decisions'])['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'per_stage_child', 'per_stage_hold', 'handover',
                                         'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the counted games (runner)
def cmd_runner(a, phase):
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    evs = m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M195 needs its preregistration and passing step-0 checks')
    base = REST_OF.get(phase, phase)
    if base == 'cp1' and not cp0_passed(evs):
        sys.exit('M195 CP1 needs an unambiguous M195 CP0 PASS event')
    for p in PARENTS:
        for w in (MOVE, SAFE):
            if committed_sha_of(p, w) != fec.sha256(model_path_of(p, w)):
                sys.exit(f'M195: the {w} model of {p} is not the committed one')
    if int(a.hard_stop) != GAME_WORST:
        sys.exit("M195: every shard plays one game and its stop is that game's own worst case")
    games = shard_games(phase, a.shard, delivered(base) if phase in REST_OF else None)
    rebind(MIX)
    lib, res = g61.game_library(a)
    out, cut = pathlib.Path(a.out_dir) / phase, []
    bud = m93.Budget(out / f'budget_{phase}_{a.shard}.json', int(a.hard_stop))

    def job(p, first):
        key, f = f'{MIX}_{DIFF}_{p}_{first}', pathlib.Path(a.out_dir) / CP[phase] / 'games' / f'{p}_{first}'
        f.parent.mkdir(parents=True, exist_ok=True)
        if pathlib.Path(f'{f}.json').exists():
            return
        if not bud.reserve(key, GAME_WORST):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        rc, wall = m93._run(ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(a.out_dir), '--cp', CP[phase], '--lineage', str(p),
                                  '--diff', DIFF, '--first', str(first), '--who', MIX], f'{f}.log', timeout=g61.GAME_TIMEOUT_S)
        bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'] if rc == 0 else GAME_WORST, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{f}.log').unlink(missing_ok=True)
    t0 = time.time()
    errs = m93.pool_run([lambda s=s: job(*s) for s in games], a.nproc)
    (pathlib.Path(a.out_dir) / f'{phase}_summary.json').write_text(json.dumps(
        {'shard': a.shard, 'games': games, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop), 'library_sha256': fec.sha256(lib),
         'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    return 1 if errs else 0


def cmd_stops(a):
    """The shard -> game map and the stops of a phase (every stop = one game's own worst case)."""
    phase = a.phase
    games = phase_games(phase)
    r = {'phase': phase, 'job_id': JOBS[phase], 'shards': {f'{phase}-s{i}': [list(g), GAME_WORST] for i, g in enumerate(games)},
         'stop_each': GAME_WORST, 'games': len(games), 'fits': fits(used_before(a.out_dir)), 'phase_cap': PHASE_CAP[phase],
         'charged_so_far': charged(phase, a.results_dir)}
    r['ok'] = bool(r['fits']['ok'])
    print(json.dumps(r, indent=1, default=str))
    return 0 if r['ok'] else 1


def cmd_rest_stops(a):
    """A cut or failed game inside a phase (T-20261128-538): the missing games of that phase, one shard each."""
    base = a.phase
    have = delivered(base, a.results_dir)
    miss = [g for g in phase_games(base) if g not in have]
    ph = 'rest0' if base == 'cp0' else 'rest1'
    r = {'phase': base, 'rest_job': JOBS[ph], 'delivered': len(have), 'missing': [list(m) for m in miss],
         'shards': {f'{ph}-s{i}': [list(g), GAME_WORST] for i, g in enumerate(miss)}, 'stop_each': GAME_WORST,
         'charged_so_far': charged(base, a.results_dir) + charged(ph, a.results_dir),
         'cap': PHASE_CAP[base]}
    r['ok'] = bool(miss) and r['charged_so_far'] + len(miss) * GAME_WORST <= TOTAL_HARD_STOP
    print(json.dumps(r, indent=1, default=str))
    return 0 if r['ok'] else 1


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/<phase>; at the final phase, replay the lowest-seed WGDB clear and verify it with the game."""
    m93, od = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    runners = {}
    for ph in ('cp0', 'cp1', 'rest0', 'rest1'):
        root = pathlib.Path(a.results_dir) / JOBS[ph]
        if root.exists():
            _, runners[ph] = fec.collect_outputs(root, ph, od / ph)
            if (od / ph / 'budget.json').exists():
                (od / ph / 'budget.json').replace(od / f'budget_{ph}.json')
    r = compute(od, a.phase)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1, default=str))
        sys.exit(f'M195 {a.phase} games incomplete')
    games_charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_cp*.json') if f.name != 'budget_local.json')
    games_charged += sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_rest*.json'))
    x = r['replay']
    if a.phase != 'cp0' and x['lowest_cleared_game'] is not None and not (od / 'replay.json').exists():
        if used_before(a.out_dir) + games_charged + GAME_WORST > TOTAL_HARD_STOP:
            sys.exit('M195: the replay could pass the hard stop')
        first, p = x['lowest_cleared_game']
        rebind(MIX)
        game = od / EV[r['where'][f'{p}_{first}']] / 'games' / f'{p}_{first}'
        rc, _ = m93._run(ME + ['replay', '--library', a.game_library, '--resource-path', a.game_resource_path, '--game', str(game),
                               '--out-prefix', str(od / 'replay')], str(od / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (od / 'replay.log').unlink(missing_ok=True)
        f = od / 'replay.json'
        j = json.loads(f.read_text())
        j['verify_replay_by_the_game'] = g61.verify_tsr(a.taisei_exe, f'{game}.tsr', a.game_resource_path, od / 'storage.tmp')
        f.write_text(json.dumps(j, sort_keys=True, default=str) + '\n')
        r = compute(od, a.phase)
    r['runners'] = runners
    r['replay_decisions'] = json.loads((od / 'replay.json').read_text())['steps'] if (od / 'replay.json').exists() else 0
    r['total_decisions'] = used_before(a.out_dir) + games_charged + r['replay_decisions']
    r['phase_charged'] = {ph: charged(ph, a.results_dir) for ph in ('cp0', 'cp1', 'rest0', 'rest1')}
    r['phase_fits'] = {ph: phase_fits(ph, r['phase_charged'][ph] + r['phase_charged']['rest0' if ph == 'cp0' else 'rest1']) for ph in ('cp0', 'cp1')}
    name = 'cp0.json' if a.phase == 'cp0' else 'result.json'
    (od / name).write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in (*SHOW, 'total_decisions', 'phase_charged')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    od = pathlib.Path(a.out_dir)
    name = 'cp0.json' if a.phase == 'cp0' else 'result.json'
    r, prev = compute(od, a.phase), json.loads((od / name).read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'chain_or_account_failures', 'per_stage_child', 'handover_gate', 'guard_gate', 'report_only',
            'by_stage', 'gating_checks', 'reporting_checks')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m195-cp0', 'm195-cp1', 'm195-rest0', 'm195-rest1'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'replay', 'local', 'step0', 'collect', 'recompute', 'stops', 'rest-stops', 'seed-scan')}
    for n in ('game', 'replay', 'local', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local', 'step0', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
    for n in ('step0', 'collect'):
        s[n].add_argument('--taisei-exe', required=True)
    s['local'].add_argument('--nproc', type=int, default=2)
    s['local'].add_argument('--only', default='both', choices=('both', 'identity', 'pipeline'))
    s['local'].add_argument('--budget-tag', default='')
    for n in ('game', 'local', 'step0', 'collect', 'recompute', 'stops', 'rest-stops'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    for n in ('collect', 'stops', 'rest-stops'):
        s[n].add_argument('--results-dir', default=str(m192.RESULTS))
    for n in ('collect', 'recompute'):
        s[n].add_argument('--phase', default='final', choices=('cp0', 'final'))
    for n in ('stops', 'rest-stops'):
        s[n].add_argument('--phase', default='cp0', choices=('cp0', 'cp1'))
    s['game'].add_argument('--cp', default=CP['cp0'])
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=MIX, choices=(MIX, IDWG))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'replay':
        rebind(MIX)
        return g61.cmd_replay(a)
    return {'game': cmd_game, 'local': cmd_local, 'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute, 'stops': cmd_stops,
            'rest-stops': cmd_rest_stops, 'm195-cp0': lambda x: cmd_runner(x, 'cp0'), 'm195-cp1': lambda x: cmd_runner(x, 'cp1'),
            'm195-rest0': lambda x: cmd_runner(x, 'rest0'), 'm195-rest1': lambda x: cmd_runner(x, 'rest1')}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
