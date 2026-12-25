#!/usr/bin/env python3
"""M199 (lane A, LONG, eval only): release the Bomb only where the deaths are -- a PHASE-TARGETED release over M195's DBONLY guard.

Brief claude/taisei-rsi-worker-brief-20261225-b.md, LANE A (supervisor Cycle 171).
H199: M195 (T-20261128-662, SUPPORTED and verified: 281 lives v M192's 339, L = 0.828909, clears 48 of 48) wins by keeping EVERY Bomb for the death-bomb
  window, but it still loses 242 of its own 281 lives in Stages 5-6, and M200 (T-20261128-663, SUPPORTED and verified) shows those deaths concentrate in a few
  NAMED boss attacks -- 62 of its 65 boss-side fatal hits are on SPELL CARDS. Releasing the guard on exactly those cells -- and nowhere else -- loses fewer
  lives than M195's blanket hold, without losing clears. It is the first task that composes two verified things (M195's guard, M200's instrument) rather than
  adding a new one.

THIN DRIVER over two pinned files, neither edited:
  * the arm and the whole game: the pinned m195_wg_dbonly.py (which pins m192_mix_stage_policy.py -> m190 -> m178 -> M176 -> M167 -> M161, and
    m194_hold_threshold.py). As M195 does over M192, this file only puts its own constants and a handful of names over M195's module and calls M195's own
    rebind, so the composition, the children, the models, the per-stage checks, the queue, the loader, the hand-over gate and M161's whole game are M195's,
    unchanged.
  * the instrument: the pinned m200_boss_phase.py. Its cell algebra (role_of / cell_key / runs_to_segments / cells_of_stage / cell_of_step), its hit model
    (hit_anatomy / split_free_tail / stage_hits, = M196's definitions) and its read-only replay observer (install_observer, the pinned
    pickup_meter.make_meter_env over native_rl.env.TaiseiEnv) are used unchanged. CP1 re-derives the killer cells with that observer on M195's OWN committed
    WGDB games, because M200's cells come from M192's MIX arm and under DBONLY the trajectories differ from the first divergence.

THE STOPPING CONDITION, answered FIRST and before any decision was spent: **YES -- the Bomb layer can read BossState at DECISION TIME in live play with NO
  pinned file edited.** The chain, every link of it already pinned and in use:
    (a) `native_rl.taisei_ffi.BossState` (simulator ABI v1, reconstructed by patch 0001 `snapshot_boss`) carries `active`, `phase_index`, `phase_type`,
        `attack_id`, `spell_id`, `spell_active`, `phase_start_frame`, `remaining_timeout_frames`, `spell_failed`, `spell_captured`, `hp`, `max_hp`.
    (b) `native_rl.env.TaiseiEnv._observe(snapshot)` is called with that snapshot on every reset and every step, and the dict it returns IS the observation the
        policy and the Bomb guard see on the NEXT decision (`TaiseiEnv.step` sets `self.prev = after` and returns `self._observe(after)`). A read-only subclass
        that overrides `_observe` therefore sees exactly the state of the decision that is about to be taken. **The pinned M97 observer
        (`m97_s3_clear_confirm.make_obs_class`, audited run 19) overrides that very method and reads `st.boss.phase_index` / `st.boss.spell_captured` out of the
        same struct: it is the precedent, and it is installed in every one of these games already.**
    (c) the live stage child `m98.cmd_episode` builds its env by REBINDING the module attribute `native_rl.torch_ppo.TaiseiEnv` twice (M97's observer, then the
        Bomb env), so a subclass installed before it is kept in the MRO and no pinned file is touched.
    (d) `m152.install_hold` -- the ONE pinned call both children of the composition reach on every stage (MOVE: m190.play_stage -> g61.full.install; SAFE:
        M176's play_stage -> g61.full.install; both = m167.install -> m166.install -> full_stack.install) -- is where M194's own guard already sits, so this
        file wraps that same call (M194's `install_hold_wrapper` pattern), installs the env subclass and its own guard there, and lets the pinned REF layer sit
        on top of them.
  NOTHING IS RECONSTRUCTED: no bullet-pattern heuristic, no timer proxy, no phase signal inferred from anything. `taisei_ffi.py`, `env.py`, the sim patch, the
  workflow's pinned library and `full_stack.py` are not touched, and the reading is PROVEN to be the same signal M200's observer reads by three per-decision
  assertions that FAIL CLOSED (the guard raises; it does not count and continue):
    `box['logical_frame'] == obs['logical_frame']`   -- the box holds the snapshot of THIS decision, not a stale one;
    `box['active'] == obs['boss'][0]` and `box['phase_type'] == obs['boss'][4]` -- the pinned observation's own boss columns agree with the box.

THE ARM. `wgdbt` = M195's arm with exactly ONE change. An **alive** Bomb request is **released** (not cancelled) iff
    a boss is active AND the current `(stage, role, attack_index)` cell is one of the THREE SELECTED CELLS AND the Bomb stock is >= 2.
  Every other alive request is cancelled exactly as M195 cancels it (M194's threshold guard at `None` = M152's DBONLY), and the NOT-ALIVE path -- M150's
  death-bomb layer -- is untouched, as in every arm since M150. The role is the Boss OBJECT's run index inside the stage, counted causally (run 0 = midboss,
  run 1 = boss, run k = boss<k>), which is M200's own `role_of` rule applied to the same per-decision active flag; `attack_index` is `BossState.phase_index`,
  as in M200. The guard writes `<prefix>.hold3.json`: every alive request with its cell, stock and source, the cancelled and the released ones, the not-alive
  ones, the per-decision cell timeline as the same run-length record M200's observer writes (so the arm's own fatal hits can be attributed with M200's pure
  functions -- the brief's mechanism check) and the box assertions' counters.
  `idrel` = the identity arm (an EMPTY target set == M195's DBONLY exactly); it exists for the tests and is never played in a counted phase.

SEGMENT CP1 -- fix the targets on the right arm (PURE REPLAY, no new game, no new seed). M200's committed observer, unchanged, over **12 of M195's 48
  committed WGDB games -- exactly the 12 starts in M200's committed `per_game`** (read out of evidence/m200_boss_phase_20261225/result.json; equality with a
  hard-coded copy of that list is a GATE, so the fitting set cannot drift). Digest-equality of each replay to the committed WGDB game at every stage start and
  end is a GATE, as in M198 and M200.
TARGET-SELECTION RULE, FIXED BY THE BRIEF BEFORE CP1 RAN, applied mechanically and never by hand: the targets are the **top three `(stage, role,
  attack_index)` cells among Stage 5 and Stage 6 BOSS-SIDE fatal hits of the fitting set, ranked by fatal hits per 10,000 exposure frames**, restricted to
  cells with **>= 3 fatal hits and >= 5,000 exposure frames**; ties broken by raw fatal count, then lower stage, then lower attack index. The rate is compared
  as an exact Fraction (fatal * 10,000 / frames), never as a rounded float, so a tie is a true tie. **Fewer than three cells qualify -> STOP and wake the
  supervisor; the restriction is not relaxed.**
CP1 PASS (preregistered): all 12 replays digest-equal AND at the committed decision count AND M161's balance clean AND every fatal hit attributed to exactly
  one cell AND at least 3 cells qualify under the rule above.

SEGMENT CP2 -- the experiment, on HELD-OUT starts. Panel = the **36 starts of M192's shared Lunatic panel 173192-173287 that the fitting set does NOT contain**
  (48 - 12). Comparator = **M195's own committed WGDB games on those same 36 starts, paired -- free, never replayed and never re-run.** The split is the point:
  the targets are fitted on 12 games and tested on 36 the fit never saw.
PREREGISTERED VERDICT over the 36 pairs. SUPPORTED iff L36 = lives(`wgdbt`) / lives(M195 WGDB on the same 36) <= 0.93 AND the paired bootstrap 95 % upper
  bound < 1.00 (M176's pinned bootstrap, ratio of sums, 10,000 resamples, random.Random(176)) AND D >= 0 genuine one-credit clears AND every clear genuine AND
  no lineage loses more than 1 clear AND the lowest-seed `wgdbt` clear replays digest-equal and passes the game's own --verify-replay AND the GUARD GATE is
  clean in every counted stage. FALSIFIED iff L36 >= 1.00 or D <= -2. Anything between -> INDETERMINATE (the supervisor's ruling).
GUARD GATE (per counted stage): the record's target set is exactly the selected cells and its minimum stock is 2; every alive request outside the selected
  cells, and every one inside them at stock < 2, was CANCELLED; every RELEASED request was inside a selected cell at stock >= 2 and is confirmed in the Bomb
  record as executed while alive; no request while not alive was cancelled; the pinned hold record is REF with nothing cancelled; and the box assertions hold
  on every decision.
MECHANISM CHECK (GATING, not decorative): the per-stage release counts are non-zero in the selected cells and ZERO everywhere else, and the arm's own fatal
  hits in the selected cells are re-derivable from the same observer (M200's pure attribution over this arm's committed cell timeline). If the guard releases
  in a cell it was not given, the result is INDETERMINATE whatever the lives say.

STEP 0, in TWO PARTS, each committed before the phase it gates (a written refinement of the brief's single step 0, disclosed in the preregistration's limits;
  no check is dropped, and nothing counted runs before its own gate):
  PART A (gates CP1, <= 250,000) -- one local observed replay of M195's committed WGDB game 48500 / 173192 under the CP1 gates: digest-equal at every stage
    start and end, the committed decision count, every per-stage death and step count equal, M161's balance clean and `unexplained` empty, boss-active frames
    > 0 in every stage, the timeline partitioning [0, decisions] exactly once, the observed first boss-active logical frame EQUAL to the committed
    `m97obs.boss_first_active_frame` in every stage, every fatal hit attributed to exactly one cell, the strict seed scan of 190724-190729, the model gate and
    M195's own SHA256SUMS over all 12 fitting games, and the fitting set equal to M200's committed `per_game`.
  PART B (gates CP2, <= 320,000; 200,000 -> 320,000 after attempt 1's charged failure, with the brief's step-0 total of 450,000 unchanged -- see the
    written deviation below) -- one local `wgdbt` PIPELINE whole game 48600 / 190724 with a PLUMBING target set, proving the release fires in a selected
    cell and nowhere else: the guard reaches BOTH children on all six stages, Stages 1-4 (which hold no target cell) cancel EVERY alive request exactly as
    M195 does, at least one request is RELEASED inside a selected cell at stock >= 2 and is confirmed executed while alive, no request outside the selected
    cells is ever released, the box assertions hold on every decision of every stage, the chain / account / M161 balance are clean, the hand-over GATE is
    clean, and the game's open-loop replay is digest-equal and passes the game's own --verify-replay.
  THE PLUMBING TARGET SET IS NOT THE COUNTED ONE and is fixed here, before Part B runs: M200's own top three cells under the same frozen rule applied to its
  committed exposure.json -- `s6:midboss:a4`, `s5:boss:a3`, `s5:midboss:a0` (7.33 / 4.94 / 4.00 fatal per 10k frames on M192's MIX panel). They are a PLUMBING
  set on a PIPELINE seed and are never used in a counted game; the counted arm uses only the cells CP1 derives on M195's own games, and `cmd_runner` refuses a
  counted game whose target set is not exactly those.
BUDGET: soft 6,500,000, hard 7,500,000. Step 0 <= 450,000 (Part A <= 250,000 + Part B <= 320,000; the brief's total is unchanged), CP1 <= 1,450,000 (its charge is known exactly ex ante: the
  twelve committed games' own decision counts), CP2 <= 4,600,000, one replay <= 150,090. Every shard runs ONE game or ONE replay with a stop equal to that
  game's own worst case (150,090) and `label_procs` 1 (standing rule 2), so no game can be refused mid-flight. CP2's 36 games go out as THREE WAVES OF 12
  (standing rule 5), never while the other lane has a wave queued. A phase whose CHARGED total would pass its cap is INCOMPLETE rather than cut.
SEEDS: no new evaluation block. CP1 replays M195's committed WGDB games and CP2 plays the SAME committed Lunatic starts 173192-173287 as a paired evaluation
  (evaluation only, re-used on purpose, same caps, Stage 6 at 40,000); pipelines 190724-190729 are this lane's own (strict scan first). No dev seed
  42152-42167, no sealed seed 43000-43099, no training.
WRITTEN DEVIATION, before any counted game and before the cells were known (also in the preregistration's limits and in the CP1 event): ATTEMPT 1 of step 0
  Part B played Stages 1 and 2 of the pipeline game and then died at the Stage 3 model gate with `FileNotFoundError ... m182-fit-20261221/fit-48600/fit/
  m182_move_of_48600.pt` -- because I narrowed this container's `git sparse-checkout` patterns WHILE THAT GAME WAS LIVE and the reapply removed the committed
  model files from the working tree under it. That is the same class of mistake as M198's `git stash --include-untracked` (standing rule 4) and it is mine. The
  attempt REACHED the simulator and played frames, so it is charged its own worst case 150,090 by the pinned rule (T-20261128-538), not zero; its budget file
  and its two stage records are kept unchanged under `checks/failed-attempt1/`, attempt 2 runs in its own budget file (`--budget-tag 2`, and step 0 sums every
  `checks/budget_localb*.json` and refuses a key charged twice), and Part B's own limit goes 200,000 -> 320,000 for that charge. THE BRIEF'S STEP-0 TOTAL OF
  450,000 IS UNCHANGED: 105,974 (Part A) + 150,090 (the failed attempt) + <= 110,000 (attempt 2) = <= 366,064. No rule, bar, seed, panel, threshold or budget of
  the experiment changed, nothing had been preregistered beyond T-20261128-664 and no counted game was played or read. STANDING RULE 4 NOW READS, FOR WHOEVER
  COMES NEXT: never `git stash --include-untracked` AND NEVER NARROW A SPARSE-CHECKOUT while a game or a replay is live.
M198's TWO PINNED LESSONS ARE HONOURED: every runner entry that plays or replays a whole game builds the WHOLE-GAME library with `g61.game_library(a)`, and no
  `git stash --include-untracked` is run at any time.
M199 BUILDS NOTHING ELSE: no trained phase-targeted policy, no reward term, no pickup layer, no stage-scoped DBONLY and no second release threshold.
NOTE FOR TESTS AND CI: importing this module imports M200 and then M195 (which imports M194 and restores M192's wiring) and then rebinds M192's names to this
  task's, so test_m199_phase_release.py must run in its own process, like test_m195_wg_dbonly.py.
Modes: game / replay (children), local-a / local-b, step0-a / step0-b, m199-cp1 / m199-cp2 / m199-rest2 (runner entries), stops, rest-stops, cells, collect,
  recompute, seed-scan."""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m195_wg_dbonly.py': '0718da09ed17b0086f65ae699eb01f6262f050ce45ad616e6b9b785ee7d726c4',
       'm200_boss_phase.py': 'b761223b07e253b5e55f1276fccb6fba85cd54b5c1d97ac94117ba69b66d2a9e'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M199: the pinned {_f} differs')
import m200_boss_phase as m200  # noqa: E402  (pinned; imported FIRST, so its own constants read M192's own names)
import m195_wg_dbonly as m195  # noqa: E402  (pinned; its import rebinds M192's names to M195's, as it is written to do)

m192, m194, m176, m178, m190, m167, m173 = m195.m192, m195.m194, m195.m176, m195.m178, m195.m190, m195.m167, m195.m173
g61, wg, fec, m112, m150, m152, tsb = m195.g61, m195.wg, m195.fec, m195.m112, m195.m150, m195.m152, m195.tsb
SAFE, MOVE, MIX, IDWG = m195.SAFE, m195.MOVE, m195.MIX, m195.IDWG
BOMB, PARENTS, CAPS = m195.BOMB, list(m195.PARENTS), m195.CAPS
GAME_WORST, MOVE_STAGES, SAFE_STAGES = m195.GAME_WORST, m195.MOVE_STAGES, m195.SAFE_STAGES
M195_OUT = m195.OUT_DIR                                                       # before this file's rebind: M195's own evidence directory
M200_OUT = m200.OUT_DIR

TASK_ID, PREREG_MARK, CP1_MARK, CELLS_MARK = 'M199', 'M199 preregistration', 'M199 CP1', 'M199 target cells'
OUT_DIR = HERE / 'evidence' / 'm199_phase_release_20261225'
IDREL = 'idrel'                                                               # the identity arm (empty target set == M195's DBONLY); never counted
PREFIX = {SAFE: 'm195_safe215_of_', MOVE: 'm195_move_of_', MIX: 'm199_wgdbt_of_', IDWG: 'm195_idwg_of_', IDREL: 'm199_id_of_'}
DIFF, DIFFS = 'l', {'l': 4}
FIRST = {'l': list(m195.FIRST['l'])}                                          # the shared Lunatic panel 173192-173287, M192's / M195's own starts
P0, PIPE_FIRST = 48600, {'l': 190724}                                         # pipelines 190724-190729 (this lane's own block)
ID_GAME = ('l', 48500, 173192)                                                # M195's committed WGDB game: the lowest-seed clear M195 itself replayed
PROBE, PROBE_REF = (-1, -1, -1), ()
SCAN_BLOCKS, LANE = ((190724, 190729),), (170000, 199999)
USED = [(170000, 173887), (173984, 179999), (190000, 190723), (190730, 199999), (42152, 42167), (43000, 43099)]
BUDGET, TOTAL_HARD_STOP = 6_500_000, 7_500_000
CHECKS_A_LIMIT, CHECKS_B_LIMIT, CHECKS_LIMIT = 250_000, 600_000, 700_000   # supervisor RULING 1 (brief 20261225-c, quoted in T-20261128-668): B 320,000 -> 600,000 and
#                                                                          # the step-0 total 450,000 -> 700,000, i.e. M195's own 600,000 allowance for the same
#                                                                          # pipeline-game-plus-pipeline-replay pair plus the one charged failure. A stays 250,000
#                                                                          # (Part A passed at 105,974). The 7,500,000 hard stop is NOT raised: the PHASE CAPS gate.
PHASE_CAP = {'cp1': 1_450_000, 'cp2': 4_600_000}
REPLAY_RESERVE = GAME_WORST
JOBS = {'cp1': 'm199-cp1-20261225', 'cp2': 'm199-cp2-20261225', 'rest2': 'm199-rest2-20261225'}
REST_OF = {'rest2': 'cp2'}
CP = {'cp1': 'cp1/phase', 'cp2': 'cp2/wgdbt', 'rest2': 'rest2/wgdbt'}
EV = dict(CP)
N_FIT, N_TEST, N_PANEL = 12, 36, 48
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
MIN_STOCK = 2                                                                 # the release needs stock >= 2 (the brief's arm)
TOP_N, MIN_FATAL, MIN_FRAMES = 3, 3, 5_000                                    # the frozen target-selection rule's restriction
LATE_STAGES = m200.LATE_STAGES                                                # (5, 6)
PLUMB_TARGETS = ('s6:midboss:a4', 's5:boss:a3', 's5:midboss:a0')              # PART B only, never counted (see the header)
# the 12 fitting starts: exactly M200's committed per_game (equality with the committed file is a step-0 GATE)
FITTING = ((48500, 173192), (48600, 173192), (48700, 173192), (48500, 173198), (48600, 173198), (48700, 173198),
           (48500, 173204), (48600, 173204), (48700, 173204), (48500, 173210), (48600, 173210), (48700, 173210))
CP1_EXACT = 1_277_000                                                         # filled and GATED by cp1_exact_committed() against M195's own committed games
MAX_RATIO, MAX_UPPER, MIN_D, GUARD_LOSS = Fraction(93, 100), Fraction(1), 0, 1
FALS_RATIO, FALS_D = Fraction(1), -2
CP1_GATING = ('all 12 replays digest-equal to the committed WGDB game at every stage start and end',
              'every replay at the committed decision count, and every per-stage death and step count equal',
              "M161's balance clean and every committed stage Account's `unexplained` empty",
              'every fatal hit attributed to exactly one cell (`none` is a legitimate cell; no hit left unattributed)',
              'at least 3 cells qualify under the frozen rule (>= 3 fatal hits AND >= 5,000 exposure frames); fewer -> STOP and wake the supervisor',
              'the fitting set is exactly the 12 starts of M200 committed per_game')
GATING = ('L36 = lives lost wgdbt / M195 WGDB on the same 36 held-out pairs <= 0.93',
          'paired bootstrap 95 % upper bound of L36 < 1.00 (10,000 resamples, random.Random(176), ratio of sums)',
          'D >= 0 genuine one-credit clears against M195 WGDB on those 36',
          'every clear genuine',
          'no lineage loses more than 1 clear',
          'the lowest-seed wgdbt clear replays digest-equal and passes the game own --verify-replay',
          'handover_gate in every counted game (M195 own integrity version, unchanged)',
          'guard_gate in every counted stage: the target set is exactly the selected cells with min stock 2; every alive request outside them and every one '
          'inside them at stock < 2 cancelled; every released request inside a selected cell at stock >= 2 and confirmed executed while alive; nothing '
          'cancelled while not alive; the pinned hold record REF with nothing cancelled; the box assertions hold on every decision',
          'mechanism: per-stage releases non-zero in the selected cells and ZERO everywhere else')
REPORTING = ("per-lineage L36 and clears; without 48700; the fitting set's own 12 pairs (reported separately, never pooled into the verdict)",
             'the cells table with exposure beside every count, on the WGDB arm (CP1) and on this arm (CP2)',
             'releases by cell, by stage and by stock; Bombs cast by source; death-bombs per hit; hits and lives per 1,000 alive by stage',
             "M195's lives-by-stage row beside this arm's, and M200's MIX cells beside CP1's WGDB cells")
lineage_of = m192.lineage_of


# ------------------------------------------------------------------ the panel (pure, tested)
def queue():
    return m195.queue()


def fitting():
    """The 12 starts the targets are fitted on: M200's committed per_game, in M192's queue order."""
    want = set(FITTING)
    return [g for g in queue() if g in want]


def heldout():
    """The 36 starts the arm is TESTED on: the panel minus the fitting set, in M192's queue order."""
    want = set(FITTING)
    return [g for g in queue() if g not in want]


def fitting_matches_m200(out_dir=None):
    """GATE: the hard-coded fitting set equals M200's committed per_game exactly."""
    res = json.loads((pathlib.Path(out_dir or M200_OUT) / 'result.json').read_text())
    got = sorted((int(g['lineage']), int(g['first_seed'])) for g in res['per_game'])
    return {'committed': [list(g) for g in got], 'mine': [list(g) for g in sorted(FITTING)], 'equal': got == sorted(FITTING),
            'games': len(got), 'm200_verdict': res.get('verdict')}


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


def phase_games(phase):
    return fitting() if phase == 'cp1' else heldout()


def block_no_use(x):
    """Supervisor RULING 2 (brief 20261225-c, quoted in T-20261128-668): the five NO-USE conditions, i.e. 'no other task
    PLAYED or CLAIMED a seed in this lane's block'. A seed value in any committed evidence or fan-out result file, an
    integer under a seed-named key in any foreign event, an overlap with a used range and a block outside this lane's
    range ALL still gate here; only one class of hit is excluded -- an integer of this lane's OWN block appearing in
    another task's ledger PROSE (lane B's T-20261128-667 `limits` reserves this very block TO lane A). The shared
    fec.seed_scan is deliberately NOT changed: it is near-core and both lanes depend on it mid-flight."""
    lo, hi = int(x['block'][0]), int(x['block'][1])
    return bool(int(x['n_block_value_hits']) == 0 and not x['ledger_seed_key_hits'] and not x['used_overlaps']
                and x['in_lane_block'] and all(lo <= int(v) <= hi for _, v in x['ledger_text_hits']))


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    nu = {k: block_no_use(x) for k, x in r.items()}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'no_use': all(nu.values()), 'no_use_by_block': nu,
            'free_is_report_only': 'a8_seed_scan gates on no_use (supervisor RULING 2, T-20261128-668) and REPORTS the aggregate `free` beside it. `free` is '
                                   'false here for exactly two integers of THIS lane\'s own block quoted in lane B\'s T-20261128-667 prose, a mention and not a '
                                   'use: n_block_value_hits 0, ledger_seed_key_hits [], used_overlaps [], in_lane_block true. Standing rule 6, adopted this '
                                   'cycle, stops the artefact at source for every future task.',
            'counted_seeds_are_the_shared_panel': [FIRST[DIFF][0], FIRST[DIFF][-1] + 5],
            'shared_evaluation_panel': 'M178 / M190 / M192 / M195 played 173192-173287; CP1 only REPLAYS M195 own committed games and CP2 plays the 36 '
                                       'held-out starts of the same panel as a paired evaluation (no new evaluation block)',
            'fitting': [list(g) for g in fitting()], 'heldout': [list(g) for g in heldout()]}


# ------------------------------------------------------------------ the frozen target-selection rule (pure, tested)
def rate(fatal, frames):
    """fatal hits per 10,000 exposure frames, EXACT (never a rounded float)."""
    return Fraction(int(fatal) * 10_000, int(frames)) if int(frames) else Fraction(0)


def qualifying(cells):
    """cells = {key: {'stage','role','attack_index','fatal','frames', ...}} -> the cells that pass the restriction, ranked by the frozen rule."""
    q = [dict(c, key=k, rate=rate(c['fatal'], c['frames'])) for k, c in cells.items()
         if int(c['fatal']) >= MIN_FATAL and int(c['frames']) >= MIN_FRAMES and c['role'] != 'none' and int(c['attack_index']) >= 0
         and int(c['stage']) in LATE_STAGES]
    q.sort(key=lambda c: (-c['rate'], -int(c['fatal']), int(c['stage']), int(c['attack_index'])))
    return q


def select_targets(cells):
    """The frozen rule -> (targets, the ranked qualifying table, enough?). Fewer than TOP_N qualify -> targets = () and enough False (STOP and wake)."""
    q = qualifying(cells)
    enough = len(q) >= TOP_N
    return (tuple(c['key'] for c in q[:TOP_N]) if enough else ()), q, enough


# ------------------------------------------------------------------ the live cell box and the release guard (the one new layer)
BOX = {'logical_frame': None, 'active': 0, 'phase_index': -1, 'phase_type': 0, 'spell_id': -1, 'spell_active': 0, 'snapshots': 0}


def _box_of(snapshot):
    st, _ = snapshot
    b = st.boss
    if not int(b.active):
        return {'logical_frame': int(st.logical_frame), 'active': 0, 'phase_index': -1, 'phase_type': 0, 'spell_id': -1, 'spell_active': 0}
    return {'logical_frame': int(st.logical_frame), 'active': 1, 'phase_index': int(b.phase_index), 'phase_type': int(b.phase_type),
            'spell_id': int(b.spell_id), 'spell_active': int(b.spell_active)}


def reset_cell_box():
    """READ-ONLY per episode: the box the guard reads. It is filled by the `_observe` override that this file adds to the env class
    `tsb.make_bomb_env` returns (see install_release), which is built INSIDE `m98.cmd_episode` after every other layer is installed -- so no module attribute
    is rebound at install time and the pinned TSKILL3 switch's `torch_ppo.TaiseiEnv is native_rl.env.TaiseiEnv` check is untouched. The pinned M97 observer
    overrides that same `_observe` method and is the precedent."""
    BOX.update({'logical_frame': None, 'active': 0, 'phase_index': -1, 'phase_type': 0, 'spell_id': -1, 'spell_active': 0, 'snapshots': 0})
    return BOX


def cell_of_box(stage, box, run_index):
    """Pure (tested): the box of a decision -> M200's cell key, with the run index counted causally by the caller."""
    if not int(box['active']):
        return m200.cell_key(stage, 'none', -1)
    return m200.cell_key(stage, m200.role_of(run_index), int(box['phase_index']))


def release_rule(targets, alive, stock, box, cell):
    """Pure (tested). True iff a pending alive request is RELEASED; False iff it is cancelled (M195's DBONLY is targets = ())."""
    return bool(alive) and bool(int(box['active'])) and cell in tuple(targets) and int(stock) >= MIN_STOCK


def install_release(prefix, targets, stage, learned):
    """Inside the episode process, where the pinned `m152.install_hold` is called (after install_learned and install_db, so a request of either source is
    visible): the cell box + one more BombGuard subclass + its record <prefix>.hold3.json. The pinned REF layer is installed ON TOP of this one by
    install_hold_wrapper, so its own record logs exactly the requests that survive here (and stays self-consistent, cancelled == [])."""
    box = reset_cell_box()
    rec = {'task': TASK_ID, 'stage': int(stage), 'targets': list(targets), 'min_stock': MIN_STOCK, 'decisions': 0, 'alive_requests': [], 'cancelled': [],
           'released': [], 'not_alive_requests': [], 'runs': [], 'cell_frames': {}, 'boss_active_decisions': 0, 'runs_seen': 0,
           'box': {'frame_mismatch': 0, 'active_mismatch': 0, 'phase_type_mismatch': 0, 'missing': 0}}
    prev = tsb.BombGuard
    state = {'run': -1, 'prev_active': False}

    def push(k, key, active, idx, ptype, sid, sact):
        if rec['runs'] and rec['runs'][-1][2:] == [key, int(active), int(idx), int(ptype), int(sid), int(sact)]:
            rec['runs'][-1][1] = int(k)
        else:
            rec['runs'].append([int(k), int(k), key, int(active), int(idx), int(ptype), int(sid), int(sact)])

    class ReleaseGuard(prev):
        def __call__(self, obs, move):
            st = self.state
            n = len(st.requests)
            a = super().__call__(obs, move)
            k = st.decisions - 1
            rec['decisions'] += 1
            # (1) the box assertions: the box must be the snapshot of THIS decision and must agree with the pinned observation's own boss columns
            if box['logical_frame'] is None:
                rec['box']['missing'] += 1
                raise RuntimeError(f'M199: no boss snapshot at decision {k} (the cell box was never filled; fail closed)')
            if int(box['logical_frame']) != int(obs['logical_frame']):
                rec['box']['frame_mismatch'] += 1
                raise RuntimeError(f"M199: the cell box is frame {box['logical_frame']} at decision {k}, the observation is {obs['logical_frame']} "
                                   '(fail closed)')
            if int(box['active']) != int(round(float(obs['boss'][0]))):
                rec['box']['active_mismatch'] += 1
                raise RuntimeError(f'M199: boss active {box["active"]} in the box, {obs["boss"][0]} in the observation at decision {k} (fail closed)')
            if int(box['phase_type']) != int(round(float(obs['boss'][4]))) and int(box['active']):
                rec['box']['phase_type_mismatch'] += 1
                raise RuntimeError(f'M199: boss phase_type {box["phase_type"]} in the box, {obs["boss"][4]} in the observation at decision {k} (fail closed)')
            # (2) the cell of this decision, with the run index counted causally (M200's role_of on the same active flag)
            active = bool(int(box['active']))
            if active and not state['prev_active']:
                state['run'] += 1
                rec['runs_seen'] = state['run'] + 1
            state['prev_active'] = active
            cell = cell_of_box(int(stage), box, state['run'])
            rec['boss_active_decisions'] += int(active)
            rec['cell_frames'][cell] = rec['cell_frames'].get(cell, 0) + 1
            push(k, cell, box['active'], box['phase_index'], box['phase_type'], box['spell_id'], box['spell_active'])
            # (3) the rule
            alive = bool(obs['skill_state'][0])
            if st.pending:
                rule, head = len(st.requests) > n, int(learned['learned'][-1]) == tsb.SKILL_BOMB
                src = 'both' if rule and head else 'rule' if rule else 'learned' if head else None
                if not alive:
                    rec['not_alive_requests'].append([k, src])                # the death-bomb layer's business, exactly as M194's guard leaves it
                else:
                    if src is None:
                        raise RuntimeError(f'M199: a Bomb is pending while alive at decision {k} with no known source (fail closed)')
                    row, stock = self.inner.rows[-1], tsb.obs_stock(obs)
                    rec['alive_requests'].append([k, src, int(stock), row[3], row[4], int(bool(row[5])), cell, int(box['active']),
                                                  int(box['phase_type']), int(box['spell_id'])])
                    if release_rule(targets, alive, stock, box, cell):
                        rec['released'].append(k)
                    else:
                        rec['cancelled'].append(k)
                        st.pending = False
            return a
    tsb.BombGuard = ReleaseGuard
    orig = tsb.make_bomb_env

    def make_bomb_env(base, bstate, out_path, force_step=None):
        cls = orig(base, bstate, out_path, force_step)

        class ReleaseRecordEnv(cls):
            def _observe(self, snapshot):
                BOX.update(_box_of(snapshot))
                BOX['snapshots'] += 1
                return super()._observe(snapshot)

            def __exit__(self, *exc):
                r = super().__exit__(*exc)
                rec['box_snapshots'] = int(BOX['snapshots'])
                rec['segments'] = m200.runs_to_segments([[q[0], q[1], q[3], q[4], q[5], q[6], q[7]] for q in rec['runs']])
                rec['cover_ok'] = m200.cover_ok([[q[0], q[1]] for q in rec['runs']], int(rec['decisions']) - 1)
                pathlib.Path(f'{prefix}.hold3.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
                return r
        return ReleaseRecordEnv
    tsb.make_bomb_env = make_bomb_env
    return rec


def install_hold_wrapper(targets, stage):
    """The one pinned call this task wraps: full_stack.install's `m152.install_hold(prefix, REF, learned)`. The new guard goes in FIRST (inner), the pinned
    layer ON TOP of it (outer), so the pinned record logs the requests that survived and stays self-consistent. M194's own pattern, unchanged."""
    pinned = m152.install_hold

    def install_hold(prefix, arm, learned):
        if arm != m152.REF:
            sys.exit('M199: the pinned hold layer must be installed as REF (hold1=False); the release guard does the cancelling')
        install_release(prefix, targets, stage, learned)
        return pinned(prefix, arm, learned)
    m152.install_hold = install_hold
    return pinned


# ------------------------------------------------------------------ the guard's records on a counted game (pure given the files)
def check_release_stages(g, targets, who=MIX):
    """THIS task's guard gate per stage. Returns (failures, per-stage table)."""
    bad, per, want = [], [], list(targets)
    for x in g['eps']:
        k = int(x['stage_record']['stage'])
        c = child_of(who, k)
        f = pathlib.Path(f"{x['prefix']}.hold3.json")
        if not f.exists():
            bad.append(f'stage {k}: no release-guard record')
            continue
        r = json.loads(f.read_text())
        pin = x.get('hold')
        if pin is None:
            pf = pathlib.Path(f"{x['prefix']}.hold.json")
            pin = json.loads(pf.read_text()) if pf.exists() else None
        bad += [f'stage {k}: {s}' for s in check_hold3(r, targets, x['ep']['decisions'], {int(q[0]) for q in x['bomb']['requests']},
                                                       {int(i) for i in x['learned']['learned_bomb_decisions']}, x['bomb']['bombs'], pin)]
        if list(r.get('targets') or []) != want or int(r.get('min_stock', -1)) != MIN_STOCK:
            bad.append(f"stage {k}: the record's target set is {r.get('targets')} / min stock {r.get('min_stock')}, not {want} / {MIN_STOCK}")
        rel_cells, by_stock = {}, {}
        can = set(int(i) for i in r['cancelled'])
        rel = set(int(i) for i in r['released'])
        for q in r['alive_requests']:
            if int(q[0]) in rel:
                rel_cells[q[6]] = rel_cells.get(q[6], 0) + 1
                by_stock[str(int(q[2]))] = by_stock.get(str(int(q[2])), 0) + 1
        if set(rel_cells) - set(want):
            bad.append(f'stage {k}: released in a cell it was not given: {sorted(set(rel_cells) - set(want))}')
        per.append({'stage': k, 'child': c, 'targets': list(r.get('targets') or []), 'decisions': int(r['decisions']),
                    'alive_requests': len(r['alive_requests']), 'cancelled': len(can), 'released': len(rel),
                    'released_by_cell': rel_cells, 'released_by_stock': by_stock, 'not_alive_requests': len(r['not_alive_requests']),
                    'bombs_executed_while_alive': sum(1 for b in x['bomb']['bombs'] if b['alive'][0]),
                    'boss_active_decisions': int(r['boss_active_decisions']), 'runs_seen': int(r['runs_seen']),
                    'cell_frames': r['cell_frames'], 'box': r['box'], 'cover_ok': bool(r.get('cover_ok')),
                    'pinned_arm': (pin or {}).get('arm'), 'pinned_cancelled': len((pin or {}).get('cancelled') or [])})
        x['hold3'] = r
    if [q['stage'] for q in per] != list(range(1, len(g['eps']) + 1)):
        bad.append('the stages are not 1..n in order')
    if not bad and {q['child'] for q in per} != {MOVE, SAFE}:
        bad.append('the guard did not reach both children in this game')
    return bad, per


def check_hold3(r, targets, decisions, rule_steps, head_steps, bombs, pinned):
    """Pure (tested). The release record against the episode's own records and the pinned REF record -> list of failures (fail closed)."""
    bad, want = [], tuple(targets)
    req = {int(q[0]): q for q in r['alive_requests']}
    can, rel = set(int(i) for i in r['cancelled']), set(int(i) for i in r['released'])
    if r.get('task') != TASK_ID or int(r['decisions']) != int(decisions) or len(req) != len(r['alive_requests']):
        bad.append('header')
    if can & rel or (can | rel) != set(req):
        bad.append('every alive request is cancelled or released, exactly one of the two')
    for i, q in req.items():
        fired = release_rule(want, True, int(q[2]), {'active': int(q[7])}, q[6])
        if (i in rel) != fired:
            bad.append(f'decision {i}: the release is not the rule')
            break
    if any(int(q[0]) in can or int(q[0]) in rel for q in r['not_alive_requests']):
        bad.append('a request while not alive was cancelled or released')
    if any(q[1] != ('both' if i in rule_steps and i in head_steps else 'rule' if i in rule_steps else 'learned' if i in head_steps else None)
           for i, q in req.items()):
        bad.append('source')
    al = {int(b['step']) for b in bombs if b['alive'][0]}
    if al != rel:
        bad.append('executed while alive != released')
    dead = {int(b['step']) for b in bombs if not b['alive'][0]}
    if can & (al | dead):
        bad.append('a cancelled request was executed')
    if any(v for v in r['box'].values()):
        bad.append(f"box assertions: {r['box']}")
    if pinned is None:
        bad.append('no pinned hold record')
    else:
        if pinned.get('arm') != m152.REF or (pinned.get('cancelled') or []):
            bad.append('the pinned hold layer is not REF with nothing cancelled')
        if {int(q[0]) for q in (pinned.get('alive_requests') or [])} != rel:
            bad.append('the pinned REF record does not log exactly the released requests')
    return bad


def load_rel_game(out_dir, cp, p, first, targets, who=MIX):
    """M192's / M195's loader (every pinned integrity check, both committed shas, the per-stage switch and side records), then this task's guard records."""
    g = m192.load_mix_game(out_dir, cp, p, first, who)
    bad, per = check_release_stages(g, targets, who)
    if bad:
        raise RuntimeError(f'release-guard record failure in {p}_{first}: {bad}')
    g['per_stage_release'] = per
    return g


# ------------------------------------------------------------------ this file's names over M195's (M195's own rebind pushes them down)
def child_of(who, stage):
    """M195's switch, with this task's arms added: every arm plays MOVE's child on Stages 1-5 and SAFE-215's on Stage 6."""
    if who in (MIX, IDWG, IDREL):
        return MOVE if int(stage) in MOVE_STAGES else SAFE
    return who


def committed_model_sha(c):
    """M195's per-stage answer, with this task's arms added (M192's `_STAGE` set by its play_stage)."""
    p, w = lineage_of(c), m192.who_of(c)
    if w not in (MIX, IDWG, IDREL):
        return m192.committed_sha_of(p, w)
    k = m192._STAGE['k']
    if k is not None:
        return m192.committed_sha_of(p, child_of(w, k))
    return m192.AnySha([m192.committed_sha_of(p, MOVE), m192.committed_sha_of(p, SAFE)])


def switches(stage=None):
    """M195's stack: the pinned hold layer installed as M152's REF (hold1=False); the release guard does the cancelling."""
    return dict(m176.STACK, hold1=False)


_TARGETS = {'t': None}                                                        # the target set of the child being played (set by cmd_game before play_stage)


def play_stage(argv, row, sw):
    """M192's stage, with THIS task's guard installed on the ONE pinned call both children reach (m152.install_hold, called by full_stack.install after
    install_learned and install_db). Per stage: M161's whole game restores every repo module between stages (wg.RepoState), so this is one guard per stage."""
    a = m112._ns(argv[1:])
    if sw.get('hold1'):
        sys.exit('M199: the pinned hold layer must be installed as REF (hold1=False)')
    who = m192.who_of(a.cand)
    if who not in (MIX, IDREL):
        sys.exit(f'M199: {who} is not an arm of this task')
    if _TARGETS['t'] is None:
        sys.exit('M199: no target set was fixed for this child (fail closed)')
    install_hold_wrapper(tuple(_TARGETS['t']), int(a.stage))
    return _M192_PLAY(argv, row, sw)                                          # M192's own stage, NOT M195's: see the defect note below


def seed_allowed(a, events=None):
    """(a) the counted arm with --check: the pipeline game 48600 / 190724 only; (b) after the preregistration AND the target-cells plan event: a stage of a
    counted HELD-OUT game of the panel. Lunatic only; never a sealed or dev seed; the 12 fitting starts are NEVER played by this task."""
    if a.arm != BOMB or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    try:
        w = m192.who_of(a.cand)
    except ValueError:
        return False
    p, k, d, x = lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if k not in CAPS or d != DIFFS[DIFF] or a.identity:
        return False
    first = x - k + 1
    if w != MIX:
        return False
    if a.check:
        return p == P0 and first == PIPE_FIRST[DIFF]
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and cells_event(evs) is not None and (p, first) in set(heldout())


# M192's OWN play_stage, as M195 captured it at its import, and M195's own rebind.
# THE ONE DEFECT THIS TASK FOUND IN ITSELF, before any counted game: play_stage first called M195's play_stage, which installs M194's threshold guard
# (ARM_OF[MIX] = DBONLY) on the same pinned m152.install_hold call this file wraps. The two wrappers nest, M194's guard ends up BELOW this one in the chain,
# and it cancels EVERY alive request before this guard can look at `st.pending` -- so no release can ever fire and the arm plays as pure DBONLY. Step 0
# Part B caught it exactly where it should: conditions b4 (a release fired in a selected cell) and b5 (the mechanism gate) failed while every other condition
# passed, and the committed records show it to the request: the pipeline game's `.hold2.json` reads arm dbonly, threshold None, 927 alive requests all
# cancelled in Stage 6, against this file's `.hold3.json` with 0 alive requests and the same 52 not-alive ones. The fix is to call M192's stage directly, so
# this file's guard is the only one on that call.
_M195_PLAY, _M195_REBIND = m195.play_stage, m195.rebind
_M192_PLAY = m195._M192_PLAY
_M195_OWN = {k: vars(m192)[k] for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'PREFIX', 'DIFF', 'DIFFS', 'FIRST', 'P0', 'PIPE_FIRST', 'ID_GAME', 'PROBE',
                                        'PROBE_REF', 'SCAN_BLOCKS', 'USED', 'BUDGET', 'TOTAL_HARD_STOP', 'CHECKS_LIMIT', 'JOBS', 'CP', 'EV', 'ME', 'N_MAIN',
                                        'N_GAMES', 'child_of', 'play_stage', 'rebind', 'seed_allowed', 'seed_scan', 'committed_model_sha', 'NAMES')}


def rebind(who=MIX):
    """M195's rebind (its names over M192's, then M192's over M176's / M167's / M161's), then THIS task's switch dict."""
    r = _M195_REBIND(who)
    vars(g61).update(switches=switches)
    return r


OVER = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, PREFIX=PREFIX, DIFF=DIFF, DIFFS=DIFFS, FIRST=FIRST, P0=P0, PIPE_FIRST=PIPE_FIRST,
            ID_GAME=ID_GAME, PROBE=PROBE, PROBE_REF=PROBE_REF, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
            CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, CP=CP, EV=EV, ME=ME, N_MAIN=N_TEST, N_GAMES=N_TEST, child_of=child_of, play_stage=play_stage,
            rebind=rebind, seed_allowed=seed_allowed, seed_scan=seed_scan, committed_model_sha=committed_model_sha)
vars(m192).update(OVER)
m192.NAMES = dict(m192.NAMES, TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST,
                  SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX,
                  ME=ME, seed_allowed=seed_allowed, seed_scan=seed_scan, play_stage=play_stage, committed_model_sha=committed_model_sha)
rebind(MIX)
_M199_NAMES = dict(m192.NAMES)

cand, who_of = m192.cand, m192.who_of
model_path_of, committed_sha_of = m192.model_path_of, m192.committed_sha_of
stage_argv = m192.stage_argv
ALL_CANDS = [cand(p, w) for w in (MIX, IDREL) for p in PARENTS]


@contextlib.contextmanager
def as_m195():
    """M195's own names over M192's module (its committed WGDB games are loaded with them: its candidate prefix, its task id), then this file's again."""
    vars(m192).update(_M195_OWN)
    _M195_REBIND(MIX)
    try:
        yield
    finally:
        vars(m192).update(OVER)
        m192.NAMES = _M199_NAMES
        rebind(MIX)


# ------------------------------------------------------------------ M195's committed WGDB games (the comparator and CP1's replay inputs)
def m195_manifest():
    return {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M195_OUT / 'SHA256SUMS').read_text().splitlines())}


def m195_where(p, first):
    """Which committed sub-directory of M195's evidence holds the game (cp0 / cp1 / rest0 / rest1)."""
    res = json.loads((M195_OUT / 'result.json').read_text())
    ph = res['where'][f'{p}_{first}']
    return m195.EV[ph], ph


def m195_game_path(p, first):
    sub, _ = m195_where(p, first)
    f = M195_OUT / sub / 'games' / f'{p}_{first}'
    if not pathlib.Path(f'{f}.json').exists():
        raise FileNotFoundError(f'M199: no committed M195 WGDB game {p}_{first}')
    return f


def m195_committed_game(p, first):
    return json.loads(pathlib.Path(f'{m195_game_path(p, first)}.json').read_text())


def m195_manifest_ok(p, first, man=None):
    man = m195_manifest() if man is None else man
    f, ok = m195_game_path(p, first), {}
    for ext in ('.json', '.replay.json.gz', '.tsr'):
        q = pathlib.Path(f'{f}{ext}')
        if q.exists():
            rel = str(q.relative_to(M195_OUT))
            ok[rel] = man.get(rel) == fec.sha256(q)
    return {'files': ok, 'pass': bool(ok) and all(ok.values())}


def m195_stage_record(p, first, stage, ext):
    """One committed per-stage side record of a committed M195 WGDB game."""
    sub, _ = m195_where(p, first)
    g = m195_committed_game(p, first)
    row = [r for r in g['stages'] if int(r['stage']) == int(stage)][0]
    f = M195_OUT / sub / row['row'] / g['cand'] / BOMB / f"{row['seed']}.{ext}"
    return json.loads(f.read_text()) if f.exists() else None


def m195_reference(games):
    """M195's committed WGDB games through M195's own loader (every pinned check), manifest-verified. Never replayed, never re-run."""
    man, out = m195_manifest(), []
    with as_m195():
        for p, x in games:
            sub = m195.EV[json.loads((M195_OUT / 'result.json').read_text())['where'][f'{p}_{x}']]
            rel = f'{sub}/games/{p}_{x}.json'
            if man.get(rel) != fec.sha256(M195_OUT / rel):
                raise RuntimeError(f'M195 manifest mismatch {rel}')
            out.append(m195.load_wg_game(M195_OUT, sub, p, x, MIX))
    return out


def m195_result():
    res = json.loads((M195_OUT / 'result.json').read_text())
    return {'verdict': res['verdict'], 'lives_lost': res['rule']['lives_lost'], 'clears': res['rule']['clears'], 'ratio_float': res['rule']['ratio_float'],
            'bootstrap95': res['rule']['bootstrap95'], 'by_stage': res['by_stage'][MIX], 'review_required': True}


def read_bombs(p, first):
    g = m195_committed_game(p, first)
    return ({int(r['stage']): m195_stage_record(p, first, int(r['stage']), 'bomb.json') for r in g['stages']},
            {int(r['stage']): m195_stage_record(p, first, int(r['stage']), 'm97obs.json') for r in g['stages']})


def cp1_exact_committed():
    """The twelve committed WGDB games' own decision counts, summed -- CP1's exact charge if every replay succeeds (a step-0 GATE against CP1_EXACT)."""
    per = {f'{p}_{x}': int(m195_committed_game(p, x)['decisions']) for p, x in fitting()}
    return {'per_game': per, 'total': sum(per.values()), 'constant': CP1_EXACT, 'equal': sum(per.values()) == CP1_EXACT,
            'max_game': max(per.values()), 'inside_cp1_cap': sum(per.values()) <= PHASE_CAP['cp1']}


def stage_models(p, first):
    """The model gate on a committed WGDB game: every per-stage episode carries the committed model sha of the child the switch names."""
    game, rows = m195_committed_game(p, first), []
    sub, _ = m195_where(p, first)
    for r in game['stages']:
        who = child_of(MIX, int(r['stage']))
        pre = M195_OUT / sub / r['row'] / game['cand'] / BOMB / str(r['seed'])
        ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
        want = committed_sha_of(p, who)
        rows.append({'stage': int(r['stage']), 'child': who, 'model_sha256': ep.get('model_sha256'), 'committed': want,
                     'equal': ep.get('model_sha256') == want})
    return {'stages': rows, 'pass': len(rows) == len(game['stages']) and all(x['equal'] for x in rows)}


# ------------------------------------------------------------------ CP1: the observed replays and the cells table (pure given the files)
def cells_from_games(per):
    """Pure. The per-game attributions of the fitting set -> {cell key: {stage, role, attack_index, fatal, saved, frames, phase_type, spell_id}}."""
    cells = {}
    for g in per:
        for k, v in g['cell_table'].items():
            c = cells.setdefault(k, {'stage': v['stage'], 'role': v['role'], 'attack_index': v['attack_index'], 'fatal': 0, 'saved': 0, 'frames': 0,
                                     'spell_active_frames': 0, 'phase_type': v['phase_type'], 'phase_type_name': v['phase_type_name'],
                                     'spell_id': v['spell_id'], 'spell': v['spell']})
            for f in ('fatal', 'saved', 'frames', 'spell_active_frames'):
                c[f] += int(v[f])
    return cells


def game_cells(phase, game, bombs):
    """Pure. One game's per-cell exposure and hits, from the observer record and the committed per-stage Bomb records (M200's algebra, unchanged)."""
    out, problems, fatal, saved, free, unattributed = {}, [], 0, 0, 0, 0
    for r in game['stages']:
        k = int(r['stage'])
        s = next((q for q in phase['stages'] if int(q['stage']) == k), None)
        if s is None:
            problems.append(f'stage {k}: no observer record')
            continue
        if int(s['decisions']) != int(r['decisions']):
            problems.append(f"stage {k}: observer {s['decisions']} decisions != committed {r['decisions']}")
        spans = m200.cells_of_stage(s['runs'], k)
        for a0, b0, c0 in spans:                                              # exposure in frames for EVERY cell of the stage, the `none` stretches included
            c = out.setdefault(c0['key'], {'stage': k, 'role': c0['role'], 'attack_index': int(c0['attack_index']), 'fatal': 0, 'saved': 0, 'frames': 0,
                                           'spell_active_frames': 0, 'phase_type': int(c0['phase_type']), 'phase_type_name': c0['phase_type_name'],
                                           'spell_id': int(c0['spell_id']), 'spell': bool(c0['spell'])})
            c['frames'] += int(b0) - int(a0) + 1
        for seg in s['segments']:
            for a in seg['attacks']:
                key = m200.cell_key(k, seg['role'], int(a['attack_index']))
                out[key]['spell_active_frames'] += int(a['spell_active_frames'])
        h = m200.stage_hits(r, bombs[k])
        problems.extend(h['problems'])
        fatal += len(h['fatal'])
        saved += len(h['saved'])
        free += len(h['free'])
        for x in h['fatal']:
            if not 0 <= int(x['step']) < int(s['decisions']):
                unattributed += 1
                problems.append(f"stage {k}: fatal hit at step {x['step']} is outside the stage")
                continue
            c = m200.cell_of_step(spans, int(x['step']))
            out.setdefault(c['key'], {'stage': k, 'role': c['role'], 'attack_index': int(c['attack_index']), 'fatal': 0, 'saved': 0, 'frames': 0,
                                      'spell_active_frames': 0, 'phase_type': int(c['phase_type']), 'phase_type_name': c['phase_type_name'],
                                      'spell_id': int(c['spell_id']), 'spell': bool(c['spell'])})['fatal'] += 1
        for x in h['saved']:
            if 0 <= int(x['step']) < int(s['decisions']):
                c = m200.cell_of_step(spans, int(x['step']))
                out.setdefault(c['key'], {'stage': k, 'role': c['role'], 'attack_index': int(c['attack_index']), 'fatal': 0, 'saved': 0, 'frames': 0,
                                          'spell_active_frames': 0, 'phase_type': int(c['phase_type']), 'phase_type_name': c['phase_type_name'],
                                          'spell_id': int(c['spell_id']), 'spell': bool(c['spell'])})['saved'] += 1
    return {'cell_table': out, 'problems': problems, 'fatal_hits': fatal, 'saved_hits': saved, 'free_tail_hits': free, 'unattributed': unattributed,
            'every_fatal_hit_attributed': unattributed == 0}


def cp1_measure(out_dir):
    """The 12 observed replays -> the gate, the per-game rows, the pooled cells table and the frozen rule's selection."""
    od, per, missing = pathlib.Path(out_dir), [], []
    gate = {'digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True, 'unexplained_empty': True,
            'timeline_partitions': True, 'm97obs_first_frame_equal': True}
    for p, first in fitting():
        pre = od / CP['cp1'] / f'{p}_{first}'
        if not (pathlib.Path(f'{pre}.json').exists() and pathlib.Path(f'{pre}.phase.json').exists()):
            missing.append([p, first])
            continue
        phase = json.loads(pathlib.Path(f'{pre}.phase.json').read_text())
        replay = json.loads(pathlib.Path(f'{pre}.json').read_text())
        game = m195_committed_game(p, first)
        bombs, obs97 = read_bombs(p, first)
        r = m200.replay_gates(replay, game, phase)
        c = game_cells(phase, game, bombs)
        unexplained = m200.unexplained_of(game)
        per_stage = all(int(s['decisions']) == int(x['decisions']) for s, x in
                        zip(sorted(phase['stages'], key=lambda z: int(z['stage'])), sorted(game['stages'], key=lambda z: int(z['stage']))))
        deaths_ok = all(int(m200.stage_hits(x, bombs[int(x['stage'])])['deaths']) == int(x['end']['deaths']) - int(x['start']['deaths'])
                        for x in game['stages'])
        first_frame = all(int(s['first_boss_active_logical_frame']) == int((obs97.get(int(s['stage'])) or {}).get('boss_first_active_frame'))
                          for s in phase['stages']
                          if s.get('first_boss_active_logical_frame') is not None and (obs97.get(int(s['stage'])) or {}).get('boss_first_active_frame')
                          is not None)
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
    cells = cells_from_games(per) if per else {}
    targets, ranked, enough = select_targets(cells)
    late = {k: v for k, v in cells.items() if int(v['stage']) in LATE_STAGES and v['role'] != 'none' and int(v['attack_index']) >= 0}
    out = {'task': TASK_ID, 'phase': 'cp1', 'missing': missing, 'gate': gate, 'per_game': [{k: v for k, v in g.items() if k != 'cell_table'} for g in per],
           'cells': {k: {**v, 'rate_per_10k': str(rate(v['fatal'], v['frames'])), 'rate_float': float(rate(v['fatal'], v['frames']))}
                     for k, v in sorted(cells.items())},
           'ranked_qualifying': [{k: (str(v) if isinstance(v, Fraction) else v) for k, v in c.items()} for c in ranked],
           'targets': list(targets), 'enough_cells': bool(enough), 'min_fatal': MIN_FATAL, 'min_frames': MIN_FRAMES, 'top_n': TOP_N,
           'late_boss_side_fatal_hits': sum(int(v['fatal']) for v in late.values()),
           'fatal_hits': sum(g['fatal_hits'] for g in per), 'saved_hits': sum(g['saved_hits'] for g in per),
           'free_tail_hits': sum(g['free_tail_hits'] for g in per), 'games': len(per),
           'fitting_matches_m200': fitting_matches_m200(), 'gating_checks': list(CP1_GATING)}
    cond = {**gate, 'games_complete': not missing and len(per) == N_FIT, 'at_least_3_cells_qualify': bool(enough),
            'fitting_set_is_m200s': bool(out['fitting_matches_m200']['equal'])}
    out['conditions'] = cond
    out['verdict'] = 'INCOMPLETE' if missing else ('PASS' if all(cond.values()) else 'MISS')
    return out


# ------------------------------------------------------------------ the cells gate (the ledger side)
def cells_event(events):
    """Pure. The FIRST 'M199 target cells' experiment_plan event (only the first counts); its metrics.target_cells is the arm CP2 may play."""
    return next((e for e in events if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(CELLS_MARK)), None)


def counted_targets(events=None, out_dir=None):
    """The counted target set: the committed cp1.json's own selection AND the ledger's target-cells event must agree, or nothing is played (fail closed)."""
    evs = m112._events() if events is None else events
    e = cells_event(evs)
    if e is None:
        return None, 'no M199 target cells event'
    want = tuple((e.get('metrics') or {}).get('target_cells') or ())
    f = pathlib.Path(out_dir or OUT_DIR) / 'cp1.json'
    if not f.exists():
        return None, 'no committed cp1.json'
    j = json.loads(f.read_text())
    got = tuple(j.get('targets') or ())
    if not want or want != got:
        return None, f'the ledger target cells {list(want)} are not the committed cp1.json selection {list(got)}'
    if j.get('verdict') != 'PASS':
        return None, 'the committed cp1.json is not a PASS'
    return want, None


# ------------------------------------------------------------------ budget (pure, tested)
def fits(used):
    total = int(used) + CP1_EXACT + N_TEST * GAME_WORST + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'stop_each': GAME_WORST, 'hard_stop': TOTAL_HARD_STOP, 'soft_budget': BUDGET,
            'cp1_exact': CP1_EXACT}


def phase_fits(phase, charged_now):
    return {'ok': int(charged_now) <= PHASE_CAP[phase], 'charged': int(charged_now), 'cap': PHASE_CAP[phase]}


def delivered(phase, results=None):
    root, out = pathlib.Path(results or m192.RESULTS) / JOBS[phase], set()
    if root.exists():
        for d in sorted(x for x in root.iterdir() if x.is_dir() and (x / 'SHA256SUMS').exists()):
            for f in d.glob(f"{CP[phase]}/games/*_*.json"):
                p, x = f.stem.split('_')
                out.add((int(p), int(x)))
            for f in d.glob(f"{CP[phase]}/*_*.phase.json"):
                p, x = f.name.split('.')[0].split('_')
                out.add((int(p), int(x)))
    return out


def charged(phase, results=None):
    root, n = pathlib.Path(results or m192.RESULTS) / JOBS[phase], 0
    if root.exists():
        for f in root.glob(f'*/{phase}/budget_*.json'):
            n += sum(json.loads(f.read_text())['charged'].values())
    return n


def checks_passed(part, out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / f'checks_{part}.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    n = 0
    for part in ('a', 'b'):
        f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / f'checks_{part}.json'
        if f.exists():
            n += int(json.loads(f.read_text())['total_decisions'])
    return n


def local_charged(out_dir=None, tag=''):
    charged_ = {}
    for f in sorted((pathlib.Path(out_dir or OUT_DIR) / 'checks').glob(f'budget_local{tag}*.json')):
        for k, v in json.loads(f.read_text())['charged'].items():
            if k in charged_:
                raise SystemExit(f'M199: {k} charged twice')
            charged_[k] = int(v)
    return charged_


# ------------------------------------------------------------------ the verdict (pure, tested)
def final_rule(pairs, clears, all_genuine, replays_ok, per_lineage, handover_ok, guard_ok, mechanism_ok):
    ls, lr = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
    ratio = Fraction(ls, lr) if lr else Fraction(10 ** 9)
    up, lo = m176.bootstrap_upper(pairs)
    d = int(clears[MIX]) - int(clears['comparator'])
    guard = {str(p): int(v[MIX]) - int(v['comparator']) for p, v in per_lineage.items()}
    cond = {'pairs': len(pairs) == N_TEST, 'ratio': ratio <= MAX_RATIO, 'bootstrap_upper': up < MAX_UPPER, 'D': d >= MIN_D,
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'lineage_guard': all(v >= -GUARD_LOSS for v in guard.values()), 'handover_gate': bool(handover_ok), 'guard_gate': bool(guard_ok),
            'mechanism': bool(mechanism_ok)}
    v = 'FALSIFIED' if ratio >= FALS_RATIO or d <= FALS_D else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'lives_lost': {MIX: ls, 'comparator': lr}, 'ratio': ratio, 'ratio_float': float(ratio), 'bootstrap95': [float(lo), float(up)], 'D': d,
            'clears': dict(clears), 'guard_lineage_D': guard, 'conditions': cond, 'verdict': v,
            'thresholds': {'ratio': str(MAX_RATIO), 'bootstrap_upper': '< 1', 'D': MIN_D, 'lineage_guard': 'no lineage loses > 1 clear',
                           'falsified': 'ratio >= 1 or D <= -2',
                           'indeterminate_note': 'anything between SUPPORTED and FALSIFIED is INDETERMINATE and goes to the supervisor'},
            'gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}


def mechanism_gate(games, targets):
    """GATING: releases non-zero in the selected cells and ZERO everywhere else, over the counted games."""
    by_cell, outside, total = {}, {}, 0
    for g in games:
        for r in g.get('per_stage_release', []):
            for k, n in r['released_by_cell'].items():
                by_cell[k] = by_cell.get(k, 0) + int(n)
                total += int(n)
                if k not in tuple(targets):
                    outside[k] = outside.get(k, 0) + int(n)
    return {'released_by_cell': dict(sorted(by_cell.items())), 'released_outside_targets': dict(sorted(outside.items())), 'releases': total,
            'cells_with_a_release': sorted(by_cell), 'targets': list(targets),
            'pass': bool(total > 0 and not outside and set(by_cell) <= set(targets))}


# ------------------------------------------------------------------ CP2 compute
def where(out_dir, p, first):
    f = [ph for ph in ('cp2', 'rest2') if (pathlib.Path(out_dir) / EV[ph] / 'games' / f'{p}_{first}.json').exists()]
    return f[0] if len(f) == 1 else None if not f else 'twice'


def compute(out_dir, targets=None):
    od = pathlib.Path(out_dir)
    if targets is None:
        j = od / 'cp1.json'
        targets = tuple(json.loads(j.read_text()).get('targets') or ()) if j.exists() else ()
    want = heldout()
    loc = {(p, x): where(od, p, x) for p, x in want}
    if any(v in (None, 'twice') for v in loc.values()):
        return {'task': TASK_ID, 'phase': 'cp2', 'verdict': 'INCOMPLETE', 'targets': list(targets),
                'missing': [f'{p}_{x}' for (p, x), v in loc.items() if v is None],
                'twice': [f'{p}_{x}' for (p, x), v in loc.items() if v == 'twice']}
    mine = [load_rel_game(od, EV[loc[(p, x)]], p, x, targets) for p, x in want]
    comparator = m195_reference(want)
    pairs = []
    for a, b in zip(mine, comparator):
        if (a['lineage'], a['first_seed']) != (b['lineage'], b['first_seed']):
            raise RuntimeError('unpaired games')
        pairs.append((m176.deaths(a), m176.deaths(b)))
    bad, gen, clears, per, all_gen = m195._integrity(mine, comparator)
    hand = [m195.handover(g) for g in mine]
    hand_bad = [{'game': h.get('game'), 'violations': h['gate']['violations']} for h in hand if h.get('reached') and not h['gate']['pass']]
    guard_tab = {f"{g['lineage']}_{g['first_seed']}": g['per_stage_release'] for g in mine}
    guard_ok = all(all(list(r['targets']) == list(targets) and not (set(r['released_by_cell']) - set(targets)) and not any(r['box'].values())
                       and r['pinned_arm'] == m152.REF and r['pinned_cancelled'] == 0 for r in t) for t in guard_tab.values())
    mech = mechanism_gate(mine, targets)
    won = [g for g in mine if g['one_credit_clear']]
    low = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    f = od / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    v = j.get('verify_replay_by_the_game') if j else None
    rp = {'lowest_cleared_game': low, 'replay': j,
          'ok': low is None or bool(j and j['pass'] and j['game'] == f'{low[1]}_{low[0]}' and j['stages'] == len(CAPS) and v and v.get('pass'))}
    rule = final_rule(pairs, clears, all_gen, rp['ok'], per, not hand_bad, guard_ok, mech['pass'])
    by_lin = {str(p): [pr for pr, g in zip(pairs, mine) if g['lineage'] == p] for p in PARENTS}
    no87 = [pr for pr, g in zip(pairs, mine) if g['lineage'] != 48700]
    out = {'task': TASK_ID, 'phase': 'cp2', 'verdict': rule['verdict'], 'rule': rule, 'targets': list(targets), 'pairs': pairs,
           'chain_or_account_failures': bad, 'genuine': gen, 'replay': rp, 'per_lineage_clears': per,
           'where': {f'{p}_{x}': v2 for (p, x), v2 in loc.items()},
           'per_stage_child': {f"{g['lineage']}_{g['first_seed']}": [r['child'] for r in g['per_stage_child']] for g in mine},
           'guard_gate': {'pass': guard_ok, 'per_game': guard_tab}, 'mechanism': mech,
           'handover_gate': {'pass': not hand_bad, 'violations': hand_bad, 'games_reaching_stage_6': sum(h['reached'] for h in hand)},
           'gating_checks': list(GATING), 'reporting_checks': list(REPORTING),
           'report': {MIX: m176.game_report(mine), 'comparator': m176.game_report(comparator)},
           'by_stage': {MIX: m190.stage_report(mine), 'comparator': m190.stage_report(comparator)},
           'bombs_by_source': {MIX: m190.bombs_by_source(mine), 'comparator': m190.bombs_by_source(comparator)},
           'decisions': {MIX: sum(g['decisions'] for g in mine), 'comparator_m195': sum(g['decisions'] for g in comparator)}}
    out['report_only'] = {'per_lineage_ratio': m178.per_lineage_ratios(by_lin),
                          'without_48700': {'pairs': len(no87), 'ratio': float(Fraction(sum(x[0] for x in no87), sum(x[1] for x in no87))) if no87 else None},
                          'release_table': release_report(mine),
                          'm195_committed_result': m195_result()}
    return out


def release_report(games):
    by_stage, by_cell, by_stock = {}, {}, {}
    for g in games:
        for r in g.get('per_stage_release', []):
            k = str(r['stage'])
            t = by_stage.setdefault(k, {'child': r['child'], 'alive_requests': 0, 'cancelled': 0, 'released': 0, 'not_alive_requests': 0,
                                        'bombs_while_alive': 0, 'boss_active_decisions': 0})
            for f, q in (('alive_requests', 'alive_requests'), ('cancelled', 'cancelled'), ('released', 'released'),
                         ('not_alive_requests', 'not_alive_requests'), ('bombs_while_alive', 'bombs_executed_while_alive'),
                         ('boss_active_decisions', 'boss_active_decisions')):
                t[f] += int(r[q])
            for c, n in r['released_by_cell'].items():
                by_cell[c] = by_cell.get(c, 0) + int(n)
            for s, n in r['released_by_stock'].items():
                by_stock[s] = by_stock.get(s, 0) + int(n)
    return {'by_stage': by_stage, 'released_by_cell': dict(sorted(by_cell.items())),
            'released_by_stock': dict(sorted(by_stock.items(), key=lambda kv: int(kv[0]))),
            'total_released': sum(by_cell.values()), 'total_cancelled': sum(t['cancelled'] for t in by_stage.values())}


# ------------------------------------------------------------------ children
def cmd_game(a):
    """Child: one whole game of this task's composition, with the release guard at this game's target set."""
    if a.who not in (MIX, IDREL):
        sys.exit('M199: only the counted arm and the identity arm play')
    if a.check:
        _TARGETS['t'] = tuple(PLUMB_TARGETS)                                  # PART B's plumbing set, on a pipeline seed; never a counted game
    else:
        t, why = counted_targets()
        if t is None:
            sys.exit(f'M199: no counted target set ({why})')
        _TARGETS['t'] = tuple(t)
    rebind(a.who)
    return g61.cmd_game(a)


def cmd_replay(a):
    """Child: the pinned replay of one committed WGDB game, with M200's read-only boss observer attached (CP1), or of one of this arm's own games."""
    if not a.no_observer:
        m200.install_observer(a.out_prefix)
    rebind(MIX)
    return g61.cmd_replay(a)


def replay_one(bud, m93, key, p, first, out, library, resource_path, timeout, game=None):
    pre = pathlib.Path(out) / f'{p}_{first}'
    pre.parent.mkdir(parents=True, exist_ok=True)
    if pathlib.Path(f'{pre}.json').exists() and pathlib.Path(f'{pre}.phase.json').exists():
        return
    if not bud.reserve(key, GAME_WORST):
        raise RuntimeError(f'hard stop at {key}')
    g = m195_game_path(p, first) if game is None else game
    rc, wall = m93._run(ME + ['replay', '--library', library, '--resource-path', resource_path, '--game', str(g), '--out-prefix', str(pre)],
                        f'{pre}.log', timeout=timeout)
    n = json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0 and pathlib.Path(f'{pre}.json').exists() else GAME_WORST
    bud.settle(key, n, {'job': key, 'rc': rc, 'wall_s': wall})
    if rc != 0:
        raise RuntimeError(f'{key} rc {rc}')
    pathlib.Path(f'{pre}.log').unlink(missing_ok=True)


# ------------------------------------------------------------------ the local step-0 parts
def cmd_local_a(a):
    """PART A: one observed replay of M195's committed WGDB game 48500 / 173192, locally."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    tag = f'_{a.budget_tag}' if a.budget_tag else ''
    bud = m93.Budget(out / f'budget_locala{tag}.json', CHECKS_A_LIMIT)
    _, p, first = ID_GAME
    replay_one(bud, m93, f'step0a_replay_{p}_{first}{tag}', p, first, out / 'replay', a.library, a.resource_path, g61.GAME_TIMEOUT_S)
    return 0


def cmd_local_b(a):
    """PART B: one local `wgdbt` pipeline whole game 48600 / 190724 with the PLUMBING target set, plus its open-loop replay."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    tag = f'_{a.budget_tag}' if a.budget_tag else ''
    bud = m93.Budget(out / f'budget_localb{tag}.json', CHECKS_B_LIMIT)
    gpi = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    lib = ['--library', a.game_library, '--resource-path', a.game_resource_path]
    if not pathlib.Path(f'{gpi}.json').exists():
        m190.run_checked(bud, m93, f'pipeline_wgdbt{tag}', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0),
                                                                 '--diff', DIFF, '--first', str(PIPE_FIRST[DIFF]), '--who', MIX, '--check'],
                         gpi, GAME_WORST, g61.GAME_TIMEOUT_S)
    if not (out / 'replay_b.json').exists():
        n = json.loads(pathlib.Path(f'{gpi}.json').read_text())['decisions']
        m190.run_checked(bud, m93, f'pipeline_replay{tag}', ME + ['replay', *lib, '--game', str(gpi), '--out-prefix', str(out / 'replay_b'),
                                                                  '--no-observer'], out / 'replay_b', n, g61.GAME_TIMEOUT_S)
    return 0


def cmd_step0_a(a):
    """PART A's gate -> checks/checks_a.json. Every condition gates CP1."""
    od = pathlib.Path(a.out_dir)
    out = od / 'checks'
    _, p, first = ID_GAME
    pre = out / 'replay' / f'{p}_{first}'
    res = {'task': TASK_ID, 'part': 'a', 'pins': {**PIN, **m195.PIN, **m192.PIN}, 'driver': {'m199_phase_release.py': fec.sha256(__file__)},
           'library_sha256': fec.sha256(a.library), 'step0_game': [p, first],
           'stopping_condition': {
               'question': 'can the Bomb layer read BossState at DECISION TIME in live play without editing a pinned file (taisei_ffi.py, env.py, the sim '
                           'patch, the workflow pinned library, full_stack.py)?',
               'answer': 'yes',
               'how': 'native_rl.env.TaiseiEnv._observe(snapshot) is called with the FFI snapshot on every reset and step and returns the observation the '
                      'policy and the Bomb guard see on the NEXT decision (step() sets self.prev = after and returns self._observe(after)), so a read-only '
                      'subclass overriding _observe sees exactly the state of the decision about to be taken; the pinned M97 observer overrides that same '
                      'method and reads st.boss.phase_index / spell_captured out of the same struct and is installed in every one of these games already; '
                      'm98.cmd_episode builds the env by rebinding the module attribute native_rl.torch_ppo.TaiseiEnv, so a subclass installed before it stays '
                      'in the MRO; and m152.install_hold -- the one pinned call both children reach on every stage, where M194 own guard already sits -- is '
                      'where this file installs the subclass and its guard.',
               'pinned_file_edited': False, 'heuristic_from_bullet_patterns': False, 'timer_proxy': False,
               'per_decision_assertions_that_fail_closed': ['box.logical_frame == obs.logical_frame', 'box.active == obs.boss[0]',
                                                            'box.phase_type == obs.boss[4] while the boss is active']},
           'seed_scan': seed_scan(), 'fitting_matches_m200': fitting_matches_m200(),
           'gating_checks': list(CP1_GATING), 'cp2_gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}
    phase = json.loads(pathlib.Path(f'{pre}.phase.json').read_text())
    replay = json.loads(pathlib.Path(f'{pre}.json').read_text())
    game = m195_committed_game(p, first)
    bombs, obs97 = read_bombs(p, first)
    res['replay_gate'] = m200.replay_gates(replay, game, phase)
    c = game_cells(phase, game, bombs)
    res['cells'] = {k: {**v, 'rate_per_10k': str(rate(v['fatal'], v['frames']))} for k, v in sorted(c['cell_table'].items())}
    res['measure'] = {k: v for k, v in c.items() if k != 'cell_table'}
    res['unexplained'] = m200.unexplained_of(game)
    res['models'] = stage_models(p, first)
    man = m195_manifest()
    res['manifest'] = {f'{q}_{x}': m195_manifest_ok(q, x, man) for q, x in fitting()}
    res['cp1_exact'] = cp1_exact_committed()
    res['charged'] = local_charged(a.out_dir, 'a')
    res['total_decisions'] = sum(res['charged'].values())
    res['phase_caps'] = {'step0': {'ok': res['total_decisions'] <= CHECKS_A_LIMIT, 'charged': res['total_decisions'], 'cap': CHECKS_A_LIMIT},
                         'cp1': phase_fits('cp1', CP1_EXACT), 'cp2': phase_fits('cp2', 0)}      # RULING 1: the phase caps are what bind
    res['phase_caps']['ok'] = all(v['ok'] for k, v in res['phase_caps'].items() if k != 'ok')
    per_stage_steps = all(int(s['decisions']) == int(r['decisions']) for s, r in
                          zip(sorted(phase['stages'], key=lambda z: int(z['stage'])), sorted(game['stages'], key=lambda z: int(z['stage']))))
    per_stage_deaths = all(int(m200.stage_hits(r, bombs[int(r['stage'])])['deaths']) == int(r['end']['deaths']) - int(r['start']['deaths'])
                           for r in game['stages'])
    first_frame = all(int(s['first_boss_active_logical_frame']) == int(obs97[int(s['stage'])]['boss_first_active_frame']) for s in phase['stages'])
    res['first_boss_active_frames'] = {str(int(s['stage'])): [s['first_boss_active_logical_frame'],
                                                              obs97[int(s['stage'])]['boss_first_active_frame']] for s in phase['stages']}
    res['conditions'] = {
        'a1_digest_equal': bool(res['replay_gate']['digest_equal']),
        'a2_decisions_and_per_stage_equal': bool(res['replay_gate']['decisions_equal'] and per_stage_steps and per_stage_deaths),
        'a3_unexplained_empty_and_balance_clean': bool(not res['unexplained'] and res['replay_gate']['balance_clean']),
        'a4_boss_active_frames_every_stage': all(int(s['boss_active_frames']) > 0 for s in phase['stages']) and len(phase['stages']) == len(game['stages']),
        'a5_every_fatal_hit_attributed': bool(c['every_fatal_hit_attributed']) and not c['problems'],
        'a6_timeline_partitions_the_stage': all(bool(s.get('cover_ok')) and bool(s.get('frame_offset_ok', True)) for s in phase['stages']),
        'a7_m97obs_first_boss_frame_equal': bool(first_frame),
        'a8_seed_scan': res['seed_scan']['no_use'],                  # RULING 2 (T-20261128-668): the NO-USE conditions gate, `free` is reported beside them
        'a9_models_and_fitting_manifest': bool(res['models']['pass']) and all(v['pass'] for v in res['manifest'].values()),
        'a10_fitting_set_is_m200s': bool(res['fitting_matches_m200']['equal']),
        'a11_cp1_exact_matches_committed': bool(res['cp1_exact']['equal'] and res['cp1_exact']['inside_cp1_cap']),
        'a12_budget': res['total_decisions'] <= CHECKS_A_LIMIT and res['phase_caps']['ok']}
    res['fits'] = {**fits(res['total_decisions']), 'gating': False,
                   'why_report_only': 'RULING 1 (T-20261128-668): the PHASE CAPS gate and a phase whose charged total would pass its cap is INCOMPLETE rather '
                                      'than cut, so the all-36-stopped hypothetical is reported, not gating.'}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks_a.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'conditions': res['conditions'], 'decisions': res['total_decisions'],
                      'measure': res['measure'], 'first_boss_active_frames': res['first_boss_active_frames']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def cmd_step0_b(a):
    """PART B's gate -> checks/checks_b.json. Every condition gates CP2."""
    od = pathlib.Path(a.out_dir)
    out = od / 'checks'
    res = {'task': TASK_ID, 'part': 'b', 'driver': {'m199_phase_release.py': fec.sha256(__file__)},
           'game_library_sha256': fec.sha256(a.game_library), 'plumbing_targets': list(PLUMB_TARGETS),
           'plumbing_note': 'PART B only, on the pipeline start 48600 / 190724: these are M200 own top three cells under the same frozen rule applied to its '
                            'committed exposure.json, used to prove the plumbing. They are NEVER a counted target set; cmd_runner refuses a counted game whose '
                            'target set is not the committed cp1.json selection.'}
    rebind(MIX)
    g = load_rel_game(out, 'pipeline', P0, PIPE_FIRST[DIFF], PLUMB_TARGETS, MIX)
    rp = json.loads((out / 'replay_b.json').read_text())
    f = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')},
                       'chain': g61.chain_ok(g), 'balance': g61.balance(g['stages']),
                       'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                       'genuine_game': g61.genuine_game(g) if g['one_credit_clear'] else None, 'switches': [r['switches'] for r in g['stages']],
                       'per_stage_child': g['per_stage_child'], 'per_stage_release': g['per_stage_release'], 'handover': m195.handover(g),
                       'layers': m167.layer_restarts(g, lambda r: g61.stage_prefix(out, 'pipeline', r['row'], P0, r['seed'])),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    res['mechanism'] = mechanism_gate([g], PLUMB_TARGETS)
    res['charged'] = local_charged(a.out_dir, 'b')
    res['total_decisions'] = sum(res['charged'].values())
    res['step0_total_a_and_b'] = {'charged': sum(local_charged(a.out_dir, 'a').values()) + res['total_decisions'], 'limit': CHECKS_LIMIT, 'gating': False,
                                  'note': "RULING 1 (T-20261128-668) raised the step-0 total to 700,000; reported here beside b10_budget's own 600,000 limit."}
    stack = switches()
    early = [r for r in pl['per_stage_release'] if int(r['stage']) not in LATE_STAGES]
    late = [r for r in pl['per_stage_release'] if int(r['stage']) in LATE_STAGES]
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q[0] for q in pl['genuine_clears']) and pl['replay']['pass']
               and pl['verify_replay_by_the_game']['pass'] and not any(pl['unexplained_invulnerability']) and len(pl['stages']) == len(CAPS)
               and all(s == stack for s in pl['switches']) and all(r['model_is_committed'] for r in pl['per_stage_child'])
               and [r['child'] for r in pl['per_stage_child']] == [child_of(MIX, k) for k in sorted(CAPS)]
               and all(q['aim_observations'] == q['decisions'] + 1 for q in pl['layers']))
    res['conditions'] = {
        'b1_pipeline_game_clean': bool(ok_pipe),
        'b2_guard_reaches_both_children': {r['child'] for r in pl['per_stage_release']} == {MOVE, SAFE} and len(pl['per_stage_release']) == len(CAPS),
        'b3_early_stages_cancel_everything_alive': all(int(r['released']) == 0 and int(r['cancelled']) == int(r['alive_requests']) for r in early),
        'b4_a_release_fired_in_a_selected_cell_at_stock_2_or_more': (sum(int(r['released']) for r in late) > 0
                                                                     and all(int(s) >= MIN_STOCK for r in late for s in r['released_by_stock'])),
        'b5_no_release_outside_the_selected_cells': bool(res['mechanism']['pass']),
        'b6_released_equals_bombs_executed_while_alive': sum(int(r['released']) for r in pl['per_stage_release']) == sum(
            int(r['bombs_executed_while_alive']) for r in pl['per_stage_release']),
        'b7_box_assertions_hold_everywhere': not any(v for r in pl['per_stage_release'] for v in r['box'].values()),
        'b8_pinned_layer_is_ref_with_nothing_cancelled': all(r['pinned_arm'] == m152.REF and r['pinned_cancelled'] == 0 for r in pl['per_stage_release']),
        'b9_handover_gate': pl['handover']['gate']['pass'] is True,
        'b10_budget': res['total_decisions'] <= CHECKS_B_LIMIT}
    res['pass'] = all(bool(v) for v in res['conditions'].values())
    (out / 'checks_b.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'conditions': res['conditions'], 'decisions': res['total_decisions'],
                      'per_stage_release': pl['per_stage_release'], 'mechanism': res['mechanism'], 'handover': pl['handover'].get('gate')},
                     default=str, indent=1))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the counted phases (runner)
def cmd_runner(a, phase):
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    evs = m112._events()
    if m112.prereg_id(evs) is None:
        sys.exit('M199 needs its preregistration')
    base = REST_OF.get(phase, phase)
    if int(a.hard_stop) != GAME_WORST:
        sys.exit("M199: every shard runs one game and its stop is that game's own worst case")
    if base == 'cp1':
        if not checks_passed('a'):
            sys.exit('M199 CP1 needs passing step-0 Part A checks')
        games = shard_games('cp1', a.shard)
        man = m195_manifest()
        for p, first in games:
            if not m195_manifest_ok(p, first, man)['pass']:
                sys.exit(f'M199: the committed WGDB game {p}_{first} does not verify against M195 SHA256SUMS')
        out = pathlib.Path(a.out_dir) / 'cp1'
        lib, res = g61.game_library(a)                                        # the WHOLE-GAME library (standing rule 3)
        bud = m93.Budget(out / f'budget_cp1_{a.shard}.json', int(a.hard_stop))
        t0 = time.time()
        errs = m93.pool_run([lambda s=s: replay_one(bud, m93, f'replay_{s[0]}_{s[1]}', s[0], s[1], pathlib.Path(a.out_dir) / CP['cp1'], lib, res,
                                                    g61.GAME_TIMEOUT_S) for s in games], a.nproc)
        (pathlib.Path(a.out_dir) / 'cp1_summary.json').write_text(json.dumps(
            {'shard': int(a.shard), 'games': [list(s) for s in games], 'errors': errs, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop),
             'library_sha256': fec.sha256(lib), 'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
        if errs:
            sys.exit(f'M199 CP1 shard {a.shard}: {errs}')
        return 0
    if not (checks_passed('a') and checks_passed('b')):
        sys.exit('M199 CP2 needs passing step-0 Part A and Part B checks')
    targets, why = counted_targets(evs)
    if targets is None:
        sys.exit(f'M199 CP2 needs its target cells ({why})')
    for p in PARENTS:
        for w in (MOVE, SAFE):
            if committed_sha_of(p, w) != fec.sha256(model_path_of(p, w)):
                sys.exit(f'M199: the {w} model of {p} is not the committed one')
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
        {'shard': a.shard, 'games': games, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop), 'targets': list(targets),
         'library_sha256': fec.sha256(lib), 'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    return 1 if errs else 0


def cmd_stops(a):
    phase = a.phase
    games = phase_games(phase)
    r = {'phase': phase, 'job_id': JOBS[phase], 'shards': {f'{phase}-s{i}': [list(g), GAME_WORST] for i, g in enumerate(games)},
         'stop_each': GAME_WORST, 'games': len(games), 'fits': fits(used_before(a.out_dir) if checks_passed('a', a.out_dir) else 0),
         'phase_cap': PHASE_CAP[phase], 'charged_so_far': charged(phase, a.results_dir)}
    r['ok'] = bool(r['fits']['ok'])
    print(json.dumps(r, indent=1, default=str))
    return 0 if r['ok'] else 1


def cmd_rest_stops(a):
    base = a.phase
    have = delivered(base, a.results_dir)
    miss = [g for g in phase_games(base) if g not in have]
    ph = 'rest2'
    r = {'phase': base, 'rest_job': JOBS[ph], 'delivered': len(have), 'missing': [list(m) for m in miss],
         'shards': {f'{ph}-s{i}': [list(g), GAME_WORST] for i, g in enumerate(miss)}, 'stop_each': GAME_WORST,
         'charged_so_far': charged(base, a.results_dir) + charged(ph, a.results_dir), 'cap': PHASE_CAP[base]}
    r['ok'] = bool(miss) and r['charged_so_far'] + len(miss) * GAME_WORST <= TOTAL_HARD_STOP
    print(json.dumps(r, indent=1, default=str))
    return 0 if r['ok'] else 1


# ------------------------------------------------------------------ collect
def cmd_collect(a):
    m93, od = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    runners = {}
    for ph in (('cp1',) if a.phase == 'cp1' else ('cp2', 'rest2')):
        root = pathlib.Path(a.results_dir) / JOBS[ph]
        if root.exists():
            _, runners[ph] = fec.collect_outputs(root, ph, od / ph)
            if (od / ph / 'budget.json').exists():
                (od / ph / 'budget.json').replace(od / f'budget_{ph}.json')
    if a.phase == 'cp1':
        r = cp1_measure(od)
        r['runners'] = runners
        r['phase_charged'] = {'cp1': charged('cp1', a.results_dir)}
        r['phase_fits'] = {'cp1': phase_fits('cp1', r['phase_charged']['cp1'])}
        r['total_decisions'] = used_before(a.out_dir) + r['phase_charged']['cp1']
        (od / 'cp1.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
        print(json.dumps({k: r.get(k) for k in ('verdict', 'conditions', 'targets', 'enough_cells', 'ranked_qualifying', 'fatal_hits',
                                                'late_boss_side_fatal_hits', 'missing', 'total_decisions', 'phase_charged')}, default=str, indent=1))
        return 0
    targets, why = counted_targets(out_dir=a.out_dir)
    if targets is None:
        sys.exit(f'M199 collect: {why}')
    r = compute(od, targets)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1, default=str))
        sys.exit('M199 cp2 games incomplete')
    games_charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_cp2*.json'))
    games_charged += sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_rest*.json'))
    x = r['replay']
    if x['lowest_cleared_game'] is not None and not (od / 'replay.json').exists():
        if used_before(a.out_dir) + games_charged + GAME_WORST > TOTAL_HARD_STOP:
            sys.exit('M199: the replay could pass the hard stop')
        first, p = x['lowest_cleared_game']
        rebind(MIX)
        game = od / EV[r['where'][f'{p}_{first}']] / 'games' / f'{p}_{first}'
        rc, _ = m93._run(ME + ['replay', '--library', a.game_library, '--resource-path', a.game_resource_path, '--game', str(game),
                               '--out-prefix', str(od / 'replay'), '--no-observer'], str(od / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (od / 'replay.log').unlink(missing_ok=True)
        f = od / 'replay.json'
        j = json.loads(f.read_text())
        j['verify_replay_by_the_game'] = g61.verify_tsr(a.taisei_exe, f'{game}.tsr', a.game_resource_path, od / 'storage.tmp')
        f.write_text(json.dumps(j, sort_keys=True, default=str) + '\n')
        r = compute(od, targets)
    r['runners'] = runners
    r['replay_decisions'] = json.loads((od / 'replay.json').read_text())['steps'] if (od / 'replay.json').exists() else 0
    r['total_decisions'] = used_before(a.out_dir) + charged('cp1', a.results_dir) + games_charged + r['replay_decisions']
    r['phase_charged'] = {ph: charged(ph, a.results_dir) for ph in ('cp1', 'cp2', 'rest2')}
    r['phase_fits'] = {'cp1': phase_fits('cp1', r['phase_charged']['cp1']),
                       'cp2': phase_fits('cp2', r['phase_charged']['cp2'] + r['phase_charged']['rest2'])}
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'rule', 'targets', 'mechanism', 'per_lineage_clears', 'chain_or_account_failures', 'handover_gate',
                                            'by_stage', 'total_decisions', 'phase_charged')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    od = pathlib.Path(a.out_dir)
    if a.phase == 'cp1':
        r, prev = cp1_measure(od), json.loads((od / 'cp1.json').read_text())
        keys = ('verdict', 'conditions', 'targets', 'enough_cells', 'ranked_qualifying', 'cells', 'per_game', 'gate')
    else:
        targets, _ = counted_targets(out_dir=a.out_dir)
        r, prev = compute(od, targets), json.loads((od / 'result.json').read_text())
        keys = ('verdict', 'rule', 'targets', 'pairs', 'mechanism', 'guard_gate', 'per_lineage_clears', 'chain_or_account_failures', 'handover_gate',
                'per_stage_child', 'by_stage', 'report_only', 'gating_checks', 'reporting_checks')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r.get('verdict'), f'{a.phase}_reproduced': same}))
    return 0 if same else 1


def cmd_cells(a):
    """Print the frozen rule's selection from the committed cp1.json (what the target-cells ledger event must carry)."""
    j = json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
    cells = {k: {kk: v[kk] for kk in ('stage', 'role', 'attack_index', 'fatal', 'saved', 'frames', 'spell_active_frames', 'phase_type',
                                      'phase_type_name', 'spell_id', 'spell')} for k, v in j['cells'].items()}
    targets, ranked, enough = select_targets(cells)
    print(json.dumps({'targets': list(targets), 'enough_cells': enough, 'committed_targets': j.get('targets'),
                      'agrees_with_committed': list(targets) == list(j.get('targets') or []),
                      'ranked': [{k: (str(v) if isinstance(v, Fraction) else v) for k, v in c.items()} for c in ranked],
                      'rule': {'top_n': TOP_N, 'min_fatal': MIN_FATAL, 'min_frames': MIN_FRAMES, 'late_stages': list(LATE_STAGES),
                               'rank_by': 'fatal hits per 10,000 exposure frames (exact Fraction)',
                               'ties': 'raw fatal count, then lower stage, then lower attack index'}}, default=str, indent=1))
    return 0 if enough else 1


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m199-cp1', 'm199-cp2', 'm199-rest2'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'replay', 'local-a', 'local-b', 'step0-a', 'step0-b', 'collect', 'recompute', 'stops', 'rest-stops',
                                        'cells', 'seed-scan')}
    for n in ('game', 'replay', 'local-a', 'step0-a'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local-b', 'step0-b', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
    for n in ('step0-b', 'collect'):
        s[n].add_argument('--taisei-exe', required=True)
    for n in ('local-a', 'local-b'):
        s[n].add_argument('--nproc', type=int, default=2)
        s[n].add_argument('--budget-tag', default='')
    for n in ('game', 'local-a', 'local-b', 'step0-a', 'step0-b', 'collect', 'recompute', 'stops', 'rest-stops', 'cells'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    for n in ('collect', 'stops', 'rest-stops'):
        s[n].add_argument('--results-dir', default=str(m192.RESULTS))
    for n in ('collect', 'recompute'):
        s[n].add_argument('--phase', default='cp2', choices=('cp1', 'cp2'))
    for n in ('stops', 'rest-stops'):
        s[n].add_argument('--phase', default='cp2', choices=('cp1', 'cp2'))
    s['game'].add_argument('--cp', default=CP['cp2'])
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=MIX, choices=(MIX, IDREL))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    s['replay'].add_argument('--no-observer', action='store_true')
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['no_use'] else 1                                        # RULING 2 (T-20261128-668): the no-use conditions; `free` is printed beside them
    if a.mode == 'replay':
        return cmd_replay(a)
    return {'game': cmd_game, 'local-a': cmd_local_a, 'local-b': cmd_local_b, 'step0-a': cmd_step0_a, 'step0-b': cmd_step0_b, 'collect': cmd_collect,
            'recompute': cmd_recompute, 'stops': cmd_stops, 'rest-stops': cmd_rest_stops, 'cells': cmd_cells,
            'm199-cp1': lambda x: cmd_runner(x, 'cp1'), 'm199-cp2': lambda x: cmd_runner(x, 'cp2'),
            'm199-rest2': lambda x: cmd_runner(x, 'rest2')}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
