#!/usr/bin/env python3
"""M200 (lane A, NEW, report-only, REPLAY ONLY): the boss-phase / spell-card hit instrument.

Brief claude/taisei-rsi-worker-brief-20261225.md, LANE A (supervisor Cycle 170).
H200: the fatal hits in Stages 5-6 are concentrated in a small number of boss attack phases, so a phase-targeted successor (M199) has a real target.
WHY: M196 (T-20261128-654) established that 319 of M192's 339 lost lives are lost at a boss (S3 53/53, S5 104/108, S6 144/154) and M195's CP0 (T-20261128-658)
then showed that cancelling the whole alive-Bomb economy wins its lives in Stages 3-4 (25 of 39) and barely touches Stages 5-6 (12 of 39) although those hold 116
of the remaining 135. Both point at late-game HITS as the binding lever. But M199 cannot be AIMED: the committed records carry only
`m97obs.boss_first_active_frame` -- the first frame ANY boss (midboss included) was active -- so midboss and boss cannot be told apart, let alone one attack from
another (M196 says so itself, and records it as a finding). M200 is the instrument that closes that gap. It costs no new game.

READ-ONLY OBSERVER ON AN OPEN-LOOP REPLAY, so the games cannot change. No new game is played: every decision of this task is a replay of one of M192's own
committed MIX games (T-20261128-650, the project's verified best whole game), with a read-only boss observer attached. The observer is the PINNED
pickup_meter.make_meter_env (M70's read-only subclass factory, M198's now-proven pattern) over native_rl.env.TaiseiEnv; this file adds only a boss-phase
accumulator. The pinned replay loop (m161_one_credit.cmd_replay, reached through M192's own `replay` mode) is called unchanged, and DIGEST-EQUALITY of the replay
to the committed game is a GATE, not an assumption. No pinned file is edited.

STOPPING CONDITION (the brief's, to be answered FIRST): ANSWERED -- boss, attack and spell-card state is observable with NO pinned-file edit.
  The pinned `native_rl.taisei_ffi.BossState` -- part of the simulator ABI, reconstructed by patch 0001 `snapshot_boss()` -- already carries `active`,
  `phase_index`, `phase_type`, `attack_id`, `spell_id`, `spell_active`, `phase_start_frame`, `phase_end_frame`, `phase_timeout_frames`,
  `remaining_timeout_frames`, `spell_failed`, `spell_captured`, `hp` and `max_hp`, and `native_rl.env.TaiseiEnv` already keeps the whole snapshot in `self.prev`.
  `pickup_meter.make_meter_env` subclasses the env class and feeds every (pre, post) snapshot pair to a meter AFTER `super().step(action)` returns, changing
  nothing; `m161.cmd_replay` imports `TaiseiEnv` from the module at call time, so rebinding the module attribute is enough. The pinned M97 observer
  (m97_s3_clear_confirm.make_obs_class) reads `st.boss.phase_index` and `st.boss.spell_captured` from exactly the same struct and is the precedent.
  No hook, no layer, no edit, and no heuristic reconstructed from bullet patterns.

WHAT A CELL IS. The brief's cell is `(stage, boss|midboss|none, attack index, spell?)`. Within one stage the boss's own attack array fixes `phase_type` and
`spell_id` for a given (role, attack index), so the 4-tuple collapses to the 3-tuple `(stage, role, attack_index)` and the spell flag is carried beside it
(asserted per stage: `cell_spell_consistent`). Roles come from the Boss OBJECT lifecycle, not from a guess: `snapshot_boss` sets `active = 1` exactly while
`global.boss` is non-NULL, so a stage's boss-active frames fall into contiguous RUNS separated by stretches with no boss at all. The run index within the stage
names the role -- run 0 = `midboss`, run 1 = `boss`, run k >= 2 = `boss<k>` -- and the number of runs per stage is REPORTED so the labelling can be checked
(Taisei's stages 1-6 each have one midboss and one boss; the attack counts corroborate it: a midboss carries 2-3 attacks, the Stage 6 boss 17).
  `phase_type` = the game's own AttackType + 1 (patch 0001 `snapshot_boss`): 1 = AT_Normal, 2 = AT_Move, 3 = AT_Spellcard, 4 = AT_SurvivalSpell, 5 = AT_ExtraSpell,
  0 = no current attack (src/boss.h:42-50, ATTACK_IS_SPELL = {Spellcard, SurvivalSpell, ExtraSpell}). An attack is a SPELL iff its phase_type is in {3, 4, 5};
  `spell_active` (the game's own ATTACK_IS_SPELL && attack_is_active) and `spell_id` (the difficulty's idmap entry, 65535 = no spell info) are recorded beside it
  and are expected to agree -- reported, never gating.

WHAT A FATAL HIT IS -- M196's definitions exactly, over the COMMITTED records, so nothing is re-derived:
  * HIT        = an alive->not-alive transition: `bomb.json: life_losses[] = {step, stock_before, bomb_active_before}`.
  * SAVED hit  = a Bomb requested while NOT alive, confirmed within the native death-bomb window (12 frames), that leaves the player alive (m150.hit_anatomy's
                 rule, reimplemented pure here as M196 reimplemented it). A saved hit costs a Bomb, not a life.
  * FREE hit   = an unsaved hit the engine never charged, in the stage's closing tail: the stage's unsaved hits exceed `end.deaths - start.deaths` by k and the
                 last k of them are dropped (M196 measured that every such hit in these games is the last unsaved hit of a cleared Stage 3 at fraction >= 0.98).
  * FATAL HIT  = LOST LIFE = an unsaved hit that is not free. This file attributes fatal hits (gating) and saved hits (reported) to cells.
The observer supplies only WHERE each step was in the boss timeline; the hits themselves come from M192's own committed per-stage records.

TEST (CP1, the same 12 games M198 replayed -- the lowest four starts of each lineage -- so supply and phase data sit on one panel).
  SUPPORTED   -- all 12 games digest-equal, every fatal hit attributed, and the top 3 `(stage, role, attack_index)` cells hold >= 25 % of Stage 5 + Stage 6
                 boss-side fatal hits -> the instrument is usable and M199 has a target.
  FALSIFIED   -- the gate is clean and the top 3 cells hold < 10 % -> the hits are spread too evenly for phase targeting to have purchase.
  10-25 %     -> INDETERMINATE (the supervisor rules).
  Any game not digest-equal -> INDETERMINATE whatever the counts say (M198's rule).
  Boss-side = a boss (midboss or boss) was active at the hit; `none` is a legitimate cell and is reported, never counted in the share's numerator or denominator.
MECHANISM CHECK (REPORT, not GATE): the observer's per-stage fatal-hit totals over the twelve games agree with M192's committed per-stage life counts restricted
  to those games (`by_stage.lives_lost` of M192's own result.json is over all 48, so the restriction is recomputed from the same committed records), and the
  boss-side share is compared with M196's 319/339 and M197's boss-side shares.
STEP 0 (local, one game 48500/173192), every condition a GATE -- the brief's six, in its own order, plus four this file adds (strictly stricter, disclosed):
  1. the replay's decision count equals M192's committed count for that game, and every per-stage death count and step count equals the committed game's;
  2. `unexplained` empty and M161's balance clean;
  3. boss-active frames > 0 in EVERY stage (a silently-null hook cannot pass as "no boss anywhere");
  4. >= 2 distinct boss attack indices observed in Stage 6;
  5. every fatal hit in that game is attributed to exactly one cell (`none` is legitimate; no hit may be left unattributed);
  6. step-0 spend <= 450,000 (two charged failed attempts at the 150,090 worst case fit, so a crash is not a budget deviation).
  Added by this file: (7) the observed first boss-active logical frame of every stage EQUALS the committed `m97obs.boss_first_active_frame` of that stage -- the
  sharpest available proof that the observer sees the same boss the committed records saw; (8) the per-stage timeline partitions [0, decisions] exactly once, so
  "attributed to exactly one cell" is a property of the record and not of the lookup; (9) the strict seed scan of 190718-190723; (10) the model gate and M192's
  own SHA256SUMS over all 12 panel games (M198's (e)).
BUDGET: step 0 <= 450,000 + CP1 <= 1,450,000; soft 1,750,000, hard 2,100,000. Every shard replays ONE game with its own worst case as its stop (150,090,
  `label_procs` 1), so no replay can be refused. A failed attempt that reached the simulator is charged its own worst case (T-20261128-538); a crash before the
  library loads is charged zero with its logs committed (M195's attempt 0, M198's CP1 run 1).
  ONE BUDGET DISCLOSURE, written before the preregistration and before any counted decision: an open-loop replay's decision count is FIXED by the committed game,
  so CP1's charge is known exactly ex ante -- the sum of the twelve committed games' own counts, CP1_EXACT = 1,255,354 (M198 charged exactly that on this panel),
  which is inside the brief's 1,450,000. The shard STOP stays the game's own worst case (150,090, standing rule 2), and that is 45,012 more than the longest of
  the twelve games, so the hypothetical of all twelve stopping at once (450,000 + 1,801,080 = 2,251,080) would exceed the 2,100,000 hard stop. The budget is
  therefore read against the exact charge and `fits` reports how many FAILED replays the hard stop still absorbs (9 at step 0's full allowance). Nothing is
  relaxed: if more than that failed, the task stops and wakes the supervisor rather than exceeding the hard stop, and `cp1_exact_matches_committed` is a step-0
  GATE so the figure cannot drift from the committed games.
SEEDS: replays of M192's committed Lunatic starts 173192-173287 (evaluation only, re-used on purpose, NO new evaluation block) + pipelines 190718-190723, scanned
  strictly and claimed so the other lane cannot take them. No dev seed, no sealed seed, no training.
M198's TWO PINNED LESSONS ARE HONOURED: `cmd_runner` builds the WHOLE-GAME library with g61.game_library(a) (the workflow's pinned library has no
  taisei_sim_next_stage and M198's first CP1 run died in 0.3 s on all twelve shards for exactly this), and no `git stash --include-untracked` is run at any time.
M200 IS THE INSTRUMENT ONLY: it builds no policy, no reward term, no pickup layer and no part of M199.
Modes: replay (child), local, step0, m200-cp1 (runner entry), stops, seed-scan, collect, recompute."""
from __future__ import annotations

import argparse
import collections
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
       'pickup_meter.py': 'dfb37ae84a161aa71659dd1542ab6da8b10be9a9c8bbaf81b76cd8899d635b07',
       'whole_game.py': '7f9f08579156653211e68cbdb776146eb4d0590b2e104d41974847e15689d785',
       'm161_one_credit.py': '0df24aa7e321267566bc07dcf3644b1cd1d487706cd59c692d2227cf6918ca40'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M200: the pinned {_f} differs')
import m192_mix_stage_policy as m192  # noqa: E402  (pins M190 / M178 / M176 / M167 / M173 itself)
import pickup_meter as pm  # noqa: E402

g61, wg, fec, m112, m150, m93m = m192.g61, m192.wg, m192.fec, m192.m112, m192.m150, m192.m98
TASK_ID, PREREG_MARK = 'M200', 'M200 preregistration'
OUT_DIR = HERE / 'evidence' / 'm200_boss_phase_20261225'
M192_OUT = m192.OUT_DIR
RESULTS = m192.RESULTS
DIFF = m192.DIFF
PARENTS = list(m192.PARENTS)
FIRSTS = m192.FIRST[DIFF][:4]                                                 # 173192, 173198, 173204, 173210: the lowest four starts of each lineage
ID_GAME = (48500, 173192)                                                     # M192's lowest-seed committed MIX clear (the one M192 itself replayed)
SCAN_BLOCKS, LANE = ((190718, 190723),), (170000, 199999)
USED = [(170000, 173887), (173984, 179999), (190000, 190717), (190724, 199999)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT, CP1_LIMIT = 1_750_000, 2_100_000, 450_000, 1_450_000
GAME_WORST = m192.GAME_WORST                                                  # 150,090: one game's own worst case, so a one-game shard can never be refused
N_GAMES = 12
CP1_EXACT = 1_255_354                                                         # the sum of the twelve committed games' own decision counts (a replay charges exactly that; M198 did)
MAX_GAME = 109_891                                                            # the longest of the twelve committed games, rounded up (48500/173198 = 109,885)
JOB = 'm200-cp1-20261225'
CPDIR = 'cp1/phase'                                                           # runner side and evidence side: <out>/cp1/phase
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
WINDOW = 12                                                                   # the native death-bomb window, frames (m150.WINDOW; M196 uses the same)
TAIL = Fraction(97, 100)                                                      # a hit this far into a stage may be a free closing-tail hit (M196's measured rule)
NO_SPELL_ID = 65535                                                           # UINT16_MAX: the attack carries no spell info (patch 0001 snapshot_boss)
SPELL_PHASE_TYPES = (3, 4, 5)                                                 # AttackType + 1 for AT_Spellcard / AT_SurvivalSpell / AT_ExtraSpell (src/boss.h:42-50)
PHASE_TYPE_NAME = {0: 'none', 1: 'normal', 2: 'move', 3: 'spellcard', 4: 'survival_spell', 5: 'extra_spell'}
LATE_STAGES = (5, 6)                                                          # the stages the reading is about
TOP_N = 3
MIN_SHARE, FALS_SHARE = Fraction(1, 4), Fraction(1, 10)                       # >= 25 % -> SUPPORTED, < 10 % -> FALSIFIED, else INDETERMINATE
GATING = ('read_only_digest_equal', 'decisions_equal', 'balance_clean', 'every_fatal_hit_attributed', 'games_complete', 'top3_share_late_boss_side')
REPORTING = ('saved_hits', 'free_tail_hits', 'cells_none', 'by_stage', 'by_role', 'spell_split', 'cell_spell_consistent', 'segments_per_stage',
             'boss_side_share', 'm192_per_stage_agreement', 'top_cells_all_stages', 'spell_id', 'hp_at_hit', 'attack_frame_at_hit')
EXPECT = ('SUPPORTED iff every one of the 12 replays is digest-equal to its committed game AND every fatal hit is attributed to exactly one cell AND the top 3 '
          '(stage, role, attack_index) cells hold >= 25 % of the Stage 5 + Stage 6 BOSS-SIDE fatal hits; FALSIFIED iff the gate is clean and that share is '
          '< 10 %; 10-25 % -> INDETERMINATE (the supervisor rules); any game not digest-equal -> INDETERMINATE whatever the counts say. Boss-side = a boss or '
          'midboss was active at the hit. Saved hits, free-tail hits, the `none` cells, the spell split, the per-role and per-stage tables and the agreement '
          "with M192's own committed per-stage life counts are reported, never gating.")


# ------------------------------------------------------------------ the panel, shards, stops, seeds (pure, tested)
def panel():
    """[(lineage, first seed)] of the 12 replayed games: the lowest four starts of each lineage, lineage-major within a start (M192's queue order)."""
    return [(p, x) for x in FIRSTS for p in PARENTS]


def shard_games(i):
    if not 0 <= int(i) < N_GAMES:
        raise ValueError('shard out of range')
    return [panel()[int(i)]]


def fits(used, cp1_exact=None):
    """Pure. An OPEN-LOOP REPLAY's decision count is fixed by the committed game, so CP1's charge is known exactly ex ante: the sum of the twelve committed
    games' own decision counts (CP1_EXACT, M198 charged exactly that on the same panel). The SHARD STOP stays the game's own worst case 150,090 (standing rule 2,
    so no replay can be refused mid-flight) -- which is 45,012 more than the longest game, so the worst case of all twelve stopping at once
    (450,000 + 1,801,080 = 2,251,080) would exceed this task's 2,100,000 hard stop. That is why the budget is read against the exact charge and the number of
    FAILED replays the hard stop still absorbs is stated, instead of the worst-case sum M198 could afford under its larger hard stop. If more replays than that
    failed, the task stops and wakes the supervisor rather than exceeding the hard stop."""
    exact = CP1_EXACT if cp1_exact is None else int(cp1_exact)
    total = int(used) + exact
    room = TOTAL_HARD_STOP - total
    return {'ok': exact <= CP1_LIMIT and total <= BUDGET and total <= TOTAL_HARD_STOP, 'cp1_exact': exact,
            'total_if_all_succeed': total, 'total_if_all_stop': int(used) + N_GAMES * GAME_WORST, 'stop_each': GAME_WORST,
            'cp1_limit': CP1_LIMIT, 'soft_budget': BUDGET, 'hard_stop': TOTAL_HARD_STOP,
            'failed_replays_inside_hard_stop': max(0, room // (GAME_WORST - MAX_GAME)) if room >= 0 else 0}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'replayed_starts': [list(g) for g in panel()],
            'note': 'replay only: no new seed is played; the pipeline block is claimed so the other lane cannot take it'}


# ------------------------------------------------------------------ the boss cell (pure, tested)
def role_of(run_index):
    """The Boss OBJECT lifecycle names the role: run 0 = midboss, run 1 = boss, run k >= 2 = boss<k> (reported per stage so it can be checked)."""
    k = int(run_index)
    return 'midboss' if k == 0 else 'boss' if k == 1 else f'boss{k}'


def is_spell(phase_type):
    return int(phase_type) in SPELL_PHASE_TYPES


def cell_key(stage, role, attack):
    return f's{int(stage)}:{role}:a{int(attack)}'


def cover_ok(runs, decisions):
    """Pure: the run-length timeline partitions [0, decisions] (the extra entry is the stage's last snapshot) exactly once, contiguously."""
    if not runs:
        return False
    at = 0
    for r in runs:
        if int(r[0]) != at or int(r[1]) < int(r[0]):
            return False
        at = int(r[1]) + 1
    return at == int(decisions) + 1


def runs_to_segments(runs):
    """Pure: the boss-active runs of one stage -> [{'run': k, 'role': ..., 'start': s, 'end': e, 'attacks': [...]}] (attack spans in order)."""
    segs, cur, k = [], None, 0
    for r in runs:
        start, end, active, idx, ptype, sid, sact = (int(x) for x in r[:7])
        if not active:
            if cur is not None:
                segs.append(cur)
                cur, k = None, k + 1
            continue
        if cur is None:
            cur = {'run': k, 'role': role_of(k), 'start': start, 'end': end, 'attacks': []}
        cur['end'] = end
        a = cur['attacks'][-1] if cur['attacks'] else None
        if a is not None and a['attack_index'] == idx and a['phase_type'] == ptype and a['spell_id'] == sid:
            a['end'] = end
            a['frames'] += end - start + 1
            a['spell_active_frames'] += (end - start + 1) if sact else 0
        else:
            cur['attacks'].append({'attack_index': idx, 'phase_type': ptype, 'phase_type_name': PHASE_TYPE_NAME.get(ptype, str(ptype)),
                                   'spell_id': sid, 'spell': is_spell(ptype), 'start': start, 'end': end, 'frames': end - start + 1,
                                   'spell_active_frames': (end - start + 1) if sact else 0})
    if cur is not None:
        segs.append(cur)
    return segs


def cells_of_stage(runs, stage):
    """Pure: {step-range -> cell} as a flat list of (start, end, cell) using the segment roles, so one pass names every step's cell."""
    out, k = [], -1
    prev_active = False
    for r in runs:
        start, end, active = int(r[0]), int(r[1]), int(r[2])
        if active and not prev_active:
            k += 1
        prev_active = bool(active)
        if not active:
            out.append((start, end, {'key': cell_key(stage, 'none', -1), 'stage': int(stage), 'role': 'none', 'attack_index': -1,
                                     'phase_type': 0, 'phase_type_name': 'none', 'spell_id': -1, 'spell': False, 'spell_active': False,
                                     'boss_side': False}))
        else:
            idx, ptype, sid, sact = int(r[3]), int(r[4]), int(r[5]), int(r[6])
            out.append((start, end, {'key': cell_key(stage, role_of(k), idx), 'stage': int(stage), 'role': role_of(k), 'attack_index': idx,
                                     'phase_type': ptype, 'phase_type_name': PHASE_TYPE_NAME.get(ptype, str(ptype)), 'spell_id': sid,
                                     'spell': is_spell(ptype), 'spell_active': bool(sact), 'boss_side': True}))
    return out


def cell_of_step(spans, step):
    """Pure: binary search over cells_of_stage's spans."""
    i, lo, hi = int(step), 0, len(spans) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s, e, c = spans[mid]
        if i < s:
            hi = mid - 1
        elif i > e:
            lo = mid + 1
        else:
            return c
    raise KeyError(f'M200: step {i} is outside the stage timeline (fail closed)')


# ------------------------------------------------------------------ M196's hit model (pure, tested)
def hit_anatomy(life_losses, bombs):
    """m150.hit_anatomy / M196, reimplemented pure: one entry per hit; SAVED iff a Bomb requested while not alive is confirmed in the window."""
    out = []
    for q in life_losses:
        i = int(q['step'])
        sv = [b for b in bombs
              if i < int(b['step']) <= i + WINDOW and not b['alive'][0] and b['alive'][1] and int(b['bombs_used_delta']) > 0]
        out.append({'step': i, 'stock': int(q['stock_before']), 'bomb_active_before': bool(q.get('bomb_active_before')),
                    'saved': bool(sv), 'bomb_step': int(sv[0]['step']) if sv else None})
    return out


def split_free_tail(unsaved, deaths):
    """Pure (M196): (charged hits, free closing-tail hits). The engine charged `deaths` of the unsaved hits; the excess must be in the closing tail."""
    k = len(unsaved) - int(deaths)
    if k <= 0:
        return list(unsaved), []
    return list(unsaved[:-k]), list(unsaved[-k:])


def top_share(counter, top_n=TOP_N):
    """Pure: (share of the top n keys, the top n rows, total). Ties are broken by key so the result is deterministic."""
    total = sum(int(v) for v in counter.values())
    rows = sorted(((str(k), int(v)) for k, v in counter.items()), key=lambda kv: (-kv[1], kv[0]))[:int(top_n)]
    cover = sum(v for _k, v in rows)
    return (Fraction(cover, total) if total else Fraction(0)), rows, total


def final_rule(per_game, gate):
    """Pure. per_game = [{'late_boss_side_cells': {key: n}, 'unattributed': int, ...}]; gate = {name: bool}."""
    n = len(per_game)
    cells = collections.Counter()
    for g in per_game:
        for k, v in g['late_boss_side_cells'].items():
            cells[k] += int(v)
    share, rows, total = top_share(cells)
    cond = {**{k: bool(v) for k, v in gate.items()}, 'games_complete': n == N_GAMES,
            'top3_share_late_boss_side': share >= MIN_SHARE}
    clean = all(bool(v) for v in gate.values()) and n == N_GAMES
    verdict = 'INDETERMINATE'
    if clean:
        verdict = 'SUPPORTED' if share >= MIN_SHARE else 'FALSIFIED' if share < FALS_SHARE else 'INDETERMINATE'
    return {'games': n, 'late_boss_side_fatal_hits': total, 'top3_share': share, 'top_cells': rows, 'conditions': cond, 'verdict': verdict,
            'gate_clean': clean, 'late_stages': list(LATE_STAGES), 'top_n': TOP_N,
            'thresholds': {'supported_share_at_least': MIN_SHARE, 'falsified_share_below': FALS_SHARE},
            'gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}


# ------------------------------------------------------------------ the read-only observer (M198's proven pattern over the pinned factory)
class BossPhaseMeter:
    """One game, stage by stage. `step(pre, post)` per decision; read-only (it never touches the env or the action).

    The cell of decision k is read from its PRE snapshot -- the state the player was hit in -- whose logical_frame is k + 1."""

    def __init__(self):
        self.stages, self.cur, self.runs, self.last = [], None, None, None

    @staticmethod
    def _cell(snapshot):
        st, _ = snapshot
        b = st.boss
        if not int(b.active):
            return (0, -1, 0, -1, 0)
        return (1, int(b.phase_index), int(b.phase_type), int(b.spell_id), int(b.spell_active))

    @staticmethod
    def _extra(snapshot):
        st, _ = snapshot
        b = st.boss
        return {'hp': round(float(b.hp), 3), 'max_hp': round(float(b.max_hp), 3), 'phase_start_frame': int(b.phase_start_frame),
                'remaining_timeout_frames': int(b.remaining_timeout_frames), 'spell_failed': int(b.spell_failed),
                'spell_captured': int(b.spell_captured), 'boss_invulnerable': int(b.invulnerable),
                'logical_frame': int(st.logical_frame)}

    def start(self, stage, seed, snapshot):
        self.cur = {'stage': int(stage), 'seed': int(seed), 'decisions': 0, 'runs': [], 'boss_active_frames': 0,
                    'first_boss_active_logical_frame': None, 'frame_offset_ok': True, 'at': {}}
        self.runs = self.cur['runs']
        self._push(0, self._cell(snapshot), snapshot)
        self.last = snapshot

    def _push(self, k, cell, snapshot):
        c = self.cur
        active = int(cell[0])
        if active:
            c['boss_active_frames'] += 1
            if c['first_boss_active_logical_frame'] is None:
                st, _ = snapshot
                c['first_boss_active_logical_frame'] = int(st.logical_frame)
        if c['runs'] and tuple(int(x) for x in c['runs'][-1][2:7]) == tuple(int(x) for x in cell):
            c['runs'][-1][1] = int(k)
        else:
            c['runs'].append([int(k), int(k), *[int(x) for x in cell]])

    def step(self, pre, post):
        c = self.cur
        if c is None:
            raise RuntimeError('M200: the observer stepped before reset (fail closed)')
        k = c['decisions']
        st, _ = pre
        if int(st.logical_frame) != k + 1:
            c['frame_offset_ok'] = False
        if k:                                                                 # decision 0's PRE snapshot is the one `start` already pushed
            self._push(k, self._cell(pre), pre)
        c['decisions'] = k + 1
        self.last = post
        return 0

    def finish(self):
        c = self.cur
        if c is None:
            return
        n = int(c['decisions'])
        self._push(n, self._cell(self.last), self.last)                       # the stage's last snapshot (logical_frame n + 1), so the record covers [0, n]
        c['segments'] = runs_to_segments(c['runs'])
        c['segments_count'] = len(c['segments'])
        c['distinct_attack_indices'] = sorted({a['attack_index'] for s in c['segments'] for a in s['attacks']})
        c['cover_ok'] = cover_ok(c['runs'], n)
        self.stages.append(c)
        self.cur = None


def install_observer(out_prefix):
    """Rebinds native_rl.env.TaiseiEnv to the PINNED pickup_meter.make_meter_env subclass with this file's meter, and writes the record at every stage exit.
    Read only: the subclass calls super().step(action) and only reads self.prev afterwards. No pinned file is edited."""
    import importlib
    nenv = importlib.import_module('native_rl.env')                           # the module object m161.cmd_replay imports TaiseiEnv from, at call time
    base, meter = nenv.TaiseiEnv, BossPhaseMeter()
    rec = {'task': TASK_ID, 'observer': 'pickup_meter.make_meter_env (pinned) + m200 BossPhaseMeter',
           'phase_type_name': {str(k): v for k, v in PHASE_TYPE_NAME.items()}, 'spell_phase_types': list(SPELL_PHASE_TYPES),
           'no_spell_id': NO_SPELL_ID, 'stages': []}
    cls = pm.make_meter_env(base, meter)

    class PhaseEnv(cls):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            meter.start(int(self.cfg.stage_id), int(kw.get('seed', args[0] if args else -1)), self.prev)
            return out

        def __exit__(self, *exc):
            meter.finish()
            rec['stages'] = list(meter.stages)
            pathlib.Path(f'{out_prefix}.phase.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)

    nenv.TaiseiEnv = PhaseEnv
    return rec, meter


# ------------------------------------------------------------------ committed games, records, model gates
def game_path(p, first, out_dir=None):
    """M192's committed game (cp1 or rest), by lineage and first seed."""
    for sub in ('cp1/mix', 'rest/mix'):
        f = pathlib.Path(out_dir or M192_OUT) / sub / 'games' / f'{p}_{first}'
        if pathlib.Path(f'{f}.json').exists():
            return f
    raise FileNotFoundError(f'M200: no committed M192 game {p}_{first}')


def committed_game(p, first, out_dir=None):
    return json.loads(pathlib.Path(f'{game_path(p, first, out_dir)}.json').read_text())


def stage_record(p, first, stage, ext, out_dir=None):
    """One committed per-stage side record of a committed game (bomb / hold / db / m97obs / the episode report)."""
    base = game_path(p, first, out_dir).parent.parent                         # <evidence>/<cp1|rest>/mix
    g = committed_game(p, first, out_dir)
    row = [r for r in g['stages'] if int(r['stage']) == int(stage)][0]
    f = base / row['row'] / g['cand'] / m192.BOMB / f"{row['seed']}.{ext}"
    return json.loads(f.read_text()) if f.exists() else None


def manifest_ok(p, first, out_dir=None):
    """The three committed files of one game verify against M192's SHA256SUMS."""
    root = pathlib.Path(out_dir or M192_OUT)
    want = {}
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            name = name.strip().lstrip('*')
            want[name[2:] if name.startswith('./') else name] = h
    f, ok = game_path(p, first, out_dir), {}
    for ext in ('.json', '.replay.json.gz', '.tsr'):
        rel = str(pathlib.Path(f'{f}{ext}').relative_to(root))
        ok[rel] = want.get(rel) == fec.sha256(f'{f}{ext}')
    return {'files': ok, 'pass': bool(ok) and all(ok.values())}


def stage_models(p, first, out_dir=None):
    """The model gate: every per-stage episode of a committed game carries the committed model sha of the child M192's switch names for that stage."""
    game, rows = committed_game(p, first, out_dir), []
    root = game_path(p, first, out_dir).parent.parent
    for r in game['stages']:
        who = m192.child_of(m192.MIX, int(r['stage']))
        pre = root / r['row'] / m192.cand(p, m192.MIX) / m192.BOMB / str(r['seed'])
        ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
        want = m192.committed_sha_of(p, who)
        rows.append({'stage': int(r['stage']), 'child': who, 'model_sha256': ep.get('model_sha256'), 'committed': want,
                     'equal': ep.get('model_sha256') == want})
    return {'stages': rows, 'pass': len(rows) == len(game['stages']) and all(x['equal'] for x in rows)}


# ------------------------------------------------------------------ per-game attribution (pure over the committed records, tested)
def stage_hits(game_row, bomb):
    """Pure (M196): one stage's hits -> {'fatal': [...], 'saved': [...], 'free': [...], 'deaths': n, 'problems': [...]}."""
    dec = int(game_row['decisions'])
    deaths = int(game_row['end']['deaths']) - int(game_row['start']['deaths'])
    hits = hit_anatomy(bomb['life_losses'], bomb['bombs'])
    unsaved = [x for x in hits if not x['saved']]
    saved = [x for x in hits if x['saved']]
    fatal, free = split_free_tail(unsaved, deaths)
    problems = []
    if len(fatal) != deaths:
        problems.append(f"stage {game_row['stage']}: {len(unsaved)} unsaved hits, the engine charged {deaths}")
    for x in free:
        if dec and Fraction(int(x['step']), dec) < TAIL:
            problems.append(f"stage {game_row['stage']}: uncharged hit at {x['step']} is at fraction {float(x['step']) / dec:.4f} < {float(TAIL)}")
    if int(bomb['decisions']) != dec or int(bomb['steps']) != dec:
        problems.append(f"stage {game_row['stage']}: bomb record decisions {bomb['decisions']}/{bomb['steps']} != stage {dec}")
    return {'fatal': fatal, 'saved': saved, 'free': free, 'deaths': deaths, 'decisions': dec, 'hits': len(hits), 'problems': problems}


def game_measure(phase, game, bombs, obs97=None):
    """Pure. phase = the observer record, game = M192's committed game, bombs = {stage: bomb.json}, obs97 = {stage: m97obs.json} -> one game's attribution."""
    stages, rows, problems = [], [], []
    late_cells, all_cells, saved_cells = collections.Counter(), collections.Counter(), collections.Counter()
    unattributed, boss_side, fatal_total, saved_total, free_total = 0, 0, 0, 0, 0
    spell_consistent, cover_all, first_frame_all, offsets_ok = True, True, True, True
    by_stage = {}
    obs = {int(s['stage']): s for s in phase['stages']}
    for r in game['stages']:
        k = int(r['stage'])
        s = obs.get(k)
        if s is None:
            problems.append(f'stage {k}: no observer record')
            continue
        spans = cells_of_stage(s['runs'], k)
        cover_all = cover_all and bool(s.get('cover_ok', cover_ok(s['runs'], int(s['decisions']))))
        offsets_ok = offsets_ok and bool(s.get('frame_offset_ok', True))
        if obs97 is not None and k in obs97 and obs97[k] is not None:
            want = obs97[k].get('boss_first_active_frame')
            got = s.get('first_boss_active_logical_frame')
            first_frame_all = first_frame_all and (int(want) == int(got) if (want is not None and got is not None) else want == got)
        if int(s['decisions']) != int(r['decisions']):
            problems.append(f"stage {k}: observer {s['decisions']} decisions != committed {r['decisions']}")
        # the spell flag is a function of (role, attack index) inside a stage
        seen = {}
        for seg in s['segments']:
            for a in seg['attacks']:
                key = (seg['role'], int(a['attack_index']))
                val = (int(a['phase_type']), int(a['spell_id']))
                if seen.setdefault(key, val) != val:
                    spell_consistent = False
        h = stage_hits(r, bombs[k])
        problems.extend(h['problems'])
        fatal_total += len(h['fatal'])
        saved_total += len(h['saved'])
        free_total += len(h['free'])
        by_stage[str(k)] = {'fatal': len(h['fatal']), 'saved': len(h['saved']), 'free_tail': len(h['free']), 'hits': h['hits'],
                            'deaths': h['deaths'], 'decisions': h['decisions'], 'boss_active_frames': int(s['boss_active_frames']),
                            'segments': int(s['segments_count']), 'distinct_attack_indices': list(s['distinct_attack_indices']),
                            'first_boss_active_logical_frame': s.get('first_boss_active_logical_frame'),
                            'm97obs_boss_first_active_frame': (obs97 or {}).get(k, {}).get('boss_first_active_frame') if obs97 else None,
                            'fatal_boss_side': 0, 'fatal_spell': 0}
        for x in h['fatal']:
            if not 0 <= int(x['step']) < int(s['decisions']):
                unattributed += 1
                problems.append(f"stage {k}: fatal hit at step {x['step']} is outside the stage")
                continue
            c = cell_of_step(spans, int(x['step']))
            all_cells[c['key']] += 1
            if c['boss_side']:
                boss_side += 1
                by_stage[str(k)]['fatal_boss_side'] += 1
                if k in LATE_STAGES:
                    late_cells[c['key']] += 1
            if c['spell']:
                by_stage[str(k)]['fatal_spell'] += 1
            rows.append({'stage': k, 'seed': int(r['seed']), 'step': int(x['step']), 'stage_decisions': int(s['decisions']),
                         'frac': round(float(Fraction(int(x['step']), int(s['decisions']))), 4) if int(s['decisions']) else None,
                         'bomb_stock': int(x['stock']), 'bomb_active_before': bool(x['bomb_active_before']), **c})
        for x in h['saved']:
            if 0 <= int(x['step']) < int(s['decisions']):
                saved_cells[cell_of_step(spans, int(x['step']))['key']] += 1
        stages.append({'stage': k, **by_stage[str(k)]})
    share, top, total = top_share(late_cells)
    return {'lineage': int(game['lineage']), 'first_seed': int(game['first_seed']), 'cleared': bool(game['one_credit_clear']),
            'decisions': int(game['decisions']), 'stages': stages, 'by_stage': by_stage, 'fatal_hits': fatal_total,
            'saved_hits': saved_total, 'free_tail_hits': free_total, 'fatal_boss_side': boss_side,
            'late_boss_side_cells': dict(late_cells), 'all_cells': dict(all_cells), 'saved_cells': dict(saved_cells),
            'late_boss_side_fatal_hits': total, 'top3_share_this_game': share, 'top_cells_this_game': top,
            'unattributed': unattributed, 'attributed': sum(all_cells.values()),
            'every_fatal_hit_attributed': unattributed == 0 and sum(all_cells.values()) == fatal_total,
            'cell_spell_consistent': spell_consistent, 'cover_ok': cover_all, 'frame_offset_ok': offsets_ok,
            'm97obs_first_frame_equal': first_frame_all, 'problems': problems, 'fatal_rows': rows}


def replay_gates(replay, game, phase):
    """Pure. The read-only gate: the pinned replay's own equality record, decision count and balance, for one game."""
    eq = bool(replay.get('pass')) and all(all(x) for x in replay.get('equal', [])) and len(replay.get('equal', [])) == len(game['stages'])
    dec = int(replay.get('decisions', -1)) == int(game['decisions']) == sum(int(s['decisions']) for s in phase['stages'])
    return {'digest_equal': eq, 'decisions_equal': dec, 'balance_clean': not replay.get('balance', {}).get('failures'),
            'stages': len(replay.get('equal', []))}


def unexplained_of(game):
    """Pure: every committed stage Account's `unexplained` list of one game (step-0 GATE 2)."""
    return [u for r in game['stages'] for u in (r['account'].get('unexplained') or [])]


# ------------------------------------------------------------------ children and the local step-0 checks
def cmd_replay(a):
    """Child: M192's pinned replay of one committed game with the read-only boss observer attached."""
    install_observer(a.out_prefix)
    m192.rebind(m192.MIX)
    return g61.cmd_replay(a)


def replay_one(bud, m93, key, p, first, out, library, resource_path, timeout):
    """One replay child under the budget (own worst case reserved, settled at its real decisions)."""
    pre = out / 'phase' / f'{p}_{first}'
    pre.parent.mkdir(parents=True, exist_ok=True)
    if pathlib.Path(f'{pre}.json').exists() and pathlib.Path(f'{pre}.phase.json').exists():
        return
    if not bud.reserve(key, GAME_WORST):
        raise RuntimeError(f'hard stop at {key}')
    game = game_path(p, first)
    rc, wall = m93._run(ME + ['replay', '--library', library, '--resource-path', resource_path, '--game', str(game), '--out-prefix', str(pre)],
                        f'{pre}.log', timeout=timeout)
    n = json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0 and pathlib.Path(f'{pre}.json').exists() else GAME_WORST
    bud.settle(key, n, {'job': key, 'rc': rc, 'wall_s': wall})
    if rc != 0:
        raise RuntimeError(f'{key} rc {rc}')
    pathlib.Path(f'{pre}.log').unlink(missing_ok=True)


def cmd_local(a):
    """One observed replay of the step-0 game, locally. `--budget-tag` gives an attempt its own budget file (step 0 sums them all and refuses a key charged
    twice), so a re-run on a changed driver is charged beside the first attempt instead of over it (M198's rule)."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    tag = f'_{a.budget_tag}' if a.budget_tag else ''
    bud = m93.Budget(out / f'budget_local{tag}.json', CHECKS_LIMIT)
    p, first = ID_GAME
    replay_one(bud, m93, f'step0_replay_{p}_{first}{tag}', p, first, out, a.library, a.resource_path, g61.GAME_TIMEOUT_S)
    return 0


def local_charged(out_dir=None):
    """Every checks/budget_local*.json summed; a key charged twice is refused (M195's / M198's rule)."""
    charged = {}
    for f in sorted((pathlib.Path(out_dir or OUT_DIR) / 'checks').glob('budget_local*.json')):
        for k, v in json.loads(f.read_text())['charged'].items():
            if k in charged:
                raise SystemExit(f'M200: {k} charged twice')
            charged[k] = int(v)
    return charged


def cp1_exact_committed(out_dir=None):
    """The twelve committed games' own decision counts, summed -- CP1's exact charge if every replay succeeds (a step-0 GATE against CP1_EXACT)."""
    per = {f'{p}_{x}': int(committed_game(p, x, out_dir)['decisions']) for p, x in panel()}
    return {'per_game': per, 'total': sum(per.values()), 'constant': CP1_EXACT, 'equal': sum(per.values()) == CP1_EXACT,
            'max_game': max(per.values()), 'max_game_constant_ok': max(per.values()) <= MAX_GAME}


def read_bombs(p, first, out_dir=None):
    g = committed_game(p, first, out_dir)
    return ({int(r['stage']): stage_record(p, first, int(r['stage']), 'bomb.json', out_dir) for r in g['stages']},
            {int(r['stage']): stage_record(p, first, int(r['stage']), 'm97obs.json', out_dir) for r in g['stages']})


def cmd_step0(a):
    """The brief's six GATE conditions plus the four this file adds -> checks/checks.json. Every condition gates."""
    od = pathlib.Path(a.out_dir)
    out = od / 'checks'
    p, first = ID_GAME
    pre = out / 'phase' / f'{p}_{first}'
    res = {'task': TASK_ID, 'pins': {**PIN, **m192.PIN, **m192.m190.PIN}, 'driver': {'m200_boss_phase.py': fec.sha256(__file__)},
           'library_sha256': fec.sha256(a.library), 'step0_game': [p, first], 'stopping_condition': {
               'question': 'is boss / attack / spell-card state reachable from the FFI snapshot without editing a pinned file '
                           '(taisei_ffi.py, the sim patch, the workflow pinned library)?', 'answer': 'yes',
               'how': 'native_rl.taisei_ffi.BossState (ABI v1, patch 0001 snapshot_boss) already carries active, phase_index, phase_type, attack_id, spell_id, '
                      'spell_active, phase_start/end/timeout frames, spell_failed, spell_captured, hp and max_hp; native_rl.env.TaiseiEnv keeps the snapshot in '
                      'self.prev; the pinned pickup_meter.make_meter_env subclasses the env class and feeds every (pre, post) pair to a meter after '
                      'super().step() returns; m161.cmd_replay imports TaiseiEnv from the module at call time, so rebinding the module attribute is enough. '
                      'The pinned M97 observer reads phase_index and spell_captured from the same struct and is the precedent.',
               'pinned_file_edited': False, 'heuristic_from_bullet_patterns': False}}
    res['seed_scan'] = seed_scan()
    phase = json.loads(pathlib.Path(f'{pre}.phase.json').read_text())
    replay = json.loads(pathlib.Path(f'{pre}.json').read_text())
    game = committed_game(p, first)
    bombs, obs97 = read_bombs(p, first)
    res['replay_gate'] = replay_gates(replay, game, phase)
    m = game_measure(phase, game, bombs, obs97)
    res['measure'] = {k: v for k, v in m.items() if k != 'fatal_rows'}
    res['fatal_rows'] = m['fatal_rows']
    res['unexplained'] = unexplained_of(game)
    res['models'] = stage_models(p, first)
    res['manifest'] = {f'{q}_{x}': manifest_ok(q, x) for q, x in panel()}
    res['charged'] = local_charged(a.out_dir)
    res['total_decisions'] = sum(res['charged'].values())
    res['cp1_exact'] = cp1_exact_committed()
    res['fits'] = fits(res['total_decisions'])
    per_stage_steps = all(int(s['decisions']) == int(r['decisions']) for s, r in
                          zip(sorted(phase['stages'], key=lambda z: int(z['stage'])), sorted(game['stages'], key=lambda z: int(z['stage']))))
    per_stage_deaths = all(int(m['by_stage'][str(int(r['stage']))]['deaths']) == int(r['end']['deaths']) - int(r['start']['deaths'])
                           for r in game['stages'])
    s6 = m['by_stage'].get('6', {})
    res['conditions'] = {
        # the brief's six, in its own order
        'g1_decisions_and_per_stage_equal': bool(res['replay_gate']['decisions_equal'] and per_stage_steps and per_stage_deaths),
        'g2_unexplained_empty_and_balance_clean': bool(not res['unexplained'] and res['replay_gate']['balance_clean']),
        'g3_boss_active_frames_every_stage': all(int(s['boss_active_frames']) > 0 for s in m['stages']) and len(m['stages']) == len(game['stages']),
        'g4_two_distinct_attack_indices_in_stage6': len([i for i in s6.get('distinct_attack_indices', []) if int(i) >= 0]) >= 2,
        'g5_every_fatal_hit_attributed': bool(m['every_fatal_hit_attributed']) and not m['problems'],
        'g6_budget': res['total_decisions'] <= CHECKS_LIMIT,
        # added by this file, strictly stricter and disclosed in the preregistration
        'g7_m97obs_first_boss_frame_equal': bool(m['m97obs_first_frame_equal']),
        'g8_timeline_partitions_the_stage': bool(m['cover_ok']) and bool(m['frame_offset_ok']),
        'g9_seed_scan': res['seed_scan']['free'],
        'g10_models_and_panel_manifest': bool(res['models']['pass']) and all(v['pass'] for v in res['manifest'].values()),
        'read_only_digest_equal': res['replay_gate']['digest_equal'],
        'cp1_exact_matches_committed': bool(res['cp1_exact']['equal'] and res['cp1_exact']['max_game_constant_ok']),
        'cp1_fits': fits(res['total_decisions'])['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'conditions': res['conditions'], 'decisions': res['total_decisions'],
                      'fatal_hits': m['fatal_hits'], 'saved_hits': m['saved_hits'], 'fatal_boss_side': m['fatal_boss_side'],
                      'by_stage': m['by_stage'], 'top_cells_this_game': m['top_cells_this_game']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


# ------------------------------------------------------------------ the counted replays (runner)
def cmd_runner(a):
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M200 needs its preregistration and passing step-0 checks')
    if int(a.hard_stop) != GAME_WORST:
        sys.exit("M200: every shard replays one game and its stop is that game's own worst case")
    games = shard_games(a.shard)
    for p, first in games:
        if not manifest_ok(p, first)['pass']:
            sys.exit(f'M200: the committed game {p}_{first} does not verify against M192 SHA256SUMS')
    out = pathlib.Path(a.out_dir) / 'cp1'
    lib, res = g61.game_library(a)                                            # the WHOLE-GAME library (patch 0003 / taisei_sim_next_stage), as M192's runner does
    bud = m93.Budget(out / f'budget_cp1_{a.shard}.json', int(a.hard_stop))
    t0, errs = time.time(), m93.pool_run([lambda s=s: replay_one(bud, m93, f'replay_{s[0]}_{s[1]}', s[0], s[1], out, lib, res,
                                                                 g61.GAME_TIMEOUT_S) for s in games], a.nproc)
    (pathlib.Path(a.out_dir) / 'cp1_summary.json').write_text(json.dumps(
        {'shard': int(a.shard), 'games': [list(s) for s in games], 'errors': errs, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop)}, default=str) + '\n')
    bf = out / f'budget_cp1_{a.shard}.json'
    print(json.dumps({'shard': int(a.shard), 'games': [list(s) for s in games], 'errors': errs, 'wall_s': round(time.time() - t0, 1), 'library': lib,
                      'charged': sum(json.loads(bf.read_text())['charged'].values()) if bf.exists() else None}))
    if errs:
        sys.exit(f'M200 shard {a.shard}: {errs}')
    return 0


def cmd_stops(a):
    print(json.dumps({'job': JOB, 'shards': N_GAMES, 'stop_each': GAME_WORST, 'label_procs': 1,
                      'map': {f'cp1-s{i}': list(shard_games(i)[0]) for i in range(N_GAMES)},
                      'fits': fits(used_before(a.out_dir) if checks_passed(a.out_dir) else 0)}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ collect and the verdict
def compute(out_dir):
    od = pathlib.Path(out_dir)
    per, gate = [], {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
    missing = []
    for p, first in panel():
        pre = od / CPDIR / f'{p}_{first}'
        if not (pathlib.Path(f'{pre}.phase.json').exists() and pathlib.Path(f'{pre}.json').exists()):
            missing.append([p, first])
            continue
        phase, replay, game = (json.loads(pathlib.Path(f'{pre}.phase.json').read_text()), json.loads(pathlib.Path(f'{pre}.json').read_text()),
                               committed_game(p, first))
        bombs, obs97 = read_bombs(p, first)
        g = game_measure(phase, game, bombs, obs97)
        r = replay_gates(replay, game, phase)
        gate['read_only_digest_equal'] &= bool(r['digest_equal'])
        gate['decisions_equal'] &= bool(r['decisions_equal'])
        gate['balance_clean'] &= bool(r['balance_clean'])
        gate['every_fatal_hit_attributed'] &= bool(g['every_fatal_hit_attributed'])
        per.append({**g, 'replay_gate': r})
    rule = final_rule(per, gate)
    out = {'task': TASK_ID, 'verdict': 'INCOMPLETE' if missing else rule['verdict'], 'rule': rule, 'missing': missing,
           'per_game': [{k: v for k, v in g.items() if k != 'fatal_rows'} for g in per],
           'expectation': EXPECT, 'gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}
    if per:
        out['report_only'] = report_only(per)
        out['fatal_rows'] = [r for g in per for r in g['fatal_rows']]
    return out


def report_only(per):
    cells_all, cells_late, saved_all = collections.Counter(), collections.Counter(), collections.Counter()
    by_stage = {}
    roles, spells, segs = collections.Counter(), collections.Counter(), collections.Counter()
    for g in per:
        for k, v in g['all_cells'].items():
            cells_all[k] += int(v)
        for k, v in g['late_boss_side_cells'].items():
            cells_late[k] += int(v)
        for k, v in g['saved_cells'].items():
            saved_all[k] += int(v)
        for k, v in g['by_stage'].items():
            d = by_stage.setdefault(k, {'fatal': 0, 'saved': 0, 'free_tail': 0, 'hits': 0, 'deaths': 0, 'fatal_boss_side': 0, 'fatal_spell': 0,
                                        'boss_active_frames': 0, 'decisions': 0})
            for f in d:
                d[f] += int(v.get(f, 0))
            segs[f"s{k}:{int(v.get('segments', 0))}"] += 1
        for r in g['fatal_rows']:
            roles[f"s{r['stage']}:{r['role']}"] += 1
            spells[r['phase_type_name']] += 1
    share_all, top_all, total_all = top_share(cells_all)
    share_late, top_late, total_late = top_share(cells_late)
    fatal = sum(g['fatal_hits'] for g in per)
    boss_side = sum(g['fatal_boss_side'] for g in per)
    return {'fatal_hits': fatal, 'saved_hits': sum(g['saved_hits'] for g in per), 'free_tail_hits': sum(g['free_tail_hits'] for g in per),
            'fatal_boss_side': boss_side, 'boss_side_share': Fraction(boss_side, fatal) if fatal else Fraction(0),
            'top_cells_all_stages': top_all, 'top3_share_all_stages': share_all, 'all_stage_cells_total': total_all,
            'top_cells_late_boss_side': top_late, 'late_boss_side_total': total_late,
            'cells_ranked_late': sorted(((k, int(v)) for k, v in cells_late.items()), key=lambda kv: (-kv[1], kv[0]))[:20],
            'cells_ranked_all': sorted(((k, int(v)) for k, v in cells_all.items()), key=lambda kv: (-kv[1], kv[0]))[:20],
            'saved_cells_ranked': sorted(((k, int(v)) for k, v in saved_all.items()), key=lambda kv: (-kv[1], kv[0]))[:20],
            'by_stage': by_stage, 'by_stage_role': dict(sorted(roles.items())), 'fatal_by_phase_type': dict(sorted(spells.items())),
            'segments_per_stage': dict(sorted(segs.items())),
            'cell_spell_consistent_all_games': all(g['cell_spell_consistent'] for g in per),
            'm97obs_first_frame_equal_all_games': all(g['m97obs_first_frame_equal'] for g in per),
            'cover_ok_all_games': all(g['cover_ok'] for g in per),
            'problems': [q for g in per for q in g['problems']],
            'per_game_fatal': {f"{g['lineage']}_{g['first_seed']}": g['fatal_hits'] for g in per},
            'per_game_late_boss_side': {f"{g['lineage']}_{g['first_seed']}": g['late_boss_side_fatal_hits'] for g in per}}


SHOW = ('verdict', 'rule', 'missing')


def cmd_collect(a):
    od = pathlib.Path(a.out_dir)
    runners = {}
    root = pathlib.Path(a.results_dir) / JOB
    if root.exists():
        _, runners = fec.collect_outputs(root, 'cp1', od / 'cp1')
        if (od / 'cp1' / 'budget.json').exists():
            (od / 'cp1' / 'budget.json').replace(od / 'budget_cp1.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps({k: r.get(k) for k in SHOW}, default=str, indent=1))
        sys.exit('M200 replays incomplete')
    charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_*.json')) if list(od.glob('budget_*.json')) else 0
    r['runners'], r['total_decisions'] = runners, used_before(a.out_dir) + charged
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({**{k: r.get(k) for k in SHOW}, 'report_only': r.get('report_only'), 'total_decisions': r['total_decisions']},
                     default=str, indent=1))
    return 0


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'rule', 'per_game', 'report_only', 'gating_checks', 'reporting_checks')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('m200-cp1'))
    s = {n: sub.add_parser(n) for n in ('replay', 'local', 'step0', 'collect', 'recompute', 'stops', 'seed-scan')}
    for n in ('replay', 'local', 'step0'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local', 'step0', 'collect', 'recompute', 'stops'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    s['collect'].add_argument('--results-dir', default=str(RESULTS))
    s['local'].add_argument('--budget-tag', default='')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'replay': cmd_replay, 'local': cmd_local, 'step0': cmd_step0, 'm200-cp1': cmd_runner, 'collect': cmd_collect,
            'recompute': cmd_recompute, 'stops': cmd_stops}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
