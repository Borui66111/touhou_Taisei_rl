#!/usr/bin/env python3
"""M192 (lane A, single run, eval only): per-stage policy composition over the whole Lunatic game on one credit.

Brief claude/taisei-rsi-worker-brief-20261223-b.md, lane A 1 (supervisor Cycle 158).
H192: a whole-game stack that uses MOVE's stack child for Stages 1-5 and SAFE-215's for Stage 6 loses fewer lives over the whole Lunatic game on one credit than
the all-SAFE-215 stack (M178's arm). No training: a composition of two already verified components. M190's per-stage split is the reason to test it (MOVE / SAFE
lives lost S1 1/12, S2 4/13, S3 53/55, S4 19/26, S5 108/110, S6 177/159: MOVE wins Stages 1-5 and loses Stage 6; under stage-wise additivity the composition is
344 v 375 lives, L ~ 0.917).

THIN DRIVER over M190's pinned whole-game driver (m190_move_whole_game.py -> m178_safe_base_fresh.py -> M176 -> M167 -> M161: one credit, QA-19 account,
stage-change balance, FULL + LASER, instant dialogue, one native process per game, the open-loop replay and the game's own --verify-replay). No pinned file is
edited; this file puts its names over M176's module as M190 does and replaces M176's stage function by one that picks the child by the stage number:
  stages 1-5 -> M190's MOVE branch, called through m190.play_stage itself (so the MOVE child is M186's, call for call);
  stage 6     -> M176's SAFE stage, unchanged (= M178's SAFE arm, the same call as M190's SAFE branch).
The model is chosen in the parent, per stage, by this file's stage_argv (M161's, with the per-stage model): MOVE = M182's MOVE per lineage (M182's gate),
SAFE = M173's SAFE-215 (M173's gate). ARMS: MIX (counted), MOVE / SAFE (step-0 identity paths only).
SEEDS: M178 / M190's Lunatic seeds 173192-173287 (16 games x 3 lineages = 48; six consecutive seeds per game), played once more by MIX only.
  Comparator = M178's committed SAFE Lunatic games (evidence/m178_safe_base_fresh_20261219/cp1/safe, manifest-checked), NOT replayed; M190's committed MOVE-WG
  result is read for the report only. Pipelines 190700-190705; step 0 (b) re-uses M190's committed probe start 48600 / 190694 for an identity comparison only.
TEST (pooled 48 paired games; lives lost = last stage end deaths - first stage start deaths, as M190):
  L = lives lost MIX / SAFE. D = MIX - SAFE genuine one-credit clears (SAFE 46 of 48).
  SUPPORTED iff L <= 0.95 AND the paired-game bootstrap 95 % upper bound of L < 1.00 (10,000 resamples, random.Random(176), ratio of sums: M176's pinned
  bootstrap) AND D >= 0 AND every clear of both arms genuine (one credit, no continue / practice / game over, chain, account, balance, no unexplained
  invulnerability) AND no lineage loses more than 2 clears AND the lowest-seed MIX clear replays digest-equal and passes the game's own --verify-replay.
  FALSIFIED iff L >= 1.00 OR D <= -3. Else INDETERMINATE.
  The effect-size bar is 0.95, not M190's 0.93, because the predicted effect here is L ~ 0.92 from already-verified parts and the statistical weight is carried
  by the paired bootstrap; whether L <= 0.93 (M190's bar) is reported, and decides nothing.
  Report only: lives lost / Bombs (learned / rule) / games lost by stage, lives and Bombs carried into Stage 6, clears with <= 1 life in reserve, frames per lost
  life, by lineage and without 48700, and the same table for M190's committed MOVE-WG arm.
STEP 0 (<= 400,000; local Intel, `local` then `step0`): (a) with the switch forced to SAFE for every stage, M178's committed SAFE Lunatic game 48600 / 173228
  played through this file equals it on every field, stage record, side record and replay-file event; (b) with it forced to MOVE, the first 200 forward passes of
  this file's MOVE child on Stage 1 Lunatic 48600 / 190694 equal M190's two committed probe files (the MOVE-WG whole-game child and M186's own child) on inputs
  (630), movement logits and skill logits; (c) the switch itself: one MIX pipeline game 48600 / 190700 (--check: independent swept recomputation) records MOVE for
  stages 1-5 and SAFE for stage 6 (per-stage model sha and side records), with chain / account / balance clean, the open-loop replay equal at every stage start /
  end and the game's own --verify-replay passing; (d) the hand-over into Stage 6 is clean: deaths and Bombs used carried exactly, nothing lost, every gain covered
  by M161's balance; (e) seed scan of 190700-190705 free.
STEP-0 BUDGET DEVIATION (written reason, before any counted game and before the preregistration): the brief's step-0 limit is 400,000 and this file now allows
  600,000. Attempt 1 of the MIX pipeline game failed at the Stage 6 switch: the pinned episode gate (m93_shield_sweep.cmd_episode) compares the child's model
  BOTH by sha and by path with model_path(cand), and model_path was not stage-aware, so the SAFE stage-6 child was refused after stages 1-5 had played. The fix
  is the `_STAGE` context above (one line in play_stage; no pinned file touched). The failed attempt stays charged at its worst case (150,090, the budget rule for
  a failed child) and attempt 2 runs under its own budget keys, so step 0 charges 102,860 (identity, kept) + 20,015 (probe, kept) + 150,090 (failed attempt 1)
  + the attempt-2 game and its replay ~ 480,000 <= 600,000. Nothing else changed; main is 39 games instead of 40 so that the hard stop still holds.
BUDGET soft 5.5M, hard 6.5M in all (step 0 + games + one replay). 48 own worst cases (150,090 each) do not fit, so the games run in two waves of one game per
  shard, all stops equal to one game's own worst case (no game is ever refused): `main` = the first 39 games of the queue; `rest` = every game still missing
  (normally the last 8), launched only when rest_gate() shows that step 0 + the charged decisions of finished main shards + the stops of unfinished ones + all
  rest stops + the replay reserve stay inside the hard stop, else INCOMPLETE. A crashed game follows T-20261128-470.
Modes: game / replay / probe (children), local, step0, m192-main / m192-rest (runner entries), rest-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import argparse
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
PIN = {'m190_move_whole_game.py': '4b0012536df8472580a36e870a6b03689ecf0bd1430caca21689934b2ebce834',
       'm190_m186_probe.py': 'f82ebaf7f4b38dd3ccc15e04682afdfe7c5c0b62e67798959708ccee12400559'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M192: the pinned {_f} differs')
import m190_move_whole_game as m190  # noqa: E402  (pins M178 / M176 / M186 / M182 / M175 / M169 itself)

m176, m178, m82 = m190.m176, m190.m178, m190.m82
m167, m173, g61, m170, m166 = m190.m167, m190.m173, m190.g61, m190.m170, m190.m166
wg, m150, m112, m98, e9, fec = m190.wg, m190.m150, m190.m112, m190.m98, m190.e9, m190.fec
m175 = m190.m175
_M176 = dict(m190._M176)                                                      # M176's module state after M178's import (restored by as_m178)
SAFE, MOVE, MIX = 'safe', 'move', 'mix'
BOMB, PARENTS, CAPS = m176.BOMB, list(m176.PARENTS), m176.CAPS
assert (SAFE, MOVE) == (m190.SAFE, m190.MOVE) and SAFE == m176.SAFE
TASK_ID, PREREG_MARK = 'M192', 'M192 preregistration'
OUT_DIR = HERE / 'evidence' / 'm192_mix_stage_policy_20261223'
M178_OUT, M190_OUT = m178.OUT_DIR, m190.OUT_DIR
RESULTS = m176.RESULTS
PREFIX = {SAFE: 'm192_safe215_of_', MOVE: 'm192_move_of_', MIX: 'm192_mix6_of_'}
DIFF, DIFFS = 'l', {'l': 4}
FIRST = {'l': list(range(173192, 173288, 6))}                                 # = M178's / M190's Lunatic games
P0, PIPE_FIRST = 48600, {'l': 190700}                                         # 190700-190705
ID_GAME = ('l', 48600, 173228)                                                # M178's committed SAFE Lunatic game (Intel runner, cleared), as M190's step 0 (a)
PROBE = (1, 48600, 190694)                                                    # M190's committed probe start: Stage 1 Lunatic, lineage 48600, seed 190694
PROBE_REF = (M190_OUT / 'checks' / 'pipeline' / 's1l' / 'm190_move_of_48600' / 'bomb' / '190694.probe.npz',
             M190_OUT / 'checks' / 'probe' / 'm186_child.probe.npz')
MOVE_STAGES, SAFE_STAGES = (1, 2, 3, 4, 5), (6,)
SCAN_BLOCKS, LANE = ((190700, 190705),), (170000, 199999)
USED = [(170000, 173887), (173984, 179999), (190000, 190699), (190706, 199999)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 5_500_000, 6_500_000, 600_000
ATTEMPT = 2                                                                   # the pipeline game's attempt (attempt 1 failed at the Stage 6 switch; see the header)
JOBS = {'main': 'm192-main-20261223', 'rest': 'm192-rest-20261223'}
CP = {'main': 'main/mix', 'rest': 'rest/mix'}                                 # runner side: <out>/<phase>/mix (fec.collect_outputs copies <shard>/<phase>/*)
EV = {'main': 'cp1/mix', 'rest': 'rest/mix'}                                  # evidence side: collect copies main -> OUT_DIR/cp1, rest -> OUT_DIR/rest
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
GAME_WORST = m176.GAME_WORST
REPLAY_RESERVE = GAME_WORST                                                   # one replay: the lowest-seed MIX clear
N_MAIN, N_GAMES = 39, 48
MAX_RATIO, MAX_UPPER, MIN_D, FALS_RATIO, FALS_D, GUARD_LOSS = Fraction(95, 100), Fraction(1), 0, Fraction(1), -3, 2
M190_RATIO_BAR = Fraction(93, 100)                                            # report only
lineage_of = e9.lineage_of
_WHO = {'who': MIX}
_STAGE = {'k': None}                                                          # the stage a child is playing (set by play_stage); None in the parent


# ------------------------------------------------------------------ candidates, the switch, models, seeds (tested)
def cand(p, who=None):
    return f'{PREFIX[who or _WHO["who"]]}{p}'


def who_of(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M192 candidate: {c}')


def child_of(who, stage):
    """THE SWITCH. MIX: MOVE's child for stages 1-5, SAFE-215's for stage 6. The forced arms (step 0 (a) / (b)) play one child everywhere."""
    if who == MIX:
        return MOVE if int(stage) in MOVE_STAGES else SAFE
    return who


def model_path_of(p, w):
    """MOVE: M182's MOVE of this lineage (as M186 / M190). SAFE: M173's SAFE-215 (as M176 / M178)."""
    return m173.safe_path(p) if w == SAFE else m82.model_path(m82.cand(p, m82.ARM))


def committed_sha_of(p, w):
    """The gate of one child's model: SAFE = M173's (M169's phase-215 state == manifest == passing report), MOVE = M182's (file == fit record == manifest == the
    sha G1 was read with)."""
    if w == SAFE:
        return m173.committed_model_sha(m173.cand(p, m173.SAFE))
    return m82.committed_model_sha(m82.cand(p, m82.ARM))


def model_path(c):
    """The pinned code asks for one model per candidate; a MIX game has two, so this answers for the stage being played (`_STAGE`, set by play_stage in the
    stage's own child process). The pinned episode gate compares both the sha and the path with these two functions, so they must name the stage's child."""
    p, w = lineage_of(c), who_of(c)
    return model_path_of(p, child_of(w, _STAGE['k'] if _STAGE['k'] is not None else MOVE_STAGES[0]))


def committed_model_sha(c):
    """In a stage's child (`_STAGE` set): exactly that stage's child's committed sha. Outside one (the loaders in the parent): either committed sha of the game,
    because m144._tag compares one sha per lineage (see AnySha / mix_shas); check_mix_stages is what pins each stage to its own child."""
    p, w = lineage_of(c), who_of(c)
    if w != MIX:
        return committed_sha_of(p, w)
    if _STAGE['k'] is not None:
        return committed_sha_of(p, child_of(MIX, _STAGE['k']))
    return AnySha([committed_sha_of(p, MOVE), committed_sha_of(p, SAFE)])


def seed_allowed(a, events=None):
    """(a) SAFE with --identity: the stages of M178's game ID_GAME only; (b) MOVE with --check: the probe start PROBE only; (c) MIX with --check: the pipeline
    game 48600 / 190700 only; after the preregistration: a stage of a counted MIX game. Lunatic only; never a sealed or dev seed."""
    if a.arm != BOMB or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    try:
        w = who_of(a.cand)
    except ValueError:
        return False
    p, k, d, x = lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if k not in CAPS or d != DIFFS[DIFF]:
        return False
    first = x - k + 1
    if a.identity:
        return not a.check and w == SAFE and (DIFF, p, first) == ID_GAME
    if w == MOVE:
        return bool(a.check) and (k, p, x) == PROBE
    if w != MIX:
        return False
    if a.check:
        return p == P0 and first == PIPE_FIRST[DIFF]
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and first in FIRST[DIFF]


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'counted_seeds_are_m178s': [FIRST[DIFF][0], FIRST[DIFF][-1] + 5],
            'reused_for_identity_only': {'m178_game': list(ID_GAME), 'm190_probe_start': list(PROBE)}}


class AnySha(str):
    """A sha placeholder for a game with two models: the pinned loader compares one sha per lineage (m144._tag), and a MIX game's stages do not share one. It
    equals any of the accepted shas; the strict gate is check_mix_stages, which demands MOVE's committed sha on stages 1-5 and SAFE-215's on stage 6."""

    def __new__(cls, shas):
        o = str.__new__(cls, sorted(shas)[0])
        o.shas = frozenset(str(s) for s in shas)
        return o

    def __eq__(self, other):
        return str(other) in self.shas

    def __ne__(self, other):
        return str(other) not in self.shas

    def __hash__(self):
        return hash(self.shas)


@contextlib.contextmanager
def mix_shas():
    """m150._load compares every episode's model with m145.SHORT_SHA; here both committed shas per lineage (as m173.model_shas / m190.move_shas do for one)."""
    keep = m173.m145.SHORT_SHA
    m173.m145.SHORT_SHA = {p: AnySha([committed_sha_of(p, MOVE), committed_sha_of(p, SAFE)]) for p in PARENTS}
    try:
        yield
    finally:
        m173.m145.SHORT_SHA = keep


# ------------------------------------------------------------------ the stage: M190's MOVE child or M176's SAFE stage, by the stage number
@contextlib.contextmanager
def as_move():
    """M190's own MOVE branch is reached by answering MOVE to its who_of for this one call (its code and this file's are otherwise untouched; the models, the
    records and the seed gate are this file's)."""
    keep = m190.who_of
    m190.who_of = lambda c: MOVE if who_of(c) in (MOVE, MIX) else who_of(c)
    try:
        yield
    finally:
        m190.who_of = keep


def play_stage(argv, row, switches):
    """M161's stage. The switch (child_of) picks the child: MOVE = m190.play_stage's MOVE branch (M186's child call for call), SAFE = M176's stage function
    unchanged."""
    a = m112._ns(argv[1:])
    _STAGE['k'] = int(a.stage)                                                # so model_path / committed_model_sha answer for THIS stage's child
    if child_of(who_of(a.cand), a.stage) == SAFE:
        return _M176['play_stage'](argv, row, switches)
    with as_move():
        return m190.play_stage(argv, row, switches)


def stage_argv(a, p, stage, diff, seed, prefix, flag):
    """M161's stage argv with the per-stage model (the only change: the candidate is the game's, the model is its stage's child's)."""
    c = cand(p)
    return ['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', c, '--model', str(model_path_of(p, child_of(who_of(c), stage))),
            '--stage', str(stage), '--difficulty', str(diff), '--seed', str(seed), '--arm', BOMB, '--out-prefix', str(prefix), *([flag] if flag else [])]


NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED,
             BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX, ME=ME, _WHO=_WHO, seed_allowed=seed_allowed,
             seed_scan=seed_scan, cand=cand, who_of=who_of, model_path=model_path, committed_model_sha=committed_model_sha, play_stage=play_stage,
             stage_argv=stage_argv)


def rebind(who=MIX):
    """This file's names over M176's module, then M176's own rebind (which puts them over M167's / M161's)."""
    vars(m176).update(NAMES)
    return m176.rebind(who)


rebind()


@contextlib.contextmanager
def as_m178():
    """M178's own names over M176 (its committed SAFE games are loaded with them); this file's names afterwards."""
    vars(m176).update(_M176)
    try:
        yield
    finally:
        rebind()


# ------------------------------------------------------------------ the per-stage checks (tested)
def side_of(x, w):
    """One stage's side records, read for the child that played it: MOVE = M190's check (swept answered every decision, skip layer for this model, 630 inputs with
    add_in), SAFE = M173's check through M176 (swept, skip says SAFE)."""
    if w == MOVE:
        return m190.check_side_records(m190._side(x))
    bad = list(m176.side_records(x, m176.SAFE))
    if pathlib.Path(f"{x['prefix']}.m186.json").exists():
        bad.append('a SAFE stage wrote the MOVE input record')
    return bad


def check_mix_stages(g, who=None):
    """The switch did what the preregistration says: every stage was played by the child the switch names for it, with that child's committed model and that
    child's side records. Returns (failures, per-stage table)."""
    bad, per = [], []
    p, w = g['lineage'], who or who_of(g['cand'])
    for x in g['eps']:
        k = int(x['stage_record']['stage'])
        c = child_of(w, k)
        got, want = x['ep']['model_sha256'], committed_sha_of(p, c)
        if got != want:
            bad.append(f'stage {k}: model {got[:12]} is not {c}')
        bad += [f'stage {k}: {s}' for s in side_of(x, c)]
        per.append({'stage': k, 'child': c, 'model_sha256': got, 'model_is_committed': got == want})
    if [r['stage'] for r in per] != list(range(1, len(per) + 1)):
        bad.append('the stages are not 1..n in order')
    if w == MIX and [r['child'] for r in per] != [MOVE if k in MOVE_STAGES else SAFE for k in range(1, len(per) + 1)]:
        bad.append('the children played are not MOVE on 1-5 and SAFE on 6')
    return bad, per


CARRY = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze', 'deaths', 'bombs_used')
EXACT = ('deaths', 'bombs_used')


def handover(g, at=5):
    """Step 0 (d) / report: what the MOVE path left at the end of Stage `at` is what the SAFE child started Stage `at` + 1 with. Deaths and Bombs used carry
    exactly, nothing the player holds falls, and M161's balance covers every gain at that stage change (its failures are already fatal to the game)."""
    rows = g['stages']
    if len(rows) <= at:
        return {'reached': False, 'pass': None, 'stages': len(rows)}
    a, b = rows[at - 1]['end'], rows[at]['start']
    bal = g61.balance(rows)
    mv = [m for m in bal['stage_changes'] if m['from'] == at]
    lost = {k: [a[k], b[k]] for k in CARRY if int(b[k]) < int(a[k])}
    exact = {k: [a[k], b[k]] for k in EXACT if int(a[k]) != int(b[k])}
    return {'reached': True, 'at': at, 'left_by_stage_%d' % at: {k: int(a[k]) for k in CARRY}, 'carried_into_stage_%d' % (at + 1): {k: int(b[k]) for k in CARRY},
            'balance_at_the_change': mv, 'balance_failures': bal['failures'], 'fell': lost, 'not_exact': exact,
            'pass': not lost and not exact and not bal['failures']}


def load_mix_game(out_dir, cp, p, first, who=MIX):
    """One game through M161's loader (every pinned integrity check) with both committed shas, then the per-stage switch / side-record check."""
    rebind(who)
    with mix_shas():
        g = g61.load_game(out_dir, cp, p, first, DIFF)
    bad, per = check_mix_stages(g, who)
    if bad:
        raise RuntimeError(f"record integrity failure in {p}_{first}: {bad}")
    g['per_stage_child'] = per
    return g


# ------------------------------------------------------------------ children
def cmd_game(a):
    """Child: one whole game (M161's, unchanged): MIX, or one forced arm for the step-0 identity paths."""
    rebind(a.who)
    if a.identity:
        argv = g61.stage_argv
        g61.stage_argv = lambda *x: argv(*x[:-1], '--identity')
    elif a.who != MIX:
        sys.exit('M192: only MIX plays, and SAFE only the reproduced M178 game')
    return g61.cmd_game(a)


def cmd_probe(a):
    """Child (step 0 (b)): this file's MOVE child on M190's committed probe start, in a process that plays nothing else; the first 200 forward passes (inputs,
    movement and skill logits) go to <out-prefix>.probe.npz and the process ends. Nothing here is counted."""
    k, p, x = PROBE
    rebind(MOVE)
    m190.install_probe(f'{a.out_prefix}.probe.npz', exit_after=True)
    argv = ['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', cand(p, MOVE), '--model', str(model_path_of(p, MOVE)),
            '--stage', str(k), '--difficulty', str(DIFFS[DIFF]), '--seed', str(x), '--arm', BOMB, '--out-prefix', str(a.out_prefix), '--check']
    return play_stage(argv, f's{k}{DIFF}', dict(m176.STACK))


# ------------------------------------------------------------------ queue, shards, stops (tested)
def queue():
    """[(lineage, first seed)]: seed-group-major, the lineage order rotating every four groups (M161's / M178's / M190's)."""
    return [(PARENTS[(i // 4 + k) % 3], FIRST[DIFF][i]) for i in range(16) for k in range(3)]


def shard_games(phase, i, delivered=None):
    """One game per shard. main: queue position i (0-39). rest: the i-th game still missing (normally the last 8 of the queue)."""
    if phase == 'main':
        if not 0 <= int(i) < N_MAIN:
            raise ValueError('shard out of range')
        return [queue()[int(i)]]
    have = set(delivered or ())
    miss = [g for g in queue() if g not in have]
    if not 0 <= int(i) < len(miss):
        raise ValueError(f'rest shard {i} of {len(miss)} missing games')
    return [miss[int(i)]]


def main_fits(used):
    """Pure. step 0 + 40 own-worst stops + the replay reserve inside the hard stop."""
    total = int(used) + N_MAIN * GAME_WORST + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'stop_each': GAME_WORST}


def rest_gate(used, charged_main, delivered_main, missing):
    """Pure (M176's wave-2 rule): step 0 + the charged decisions of finished main shards + the stops of unfinished ones + every rest stop + the replay reserve
    must stay inside the hard stop."""
    unfinished = max(0, N_MAIN - int(delivered_main))
    total = int(used) + int(charged_main) + unfinished * GAME_WORST + len(missing) * GAME_WORST + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP and 0 < len(missing) <= N_GAMES - N_MAIN + unfinished, 'total_if_all_stop': total, 'stop_each': GAME_WORST,
            'unfinished_main_shards': unfinished, 'missing': [list(m) for m in missing], 'used': int(used), 'charged_main': int(charged_main),
            'room': TOTAL_HARD_STOP - int(used) - int(charged_main) - unfinished * GAME_WORST - REPLAY_RESERVE}


def delivered(phase, results=None):
    """(lineage, first) of every committed game of a phase's job."""
    root, out = pathlib.Path(results or RESULTS) / JOBS[phase], set()
    if root.exists():
        for d in sorted(x for x in root.iterdir() if x.is_dir() and (x / 'SHA256SUMS').exists()):
            for f in d.glob(f"{CP[phase]}/games/*_*.json"):
                p, x = f.stem.split('_')
                out.add((int(p), int(x)))
    return out


def charged(phase, results=None):
    root, n = pathlib.Path(results or RESULTS) / JOBS[phase], 0
    if root.exists():
        for f in root.glob(f'*/{phase}/budget_*.json'):
            n += sum(json.loads(f.read_text())['charged'].values())
    return n


# ------------------------------------------------------------------ step 0
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


def cmd_local(a):
    """(c) the MIX pipeline game + its open-loop replay, (a) the reproduced M178 SAFE game, (b) this file's MOVE child on M190's probe start (it ends after 200
    forward passes and is charged its worst case)."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget_local.json', CHECKS_LIMIT)
    d, p, first = ID_GAME
    gid, gpi = out / 'identity' / 'games' / f'{p}_{first}', out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    probe = out / 'probe' / 'm192_move_child'
    lib = ['--library', a.game_library, '--resource-path', a.game_resource_path]
    T = g61.GAME_TIMEOUT_S

    def pipeline():
        if not pathlib.Path(f'{gpi}.json').exists():
            m190.run_checked(bud, m93, f'pipeline_mix{ATTEMPT}', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0), '--diff', DIFF,
                                                             '--first', str(PIPE_FIRST[DIFF]), '--who', MIX, '--check'], gpi, GAME_WORST, T)
        if not (out / 'replay.json').exists():
            n = json.loads(pathlib.Path(f'{gpi}.json').read_text())['decisions']
            m190.run_checked(bud, m93, f'replay_mix{ATTEMPT}', ME + ['replay', *lib, '--game', str(gpi), '--out-prefix', str(out / 'replay')], out / 'replay', n, T)

    def identity():
        if not pathlib.Path(f'{gid}.json').exists():
            m190.run_checked(bud, m93, 'identity_game', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d,
                                                              '--first', str(first), '--who', SAFE, '--identity'], gid, GAME_WORST, T)
        if not pathlib.Path(f'{probe}.probe.npz').exists():
            m190.run_checked(bud, m93, 'probe_move_child', ME + ['probe', '--library', a.library, '--resource-path', a.resource_path,
                                                                 '--out-prefix', str(probe)], probe, CAPS[PROBE[0]] + 15, 3600)
    errs = m93.pool_run([pipeline, identity], a.nproc)
    if errs:
        sys.exit(f'M192 local checks failed: {errs}')
    return 0


def cmd_step0(a):
    """(a)-(d) from `local`, (e) the seed scan -> checks/checks.json."""
    od, res = pathlib.Path(a.out_dir), {'task': TASK_ID}
    out = od / 'checks'
    res['pins'] = {**PIN, **m190.PIN, **m178.PIN, **m176.PIN, **m167.PIN, **m173.PIN}
    res['driver'] = {'m192_mix_stage_policy.py': fec.sha256(__file__)}
    res['library_sha256'], res['game_library_sha256'], res['seed_scan'] = fec.sha256(a.library), fec.sha256(a.game_library), seed_scan()
    res['models'] = {cand(p, w): {'sha256': fec.sha256(model_path_of(p, w)), 'committed': committed_sha_of(p, w)} for w in (SAFE, MOVE) for p in PARENTS}
    res['switch'] = {'move_stages': list(MOVE_STAGES), 'safe_stages': list(SAFE_STAGES),
                     'argv_models': {str(k): str(pathlib.Path(stage_argv(a, P0, k, DIFFS[DIFF], 0, 'x', None)[8]).relative_to(HERE)) for k in sorted(CAPS)}}
    # (a) the switch forced to SAFE everywhere
    d, p, first = ID_GAME
    rebind(SAFE)
    g = m176.load_safe_game(out, 'identity', p, first, d)
    ref = M178_OUT / 'cp1' / 'safe'
    r0 = json.loads((ref / 'games' / f'{p}_{first}.json').read_text())
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, r0),
                   'replay_file': m167.same_tsr(out / 'identity' / 'games' / f'{p}_{first}.tsr', ref / 'games' / f'{p}_{first}.tsr')}}
    for r in g['stages']:
        pre, rp = g61.stage_prefix(out, 'identity', r['row'], p, r['seed']), ref / r['row'] / f'm178_safe215_of_{p}' / BOMB / str(r['seed'])
        eq[r['row']] = {**m167.same_records(pre, rp),
                        **{f'{s}_side_record': json.loads(pathlib.Path(f'{pre}.{s}.json').read_text()) == json.loads(pathlib.Path(f'{rp}.{s}.json').read_text())
                           for s in ('skip', 'swept') if pathlib.Path(f'{rp}.{s}.json').exists()}}
    res['identity_game'] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'stages': len(g['stages']),
                            'decisions': g['decisions'], 'pass': len(g['stages']) == len(r0['stages']) and all(all(v.values()) for v in eq.values())}
    # (c) + (d) the switch itself, in one pipeline game
    rebind(MIX)
    g = load_mix_game(out, 'pipeline', P0, PIPE_FIRST[DIFF])
    rp = json.loads((out / 'replay.json').read_text())
    f = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok(g),
                       'balance': g61.balance(g['stages']), 'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                       'genuine_game': g61.genuine_game(g) if g['one_credit_clear'] else None, 'switches': [r['switches'] for r in g['stages']],
                       'per_stage_child': g['per_stage_child'], 'handover': handover(g),
                       'layers': m167.layer_restarts(g, lambda r: g61.stage_prefix(out, 'pipeline', r['row'], P0, r['seed'])),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    # (b) the MOVE child against M190's two committed probe files
    pr = out / 'probe' / 'm192_move_child.probe.npz'
    res['probe'] = {'mine': str(pr.relative_to(od)), 'refs': {str(q.relative_to(HERE)): m190.probe_equal(pr, q) for q in PROBE_REF}}
    res['probe']['pass'] = all(v['pass'] for v in res['probe']['refs'].values())
    res['decisions'] = dict(json.loads((out / 'budget_local.json').read_text())['charged'])
    res['total_decisions'] = sum(res['decisions'].values())
    stack = m167.SWITCHES[m167.LASER]
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q[0] for q in pl['genuine_clears']) and pl['replay']['pass']
               and pl['verify_replay_by_the_game']['pass'] and not any(pl['unexplained_invulnerability']) and len(pl['stages']) == len(CAPS)
               and all(s == stack for s in pl['switches']) and all(r['model_is_committed'] for r in pl['per_stage_child'])
               and [r['child'] for r in pl['per_stage_child']] == [child_of(MIX, k) for k in sorted(CAPS)]
               and all(q['aim_observations'] == q['decisions'] + 1 for q in pl['layers']))
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity_game': res['identity_game']['pass'], 'probe': res['probe']['pass'], 'pipeline': bool(ok_pipe),
                         'handover': pl['handover']['pass'] is True, 'budget': res['total_decisions'] <= CHECKS_LIMIT,
                         'main_fits': main_fits(res['total_decisions'])['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'per_stage_child', 'handover',
                                         'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the counted games (runner)
def cmd_runner(a, phase):
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M192 needs its preregistration and passing step-0 checks')
    for p in PARENTS:
        for w in (MOVE, SAFE):
            if committed_sha_of(p, w) != fec.sha256(model_path_of(p, w)):
                sys.exit(f'M192: the {w} model of {p} is not the committed one')
    if int(a.hard_stop) != GAME_WORST:
        sys.exit("M192: every shard plays one game and its stop is that game's own worst case")
    if phase == 'main':
        games = shard_games('main', a.shard)
    else:
        have = delivered('main')
        games = shard_games('rest', a.shard, have)
        r = rest_gate(used_before(), charged('main'), len(have), [g for g in queue() if g not in have])
        if not r['ok']:
            sys.exit(f'M192: the rest gate is not open: {r}')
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


def cmd_rest_stops(a):
    have = delivered('main', a.results_dir)
    miss = [g for g in queue() if g not in have]
    r = rest_gate(used_before(a.out_dir), charged('main', a.results_dir), len(have), miss)
    r['main_delivered'] = len(have)
    r['shards'] = {f'rest-s{i}': [list(shard_games('rest', i, have)[0]), GAME_WORST] for i in range(len(miss))}
    print(json.dumps(r, indent=1))
    return 0 if r['ok'] else 1


# ------------------------------------------------------------------ the rule and the report
def m178_reference():
    """M178's committed SAFE Lunatic games through M178's own loader (every pinned check), with the files it reads sha-checked against M178's manifest."""
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M178_OUT / 'SHA256SUMS').read_text().splitlines())}
    for p in PARENTS:
        for x in FIRST[DIFF]:
            rel = f'cp1/safe/games/{p}_{x}.json'
            if man.get(rel) != fec.sha256(M178_OUT / rel):
                raise RuntimeError(f'M178 manifest mismatch {rel}')
    if man.get('result.json') != fec.sha256(M178_OUT / 'result.json'):
        raise RuntimeError('M178 manifest mismatch result.json')
    with as_m178():
        games = m178.load_arm(M178_OUT, SAFE, DIFF)
    r = json.loads((M178_OUT / 'result.json').read_text())['per_difficulty'][DIFF]
    if (sum(m176.deaths(g) for g in games), sum(g['one_credit_clear'] for g in games)) != (r['lives_lost'][SAFE], r['clears'][SAFE]):
        raise RuntimeError('M178 reference does not reproduce its result.json')
    rebind(MIX)
    return games


def m190_report():
    """M190's committed MOVE-WG result, manifest-checked (report only: its pairs, clears and per-stage table)."""
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M190_OUT / 'SHA256SUMS').read_text().splitlines())}
    if man.get('result.json') != fec.sha256(M190_OUT / 'result.json'):
        raise RuntimeError('M190 manifest mismatch result.json')
    j = json.loads((M190_OUT / 'result.json').read_text())
    return {'verdict': j['verdict'], 'pairs': [tuple(x) for x in j['pairs']], 'lives_lost': j['rule']['lives_lost'], 'clears': j['rule']['clears'],
            'by_stage': j['by_stage']['move'], 'bombs_by_source': j['bombs_by_source']['move'], 'report': j['report']['move'],
            'per_lineage_clears': {p: v['move'] for p, v in j['per_lineage_clears'].items()}}


def where(out_dir, p, first):
    f = [ph for ph in ('main', 'rest') if (pathlib.Path(out_dir) / EV[ph] / 'games' / f'{p}_{first}.json').exists()]
    return f[0] if len(f) == 1 else None if not f else 'twice'


def final_rule(pairs, clears, all_genuine, replays_ok, per_lineage):
    """pairs = [(MIX lives lost, SAFE lives lost)]; clears = {MIX: n, SAFE: n} genuine one-credit clears; per_lineage = {lineage: {MIX: n, SAFE: n}}.
    M176's pinned bootstrap (10,000 resamples, random.Random(176), ratio of sums); M192's bars (the effect-size bar is 0.95, see the header)."""
    ls, lr = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
    ratio = Fraction(ls, lr)
    up, lo = m176.bootstrap_upper(pairs)
    d = int(clears[MIX]) - int(clears[SAFE])
    guard = {str(p): int(v[MIX]) - int(v[SAFE]) for p, v in per_lineage.items()}
    cond = {'ratio': ratio <= MAX_RATIO, 'D': d >= MIN_D, 'bootstrap_upper': up < MAX_UPPER, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    guard_ok = all(v >= -GUARD_LOSS for v in guard.values())
    v = 'FALSIFIED' if ratio >= FALS_RATIO or d <= FALS_D else 'SUPPORTED' if all(cond.values()) and guard_ok else 'INDETERMINATE'
    return {'lives_lost': {MIX: ls, SAFE: lr}, 'ratio': ratio, 'ratio_float': float(ratio), 'bootstrap95': [float(lo), float(up)], 'D': d, 'clears': dict(clears),
            'guard_lineage_D': guard, 'guard_ok': guard_ok, 'conditions': cond, 'verdict': v, 'also_meets_m190_bar_0.93': ratio <= M190_RATIO_BAR,
            'thresholds': {'ratio': str(MAX_RATIO), 'D': MIN_D, 'bootstrap_upper': '< 1', 'falsified': 'ratio >= 1 or D <= -3',
                           'guard': 'no lineage loses > 2 clears'}}


def compute(out_dir):
    od = pathlib.Path(out_dir)
    loc = {(p, x): where(od, p, x) for p, x in queue()}
    if any(v in (None, 'twice') for v in loc.values()):
        return {'verdict': 'INCOMPLETE', 'missing': [f'{p}_{x}' for (p, x), v in loc.items() if v is None],
                'twice': [f'{p}_{x}' for (p, x), v in loc.items() if v == 'twice']}
    mix = [load_mix_game(od, EV[loc[(p, x)]], p, x) for x in FIRST[DIFF] for p in PARENTS]
    safe = m178_reference()
    m190r = m190_report()
    pairs, gen, bad = [], {}, {}
    per = {str(p): {MIX: 0, SAFE: 0} for p in PARENTS}
    clears = {MIX: 0, SAFE: 0}
    for mv, sf in zip(mix, safe):
        if (mv['lineage'], mv['first_seed']) != (sf['lineage'], sf['first_seed']):
            raise RuntimeError('unpaired games')
        pairs.append((m176.deaths(mv), m176.deaths(sf)))
    for w, games in ((MIX, mix), (SAFE, safe)):
        for g in games:
            key = f"{w}/{g['lineage']}/{g['first_seed']}"
            if x := g61.chain_ok(g) + g61.balance(g['stages'])['failures']:
                bad[key] = x
            if g['one_credit_clear']:
                ok = g61.genuine_game(g)
                gen[key] = ok
                if ok[0]:
                    clears[w] += 1
                    per[str(g['lineage'])][w] += 1
    stages_ok = all(x['genuine'][0] for games in (mix, safe) for g in games for x in g['eps'] if x['stage_record']['cleared'])
    all_gen = not bad and stages_ok and all(v[0] for v in gen.values())
    won = [g for g in mix if g['one_credit_clear']]
    low = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    f = od / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    v = j.get('verify_replay_by_the_game') if j else None
    rp = {'lowest_cleared_game': low, 'replay': j,
          'ok': low is None or bool(j and j['pass'] and j['game'] == f'{low[1]}_{low[0]}' and j['stages'] == len(CAPS) and v and v.get('pass'))}
    rule = final_rule(pairs, clears, all_gen, rp['ok'], per)
    by_lin = {str(p): [pr for pr, g in zip(pairs, mix) if g['lineage'] == p] for p in PARENTS}
    no87 = [pr for pr, g in zip(pairs, mix) if g['lineage'] != 48700]
    switch = {f"{g['lineage']}_{g['first_seed']}": [r['child'] for r in g['per_stage_child']] for g in mix}
    hand = [handover(g) for g in mix]
    out = {'task': TASK_ID, 'verdict': rule['verdict'], 'rule': rule, 'pairs': pairs, 'chain_or_account_failures': bad, 'genuine': gen, 'replay': rp,
           'per_lineage_clears': per, 'where': {f'{p}_{x}': v for (p, x), v in loc.items()}, 'per_stage_child': switch,
           'report': {MIX: m176.game_report(mix), SAFE: m176.game_report(safe)},
           'by_stage': {MIX: m190.stage_report(mix), SAFE: m190.stage_report(safe)},
           'bombs_by_source': {MIX: m190.bombs_by_source(mix), SAFE: m190.bombs_by_source(safe)},
           'decisions': {MIX: sum(g['decisions'] for g in mix), 'safe_m178': sum(g['decisions'] for g in safe)}}
    out['handover'] = {'games_reaching_stage_6': sum(h['reached'] for h in hand), 'all_clean': all(h['pass'] for h in hand if h['reached']),
                       'failures': [h for h in hand if h['reached'] and not h['pass']],
                       'carried_into_stage_6': {k: sum(h['carried_into_stage_6'][k] for h in hand if h['reached']) for k in ('lives', 'bombs', 'stored_power')}}
    out['report_only'] = {'per_lineage_ratio': m178.per_lineage_ratios(by_lin),
                          'without_48700': {'pairs': len(no87), 'ratio': float(Fraction(sum(x[0] for x in no87), sum(x[1] for x in no87))) if no87 else None,
                                            'clears': {w: sum(per[str(p)][w] for p in PARENTS if p != 48700) for w in (MIX, SAFE)}},
                          'm190_move_wg': m190r,
                          'v_m190_move_wg': {'same_safe_column': [x[1] for x in pairs] == [x[1] for x in m190r['pairs']],
                                             'lives_lost': {MIX: sum(x[0] for x in pairs), 'move_wg': sum(x[0] for x in m190r['pairs'])},
                                             'ratio_mix_over_move': (float(Fraction(sum(x[0] for x in pairs), sum(x[0] for x in m190r['pairs'])))
                                                                     if sum(x[0] for x in m190r['pairs']) else None),
                                             'clears': {MIX: clears[MIX], 'move_wg': m190r['clears']['safe']},
                                             'additive_prediction': {'stages_1_5_move_plus_stage_6_safe':
                                                                     (sum(int(v['lives_lost']) for k, v in m190r['by_stage'].items() if int(k) in MOVE_STAGES)
                                                                      + sum(int(v['lives_lost']) for k, v in m190.stage_report(safe).items()
                                                                            if int(k) in SAFE_STAGES))}}}
    return out


SHOW = ('verdict', 'rule', 'per_lineage_clears', 'chain_or_account_failures', 'decisions', 'handover', 'report_only', 'by_stage')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1, OUT_DIR/rest; replay the lowest-seed MIX clear; verify it with the game."""
    m93, od = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    runners = {}
    for ph, sub in (('main', 'cp1'), ('rest', 'rest')):
        root = pathlib.Path(a.results_dir) / JOBS[ph]
        if root.exists():
            _, runners[ph] = fec.collect_outputs(root, ph, od / sub)
            (od / sub / 'budget.json').replace(od / f'budget_{ph}.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1))
        sys.exit('M192 games incomplete')
    games_charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_*.json'))
    x = r['replay']
    if x['lowest_cleared_game'] is not None and not (od / 'replay.json').exists():
        if used_before(a.out_dir) + games_charged + GAME_WORST > TOTAL_HARD_STOP:
            sys.exit('M192: the replay could pass the hard stop')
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
    r = compute(od)
    r['runners'] = runners
    r['replay_decisions'] = json.loads((od / 'replay.json').read_text())['steps'] if (od / 'replay.json').exists() else 0
    r['total_decisions'] = used_before(a.out_dir) + games_charged + r['replay_decisions']
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in (*SHOW, 'total_decisions')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'chain_or_account_failures', 'per_stage_child', 'handover', 'report_only', 'by_stage')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m192-main', 'm192-rest'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'replay', 'probe', 'local', 'step0', 'collect', 'recompute', 'rest-stops', 'seed-scan')}
    for n in ('game', 'replay', 'probe', 'local', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local', 'step0', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
    for n in ('step0', 'collect'):
        s[n].add_argument('--taisei-exe', required=True)
    s['local'].add_argument('--nproc', type=int, default=2)
    for n in ('game', 'local', 'step0', 'collect', 'recompute', 'rest-stops'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    for n in ('collect', 'rest-stops'):
        s[n].add_argument('--results-dir', default=str(RESULTS))
    s['game'].add_argument('--cp', default=CP['main'])
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=MIX, choices=(SAFE, MOVE, MIX))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    s['probe'].add_argument('--out-prefix', required=True)
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'replay':
        rebind(MIX)
        return g61.cmd_replay(a)
    return {'game': cmd_game, 'probe': cmd_probe, 'local': cmd_local, 'step0': cmd_step0, 'm192-main': lambda x: cmd_runner(x, 'main'),
            'm192-rest': lambda x: cmd_runner(x, 'rest'), 'collect': cmd_collect, 'recompute': cmd_recompute, 'rest-stops': cmd_rest_stops}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
