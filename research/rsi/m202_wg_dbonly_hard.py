#!/usr/bin/env python3
"""M202 (lane B, LONG, eval only): does the hold rule generalise across DIFFICULTY? DBONLY over the whole HARD game on one credit.

Brief claude/taisei-rsi-worker-brief-20261225-b.md, "LANE B -- work package B1" (supervisor Cycle 171, dispatched by Cycle 173).
H202: applying M194's threshold guard at threshold `None` (cancel EVERY alive Bomb request; M152's DBONLY, with M150's death-bomb layer still firing while not
  alive) to M192b's MIX HARD composition loses FEWER LIVES over the whole Hard game on one credit than M192b's own committed MIX Hard arm on the same 48 starts,
  without losing clears.
WHY IT IS THE RIGHT NEXT QUESTION, and what it cannot borrow: M195 verified exactly this rule on LUNATIC (T-20261128-662: lives 281 v 339, L 0.828909, clears
  48 v 48, bootstrap 95 % upper 0.894) -- and M192b is the standing warning that a composition verified on Lunatic is NOT thereby established on Hard
  (T-20261128-659: INDETERMINATE on the bootstrap upper bound ALONE, L 0.921933, D +1, upper 1.0078, per-lineage L 0.978 / 0.931 / 0.857 -- one lineage carried
  it). Nothing of M195's verdict is re-derived here and nothing of it transfers: this is the same rule measured again on a different difficulty, against a
  comparator that is already committed.

THIN DRIVER over two pinned task files, NEITHER EDITED (and through them the pinned m192_mix_stage_policy.py / m194_hold_threshold.py / m190 / m178 / M176 /
M167 / M161 chain):
  * the arm: m195_wg_dbonly.py. Its guard, its reachability construction, its records, its gates, its loaders, its rules, its queue / shards / stops, its
    collect and its recompute are M195's, unchanged. M195 installs M194's guard per stage on the ONE pinned call that BOTH children reach
    (full_stack.install -> m152.install_hold; MOVE: m190.play_stage -> g61.full.install, SAFE: M176's play_stage -> g61.full.install), with the pinned hold
    layer forced to M152's REF (hold1=False: it logs, it cancels nothing), and M161's whole game restores every repo module between stages, so one wrapper per
    stage is exactly one guard per stage.
  * the composition and the comparator's identity: m192b_mix_hard.py -- M192's per-stage switch (MOVE's stack child on Stages 1-5, SAFE-215's on Stage 6) with
    M192b's own HARD constants (difficulty h, M178's Hard starts, its candidate prefix, its evidence folder, its jobs).
  This file puts its own constants and five names over those modules and calls M195's own rebind. No stage code, no guard code and no rule code is rewritten.
ARMS: `mix` = WGDBH, the counted arm (threshold None = M194's DBONLY). `idwg` = the step-0 identity only (threshold 1 = M152's HOLD1 exactly, which is what
  M192b itself played), never counted. Both play the same composition. SAFE / MOVE are never played whole here.
COMPARATOR: M192b's OWN 48 committed MIX HARD games (T-20261128-659, evidence/m192b_mix_hard_20261224: 39 `main` + 9 `rest`, lives lost 248, clears 48 of 48) --
  the same 48 starts, the same children, the same committed models, the shipped HOLD1 rule. Paired, manifest-checked, its result reproduced, NEVER replayed and
  never re-run: the comparator costs ZERO decisions. M192b's verdict against M178's SAFE Hard arm is NOT re-derived and is not this task's question; only its
  MIX arm's own games are read.
SEEDS: M192b's Hard panel 173096-173191 (= M178's Hard game starts; evaluation only, re-used on purpose, same caps, Stage 6 at 40,000) + pipelines
  187768-187773 (lane B's own range, strict scan first). Lane A holds the Lunatic panel replays and 190724-190729 this cycle, so the two panels do not collide.
  No dev seed, no sealed seed, no training.

WHICH CHECKS GATE AND WHICH ONLY REPORT (the standing rule of Cycle 163; recount/raw_recount.py asserts exactly this gating set and defers the rest):
  CP0 GATE (24 of the 48 games = the first 8 starts of each lineage = the first 24 of M192's own queue): L(24) = lives lost WGDBH / MIX-Hard on those 24 pairs
    <= 0.97 AND genuine one-credit clears 24 of 24 (M192b's MIX cleared all 24) AND integrity clean (chain / account / M161 balance, every cleared stage
    genuine, the per-stage switch, the hand-over gate, the guard records). CP0 CHOOSES NOTHING -- there is one arm -- and its 24 games are RE-USED in the
    verdict, not replayed. An unambiguous PASS self-continues to CP1 in the same session (G7 2a); a miss or a borderline result ENDs with a wake.
  CP1 / FINAL GATE (the other 24 games; the verdict is over all 48): L <= 0.93 AND the paired-game bootstrap 95 % upper bound of L < 1.00 (M176's pinned
    bootstrap, random.Random(176), 10,000 resamples, ratio of sums) AND D = genuine one-credit clears WGDBH - MIX >= 0 (M192b's MIX = 48 of 48, so WGDBH must
    clear all 48) AND every clear genuine AND no lineage loses more than 1 clear AND the lowest-seed WGDBH clear replays digest-equal and passes the game's own
    --verify-replay AND the hand-over GATE holds in every counted game AND the guard records hold in every counted stage.
  GUARD GATE (per counted stage, M194's own record check through M195's check_hold_stages): check_hold2 passes, the record's threshold is None, EVERY alive
    request was cancelled, NO request while not alive was cancelled, and the pinned record is REF with nothing cancelled.
  HAND-OVER GATE (per game, at the Stage 5 -> 6 change; M192b's / M195's integrity version, not the strict rule the supervisor ruled defective in Cycle 163):
    deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every bomb_fragments fall is exactly -400 with the Bomb count +1; no M161
    balance failure at the change.
  SUPPORTED iff every final GATE condition holds. FALSIFIED iff L >= 1.00 OR D <= -2. Else INDETERMINATE -- in particular D = -1 with a large lives gain is
    INDETERMINATE and goes to the supervisor for a ruling, not decided here.
  REPORT, never gating: M195's own Lunatic numbers beside this panel's (L 0.828909, 58 lives won) and M192b's own L against SAFE Hard (0.921933); the 0.88
    report bar; per-lineage L and clears (M192b's Hard spread 0.978 / 0.931 / 0.857 is the thing to look at, because one lineage carried its point estimate);
    without 48700; the strict hand-over rule and `stored_power` falls; the mechanism table; M192b's lives-by-stage row beside this arm's.
READ BEFORE THE NUMBERS (the brief's own instruction): M192b failed on the BOOTSTRAP ALONE. If this panel's point estimate lands near 0.92 rather than near
  M195's 0.83, expect the same bound to decide it. The interval is reported plainly either way; no bar moves after the games.
MECHANISM (report, decides nothing): per 1,000 alive and per stage, WGDBH v M192b's MIX -- hits (lasers separately), lives lost, Bombs cast by source, death-
  bombs per hit, alive frames; the guard's cancellations by stock and by stage; Bombs held at each stage change and at the end. M195's Lunatic mechanism is the
  prediction to read it against: there the arm took MORE hits (994 v 787) and won anyway, by converting them (706 death-bomb saves v 443).
STEP 0 (<= 450,000; local, `local` then `step0`; a whole Hard game is ~ 104,000 decisions, so the identity and the pipeline game run in parallel):
  (a) REACHABILITY + IDENTITY in one game, the decisive check -- the guard at threshold 1 (= HOLD1, exactly what M192b played) replays M192b's committed MIX
  HARD game 48500 / 173096 (103,670 decisions, cleared, the lowest-seed clear M192b itself replayed) on every field, stage record, side record and replay-file
  event and on its decision count, with the hold layer compared by M194's derived equivalence identity_hold_equal (byte equality of that one record is expected
  false: the pinned layer is REF here and logs only the survivors); (b) one WGDBH pipeline whole game 48600 / 187768 (--check: independent swept recomputation)
  -- chain / account / M161 balance clean, no unexplained invulnerability, the per-stage child / committed sha / side records right on all six stages, the
  hand-over GATE clean, its open-loop replay digest-equal and the game's own --verify-replay passing; (c) the guard's record PER STAGE AND PER CHILD on that
  game: every alive request cancelled, none while not alive, the pinned record REF with nothing cancelled -- the reachability proof on both children, which is
  the brief's step-0 requirement; (d) seeds 187768-187773 free (strict scan); (e) the model gates equal on all six stages; (f) report only: the comparator's
  manifest and its reproduced result (248 lives, 48 clears).
BUDGET: step 0 <= 450,000 + CP0 <= 2,700,000 charged + CP1 <= 2,700,000 charged + one replay <= 150,090; soft 6,000,000, hard 7,000,000. Every shard plays ONE
  whole game with a stop equal to that game's OWN worst case (150,090) and label_procs 1, so no game can be refused by the fan-out budget's worst-case reserve
  and there is no rest wave by surprise. A phase whose CHARGED total would pass its cap is INCOMPLETE rather than cut (M192b's 48 Hard games charged 5,050,978,
  mean 105,229, range 101,578-110,735, so 24 games charge ~ 2.53M). The all-48-stopped hypothetical (450,000 + 48 x 150,090 + 150,090 = 7,804,410) does NOT fit
  the 7,000,000 hard stop and is not meant to: the phase caps are what bound the spend, exactly as they did for M195, and `fits` is reported rather than gating
  for that reason (disclosed in the preregistration's limits, written before any counted game).
Modes: game / replay (children, M192's), local, step0, m202-cp0 / m202-cp1 / m202-rest0 / m202-rest1 (runner entries), stops, rest-stops, seed-scan, collect,
  recompute.
NOTE FOR TESTS AND CI: importing this module imports M195 (which imports M194, which rebinds M186's and M173's names) and M192b (which rebinds M192's own names
  to Hard), so test_m202_wg_dbonly_hard.py must run in its own process, like test_m195_wg_dbonly.py / test_m192b_mix_hard.py / test_m192_mix_stage_policy.py."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m195_wg_dbonly.py': '0718da09ed17b0086f65ae699eb01f6262f050ce45ad616e6b9b785ee7d726c4',
       'm192b_mix_hard.py': '7f587e027c4750d28cd50fa5a366a47854140ed6addd8573d8061527e309d41d'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M202: the pinned {_f} differs')
import m195_wg_dbonly as m195  # noqa: E402  (the arm; pins M192 and M194, and through them M190 / M178 / M176 / M167 / M161)

m192, m194, m176, m178, m167, m173, g61, m190 = m195.m192, m195.m194, m195.m176, m195.m178, m195.m167, m195.m173, m195.g61, m195.m190
m112, m150, m152, m166, wg, fec, tsb = m195.m112, m195.m150, m195.m152, m195.m166, m195.wg, m195.fec, m195.tsb
SAFE, MOVE, MIX, IDWG = m195.SAFE, m195.MOVE, m195.MIX, m195.IDWG
BOMB, PARENTS, CAPS = m195.BOMB, list(m195.PARENTS), m195.CAPS
GAME_WORST = m195.GAME_WORST
MOVE_STAGES, SAFE_STAGES = m195.MOVE_STAGES, m195.SAFE_STAGES
ARM_OF, threshold_of, switches = m195.ARM_OF, m195.threshold_of, m195.switches

import m192b_mix_hard as m192b  # noqa: E402  (the HARD composition; its import puts M192b's own constants on M192's module -- captured below, then replaced)

_M192B_OWN = {**{k: m195._M192_OWN[k] for k in ('CP', 'EV', 'child_of', 'play_stage', 'rebind', 'seed_allowed', 'committed_model_sha')},
              **{k: vars(m192)[k] for k in m192b.OVER}}                       # M192b's own names (its OVER) plus the M192 names it inherits rather than
#                                                                               replaces -- above all CP / EV, whose keys are its own 'main' / 'rest' phases.
#                                                                               M195 captured them from M192 before overriding, so these are M192's originals.
_M192_HANDOVER = m192b._M192_HANDOVER                                        # M192's raw hand-over record (M192b put its gated version on m192.handover)
_M195_HANDOVER = m195.handover                                               # M195's gate over that record (this file's handover() wraps it; capture first)

TASK_ID, PREREG_MARK, CP0_MARK, RESULT_MARK = 'M202', 'M202 preregistration', 'M202 CP0', 'M202 result'
OUT_DIR = HERE / 'evidence' / 'm202_wg_dbonly_hard_20261225'
PREFIX = {SAFE: 'm202_safe215_of_', MOVE: 'm202_move_of_', MIX: 'm202_wgdbh_of_', IDWG: 'm202_idwh_of_'}
DIFF, DIFFS = 'h', {'h': 3}
FIRST = {'h': list(range(173096, 173192, 6))}                                 # = M178's / M192b's HARD games, 16 starts x 3 lineages
P0, PIPE_FIRST = 48600, {'h': 187768}                                         # pipelines 187768-187773 (lane B's own range)
ID_GAME = ('h', 48500, 173096)                                               # M192b's committed MIX Hard game: the lowest-seed clear, 103,670 decisions
PROBE, PROBE_REF = (-1, -1, -1), ()                                           # no probe game: the MOVE branch is M192's, pinned by sha through M195 / M192b
SCAN_BLOCKS, LANE = ((187768, 187773),), m194.LANE_B
USED = [(187500, 187767), (187774, 187999), (42152, 42167), (43000, 43099)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 6_000_000, 7_000_000, 450_000
PHASE_CAP = {'cp0': 2_700_000, 'cp1': 2_700_000}
REPLAY_RESERVE = GAME_WORST
JOBS = {'cp0': 'm202-cp0-20261225', 'cp1': 'm202-cp1-20261225', 'rest0': 'm202-rest0-20261225', 'rest1': 'm202-rest1-20261225'}
REST_OF = {'rest0': 'cp0', 'rest1': 'cp1'}
CP = {'cp0': 'cp0/wgdbh', 'cp1': 'cp1/wgdbh', 'rest0': 'rest0/wgdbh', 'rest1': 'rest1/wgdbh'}
EV = dict(CP)
N_CP0, N_GAMES = 24, 48
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
M192B_OUT = m192b.OUT_DIR
M192B_PREFIX = m192b.PREFIX[MIX]                                              # 'm192b_mix6_of_': the comparator's per-stage record prefix
M195_OUT = m195.OUT_DIR                                                       # report only: M195's committed Lunatic result
CP0_GATING = ('L(24) = lives lost WGDBH / MIX-Hard on the first 24 pairs <= 0.97',
              'genuine one-credit clears 24 of 24',
              'integrity clean on all 24 games: chain / account / M161 balance, every cleared stage genuine, the per-stage switch, the hand-over gate, the '
              'guard records',
              'CP0 chooses nothing (one arm) and its 24 games are re-used in the verdict, not replayed')
GATING = ('L <= 0.93',
          'paired bootstrap 95 % upper bound of L < 1.00 (10,000 resamples, random.Random(176), ratio of sums)',
          'D >= 0 genuine one-credit clears (M192b MIX Hard = 48 of 48)',
          'every clear genuine',
          'no lineage loses more than 1 clear',
          'the lowest-seed WGDBH clear replays digest-equal and passes --verify-replay',
          'handover_gate in every counted game: deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every bomb_fragments fall is '
          'exactly -400 fragments with the Bomb count +1; M161 balance reports no failure at the stage change',
          'guard_gate in every counted stage: check_hold2 passes, threshold None, every alive request cancelled, none cancelled while not alive, the pinned '
          'hold record REF with nothing cancelled')
REPORTING = ("M195's verified Lunatic numbers beside this panel's (L 0.828909, lives 281 v 339, clears 48 v 48) -- a prediction, never a bar",
             "M192b's own ratio against M178's SAFE Hard arm (L 0.921933, D +1, bootstrap upper 1.0078) and its per-lineage spread 0.978 / 0.931 / 0.857",
             'L <= 0.88 (the mechanism prediction if Stage 6 alone improves by 25 %)',
             'per-lineage L and clears; without 48700',
             'the strict hand-over rule and stored_power / score-like falls at the stage change (the engine own stage-change accounting; defective check, '
             'Cycle 163)',
             'the mechanism table: hits and lives per 1,000 alive by stage, Bombs by source, death-bombs per hit, the guard cancellations by stock and stage, '
             'Bombs held at each stage change and at the end',
             "M192b's lives-by-stage row beside this arm's")


# ------------------------------------------------------------------ the comparator: M192b's own committed MIX HARD games (never replayed)
@contextlib.contextmanager
def as_m192b():
    """M192b's own names over M192's module (its committed games are loaded with them: its candidate prefix, its task id, its evidence folder), then this
    file's again. The pinned hold layer is also M192b's (hold1 ON) inside the block, because that is what its games were played with."""
    vars(m192).update(_M192B_OWN)
    m192.NAMES = dict(m192.NAMES, **{k: v for k, v in _M192B_OWN.items() if k in m192.NAMES})
    m192.rebind(MIX)                                                          # M192's OWN rebind (restored just above), not M195's: M192b's games were
    #                                                                           played with the pinned hold layer ON, so its switch dict must come back too
    try:
        yield
    finally:
        vars(m192).update(OVER)
        m192.NAMES = _M202_NAMES
        rebind(MIX)


def m192b_reference(games=None):
    """M192b's committed MIX HARD games through M192's own loader (every pinned check: both committed shas, the per-stage switch, side records, chain, account,
    M161 balance), with the files it reads sha-checked against M192b's manifest and its result reproduced (lives lost 248, clears 48 over all 48 games). Never
    replayed, never re-run: this comparator costs zero decisions."""
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M192B_OUT / 'SHA256SUMS').read_text().splitlines())}
    res = json.loads((M192B_OUT / 'result.json').read_text())
    if man.get('result.json') != fec.sha256(M192B_OUT / 'result.json'):
        raise RuntimeError('M192b manifest mismatch result.json')
    loc = {f'{p}_{x}': res['where'][f'{p}_{x}'] for x in FIRST[DIFF] for p in PARENTS}
    want = list(reference_order()) if games is None else list(games)
    out = []
    with as_m192b():
        for p, x in want:
            sub = m192.EV[loc[f'{p}_{x}']]
            rel = f'{sub}/games/{p}_{x}.json'
            if man.get(rel) != fec.sha256(M192B_OUT / rel):
                raise RuntimeError(f'M192b manifest mismatch {rel}')
            out.append(m192.load_mix_game(M192B_OUT, sub, p, x))
    if games is None:
        if (sum(m176.deaths(g) for g in out), sum(g['one_credit_clear'] for g in out)) != (res['rule']['lives_lost'][MIX], res['rule']['clears'][MIX]):
            raise RuntimeError('M192b reference does not reproduce its result.json')
    return out


def m192b_result():
    """M192b's committed result, manifest-checked (report only: its lives by stage, Bombs by source, clears and its own verdict against SAFE Hard)."""
    res = json.loads((M192B_OUT / 'result.json').read_text())
    return {'verdict': res['verdict'], 'lives_lost': res['rule']['lives_lost'], 'clears': res['rule']['clears'], 'ratio_v_safe': res['rule']['ratio_float'],
            'bootstrap95_v_safe': res['rule']['bootstrap95'], 'D_v_safe': res['rule']['D'], 'by_stage': res['by_stage'][MIX],
            'bombs_by_source': res['bombs_by_source'][MIX],
            'per_lineage_clears': {p: v[MIX] for p, v in res['per_lineage_clears'].items()},
            'per_lineage_ratio_v_safe': res.get('report_only', {}).get('per_lineage_ratio'),
            'note': 'INDETERMINATE on the bootstrap upper bound alone (1.0078). Its MIX arm is this task comparator; its own verdict is not re-derived here.'}


def m195_lunatic_result():
    """Report only, and a prediction rather than a bar: M195's committed Lunatic result, manifest-checked -- the same rule on the other difficulty."""
    f = M195_OUT / 'result.json'
    if not f.exists():
        return {'available': False}
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M195_OUT / 'SHA256SUMS').read_text().splitlines())}
    res = json.loads(f.read_text())
    return {'available': True, 'manifest_ok': man.get('result.json') == fec.sha256(f), 'verdict': res['verdict'], 'ratio_float': res['rule']['ratio_float'],
            'lives_lost': res['rule']['lives_lost'], 'clears': res['rule']['clears'], 'bootstrap95': res['rule']['bootstrap95'],
            'by_stage': res['by_stage'][MIX], 'difficulty': 'l (Lunatic)'}


# ------------------------------------------------------------------ this file's names over M195's (M195's own rebind pushes them down)
def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'counted_seeds_are_m192bs_hard_panel': [FIRST[DIFF][0], FIRST[DIFF][-1] + 5],
            'shared_evaluation_panel': 'M178 and M192b played 173096-173191 (Hard); lane A holds the Lunatic panel and 190724-190729 this cycle',
            'reused_for_identity_only': {'m192b_game': list(ID_GAME)}}


def reference_order():
    """The order m192b_reference() uses when no subset is named: exactly queue().

    M192's queue is seed-group-major with the lineage order rotating every four groups, so the plain product list holds the same 48 starts in a DIFFERENT order
    from index 12 on; compute() pairs with zip() and raises 'unpaired games'. That was M195's own latent defect, fixed there and carried here by construction
    (the dispatch's standing rule 4: pair on (lineage, first seed) identity, never list order). M195's compute() checks the identity pair by pair anyway."""
    return m195.queue()


def identity_check(out):
    """(a) the identity game (threshold 1 = HOLD1) against M192b's committed MIX HARD game: every field, stage record, side record and replay-file event, its
    decision count, the per-stage switch and the guard's records, with the hold layer compared by M194's derived equivalence (byte equality of that one record
    is expected false and reported as such: the pinned layer is REF here)."""
    d, p, first = ID_GAME
    res = json.loads((M192B_OUT / 'result.json').read_text())
    with as_m192b():
        ref_dir = M192B_OUT / m192.EV[res['where'][f'{p}_{first}']]
    r0 = json.loads((ref_dir / 'games' / f'{p}_{first}.json').read_text())
    g = m195.load_wg_game(out, 'identity', p, first, IDWG)
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, r0),
                   'replay_file': m167.same_tsr(out / 'identity' / 'games' / f'{p}_{first}.tsr', ref_dir / 'games' / f'{p}_{first}.tsr')}}
    raw = {}
    for r in g['stages']:
        pre = g61.stage_prefix(out, 'identity', r['row'], p, r['seed'])
        rp = ref_dir / r['row'] / f'{M192B_PREFIX}{p}' / BOMB / str(r['seed'])
        q = {**m167.same_records(pre, rp),
             **{f'{s}_side_record': json.loads(pathlib.Path(f'{pre}.{s}.json').read_text()) == json.loads(pathlib.Path(f'{rp}.{s}.json').read_text())
                for s in ('skip', 'swept', 'm186') if pathlib.Path(f'{rp}.{s}.json').exists()}}
        byte = q.pop('hold_record', None)
        he = m194.identity_hold_equal(pre, rp)
        q.update({f'hold_{k}': v for k, v in he.items() if k != 'cancelled_count'})
        raw[r['row']] = {'hold_record_byte_equal_expected_false': byte, **he}
        eq[r['row']] = q
    children_ok = [r['child'] for r in g['per_stage_child']] == [m195.child_of(IDWG, k) for k in sorted(CAPS)]
    holds_ok = all(r['threshold'] == threshold_of(IDWG) and r['pinned_arm'] == m152.REF and r['pinned_cancelled'] == 0 for r in g['per_stage_hold'])
    return {'ref': str(ref_dir.relative_to(HERE)), 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'stages': len(g['stages']),
            'decisions': g['decisions'], 'committed_decisions': r0['decisions'], 'hold_records': raw, 'per_stage_hold': g['per_stage_hold'],
            'per_stage_child': g['per_stage_child'], 'children_are_the_switch': children_ok, 'guard_records_ok': holds_ok,
            'cancellations': sum(r['cancelled'] for r in g['per_stage_hold']),
            'pass': (len(g['stages']) == len(r0['stages']) and g['decisions'] == r0['decisions'] and all(all(v.values()) for v in eq.values())
                     and children_ok and holds_ok)}


def handover(g, at=5):
    """M195's hand-over GATE over M192's RAW record (M192b put its own gated version on m192.handover; this calls the raw one so the gate is computed exactly
    once, by M195's rule, which is M192b's rule)."""
    _saved = m192.handover
    try:
        m192.handover = _M192_HANDOVER
        return _M195_HANDOVER(g, at)
    finally:
        m192.handover = _saved


OVER = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, PREFIX=PREFIX, DIFF=DIFF, DIFFS=DIFFS, FIRST=FIRST, P0=P0, PIPE_FIRST=PIPE_FIRST,
            ID_GAME=ID_GAME, PROBE=PROBE, PROBE_REF=PROBE_REF, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
            CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, CP=CP, EV=EV, ME=ME, N_MAIN=N_CP0, N_GAMES=N_GAMES, seed_scan=seed_scan, play_stage=m195.play_stage,
            child_of=m195.child_of, committed_model_sha=m195.committed_model_sha, seed_allowed=m195.seed_allowed, rebind=m195.rebind, handover=_M192_HANDOVER)
M195_OVER = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP0_MARK=CP0_MARK, RESULT_MARK=RESULT_MARK, OUT_DIR=OUT_DIR, PREFIX=PREFIX, DIFF=DIFF, DIFFS=DIFFS,
                 FIRST=FIRST, P0=P0, PIPE_FIRST=PIPE_FIRST, ID_GAME=ID_GAME, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, LANE=LANE, BUDGET=BUDGET,
                 TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, PHASE_CAP=PHASE_CAP, JOBS=JOBS, CP=CP, EV=EV, ME=ME, N_CP0=N_CP0, N_GAMES=N_GAMES,
                 M192_OUT=M192B_OUT, CP0_GATING=CP0_GATING, GATING=GATING, REPORTING=REPORTING, seed_scan=seed_scan, reference_order=reference_order,
                 identity_check=identity_check, m192_reference=m192b_reference, m192_result=m192b_result, as_m192=as_m192b, handover=handover)
vars(m192).update(OVER)
m192.NAMES = dict(m192.NAMES, TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST,
                  SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX,
                  ME=ME, seed_allowed=m195.seed_allowed, seed_scan=seed_scan, play_stage=m195.play_stage, committed_model_sha=m195.committed_model_sha)
vars(m195).update(M195_OVER)
_M202_NAMES = dict(m192.NAMES)
vars(m195).update(_M195_NAMES=_M202_NAMES, _M192_OWN=_M192B_OWN)              # as_m192b's restore path and M195's own, kept in step
rebind = m195.rebind
rebind(MIX)

cand, who_of = m192.cand, m192.who_of
model_path_of, committed_sha_of = m192.model_path_of, m192.committed_sha_of
queue, phase_games, shard_games = m195.queue, m195.phase_games, m195.shard_games
fits, phase_fits, delivered, charged = m195.fits, m195.phase_fits, m195.delivered, m195.charged
checks_passed, used_before, cp0_event, cp0_passed = m195.checks_passed, m195.used_before, m195.cp0_event, m195.cp0_passed
cp0_rule, final_rule, compute, where = m195.cp0_rule, m195.final_rule, m195.compute, m195.where
check_hold_stages, load_wg_game, hold_report = m195.check_hold_stages, m195.load_wg_game, m195.hold_report
ALL_CANDS = [cand(p, w) for w in (MIX, IDWG) for p in PARENTS]
CP0_RATIO, MAX_RATIO, MAX_UPPER, MIN_D = m195.CP0_RATIO, m195.MAX_RATIO, m195.MAX_UPPER, m195.MIN_D
FALS_RATIO, FALS_D, GUARD_LOSS, REPORT_RATIO = m195.FALS_RATIO, m195.FALS_D, m195.GUARD_LOSS, m195.REPORT_RATIO
FRAGMENTS_PER_BOMB = m195.FRAGMENTS_PER_BOMB


# ------------------------------------------------------------------ step 0 and collect: M195's, with this task's own report rows
def cmd_step0(a):
    """M195's step 0 (the same conditions, the same budget keys, the same pass rule), then this file's own driver shas and the two report-only rows that are
    this task's reason for existing: M192b's committed Hard result (the comparator) and M195's committed Lunatic result (the prediction). Neither row can
    change `pass`: they are written after it and the conditions are M195's own."""
    rc = m195.cmd_step0(a)
    f = pathlib.Path(a.out_dir) / 'checks' / 'checks.json'
    res = json.loads(f.read_text())
    res['task'] = TASK_ID
    res['driver'] = dict(res.get('driver') or {}, **{'m202_wg_dbonly_hard.py': fec.sha256(__file__),
                                                     'm192b_mix_hard.py': fec.sha256(HERE / 'm192b_mix_hard.py')})
    res['pins'] = dict(res.get('pins') or {}, **PIN, **m192b.PIN)
    res['report_only'] = {'m192b_committed_result': m192b_result(), 'm195_committed_lunatic_result': m195_lunatic_result(),
                          'budget_note': 'the all-48-stopped hypothetical (450,000 + 48 x 150,090 + 150,090 = 7,804,410) does not fit the 7,000,000 hard stop; '
                                         'the phase caps (2,700,000 each) are what bound the spend, as they did for M195, so conditions.fits is reported here '
                                         'rather than gating -- disclosed in the preregistration limits before any counted game',
                          'fits_reported_not_gating': fits(res['total_decisions'])}
    res['conditions'] = dict(res['conditions'])
    res['conditions'].pop('fits', None)
    res['pass'] = all(res['conditions'].values())
    f.write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'task': TASK_ID, 'pass': res['pass'], 'conditions': res['conditions'], 'decisions': res['decisions'],
                      'total_decisions': res['total_decisions']}, default=str, indent=1))
    return 0 if res['pass'] else (rc or 1)


def _with_reports(r):
    """The two report-only rows on a computed result (the comparator's own verdict and M195's Lunatic prediction); they gate nothing."""
    if r.get('verdict') != 'INCOMPLETE':
        r.setdefault('report_only', {})
        r['report_only']['m192b_committed_result'] = m192b_result()
        r['report_only']['m195_committed_lunatic_result'] = m195_lunatic_result()
        r['report_only'].pop('m192_committed_result', None)
    return r


def cmd_collect(a):
    rc = m195.cmd_collect(a)
    od = pathlib.Path(a.out_dir)
    name = 'cp0.json' if a.phase == 'cp0' else 'result.json'
    f = od / name
    if f.exists():
        r = _with_reports(json.loads(f.read_text()))
        r['task'] = TASK_ID
        f.write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    return rc


def cmd_recompute(a):
    od = pathlib.Path(a.out_dir)
    name = 'cp0.json' if a.phase == 'cp0' else 'result.json'
    r, prev = _with_reports(compute(od, a.phase)), json.loads((od / name).read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'chain_or_account_failures', 'per_stage_child', 'handover_gate', 'guard_gate', 'report_only',
            'by_stage', 'gating_checks', 'reporting_checks')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'task': TASK_ID, 'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ CLI (M195's children, runner entries and modes under this task's names)
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m202-cp0', 'm202-cp1', 'm202-rest0', 'm202-rest1'):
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
    return {'game': m195.cmd_game, 'local': m195.cmd_local, 'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute, 'stops': m195.cmd_stops,
            'rest-stops': m195.cmd_rest_stops, 'm202-cp0': lambda x: m195.cmd_runner(x, 'cp0'), 'm202-cp1': lambda x: m195.cmd_runner(x, 'cp1'),
            'm202-rest0': lambda x: m195.cmd_runner(x, 'rest0'), 'm202-rest1': lambda x: m195.cmd_runner(x, 'rest1')}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
