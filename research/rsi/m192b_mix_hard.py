#!/usr/bin/env python3
"""M192b (lane A, single run + collect, eval only): M192's per-stage policy composition over the whole HARD game on one credit.

Brief claude/taisei-rsi-worker-brief-20261224.md, lane A 2 (supervisor Cycle 163, the SUPPORTED branch of M192).
H192b: the whole-game stack that uses MOVE's stack child for Stages 1-5 and SAFE-215's for Stage 6 loses fewer lives over the whole HARD game on one credit than
the all-SAFE-215 stack (M178's Hard arm). No training: the same composition of two already verified components that M192 measured on Lunatic
(T-20261128-650: lives lost 339 v 375, L 0.904, bootstrap upper 0.9683, clears 48 v 46).

THIN DRIVER over the pinned m192_mix_stage_policy.py (which pins m190_move_whole_game.py -> m178_safe_base_fresh.py -> M176 -> M167 -> M161 and the M190/M186
probe files). No pinned file is edited and no stage code is rewritten: this file only puts its own constants over M192's module (difficulty h, M178's Hard game
starts, its own candidate prefixes, evidence folder, jobs, seed block and budget), rebuilds M192's NAMES and calls M192's own rebind, exactly as M192 does over
M176. The switch, the children, the models, the per-stage checks, the queue, the shards, the loader and the bootstrap are M192's, unchanged.
  stages 1-5 -> M190's MOVE branch (M186's child, call for call); stage 6 -> M176's SAFE stage, unchanged (= M178's SAFE arm).
ARMS: MIX (counted), SAFE (the step-0 identity path only). MOVE is not played here at all: M192's step 0 (b) already compared this very MOVE branch with M190's
  two committed probe files (630 inputs, movement and skill logits, 200 rows), and that evidence is sha-checked and reported, not re-run (report only).
SEEDS: M178's HARD game starts 173096-173191 (16 games x 3 lineages = 48; six consecutive seeds per game), played once more by MIX only.
  Comparator = M178's committed SAFE Hard games (evidence/m178_safe_base_fresh_20261219/cp1/safe, manifest-checked, loaded by M178's own loader, reproducing its
  result.json: 47 of 48 clears), NOT replayed. Pipeline 190706-190711 (strict scan first). No dev seed, no sealed seed.
TEST (pooled 48 paired games; lives lost = last stage end deaths - first stage start deaths, as M190 / M192):
  WHICH CHECKS GATE THE VERDICT (the standing rule the supervisor set in Cycle 163 after M192's hand-over disagreement -- GATING and REPORTING are listed
  separately here, and recount/raw_recount.py asserts exactly this gating set):
    GATE: L = lives lost MIX / SAFE <= 0.95 AND the paired-game bootstrap 95 % upper bound of L < 1.00 (10,000 resamples, random.Random(176), ratio of sums:
      M176's pinned bootstrap) AND D = MIX - SAFE genuine one-credit clears >= 0 AND every clear of both arms genuine (one credit, no continue / practice /
      game over, chain, account, balance, no unexplained invulnerability) AND no lineage loses more than 2 clears AND the lowest-seed MIX clear replays
      digest-equal and passes the game's own --verify-replay AND the hand-over gate below holds in every counted game.
    HAND-OVER GATE (per game, at the Stage 5 -> 6 change): deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every
      `bomb_fragments` fall is exactly -400 fragments with the Bomb count +1 (fragments converting into one Bomb -- a gain); M161's balance reports no failure
      at the stage change.
    REPORT, never gating: `stored_power` (and any score-like quantity) falling at the stage change. That is the engine's own stage-change accounting, not the
      composition: the same rule fires on the switch-free SAFE-215 comparator, whose one child plays Stages 5 and 6, in 18 of its own 48 Hard games and 19 of
      its own 48 Lunatic games (M192's result event T-20261128-650 and evidence/m192_mix_stage_policy_20261223/checks/handover_defect.json). The comparator's
      own rate on the same rule is recomputed here and reported beside MIX's.
  SUPPORTED iff every GATE condition holds. FALSIFIED iff L >= 1.00 OR D <= -3. Else INDETERMINATE.
  Report only: L <= 0.93 (M190's bar); lives lost / Bombs (learned / rule) / games lost by stage; lives and Bombs carried into Stage 6; clears with <= 1 life in
  reserve; frames per lost life; by lineage and without 48700; the hand-over falls and the comparator's rate. M190 has no Hard arm, so there is no MOVE-WG
  comparator and no additive prediction on this panel (M192's Lunatic ones are not applicable and are not reported).
STEP 0 (<= 400,000; local Intel, `local` then `step0`): (a) with the switch forced to SAFE for every stage, M178's committed SAFE HARD game 48700 / 173168
  (Intel runner, cleared, 103,273 decisions) played through this file equals it on every field, stage record, side record and replay-file event; (b) the switch
  itself: one MIX Hard pipeline game 48600 / 190706 (--check: independent swept recomputation) records MOVE for stages 1-5 and SAFE for stage 6 (per-stage model
  sha and side records), with chain / account / balance clean, the open-loop replay equal at every stage start / end and the game's own --verify-replay passing;
  (c) the hand-over GATE is clean on that game (the gate above, not the defective strict rule); (d) seed scan of 190706-190711 free; (e) both model gates equal;
  (f) report only: M192's committed probe evidence, sha-checked against its manifest (the MOVE child was probe-verified there; nothing is re-run).
  DIFFERENCE FROM M192's STEP 0, written down before any counted game: no probe game is played (M192's (b)), because this file's MOVE branch IS M192's, pinned
  by sha256 here, and M192's committed probe comparison already covers it; and step 0 (c) gates on the hand-over GATE instead of the strict rule the supervisor
  ruled defective in Cycle 163. Limit 400,000 (the brief's), expected ~ 320,000: identity ~ 103,000 + pipeline ~ 105,000 + its replay ~ 105,000.
BUDGET soft 5.5M, hard 6.5M in all (step 0 + 48 games + one replay), expected ~ 5.4M. WRITTEN DEVIATION from the dispatch's "M192b <= 5.0M": a 48-game Hard
  panel cannot fit in 5.0M. M178's own 48 committed SAFE Hard games cost 5,129,274 decisions (mean 106,860) and M192's 48 MIX Lunatic games cost 5,015,718, so
  the games alone are ~ 5.0-5.1M before step 0 and the replay. The budget is therefore M192's, unchanged (soft 5,500,000, hard 6,500,000), the panel is not cut
  (cutting it would unpair it from the comparator), and the deviation is disclosed in the preregistration and at END. Governance caps are untouched (G7: 20M per
  candidate, day total far below the 135M launch margin).
  48 own worst cases (150,090 each) do not fit the hard stop, so the games run in two waves of one game per shard, every stop equal to one game's own worst case
  (no game is ever refused): `main` = the first 39 games of the queue; `rest` = every game still missing (normally the last 9), launched only when rest_gate()
  shows that step 0 + the charged decisions of finished main shards + the stops of unfinished ones + all rest stops + the replay reserve stay inside the hard
  stop, else INCOMPLETE. A crashed game follows T-20261128-470 / T-20261128-538.
NOTE FOR TESTS AND CI: importing this module rebinds m192_mix_stage_policy's own names to Hard, so test_m192_mix_stage_policy.py and test_m192b_mix_hard.py
  must not run in one process (CI runs one test file per process; same pattern as M100/M98 and M121/M119).
Modes: game / replay (children, M192's), local, step0, m192b-main / m192b-rest (runner entries), rest-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m192_mix_stage_policy.py': 'ecd735343ee9e35d8c79fa4b811a902f7e8f3ae26eb6da661645fb6e5caf2428'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M192b: the pinned {_f} differs')
import m192_mix_stage_policy as m192  # noqa: E402  (pins M190 / M186's probe / M178 / M176 / M167 / M173 itself)

m176, m178, m167, m173, g61, m190 = m192.m176, m192.m178, m192.m167, m192.m173, m192.g61, m192.m190
m112, m150, fec = m192.m112, m192.m150, m192.fec
SAFE, MOVE, MIX = m192.SAFE, m192.MOVE, m192.MIX
BOMB, PARENTS, CAPS = m192.BOMB, list(m192.PARENTS), m192.CAPS
GAME_WORST, LANE = m192.GAME_WORST, m192.LANE
M178_OUT, M192_OUT = m192.M178_OUT, m192.OUT_DIR                              # M192's evidence folder (its probe evidence is read, report only)

TASK_ID, PREREG_MARK = 'M192b', 'M192b preregistration'
OUT_DIR = HERE / 'evidence' / 'm192b_mix_hard_20261224'
PREFIX = {SAFE: 'm192b_safe215_of_', MOVE: 'm192b_move_of_', MIX: 'm192b_mix6_of_'}
DIFF, DIFFS = 'h', {'h': 3}
FIRST = {'h': list(range(173096, 173192, 6))}                                 # = M178's Hard games
P0, PIPE_FIRST = 48600, {'h': 190706}                                         # 190706-190711
ID_GAME = ('h', 48700, 173168)                                                # M178's committed SAFE Hard game (Intel Xeon 6975P-C runner, cleared, 103,273)
PROBE, PROBE_REF = (-1, -1, -1), ()                                           # no probe game is played here (see the header); M192's is read, report only
M192_PROBE = (M192_OUT / 'checks' / 'probe' / 'm192_move_child.probe.npz',)
SCAN_BLOCKS = ((190706, 190711),)
USED = [(170000, 173887), (173984, 179999), (190000, 190705), (190712, 199999)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 5_500_000, 6_500_000, 400_000
JOBS = {'main': 'm192b-main-20261224', 'rest': 'm192b-rest-20261224'}
N_MAIN, N_GAMES = 39, 48
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
FRAGMENTS_PER_BOMB = 400
GATE_FALLS = ('lives', 'bombs', 'life_fragments')                              # what may never fall at the hand-over (gating)
GATED_FALLS = GATE_FALLS + ('bomb_fragments',)                                 # bomb_fragments is gated too, but only as a fragments-to-Bomb conversion
REPORT_FALLS = ('stored_power', 'point_item_value', 'score', 'graze')          # the engine's stage-change accounting (report only)
GATING = ('L <= 0.95',
          'paired bootstrap 95 % upper bound of L < 1.00',
          'D >= 0 genuine one-credit clears',
          'every clear of both arms genuine',
          'no lineage loses more than 2 clears',
          'the lowest-seed MIX clear replays digest-equal and passes --verify-replay',
          'handover_gate in every counted game: deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every bomb_fragments fall is '
          'exactly -400 fragments with the Bomb count +1; M161 balance reports no failure at the stage change')
REPORTING = ('L <= 0.93 (M190 bar)',
             'stored_power / point_item_value / score / graze falling at the stage change (the engine own stage-change accounting; it fires on the switch-free '
             'SAFE-215 comparator in 18 of its own 48 Hard games, recomputed here)',
             'lives lost / Bombs / games lost by stage, resources carried into Stage 6, clears with <= 1 life in reserve, frames per lost life, by lineage and '
             'without 48700',
             'no MOVE-WG Hard arm exists (M190 is Lunatic only): no whole-game MOVE comparator and no additive prediction on this panel')


# ------------------------------------------------------------------ the hand-over: GATE (verdict) and REPORT (never verdict)
_M192_HANDOVER = m192.handover


def handover(g, at=5):
    """M192's hand-over record, plus THIS task's gate (over the record, so the gate itself is pure and tested without a game)."""
    h = _M192_HANDOVER(g, at)
    if not h.get('reached'):
        return h
    h['game'] = f"{g['lineage']}_{g['first_seed']}"
    return _gate_of(h)


def _gate_of(h):
    """THIS task's hand-over GATE over one M192 hand-over record. GATE: deaths and Bombs used exact, lives / Bombs / life fragments never fall, every
    bomb_fragments fall is exactly one Bomb gained, no M161 balance failure. REPORT: stored_power and the score-like quantities (the engine's own
    stage-change accounting, which the supervisor ruled a defective check in Cycle 163)."""
    at = int(h.get('at', 5))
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


def comparator_handover_rate(diff=None):
    """The same strict rule ('nothing the player holds falls') on M178's committed SAFE games, which contain no stage switch at all: the number the supervisor's
    Cycle 163 ruling rests on, recomputed here from the committed game files (report only, no project loader, no game played)."""
    d = diff or DIFF
    games, flagged, kinds, spans, frags = 0, 0, {}, [], []
    for f in sorted((M178_OUT / 'cp1' / 'safe' / 'games').glob('*.json')):
        if f.name.endswith('.replay.json'):
            continue
        j = json.loads(f.read_text())
        if j['diff'] != d or len(j['stages']) <= 5:
            continue
        games += 1
        a, b = j['stages'][4]['end'], j['stages'][5]['start']
        lost = {k: [int(a[k]), int(b[k])] for k in m192.CARRY if int(b[k]) < int(a[k])}
        if not lost:
            continue
        flagged += 1
        for k in lost:
            kinds[k] = kinds.get(k, 0) + 1
        if 'stored_power' in lost:
            spans.append(lost['stored_power'][1] - lost['stored_power'][0])
        if 'bomb_fragments' in lost:
            frags.append({'fragments': lost['bomb_fragments'], 'bombs': [int(a['bombs']), int(b['bombs'])]})
    return {'arm': 'M178 committed SAFE-215 (no switch: one child plays Stages 5 and 6)', 'difficulty': d, 'games_reaching_stage_6': games,
            'flagged_by_the_strict_rule': flagged, 'kinds': kinds, 'stored_power_spans': sorted(set(spans)), 'bomb_fragment_rows': frags}


def m192_probe_reference():
    """Report only: M192's committed probe evidence, sha-checked against M192's manifest. M192's step 0 (b) compared THIS MOVE branch (the pinned file) with
    M190's two committed probe files on 630 inputs, movement and skill logits, 200 rows; nothing is re-run here."""
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M192_OUT / 'SHA256SUMS').read_text().splitlines())}
    out = {'m192_checks': 'checks/checks.json', 'files': {}}
    for f in (*M192_PROBE, M192_OUT / 'checks' / 'checks.json'):
        rel = str(f.relative_to(M192_OUT))
        out['files'][rel] = {'in_manifest': man.get(rel) is not None, 'sha256_matches': man.get(rel) == fec.sha256(f)}
    j = json.loads((M192_OUT / 'checks' / 'checks.json').read_text())
    out['m192_probe_pass'] = j['probe']['pass']
    out['m192_probe_refs'] = {k: v['pass'] for k, v in j['probe']['refs'].items()}
    out['pass'] = all(v['sha256_matches'] for v in out['files'].values()) and bool(out['m192_probe_pass'])
    return out


# ------------------------------------------------------------------ this file's names over M192's module (M192's own rebind then pushes them down)
def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'counted_seeds_are_m178s': [FIRST[DIFF][0], FIRST[DIFF][-1] + 5],
            'reused_for_identity_only': {'m178_game': list(ID_GAME)}}


OVER = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, PREFIX=PREFIX, DIFF=DIFF, DIFFS=DIFFS, FIRST=FIRST, P0=P0, PIPE_FIRST=PIPE_FIRST,
            ID_GAME=ID_GAME, PROBE=PROBE, PROBE_REF=PROBE_REF, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
            CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, N_MAIN=N_MAIN, N_GAMES=N_GAMES, ME=ME, ATTEMPT=1, seed_scan=seed_scan, handover=handover)
vars(m192).update(OVER)
m192.NAMES = dict(m192.NAMES, TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST,
                  SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX,
                  ME=ME, seed_scan=seed_scan)
m192.rebind(MIX)

cand, who_of, child_of = m192.cand, m192.who_of, m192.child_of
model_path_of, committed_sha_of = m192.model_path_of, m192.committed_sha_of
queue, shard_games, main_fits, rest_gate = m192.queue, m192.shard_games, m192.main_fits, m192.rest_gate
delivered, charged, checks_passed, used_before = m192.delivered, m192.charged, m192.checks_passed, m192.used_before
load_mix_game, final_rule, stage_argv, play_stage = m192.load_mix_game, m192.final_rule, m192.stage_argv, m192.play_stage
rebind, seed_allowed, CP, EV = m192.rebind, m192.seed_allowed, m192.CP, m192.EV
MOVE_STAGES, SAFE_STAGES = m192.MOVE_STAGES, m192.SAFE_STAGES


# ------------------------------------------------------------------ step 0 (no probe game; the hand-over GATE, not the strict rule)
def cmd_local(a):
    """(b) the MIX Hard pipeline game + its open-loop replay, (a) the reproduced M178 SAFE Hard game. No probe game (see the header)."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget_local.json', CHECKS_LIMIT)
    d, p, first = ID_GAME
    gid, gpi = out / 'identity' / 'games' / f'{p}_{first}', out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    lib = ['--library', a.game_library, '--resource-path', a.game_resource_path]
    T = g61.GAME_TIMEOUT_S

    def pipeline():
        if not pathlib.Path(f'{gpi}.json').exists():
            m190.run_checked(bud, m93, 'pipeline_mix', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0), '--diff', DIFF,
                                                             '--first', str(PIPE_FIRST[DIFF]), '--who', MIX, '--check'], gpi, GAME_WORST, T)
        if not (out / 'replay.json').exists():
            n = json.loads(pathlib.Path(f'{gpi}.json').read_text())['decisions']
            m190.run_checked(bud, m93, 'replay_mix', ME + ['replay', *lib, '--game', str(gpi), '--out-prefix', str(out / 'replay')], out / 'replay', n, T)

    def identity():
        if not pathlib.Path(f'{gid}.json').exists():
            m190.run_checked(bud, m93, 'identity_game', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d,
                                                              '--first', str(first), '--who', SAFE, '--identity'], gid, GAME_WORST, T)
    errs = m93.pool_run([pipeline, identity], a.nproc)
    if errs:
        sys.exit(f'M192b local checks failed: {errs}')
    return 0


def cmd_step0(a):
    """(a)-(c) from `local`, (d) the seed scan, (e) the model gates, (f) M192's probe evidence (report only) -> checks/checks.json."""
    od, res = pathlib.Path(a.out_dir), {'task': TASK_ID}
    out = od / 'checks'
    res['pins'] = {**PIN, **m192.PIN, **m190.PIN, **m178.PIN, **m176.PIN, **m167.PIN, **m173.PIN}
    res['driver'] = {'m192b_mix_hard.py': fec.sha256(__file__), 'm192_mix_stage_policy.py': fec.sha256(HERE / 'm192_mix_stage_policy.py')}
    res['library_sha256'], res['game_library_sha256'], res['seed_scan'] = fec.sha256(a.library), fec.sha256(a.game_library), seed_scan()
    res['models'] = {cand(p, w): {'sha256': fec.sha256(model_path_of(p, w)), 'committed': committed_sha_of(p, w)} for w in (SAFE, MOVE) for p in PARENTS}
    res['switch'] = {'move_stages': list(MOVE_STAGES), 'safe_stages': list(SAFE_STAGES),
                     'argv_models': {str(k): str(pathlib.Path(stage_argv(a, P0, k, DIFFS[DIFF], 0, 'x', None)[8]).relative_to(HERE)) for k in sorted(CAPS)}}
    res['gating_checks'], res['reporting_checks'] = list(GATING), list(REPORTING)
    # (a) the switch forced to SAFE everywhere: M178's committed SAFE Hard game, field for field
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
                            'decisions': g['decisions'], 'committed_decisions': r0['decisions'],
                            'pass': len(g['stages']) == len(r0['stages']) and g['decisions'] == r0['decisions'] and all(all(v.values()) for v in eq.values())}
    # (b) + (c) the switch itself and the hand-over gate, in one pipeline game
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
    # (f) report only: M192's committed probe evidence; and the comparator's own rate on the strict hand-over rule
    res['m192_probe_reference'] = m192_probe_reference()
    res['comparator_handover_rate'] = {k: comparator_handover_rate(k) for k in ('h', 'l')}
    res['decisions'] = dict(json.loads((out / 'budget_local.json').read_text())['charged'])
    res['total_decisions'] = sum(res['decisions'].values())
    stack = m167.SWITCHES[m167.LASER]
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q[0] for q in pl['genuine_clears']) and pl['replay']['pass']
               and pl['verify_replay_by_the_game']['pass'] and not any(pl['unexplained_invulnerability']) and len(pl['stages']) == len(CAPS)
               and all(s == stack for s in pl['switches']) and all(r['model_is_committed'] for r in pl['per_stage_child'])
               and [r['child'] for r in pl['per_stage_child']] == [child_of(MIX, k) for k in sorted(CAPS)]
               and all(q['aim_observations'] == q['decisions'] + 1 for q in pl['layers']))
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity_game': res['identity_game']['pass'], 'pipeline': bool(ok_pipe),
                         'handover_gate': pl['handover']['gate']['pass'] is True, 'm192_probe_reference': res['m192_probe_reference']['pass'],
                         'budget': res['total_decisions'] <= CHECKS_LIMIT, 'main_fits': main_fits(res['total_decisions'])['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'per_stage_child', 'handover',
                                         'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the rule: M192's bars with the hand-over gate as a GATING condition
_M192_COMPUTE = m192.compute


def m190_report():
    """M190 has no Hard arm (it is Lunatic only), so there is no whole-game MOVE comparator on this panel. A stub with no pairs: the report keys it feeds are
    replaced by a note in compute()."""
    return {'verdict': 'not applicable', 'pairs': [], 'lives_lost': {}, 'clears': {SAFE: None, MOVE: None}, 'by_stage': {}, 'bombs_by_source': {},
            'report': {}, 'per_lineage_clears': {}}


m192.m190_report = m190_report


def handover_gate(res):
    """The GATING hand-over condition over the counted games: every game that fails it is in M192's strict `failures` list (its rule is wider), so the gate is
    read from there; every other game is strictly clean and passes the gate by construction."""
    h = res['handover']
    bad = [{'game': x.get('game'), 'violations': x['gate']['violations']} for x in h['failures'] if not x['gate']['pass']]
    falls = {}
    for x in h['failures']:
        for k in x.get('reported_falls', {}):
            falls[k] = falls.get(k, 0) + 1
    return {'pass': not bad, 'violations': bad, 'games_reaching_stage_6': h['games_reaching_stage_6'],
            'flagged_by_the_strict_rule_report_only': len(h['failures']), 'reported_falls_by_quantity': falls,
            'rule': GATING[-1], 'note': 'the strict rule ("nothing the player holds falls") is REPORT ONLY here: the supervisor ruled it a defective check in '
                                        'Cycle 163 (it fires on the switch-free comparator at a similar rate and misreads fragment-to-Bomb conversions as '
                                        'losses). See report_only.handover_rule_on_the_switch_free_comparator.'}


def compute(out_dir):
    """M192's compute (unchanged bars, pairs, clears, genuineness, replay, bootstrap), plus THIS task's explicit gating/reporting split: the hand-over gate is a
    verdict condition, the strict hand-over rule and the stored-power falls are reported."""
    res = _M192_COMPUTE(out_dir)
    if res.get('verdict') == 'INCOMPLETE':
        return res
    return _finish(res)


def _finish(res):
    """The gating/reporting split over a computed result (pure but for reading the committed comparator games)."""
    gate = handover_gate(res)
    res['gating_checks'], res['reporting_checks'] = list(GATING), list(REPORTING)
    res['handover_gate'] = gate
    res['rule']['conditions']['handover_gate'] = gate['pass']
    res['rule']['thresholds']['handover_gate'] = GATING[-1]
    if not gate['pass'] and res['verdict'] == 'SUPPORTED':
        res['verdict'] = res['rule']['verdict'] = 'INDETERMINATE'
    res['report_only']['handover_rule_on_the_switch_free_comparator'] = {k: comparator_handover_rate(k) for k in ('h', 'l')}
    res['report_only']['m190_move_wg'] = res['report_only']['v_m190_move_wg'] = (
        'not applicable: M190 (MOVE whole game) has no Hard arm, so this panel has no whole-game MOVE comparator and no additive prediction. M192 measured the '
        'Lunatic panel (T-20261128-650).')
    return res


m192.compute = compute


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'chain_or_account_failures', 'per_stage_child', 'handover', 'handover_gate', 'report_only',
            'by_stage', 'gating_checks', 'reporting_checks')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ CLI (M192's children and runner entries, this task's modes)
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m192b-main', 'm192b-rest'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'replay', 'local', 'step0', 'collect', 'recompute', 'rest-stops', 'seed-scan')}
    for n in ('game', 'replay', 'local', 'step0', 'collect'):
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
        s[n].add_argument('--results-dir', default=str(m192.RESULTS))
    s['game'].add_argument('--cp', default=CP['main'])
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=MIX, choices=(SAFE, MOVE, MIX))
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
    return {'game': m192.cmd_game, 'local': cmd_local, 'step0': cmd_step0, 'm192b-main': lambda x: m192.cmd_runner(x, 'main'),
            'm192b-rest': lambda x: m192.cmd_runner(x, 'rest'), 'collect': m192.cmd_collect, 'recompute': cmd_recompute,
            'rest-stops': m192.cmd_rest_stops}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
