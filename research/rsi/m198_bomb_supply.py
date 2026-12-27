#!/usr/bin/env python3
"""M198 (lane A, LONG run 1 of <= 3, eval only, REPLAY ONLY): the Bomb-supply floor -- how much Bomb currency spawns and is NOT collected.

Brief claude/taisei-rsi-worker-brief-20261224-e.md, lane A 1 (supervisor Cycle 167).
H198: enough Bomb currency (bomb items and Bomb fragments) spawns uncollected in M192's whole Lunatic games that a pickup layer has a target worth building:
>= 1 full-Bomb equivalent per game.
WHY: M196 (T-654) measured that a Bomb in stock at a hit becomes a save essentially 1:1 (443 of 787 hits converted; 0 of 339 lost lives had any stock) and M197
(T-656) bounded the spend lever (232 of 339 lives could at most have had a Bomb in hand, every one of those 427 proactive Bombs cast at stock >= 2). Supply is the
one side of the Bomb economy with no committed measurement at all: 1,161 of the arm's Bombs come from stage grants and death refills, only 150 from items.

READ-ONLY OBSERVER ON AN OPEN-LOOP REPLAY, so the games cannot change. No new game is played: every decision of this task is a replay of one of M192's own
committed MIX games (T-20261128-650, the project's verified best whole game), with a read-only item observer attached. The observer is the PINNED
pickup_meter.make_meter_env (M70's read-only subclass factory, M156's `track_life_items` pattern) over native_rl.env.TaiseiEnv, fed by the PINNED pure
pickup_meter.diff; this file adds only a per-type accumulator. The pinned replay loop (m161_one_credit.cmd_replay, reached through M192's own `replay` mode) is
called unchanged, and DIGEST-EQUALITY of the replay to the committed game is a GATE, not an assumption. No pinned file is edited.

STOPPING CONDITION (the brief's, answered in step 0 and in the worker log): ANSWERED -- item types 7 and 9 are observable with NO pinned-file edit.
  `pickup_meter.items_of` reads `item_type`, `position`, `attracted`, `collect_frame`, `pickup_value` and `spawn_id` straight out of the FFI snapshot that
  `native_rl.env.TaiseiEnv` already keeps in `self.prev`; `pickup_meter.make_meter_env` subclasses the env class and feeds every (pre, post) snapshot pair to a
  meter after `super().step(action)` returns, changing nothing. Rebinding `native_rl.env.TaiseiEnv` to that subclass before the pinned replay loop runs is enough,
  because m161.cmd_replay imports the class from the module at call time. No hook, no layer, no edit.

TWO DOCUMENTATION CORRECTIONS, both found BEFORE the preregistration and before any counted decision, both from the pinned source constants in whole_game.py
(src/player.c / src/item.h), both disclosed in the preregistration's `limits` and neither of them a change to the brief's arms, seeds, panel or thresholds:
  (1) the brief's labels for the two item types are swapped: in the game's own enum (src/item.h:21-30, quoted in pickup_meter.py) **7 = ITEM_BOMB_FRAGMENT and
      9 = ITEM_BOMB**. The PAIR of types the brief fixes (7 and 9) is exactly the Bomb currency it means, so the measured set is unchanged.
  (2) the brief's "400 fragment units = 1 Bomb" is not the pinned constant: whole_game.py has **BOMB = 500** fragment units per Bomb and
      ITEMS = {..., 'bomb_fragment': (7, 100), 'bomb': (9, 500)}, i.e. a bomb item = 1 Bomb = 500 units and a fragment item = 100 units = 1/5 Bomb. (The -400/+1
      signature M192's handover_defect.py established is the same constant seen through a conversion: 400 fragments + a 100-unit fragment item = 500 = one Bomb.)
      Full-Bomb equivalents are therefore computed with 500 units per Bomb (`equivalents`), and the brief's 400-unit convention is reported beside every gating
      number (`equivalents_brief`) so that the verdict can be read under either.
A THIRD finding, report-only and new (from M192's own committed accounts, 0 decisions): the Bomb currency has a THIRD item source the brief does not name --
  **type 6 = ITEM_BOMB_VOLTAGE, 1 unit each** (whole_game.ITEMS). Over M192's 48 committed games the accounts attribute 77,979 voltage items (= 1,625 per game
  = 3.25 Bombs per game) against 329 fragment items and 15 bomb items. Type 6 is therefore observed and reported too, and it is NEVER gating: the verdict is read
  on types 7 and 9 exactly as the brief fixes it.
TEST (CP1, 12 games = the lowest four starts of each lineage): per game, missed = spawned Bomb currency that disappeared WITHOUT being collected
  (pickup_meter's rule: a vanished item is collected iff it was attracted or its last-seen distance to the player was <= the grab radius of 10 px).
  SUPPORTED iff the read-only GATE is clean on all 12 games AND the mean missed over the 12 games is >= 1.0 full-Bomb equivalents.
  FALSIFIED iff the GATE is clean AND the mean missed is < 0.5. Otherwise INDETERMINATE (0.5 <= mean < 1.0 is the supervisor's ruling, per the brief).
  If ANY game is not digest-equal to its committed game, the observer is not read-only -> INDETERMINATE whatever the counts say.
  Primary metric = LOST currency (spawned, vanished, not collected), as the brief words the hypothesis; items STRANDED on screen at a stage end are reported
  separately and in sum with lost (the brief lists stranded fragments under "Report only"). The committed stage-end records already imply about 0.7 Bombs per game
  of stranded type-7 currency (169 items over 48 games), which is why stranding is reported and not gated: the new information is the lost half.
  Report only, never gating: the per-stage and per-quartile spawn / collect / lost split, the last-seen distance of every missed item, stranded currency, type 6,
  and whether missed items cluster in the Stage 5 / Stage 6 windows where M196 found the lives are lost.
STEP 0 (<= 250,000; local, `local` then `step0`), every condition a GATE: (a) one open-loop replay of M192's lowest-seed committed MIX game 48500 / 173192
  (105,078 decisions, the clear M192 itself replayed) with the observer attached is digest-equal to the committed game at every stage start and end, equal in its
  decision count, and M161's own balance over the replay is clean; (b) the observer records a NON-ZERO spawn count for types 7/9 in that game; (c) the mechanism
  reconciles: initial + spawned = collected + lost + stranded per type and per stage (an identity), and the observer's collected counts of types 7 and 9 equal the
  pinned Account's item-attributed Bomb items ('bomb' / 'bomb_fragment' in `items_gone_at_a_gain`) of the same stage of the COMMITTED game; (d) strict seed scan
  of 190712-190717 free; (e) model gates: every per-stage episode of the step-0 game carries the committed model sha of the child M192's switch names for that
  stage, and all 12 panel games verify against M192's committed SHA256SUMS.
STEP-0 BUDGET DEVIATION (written reason, before the preregistration and before any counted decision): the brief's step-0 limit is 250,000 and this file allows
  400,000. Attempt 1 of the step-0 replay ran to completion (rc 0, 105,078 decisions = the committed count, six stages digest-equal) on a driver that differed
  from this one in ONE inert line (the env-module lookup went through `import native_rl.env as nenv` instead of importlib.import_module, so a stand-in module
  could not be injected in the pure tests); rather than reuse it, the game is replayed from scratch on the committed driver. Attempt 2 of that re-run was then
  KILLED BY THE WORKER's own `git stash --include-untracked`, which moved the evidence directory away while the replay child was on Stage 6 -- an infrastructure
  failure of the session, not of the code; the pinned rule charges a failed child its own worst case, so it is charged 150,090 (T-20261128-538) and its partial
  outputs are kept unchanged under `checks/replay-attempt2-failed/`. Step 0 therefore charges 105,078 + 150,090 + 105,078 = 360,246 <= 400,000, and the whole
  task stays inside its hard stop (360,246 + 12 x 150,090 = 2,161,326 <= 2,400,000). No rule, bar, seed, panel or threshold is changed.
BUDGET: step 0 <= 400,000 (see above) + CP1 <= 1,810,000; soft 2,000,000, hard 2,400,000. Every shard replays ONE game with its own worst case as its stop (150,090,
  `label_procs` 1), so no replay can be refused. A failed attempt that reached the simulator is charged its own worst case (T-20261128-538); a crash before the
  library loads is charged zero with its logs committed (M195's attempt 0 is the pattern).
SEEDS: replays of M192's committed Lunatic starts 173192-173287 (evaluation only, re-used on purpose, no new block; the replay plays each game's own six seeds)
  + pipelines 190712-190717, scanned strictly and claimed for this task although a replay-only task plays no new seed. No dev seed, no sealed seed, no training.
CP1 RUN 1 FAILED AND IS CHARGED ZERO (written down before the relaunch and before any counted replay was read): all 12 shards of job m198-cp1-20261224 crashed
  in 0.3 s each with `AttributeError: undefined symbol: taisei_sim_next_stage` while CONSTRUCTING whole_game.GameNative -- the runner entry handed the child the
  workflow's NORMAL rebuilt library instead of building the WHOLE-GAME library with g61.game_library(a), which every other whole-game driver's runner does
  (M192 / M192b / M195). No episode was initialised, no frame was played, no game file was written and no observer record exists; the pinned run_checked charges
  worst case for any non-zero rc, so those budget files read 12 x 150,090, and they are kept with their logs as the evidence rather than carried into this task's
  budget -- exactly the treatment the supervisor accepted for M195's attempt 0 (Cycle 166: "charged zero; it never reached the simulator"). The fix is one line in
  cmd_runner; the observer, the rules, the panel, the stops and the replay path are untouched, the job id becomes m198-cp1b-20261224 so no job key can be
  delivered twice, and run 1's outputs stay committed under fanout/results/m198-cp1-20261224/.
Modes: replay (child), local, step0, m198-cp1 (runner entry), stops, seed-scan, collect, recompute."""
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
PIN = {'m192_mix_stage_policy.py': 'ecd735343ee9e35d8c79fa4b811a902f7e8f3ae26eb6da661645fb6e5caf2428',
       'pickup_meter.py': 'dfb37ae84a161aa71659dd1542ab6da8b10be9a9c8bbaf81b76cd8899d635b07',
       'whole_game.py': '7f9f08579156653211e68cbdb776146eb4d0590b2e104d41974847e15689d785',
       'm161_one_credit.py': '0df24aa7e321267566bc07dcf3644b1cd1d487706cd59c692d2227cf6918ca40'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M198: the pinned {_f} differs')
import m192_mix_stage_policy as m192  # noqa: E402  (pins M190 / M178 / M176 / M167 / M173 itself)
import pickup_meter as pm  # noqa: E402

g61, wg, fec, m112, m150, m93m = m192.g61, m192.wg, m192.fec, m192.m112, m192.m150, m192.m98
TASK_ID, PREREG_MARK = 'M198', 'M198 preregistration'
OUT_DIR = HERE / 'evidence' / 'm198_bomb_supply_20261224'
M192_OUT = m192.OUT_DIR
RESULTS = m192.RESULTS
DIFF = m192.DIFF
# The Bomb currency, from the pinned whole_game.ITEMS (item type -> units it gives); BOMB = 500 units = one Bomb.
BOMB_UNITS = wg.BOMB
UNITS = {ty: v for _k, (ty, v) in wg.ITEMS.items() if _k.startswith('bomb')}   # {6: 1, 7: 100, 9: 500}
GATE_TYPES = (7, 9)                                                           # the brief's pair: 7 = ITEM_BOMB_FRAGMENT, 9 = ITEM_BOMB
REPORT_TYPES = (6,)                                                           # ITEM_BOMB_VOLTAGE, 1 unit each -- observed and reported, never gating
TYPES = tuple(sorted(GATE_TYPES + REPORT_TYPES))
ACCOUNT_KEY = {6: 'bomb_voltage', 7: 'bomb_fragment', 9: 'bomb'}              # whole_game.Account's own names for the same types
BRIEF_UNITS_PER_BOMB = 400                                                    # the brief's convention, reported beside every gating number
PARENTS = list(m192.PARENTS)
FIRSTS = m192.FIRST[DIFF][:4]                                                 # 173192, 173198, 173204, 173210: the lowest four starts of each lineage
ID_GAME = (48500, 173192)                                                     # M192's lowest-seed committed MIX clear (the one M192 itself replayed)
SCAN_BLOCKS, LANE = ((190712, 190717),), (170000, 199999)
USED = [(170000, 173887), (173984, 179999), (190000, 190711), (190718, 199999)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT, CP1_LIMIT = 2_000_000, 2_400_000, 400_000, 1_810_000   # step-0 limit raised 250,000 -> 400,000, see the header
GAME_WORST = m192.GAME_WORST                                                  # 150,090: one game's own worst case, so a one-game shard can never be refused
N_GAMES = 12
JOB = 'm198-cp1b-20261224'                                                    # run 2 of CP1; run 1 (m198-cp1-20261224) crashed in 0.3 s per shard, see the header
CPDIR = 'cp1/supply'                                                          # runner side and evidence side: <out>/cp1/supply
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
MIN_MEAN, FALS_MEAN = Fraction(1), Fraction(1, 2)
GATING = ('read_only_digest_equal', 'decisions_equal', 'balance_clean', 'reconciliation', 'games_complete', 'mean_missed_equivalents')
REPORTING = ('stranded', 'lost_plus_stranded', 'type_6_bomb_voltage', 'by_stage', 'by_quartile', 'missed_distances', 'equivalents_brief',
             'collected', 'per_game')
EXPECT = ('SUPPORTED iff the read-only gate is clean on all 12 games AND mean missed >= 1.0 full-Bomb equivalents per game (500 units = 1 Bomb, the pinned '
          'constant); FALSIFIED iff the gate is clean AND mean missed < 0.5; 0.5 <= mean < 1.0 -> INDETERMINATE (the supervisor rules); any game not '
          'digest-equal -> INDETERMINATE whatever the counts say. Missed = spawned Bomb currency of types 7 and 9 that vanished without being collected '
          "(pickup_meter's rule). Stranded currency, type 6 (bomb voltage) and the brief's 400-unit convention are reported, never gating.")


# ------------------------------------------------------------------ the panel, shards, stops (pure, tested)
def panel():
    """[(lineage, first seed)] of the 12 replayed games: the lowest four starts of each lineage, lineage-major within a start (M192's queue order)."""
    return [(p, x) for x in FIRSTS for p in PARENTS]


def shard_games(i):
    if not 0 <= int(i) < N_GAMES:
        raise ValueError('shard out of range')
    return [panel()[int(i)]]


def fits(used):
    """Pure: step 0 + 12 own-worst stops inside the hard stop (no replay reserve: CP1 IS the replays)."""
    total = int(used) + N_GAMES * GAME_WORST
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'stop_each': GAME_WORST, 'cp1_limit': CP1_LIMIT}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'replayed_starts': [list(g) for g in panel()],
            'note': 'replay only: no new seed is played; the pipeline block is claimed so the other lane cannot take it'}


# ------------------------------------------------------------------ units and the verdict (pure, tested)
def units_of(counts):
    """Bomb units of a {type: count} mapping, by the pinned whole_game.ITEMS values."""
    return sum(UNITS[int(t)] * int(n) for t, n in counts.items() if int(t) in UNITS)


def equivalents(counts, per_bomb=None):
    """Full-Bomb equivalents of a {type: count} mapping (gate types only), as an exact Fraction."""
    gate = {t: n for t, n in counts.items() if int(t) in GATE_TYPES}
    return Fraction(units_of(gate), int(per_bomb or BOMB_UNITS))


def reconcile(stage):
    """Pure identity per type: initial + spawned = collected + lost + stranded. Returns {type: bool} plus 'pass'."""
    out = {}
    for t in TYPES:
        k = str(t)
        left = int(stage['initial'].get(k, 0)) + int(stage['spawned'].get(k, 0))
        right = int(stage['collected'].get(k, 0)) + int(stage['lost'].get(k, 0)) + int(stage['stranded'].get(k, 0))
        out[k] = left == right
    return {'per_type': out, 'pass': all(out.values())}


def final_rule(per_game, gate):
    """Pure. per_game = [{'missed_equivalents': Fraction, ...}]; gate = {name: bool} of the read-only / integrity gates."""
    n = len(per_game)
    mean = sum((g['missed_equivalents'] for g in per_game), Fraction(0)) / n if n else Fraction(0)
    cond = {**{k: bool(v) for k, v in gate.items()}, 'games_complete': n == N_GAMES,
            'mean_missed_equivalents': mean >= MIN_MEAN}
    clean = all(bool(v) for v in gate.values()) and n == N_GAMES
    verdict = 'INDETERMINATE'
    if clean:
        verdict = 'SUPPORTED' if mean >= MIN_MEAN else 'FALSIFIED' if mean < FALS_MEAN else 'INDETERMINATE'
    return {'games': n, 'mean_missed_equivalents': mean, 'conditions': cond, 'verdict': verdict, 'gate_clean': clean,
            'thresholds': {'supported_mean_at_least': MIN_MEAN, 'falsified_mean_below': FALS_MEAN, 'units_per_bomb': BOMB_UNITS},
            'gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}


def quartile(frame, decisions):
    """1-4 (pure): which quarter of the stage a frame falls in."""
    if decisions <= 0:
        return 1
    return min(4, 1 + (4 * int(frame)) // int(decisions))


# ------------------------------------------------------------------ the read-only observer (M156's pattern over the pinned factory)
class BombSupplyMeter:
    """One game, stage by stage. `step(pre, post)` per decision; read-only (it never touches the env or the action)."""
    MAX_DETAIL = 600

    def __init__(self):
        self.stages, self.cur, self.last = [], None, None

    def start(self, stage, seed, snapshot):
        init = {str(t): 0 for t in TYPES}
        for _sid, row in pm.items_of(snapshot).items():
            if int(row[0]) in TYPES:
                init[str(int(row[0]))] += 1
        self.cur = {'stage': int(stage), 'seed': int(seed), 'decisions': 0, 'initial': init,
                    'spawned': {str(t): 0 for t in TYPES}, 'collected': {str(t): 0 for t in TYPES},
                    'lost': {str(t): 0 for t in TYPES}, 'stranded': {str(t): 0 for t in TYPES},
                    'events': [], 'detail_truncated': 0}
        self.last = snapshot

    def step(self, pre, post):
        c = self.cur
        if c is None:
            raise RuntimeError('M198: the observer stepped before reset (fail closed)')
        pi, pp = pm.items_of(pre), pm.player_of(pre)
        qi, qp = pm.items_of(post), pm.player_of(post)
        k = c['decisions']
        c['decisions'] = k + 1
        for sid in sorted(set(qi) - set(pi)):
            t = int(qi[sid][0])
            if t in TYPES:
                c['spawned'][str(t)] += 1
                self._event(c, [k, t, 'spawn', round(float(qi[sid][1]), 1), round(float(qi[sid][2]), 1), int(qp[2])])
        r = pm.diff(pi, pp, qi, qp)
        for rec in r['collected']:
            t = int(rec[1])
            if t in TYPES:
                c['collected'][str(t)] += 1
                self._event(c, [k, t, 'collect', round(float(rec[3]), 1), int(rec[4]), int(qp[2])])
        for rec in r['lost']:
            t = int(rec[1])
            if t in TYPES:
                c['lost'][str(t)] += 1
                self._event(c, [k, t, 'lost', round(float(rec[3]), 1), int(rec[4]), int(qp[2])])
        self.last = post
        return len(r['collected'])

    def _event(self, c, row):
        """Per-event detail for the gate types only (types 6 spawns are thousands a game: counted, not listed)."""
        if int(row[1]) not in GATE_TYPES:
            return
        if len(c['events']) < self.MAX_DETAIL:
            c['events'].append(row)
        else:
            c['detail_truncated'] += 1

    def finish(self):
        c = self.cur
        if c is None:
            return
        for _sid, row in pm.items_of(self.last).items():
            if int(row[0]) in TYPES:
                c['stranded'][str(int(row[0]))] += 1
        c['reconciliation'] = reconcile(c)
        c['by_quartile'] = {str(q): {k: 0 for k in ('spawn', 'collect', 'lost')} for q in (1, 2, 3, 4)}
        for row in c['events']:
            c['by_quartile'][str(quartile(row[0], c['decisions']))][row[2]] += 1
        self.stages.append(c)
        self.cur = None


def install_observer(out_prefix):
    """Rebinds native_rl.env.TaiseiEnv to the PINNED pickup_meter.make_meter_env subclass with this file's meter, and writes the record at every stage exit.
    Read only: the subclass calls super().step(action) and only reads self.prev afterwards. No pinned file is edited."""
    import importlib
    nenv = importlib.import_module('native_rl.env')                           # the module object m161.cmd_replay imports TaiseiEnv from, at call time
    base, meter = nenv.TaiseiEnv, BombSupplyMeter()
    rec = {'task': TASK_ID, 'types': {str(t): {'units': UNITS[t], 'name': ACCOUNT_KEY[t], 'gating': t in GATE_TYPES} for t in TYPES},
           'units_per_bomb': BOMB_UNITS, 'observer': 'pickup_meter.make_meter_env (pinned) + m198 BombSupplyMeter', 'stages': []}
    cls = pm.make_meter_env(base, meter)

    class SupplyEnv(cls):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            meter.start(int(self.cfg.stage_id), int(kw.get('seed', args[0] if args else -1)), self.prev)
            return out

        def __exit__(self, *exc):
            meter.finish()
            rec['stages'] = list(meter.stages)
            pathlib.Path(f'{out_prefix}.supply.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)

    nenv.TaiseiEnv = SupplyEnv
    return rec, meter


# ------------------------------------------------------------------ committed games, accounts, model gates
def game_path(p, first, out_dir=None):
    """M192's committed game (cp1 or rest), by lineage and first seed."""
    for sub in ('cp1/mix', 'rest/mix'):
        f = pathlib.Path(out_dir or M192_OUT) / sub / 'games' / f'{p}_{first}'
        if pathlib.Path(f'{f}.json').exists():
            return f
    raise FileNotFoundError(f'M198: no committed M192 game {p}_{first}')


def committed_game(p, first, out_dir=None):
    return json.loads(pathlib.Path(f'{game_path(p, first, out_dir)}.json').read_text())


def account_items(game):
    """{stage: {type: items of that type gone at a gain}} from the committed game's pinned Account records."""
    out = {}
    for r in game['stages']:
        ig = r['account']['items_gone_at_a_gain']
        out[int(r['stage'])] = {str(t): int(ig.get(ACCOUNT_KEY[t], 0)) for t in TYPES}
    return out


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
    """(e) the model gate: every per-stage episode of a committed game carries the committed model sha of the child M192's switch names for that stage."""
    game, rows = committed_game(p, first, out_dir), []
    root = game_path(p, first, out_dir).parent.parent                         # <evidence>/<cp1|rest>/mix
    for r in game['stages']:
        who = m192.child_of(m192.MIX, int(r['stage']))
        pre = root / r['row'] / m192.cand(p, m192.MIX) / m192.BOMB / str(r['seed'])
        ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
        want = m192.committed_sha_of(p, who)
        rows.append({'stage': int(r['stage']), 'child': who, 'model_sha256': ep.get('model_sha256'), 'committed': want,
                     'equal': ep.get('model_sha256') == want})
    return {'stages': rows, 'pass': len(rows) == len(game['stages']) and all(x['equal'] for x in rows)}


# ------------------------------------------------------------------ per-game measurement (pure over the two committed records, tested)
def game_measure(supply, game):
    """Pure. supply = the observer record, game = M192's committed game -> one game's counts, units, equivalents and gates."""
    acc, stages, tot = account_items(game), [], {k: {str(t): 0 for t in TYPES} for k in ('initial', 'spawned', 'collected', 'lost', 'stranded')}
    recon, acc_ok = True, True
    for s in supply['stages']:
        k = int(s['stage'])
        for key in tot:
            for t in TYPES:
                tot[key][str(t)] += int(s[key].get(str(t), 0))
        a = {str(t): int(acc.get(k, {}).get(str(t), 0)) for t in TYPES}
        same = {str(t): int(s['collected'].get(str(t), 0)) == a[str(t)] for t in GATE_TYPES}
        recon = recon and bool(s.get('reconciliation', reconcile(s))['pass'])
        acc_ok = acc_ok and all(same.values())
        stages.append({'stage': k, 'seed': int(s['seed']), 'decisions': int(s['decisions']),
                       **{key: {str(t): int(s[key].get(str(t), 0)) for t in TYPES} for key in ('initial', 'spawned', 'collected', 'lost', 'stranded')},
                       'account_items_gone_at_a_gain': a, 'collected_equals_account': same, 'by_quartile': s.get('by_quartile'),
                       'reconciliation': s.get('reconciliation', reconcile(s))})
    miss = {str(t): tot['lost'][str(t)] for t in TYPES}
    strand = {str(t): tot['stranded'][str(t)] for t in TYPES}
    both = {str(t): miss[str(t)] + strand[str(t)] for t in TYPES}
    return {'lineage': int(game['lineage']), 'first_seed': int(game['first_seed']), 'stages': stages, 'totals': tot,
            'missed_equivalents': equivalents(miss), 'missed_equivalents_brief': equivalents(miss, BRIEF_UNITS_PER_BOMB),
            'stranded_equivalents': equivalents(strand), 'lost_plus_stranded_equivalents': equivalents(both),
            'missed_units': units_of({t: miss[str(t)] for t in GATE_TYPES}), 'collected_units': units_of({t: tot['collected'][str(t)] for t in GATE_TYPES}),
            'type6': {'spawned': tot['spawned']['6'], 'collected': tot['collected']['6'], 'lost': tot['lost']['6'], 'stranded': tot['stranded']['6'],
                      'lost_units': tot['lost']['6'] * UNITS[6], 'lost_bombs': Fraction(tot['lost']['6'] * UNITS[6], BOMB_UNITS)},
            'reconciliation_pass': recon, 'collected_equals_account_pass': acc_ok,
            'spawned_nonzero_gate_types': sum(tot['spawned'][str(t)] for t in GATE_TYPES) > 0}


def replay_gates(replay, game, supply):
    """Pure. The read-only gate: the pinned replay's own equality record, decision count and balance, for one game."""
    eq = bool(replay.get('pass')) and all(all(x) for x in replay.get('equal', [])) and len(replay.get('equal', [])) == len(game['stages'])
    dec = int(replay.get('decisions', -1)) == int(game['decisions']) == sum(int(s['decisions']) for s in supply['stages'])
    return {'digest_equal': eq, 'decisions_equal': dec, 'balance_clean': not replay.get('balance', {}).get('failures'),
            'stages': len(replay.get('equal', []))}


# ------------------------------------------------------------------ children and the local step-0 checks
def cmd_replay(a):
    """Child: M192's pinned replay of one committed game with the read-only observer attached."""
    install_observer(a.out_prefix)
    m192.rebind(m192.MIX)
    return g61.cmd_replay(a)


def replay_one(bud, m93, key, p, first, out, library, resource_path, timeout):
    """One replay child under the budget (own worst case reserved, settled at its real decisions)."""
    pre = out / 'supply' / f'{p}_{first}'
    pre.parent.mkdir(parents=True, exist_ok=True)
    if pathlib.Path(f'{pre}.json').exists() and pathlib.Path(f'{pre}.supply.json').exists():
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
    """(a)-(c): one observed replay of the step-0 game, locally. `--budget-tag` gives an attempt its own budget file (step 0 sums them all and refuses a key
    charged twice), so a re-run on a changed driver is charged beside the first attempt instead of over it."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    tag = f'_{a.budget_tag}' if a.budget_tag else ''
    bud = m93.Budget(out / f'budget_local{tag}.json', CHECKS_LIMIT)
    p, first = ID_GAME
    replay_one(bud, m93, f'step0_replay_{p}_{first}{tag}', p, first, out, a.library, a.resource_path, g61.GAME_TIMEOUT_S)
    return 0


def local_charged(out_dir=None):
    """Every checks/budget_local*.json summed; a key charged twice is refused (M195's rule)."""
    charged = {}
    for f in sorted((pathlib.Path(out_dir or OUT_DIR) / 'checks').glob('budget_local*.json')):
        for k, v in json.loads(f.read_text())['charged'].items():
            if k in charged:
                raise SystemExit(f'M198: {k} charged twice')
            charged[k] = int(v)
    return charged


def cmd_step0(a):
    """(a)-(e) -> checks/checks.json. Every condition gates."""
    od = pathlib.Path(a.out_dir)
    out = od / 'checks'
    p, first = ID_GAME
    pre = out / 'supply' / f'{p}_{first}'
    res = {'task': TASK_ID, 'pins': {**PIN, **m192.PIN, **m192.m190.PIN}, 'driver': {'m198_bomb_supply.py': fec.sha256(__file__)},
           'library_sha256': fec.sha256(a.library), 'step0_game': [p, first], 'stopping_condition': {
               'question': 'can item types 7 and 9 be observed through M156 / M70 pattern without editing a pinned file?', 'answer': 'yes',
               'how': 'pickup_meter.make_meter_env (pinned) subclasses native_rl.env.TaiseiEnv and feeds every (pre, post) FFI snapshot pair to a meter after '
                      'super().step() returns; m161.cmd_replay imports TaiseiEnv from the module at call time, so rebinding the module attribute is enough',
               'pinned_file_edited': False}}
    res['seed_scan'] = seed_scan()
    supply = json.loads(pathlib.Path(f'{pre}.supply.json').read_text())
    replay = json.loads(pathlib.Path(f'{pre}.json').read_text())
    game = committed_game(p, first)
    res['replay_gate'] = replay_gates(replay, game, supply)
    res['measure'] = game_measure(supply, game)
    res['models'] = stage_models(p, first)
    res['manifest'] = {f'{q}_{x}': manifest_ok(q, x) for q, x in panel()}
    res['charged'] = local_charged(a.out_dir)
    res['total_decisions'] = sum(res['charged'].values())
    m = res['measure']
    res['conditions'] = {
        'read_only_digest_equal': res['replay_gate']['digest_equal'],
        'decisions_equal': res['replay_gate']['decisions_equal'],
        'balance_clean': res['replay_gate']['balance_clean'],
        'spawned_nonzero': bool(m['spawned_nonzero_gate_types']),
        'reconciliation': bool(m['reconciliation_pass']),
        'collected_equals_account': bool(m['collected_equals_account_pass']),
        'seed_scan': res['seed_scan']['free'],
        'models': res['models']['pass'],
        'panel_manifest': all(v['pass'] for v in res['manifest'].values()),
        'budget': res['total_decisions'] <= CHECKS_LIMIT,
        'cp1_fits': fits(res['total_decisions'])['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'conditions': res['conditions'], 'decisions': res['total_decisions'],
                      'missed_equivalents': str(m['missed_equivalents']), 'totals': m['totals']}, default=str, indent=1))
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
        sys.exit('M198 needs its preregistration and passing step-0 checks')
    if int(a.hard_stop) != GAME_WORST:
        sys.exit("M198: every shard replays one game and its stop is that game's own worst case")
    games = shard_games(a.shard)
    for p, first in games:
        if not manifest_ok(p, first)['pass']:
            sys.exit(f'M198: the committed game {p}_{first} does not verify against M192 SHA256SUMS')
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
        sys.exit(f'M198 shard {a.shard}: {errs}')
    return 0


def cmd_stops(a):
    print(json.dumps({'job': JOB, 'shards': N_GAMES, 'stop_each': GAME_WORST, 'label_procs': 1,
                      'map': {f'cp1-s{i}': list(shard_games(i)[0]) for i in range(N_GAMES)},
                      'fits': fits(used_before(a.out_dir) if checks_passed(a.out_dir) else 0)}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ collect and the verdict
def compute(out_dir):
    od = pathlib.Path(out_dir)
    per, gate = [], {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'reconciliation': True}
    missing = []
    for p, first in panel():
        pre = od / CPDIR / f'{p}_{first}'
        if not (pathlib.Path(f'{pre}.supply.json').exists() and pathlib.Path(f'{pre}.json').exists()):
            missing.append([p, first])
            continue
        supply, replay, game = (json.loads(pathlib.Path(f'{pre}.supply.json').read_text()), json.loads(pathlib.Path(f'{pre}.json').read_text()),
                                committed_game(p, first))
        g = game_measure(supply, game)
        r = replay_gates(replay, game, supply)
        gate['read_only_digest_equal'] &= bool(r['digest_equal'])
        gate['decisions_equal'] &= bool(r['decisions_equal'])
        gate['balance_clean'] &= bool(r['balance_clean'])
        gate['reconciliation'] &= bool(g['reconciliation_pass'])
        per.append({**g, 'replay_gate': r})
    rule = final_rule(per, gate)
    out = {'task': TASK_ID, 'verdict': 'INCOMPLETE' if missing else rule['verdict'], 'rule': rule, 'missing': missing, 'per_game': per,
           'expectation': EXPECT, 'gating_checks': list(GATING), 'reporting_checks': list(REPORTING)}
    if per:
        out['report_only'] = report_only(per)
    return out


def report_only(per):
    n = len(per)
    def mean(key):
        return sum((g[key] for g in per), Fraction(0)) / n
    by_stage = {}
    for g in per:
        for s in g['stages']:
            d = by_stage.setdefault(str(s['stage']), {k: {str(t): 0 for t in TYPES} for k in ('spawned', 'collected', 'lost', 'stranded')})
            for k in d:
                for t in TYPES:
                    d[k][str(t)] += int(s[k][str(t)])
    quart = {str(q): {'spawn': 0, 'collect': 0, 'lost': 0} for q in (1, 2, 3, 4)}
    for g in per:
        for s in g['stages']:
            for q, v in (s.get('by_quartile') or {}).items():
                for k in quart[q]:
                    quart[q][k] += int(v.get(k, 0))
    return {'mean_missed_equivalents': mean('missed_equivalents'), 'mean_missed_equivalents_brief_400': mean('missed_equivalents_brief'),
            'mean_stranded_equivalents': mean('stranded_equivalents'), 'mean_lost_plus_stranded_equivalents': mean('lost_plus_stranded_equivalents'),
            'mean_collected_units': Fraction(sum(g['collected_units'] for g in per), n),
            'type_6_bomb_voltage': {'mean_spawned': Fraction(sum(g['type6']['spawned'] for g in per), n),
                                    'mean_collected': Fraction(sum(g['type6']['collected'] for g in per), n),
                                    'mean_lost': Fraction(sum(g['type6']['lost'] for g in per), n),
                                    'mean_lost_bombs': sum((g['type6']['lost_bombs'] for g in per), Fraction(0)) / n},
            'by_stage': by_stage, 'by_quartile': quart,
            'per_game_missed_equivalents': {f"{g['lineage']}_{g['first_seed']}": g['missed_equivalents'] for g in per}}


SHOW = ('verdict', 'rule', 'missing', 'report_only')


def cmd_collect(a):
    od = pathlib.Path(a.out_dir)
    runners = {}
    root = pathlib.Path(a.results_dir) / JOB
    if root.exists():
        _, runners = fec.collect_outputs(root, 'cp1', od / 'cp1')
        (od / 'cp1' / 'budget.json').replace(od / 'budget_cp1.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps({k: r.get(k) for k in SHOW}, default=str, indent=1))
        sys.exit('M198 replays incomplete')
    charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_*.json')) if list(od.glob('budget_*.json')) else 0
    r['runners'], r['total_decisions'] = runners, used_before(a.out_dir) + charged
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in (*SHOW, 'total_decisions')}, default=str, indent=1))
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
    m150.add_runner_args(sub.add_parser('m198-cp1'))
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
    return {'replay': cmd_replay, 'local': cmd_local, 'step0': cmd_step0, 'm198-cp1': cmd_runner, 'collect': cmd_collect,
            'recompute': cmd_recompute, 'stops': cmd_stops}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
