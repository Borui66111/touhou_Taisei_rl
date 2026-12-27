#!/usr/bin/env python3
"""M193 (lane B, LONG, eval only): do the stack's Bomb layers cause HYB-M's stack loss? HYB-stack with the death-bomb layer (DB) and / or HOLD1 switched off.

Brief claude/taisei-rsi-worker-brief-20261223-b.md, lane B 3 (supervisor Cycle 158).
H193: HYB-M loses in the final stack (65 v MOVE 108 of 144, M189) because the stack's Bomb layers are tuned around a policy that bombs early and often: with DB
  and / or HOLD1 switched off, the final stack with HYB-M as its policy beats the current best stack (MOVE, all layers on, M186).
THIN DRIVER over the pinned M189 driver (m189_hyb_stack.py f219d26d, never edited; its module names and M186's / M185's / M173's are rebound below, as M189
  rebinds M186's). No new rule and no copy of a layer: the arms differ from M189's HYB-stack only in the switch dict handed to M166's own installer
  (`m166.install(stage, prefix, sw)`, the existing layer-switch mechanism: db off = M150's layer only logs, hold1 off = M152's REF arm, which only logs).
  ID   = HYB-stack with every switch at its M186 setting (FULL + LASER: db + hold1 + life5 + SWEPT+BODY + AIM + moving lasers)  -- step 0 identity only.
  NODB = DB off, HOLD1 on.          NOH1 = DB on, HOLD1 off.          NOB = both off.           Policy of every arm = M185's hybrid HYB-M (movement MOVE,
  skill / Bomb head LATE-251), loaded exactly as M189 loads it (skip loader -> M175's wide loader -> M185's hybrid loader -> M186's MOVE input record ->
  M173's read-only skip record).
SEEDS: M186 / M189's panel, played once more by these arms (evaluation only, re-used on purpose; same caps, Stage 6 at 40,000): screen / primary S6H
  182856-182879, primary S6L 182880-182903 (40,000); guard S5L 182904-182911, S5H 182912-182919 (30,000); 3 lineages. Pipelines 187750-187755.
  COMPARATORS = M186's committed MOVE-stack and SAFE-stack games and M189's committed HYB-stack games (all layers on) on the same seeds, from their result.json
  (sha-checked against their manifests); never replayed.
CP0 (screen; the S6H row only, 3 arms x 72 games): PASS for an arm iff its genuine clears >= M186's MOVE-stack clears on that row (62 of 72) AND its value ratio
  R >= 0.98 on that row. Continue with the single best arm if any arm passes (ARM-CHOICE RULE, fixed here: most genuine clears on S6H; tie -> larger R;
  exact tie -> NODB, then NOH1, then NOB). If no arm passes: H193 FALSIFIED at CP0.
CP1 (the full M186 panel, best arm only): the S6H row is the arm's own CP0 games (same arm, same seeds, same switches, same library -> the same games; they are
  re-used, never replayed), the S6L, S5L and S5H rows are played here.
  SUPPORTED iff D >= +10 of 144 (S6H + S6L) v M186's committed MOVE-stack AND R >= 1.02 AND no lineage below MOVE-stack - 3 clears AND every clear genuine AND
  the lowest-seed clear of each primary row replays digest-equal AND the guard rows (S5L + S5H) do not fall by more than 2 clears.
  FALSIFIED iff D <= 0 OR R < 1.00. Else INDETERMINATE.
  DISCLOSED in the preregistration: the arm is chosen on the S6H row, which is half of the primary comparison, so CP1's D is optimistically biased; the S6L row
  alone (48 pairs, never seen when the arm was chosen) is reported next to it.
STEP 0 (<= 300,000; the brief's 150,000 covers M189's one identity + one pipeline + one replay, this task needs one identity + three pipeline games + three
  replays, and Stage 6 Hard games here run to ~31,000 decisions -- written reason, G7 compute rule): pins, model gates (both networks of every arm), strict seed
  scan of 187750-187755;
  (i) identity: the ID arm reproduces a committed M189 HYB-stack game (Intel runner, both switched layers acting in it) on every field and record;
  (ii) one pipeline game per candidate arm (S6H 48600 / 187750-187752): chain / account / balance clean, every layer's record check, replay digest-equal;
  (iii) the switch really changed behaviour: per arm, the number of decisions at which the switched-off layer would have fired and did not
       (DB: its logged requests, none of which became a pending Bomb; HOLD1: its logged alive requests with stock 1, none of which was cancelled). The records
       prove the switch per arm (layer off, nothing fired); the COUNT is reported, and at least one suppressed firing over the three pipeline games is required,
       because the death-bomb layer fires only a handful of times in a whole panel (M189: 0-1 requests per game), so demanding one per arm in one game would
       turn step 0 into a coin toss. The per-arm counts over all 216 CP0 games are reported with the CP0 screen.
BUDGET: step 0 <= 0.2M, CP0 <= 7.5M, total soft 10M, hard 12M. CP0: 24 shards of 9 S6H games; CP1: 12 shards of 10 games (S6L first, then the guards);
  cut games -> `m193-rest0` / `m193-rest1` within the hard stop, else INCOMPLETE.
Modes: episode / replay / alone-logits (children), step0, m193-cp0 / m193-cp1 / m193-rest0 / m193-rest1 (runner entries), cp0-stops, cp1-stops, rest-stops,
  collect-cp0, collect, recompute, seed-scan."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m189_hyb_stack.py': 'f219d26d5b94280c1f5ef00515e7be9864da1fa3c1edd11cd97a2805d2b0352c',
       'm186_move_stack.py': '9167612cc86b2c9cc14caf03c9c9fe51f66698660bef66a4104e684c2ed3107b',
       'm185_move_bomb_swap.py': 'dd385c2b631433bb9c3eb456116faf745edeae72a0a88bcd58a8d75cd18d912e',
       'm173_stack_base.py': 'ef21601369b355148e711a2f87b48d7bb0743de19084cc9856303bbcbed6dfcd',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M193: the pinned {_f} differs')
import m189_hyb_stack as m189  # noqa: E402  (pinned; its import-time bind() is replaced by bind() below)

m186, m85, m173 = m189.m186, m189.m85, m189.m173
m82, m175, m170, m166, m150, m112, m144, m98, e9, fec = (m189.m82, m186.m175, m189.m170, m189.m166, m189.m150, m189.m112, m189.m144, m189.m98, m189.e9, m189.fec)
m152 = m166.std.m152                                                             # M152's pure HOLD1 rule (read only: the switch effect below)
TASK_ID, PREREG_MARK, CP0_MARK, RESULT_MARK = 'M193', 'M193 preregistration', 'M193 CP0', 'M193 result'
OUT_DIR = HERE / 'evidence' / 'm193_layer_switch_20261223'
M186_OUT = HERE / 'evidence' / 'm186_move_stack_20261222'                        # written out: M189's import-time bind() already rebound m186.OUT_DIR
M189_OUT = HERE / 'evidence' / 'm189_hyb_stack_20261222'
RESULTS, PARENTS, BOMB, P0, CAP30, CAP40 = m189.RESULTS, list(m189.PARENTS), m189.BOMB, 48600, m189.CAP30, m189.CAP40
ID, NODB, NOH1, NOB = 'id', 'nodb', 'noh1', 'nob'
WHO, ARMS, SWEPT = (ID, NODB, NOH1, NOB), (NODB, NOH1, NOB), (ID, NODB, NOH1, NOB)
PREFIX = {w: f'm193_{w}_hybm_of_' for w in WHO}
NMOVE, NLATE = m189.NMOVE, m189.NLATE                                            # M182's network names: MOVE (movement), LATE-251 (skill / Bomb head)
ROLES = {w: (NMOVE, NLATE) for w in WHO}                                        # every arm plays HYB-M; only the switches differ
FULL = dict(m166.SWITCHES[m166.ARM])                                            # M186's / M189's stack: db + hold1 + life5 + SWEPT+BODY ('ltc') + AIM
SWITCHES = {ID: dict(FULL), NODB: dict(FULL, db=False), NOH1: dict(FULL, hold1=False), NOB: dict(FULL, db=False, hold1=False)}
OFF = {ID: (), NODB: ('db',), NOH1: ('hold1',), NOB: ('db', 'hold1')}
SCREEN, PRIMARY, GUARDS = ('s6h',), m189.PRIMARY, m189.GUARDS                   # M189's own rows = M186's panel (S6H, S6L; guards S5L, S5H)
ROWS = PRIMARY + GUARDS
CP1_ROWS = tuple(g for g in ROWS if g not in SCREEN)                            # the rows played in the CP1 phase (S6H comes from the arm's CP0 games)
FINAL_SEEDS, SD = dict(m189.FINAL_SEEDS), dict(m189.SD)
STAGES = {g: (*SD[g], FINAL_SEEDS[g]) for g in ROWS}
PIPE_ROW = 's6h'
PIPE_SEED = {NODB: 187750, NOH1: 187751, NOB: 187752}
SCAN_BLOCKS = ((187750, 187755),)
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], m189.LANE_B
USED = [(187500, 187749), (187756, 187999), (42152, 42167), (43000, 43099)]
CHECKS_LIMIT = 300_000
CP0_SHARDS, CP1_SHARDS, REST_SHARDS = 24, 12, 3
BUDGET, CP0_HARD_STOP, TOTAL_HARD_STOP = 10_000_000, 7_500_000, 12_000_000
JOBS = {'cp0': 'm193-cp0-20261223', 'cp1': 'm193-cp1-20261223', 'rest0': 'm193-rest0-20261223', 'rest1': 'm193-rest1-20261223'}
REST_OF = {'rest0': 'cp0', 'rest1': 'cp1'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP0_R = Fraction(98, 100)                                                       # PASS iff clears >= M186 MOVE-stack on S6H and R >= 0.98
MIN_D, MIN_R, GUARD_D, LINEAGE_GUARD, FALS_D, FALS_R = 10, Fraction(102, 100), -2, -3, 0, Fraction(1)
ARM_ORDER = (NODB, NOH1, NOB)                                                   # exact-tie order of the arm-choice rule (fewest layers off first)
MOVE, SAFE, HYB = m186.MOVE, m186.SAFE, m189.HYB                                # the comparators' names in M186's / M189's committed results
lineage_of = e9.lineage_of
M189_HYB_PREFIX, M189_FINAL_JOB = m189.PREFIX[m189.HYB], m189.JOBS['final']      # M189's own names, kept before bind()


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M193 candidate: {c}')


def roles(c):
    w = who_of_arm(c)
    return {'movement': ROLES[w][0], 'skill': ROLES[w][1], 'lineage': lineage_of(c)}


def switches_of(c_or_who):
    return dict(SWITCHES[c_or_who if c_or_who in SWITCHES else who_of_arm(c_or_who)])


def model_path(c):
    return m189.net_path(lineage_of(c), roles(c)['movement'])


def skill_model_path(c):
    return m189.net_path(lineage_of(c), roles(c)['skill'])


def committed_model_sha(c):
    return m189.net_sha(lineage_of(c), roles(c)['movement'])


def skill_model_sha(c):
    return m189.net_sha(lineage_of(c), roles(c)['skill'])


def prereg_id(events):
    return next((e['event_id'] for e in events if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK)), None)


def cp0_event(events):
    """Pure. The FIRST 'M193 CP0' measurement event (only the first counts)."""
    return next((e for e in events if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP0_MARK)), None)


def cp0_arm(events):
    """Pure. The arm CP0 chose, or None: the first CP0 event must be an unambiguous PASS and name an arm of this task."""
    e = cp0_event(events)
    if e is None or e.get('status') != 'succeeded':
        return None
    m = e.get('metrics') or {}
    return m.get('chosen_arm') if m.get('verdict') == 'PASS' and m.get('chosen_arm') in ARMS else None


def identity_ref():
    """The shortest committed M189 HYB-stack game of lineage 48600 made on an Intel runner IN WHICH BOTH SWITCHED LAYERS ACTED (>= 1 death-bomb request and
    >= 1 HOLD1 cancellation), so that the identity exercises them -> (row, lineage, seed, prefix in M189's evidence)."""
    best = None
    for d in sorted(x for x in (RESULTS / M189_FINAL_JOB).iterdir() if x.is_dir()):
        j = json.loads((d / 'runner_job.json').read_text())
        if 'intel' not in json.dumps(j['cpu']).lower():
            continue
        for f in sorted(d.glob(f'final/*/{M189_HYB_PREFIX}{P0}/{BOMB}/*.json')):
            if not f.stem.isdigit():
                continue
            db, hold = (json.loads(f.with_suffix(f'.{k}.json').read_text()) for k in ('db', 'hold'))
            if not db['requests'] or not hold['cancelled']:
                continue
            e = json.loads(f.read_text())
            if best is None or (e['decisions'], int(f.stem)) < best[0]:
                best = ((e['decisions'], int(f.stem)), f.parts[-4], int(f.stem))
    if best is None:
        raise SystemExit('M193: no M189 identity game in which both switched layers acted')
    _, g, s = best
    return (g, P0, s, M189_OUT / 'final' / g / f'{M189_HYB_PREFIX}{P0}' / BOMB / str(s))


def phase_of(g, seed, who, events):
    """Pure given `events`. Which counted phase a (row, seed, arm) game belongs to: 'cp0' = the screen row, 'cp1' = the other rows for the arm CP0 chose."""
    if who not in ARMS or int(seed) not in FINAL_SEEDS.get(g, []):
        return None
    if g in SCREEN:
        return 'cp0'
    return 'cp1' if who == cp0_arm(events) else None


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g is None:
        return False
    w, p = who_of_arm(a.cand), lineage_of(a.cand)
    if a.identity:
        return not a.check and w == ID and (g, p, seed) == identity_ref()[:3]
    if a.check:
        return w in ARMS and (g, p, seed) == (PIPE_ROW, P0, PIPE_SEED[w])
    evs = m112._events() if events is None else events
    return prereg_id(evs) is not None and phase_of(g, seed, w, evs) is not None


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'panel_seeds_reused_on_purpose': [182856, 182919]}


# ------------------------------------------------------------------ record checks and the switch effect (tested)
def switch_effect(x, who):
    """Pure (tested). Per episode: how often the switched-off layer would have fired and did not, from the layers' own records (both layers log in every arm).
    DB: its logged requests (with the layer off none of them makes a Bomb pending). HOLD1: its logged alive requests with stock 1 (what HOLD1 cancels)."""
    db, hold = x.get('db') or {}, x.get('hold') or {}
    would = {'db_requests': len(db.get('requests') or []),
             'hold1_cancellable': sum(1 for q in (hold.get('alive_requests') or []) if m152.hold_rule(m152.HOLD1, True, q[2])),
             'db_enabled': bool(db.get('enabled')), 'hold_arm': hold.get('arm'), 'cancelled': len(hold.get('cancelled') or [])}
    would['suppressed'] = sum(would[k] for k, lay in (('db_requests', 'db'), ('hold1_cancellable', 'hold1')) if lay in OFF[who])
    return would


def check_side_records(x, who):
    """Pure (tested). M189's record checks (swept inputs answering every decision, the skip layer of this episode's movement network, M186's 630-input record,
    M185's hybrid record with both roles and both gated shas) AND this task's switch records: the switch dict of the episode is the arm's, a layer that is off
    is off in its own record and never acted."""
    for k, s in (('m186', 'm186'), ('m185', 'm185')):
        if k not in x:
            f = pathlib.Path(f"{x['prefix']}.{s}.json")
            x[k] = json.loads(f.read_text()) if f.exists() else None
    bad, sw, sk, mv, hy = [], x.get('swept'), x.get('skip'), x['m186'], x['m185']
    if sw is None or sw['calls'] != x['ep']['decisions'] + 1 or sw['independent_mismatches']:
        bad.append('swept inputs did not answer every decision')
    if sk is None or sk['skip'] is not True or sk['model_sha256'] != x['ep']['model_sha256']:
        bad.append('skip record')
    if mv is None or mv['input_dim'] != m175.N_WIDE or mv['add_in'] is not True or mv['model_sha256'] != x['ep']['model_sha256']:
        bad.append('MOVE input record')
    c = x['ep'].get('cand')
    if hy is None or c is None or (hy.get('cand'), hy.get('movement'), hy.get('skill'), hy.get('movement_model_sha256')) != (c, *ROLES[who], x['ep']['model_sha256']) \
            or hy.get('skill_model_sha256') != skill_model_sha(c) or int(hy.get('hybrid_loads', 0)) < 1 or hy.get('other_loads'):
        bad.append('hybrid record')
    want = switches_of(who)
    got = x.get('switches')
    if got is None or any(bool(got.get(k)) != bool(want[k]) for k in ('db', 'hold1', 'life5')):
        bad.append('switch record')
    eff = switch_effect(x, who)
    if eff['db_enabled'] != want['db'] or eff['hold_arm'] != (m152.HOLD1 if want['hold1'] else m152.REF):
        bad.append('layer record arm')
    if 'hold1' in OFF[who] and eff['cancelled']:
        bad.append('HOLD1 cancelled a Bomb although it is off')
    return bad


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M189's child (the same calls in the same order) with this arm's switch dict handed to M166's own installer."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M193: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M193: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M193 episode: seed / model / gate refused')
    who = who_of_arm(a.cand)
    import m157_swept_inputs as m157
    m175.hook_swept(m157)                                           # the 18 values are appended right after the swept block
    rec = m157.install_swept(independent=bool(a.check))
    import tti_fork2 as f2
    f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    m166.install(a.stage, a.out_prefix, switches_of(who))           # M193: this arm's switches; its first act needs the unpatched env class
    m170.install_swept_record(a.out_prefix, rec)
    import m169_safe_refit as rf
    rf.install_skip_loader()
    m175.install_model()
    m85.install_hybrid(a.cand, a.out_prefix)                        # the hybrid policy object (both networks gated by sha)
    m186.install_move_record(a.out_prefix)
    m173.install_skip(a.out_prefix, False)                          # record only: the loaders above
    if a.check:
        m189.install_hybrid_inputs(f'{a.out_prefix}.inputs.npz')
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows, a, b):
    """v / c = {row: {who: ...}} -> M144's D, R of arm a against arm b."""
    return m144.measures({g: {m144.REF: v[g][b], m144.ARM: v[g][a]} for g in rows}, {g: {m144.REF: c[g][b], m144.ARM: c[g][a]} for g in rows}, rows)


def lineage_d(per, a, b, rows=PRIMARY, parents=PARENTS):
    return {str(p): sum(int(per[g][a][str(p)]) - int(per[g][b][str(p)]) for g in rows) for p in parents}


def cp0_rule(v, c, arms=ARMS):
    """Pure. v / c = {'s6h': {arm or MOVE: ...}} -> per-arm PASS and the chosen arm (most clears, then R, then ARM_ORDER)."""
    per = {}
    for w in arms:
        m = measures(v, c, SCREEN, w, MOVE)
        per[w] = {**m, 'clears': int(c[SCREEN[0]][w]), 'move_clears': int(c[SCREEN[0]][MOVE]),
                  'conditions': {'clears': int(c[SCREEN[0]][w]) >= int(c[SCREEN[0]][MOVE]), 'R': m['R'] >= CP0_R}}
        per[w]['pass'] = all(per[w]['conditions'].values())
    ok = [w for w in arms if per[w]['pass']]
    chosen = max(ok, key=lambda w: (per[w]['clears'], per[w]['R'], -ARM_ORDER.index(w))) if ok else None
    return {'checkpoint': 'CP0', 'per_arm': per, 'passed': ok, 'chosen_arm': chosen, 'verdict': 'PASS' if chosen else 'MISS',
            'h193': None if chosen else 'FALSIFIED (at CP0)', 'self_continue': bool(chosen),
            'thresholds': {'clears_at_least': 'M186 MOVE-stack on S6H', 'R': float(CP0_R)},
            'arm_choice_rule': 'most genuine clears on S6H; tie -> larger R; exact tie -> NODB, NOH1, NOB'}


def final_rule(v, c, per, all_genuine, replays_ok, arm):
    """Pure. v / c = {row: {arm, MOVE, SAFE, HYB: ...}}; per = {row: {who: {lineage: genuine clears}}}."""
    m, gm = measures(v, c, PRIMARY, arm, MOVE), measures(v, c, GUARDS, arm, MOVE)
    lin = lineage_d(per, arm, MOVE)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard_D': gm['D'] >= GUARD_D, 'lineage_guard': all(x >= LINEAGE_GUARD for x in lin.values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'arm': arm, 'guard': gm, 'D_by_lineage': lin, 'conditions': cond, 'verdict': o,
            'thresholds': {'D': MIN_D, 'R': 1.02, 'guard_D': GUARD_D, 'lineage_guard': LINEAGE_GUARD, 'falsified': 'D <= 0 or R < 1.00'}}


# ------------------------------------------------------------------ queue and budget (tested)
def row_specs(g, phase, arm=None):
    """Seed-major; the lineages of a seed rotated by the seed index (M186's / M189's order). cp0: the three candidate arms; cp1: the chosen arm only."""
    arms = list(ARMS) if phase == 'cp0' else [arm]
    per = [(p, w) for p in PARENTS for w in arms]
    return [(g, cand(p, w), SD[g][0], SD[g][1], x, False, m173.e9.EPW[SD[g][2]]) for i, x in enumerate(FINAL_SEEDS[g])
            for p, w in (per[(7 * i + k) % len(per)] for k in range(len(per)))]


def phase_rows(phase):
    return SCREEN if phase == 'cp0' else CP1_ROWS


def all_specs(phase, arm=None):
    return [s for g in phase_rows(phase) for s in row_specs(g, phase, arm)]


def shard_specs(phase, i, arm=None):
    n = CP0_SHARDS if phase == 'cp0' else CP1_SHARDS
    return [s for g in phase_rows(phase) for s in fec.shard_of(row_specs(g, phase, arm), i, n)]


def shard_worst(phase, i, arm=None):
    return sum(s[-1] for s in shard_specs(phase, i, arm))


REPLAYS = len(PRIMARY) * (CAP40 + 15)


def stops(phase, used, arm=None):
    n, cap = (CP0_SHARDS, CP0_HARD_STOP) if phase == 'cp0' else (CP1_SHARDS, TOTAL_HARD_STOP)
    share = (cap - int(used) - REPLAYS) // n
    st = {i: min(share, shard_worst(phase, i, arm)) for i in range(n)}
    total = int(used) + REPLAYS + sum(st.values())
    return {'phase': phase, 'ok': share > 0 and total <= cap, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total,
            'phase_cap': cap, 'arm': arm}


def delivered(phase, results=RESULTS):
    """Games committed by the phase's own job and by its rest job."""
    have = set()
    for ph in [phase] + [r for r, base in REST_OF.items() if base == phase]:
        root = pathlib.Path(results) / JOBS[ph]
        for d in sorted(x for x in root.iterdir() if x.is_dir()) if root.exists() else []:
            have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'{ph}/*/*/{BOMB}/*.json') if f.stem.isdigit()}
    return have


def missing_specs(phase, arm=None, results=RESULTS):
    have = delivered(phase, results)
    return [s for s in all_specs(phase, arm) if (s[0], s[1], s[4]) not in have]


def rest_specs(phase, i, arm=None, results=RESULTS):
    return fec.shard_of(missing_specs(phase, arm, results), i, REST_SHARDS)


def rest_stops(phase, used, arm=None, results=RESULTS):
    cap = CP0_HARD_STOP if phase == 'cp0' else TOTAL_HARD_STOP
    share = (cap - int(used) - REPLAYS) // REST_SHARDS
    st = {i: min(share, sum(s[-1] for s in rest_specs(phase, i, arm, results))) for i in range(REST_SHARDS)}
    return {'phase': phase, 'ok': share > 0, 'missing': len(missing_specs(phase, arm, results)), 'stops': st, 'used': int(used),
            'total_if_all_stop': int(used) + REPLAYS + sum(st.values())}


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    m93 = m112.apply(ROWS[0], 'cp1')
    evs = m112._events()
    if prereg_id(evs) is None or not checks_passed():
        sys.exit('M193 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None or skill_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    base = REST_OF.get(phase, phase)
    arm = None
    if base == 'cp1':
        arm = cp0_arm(evs)
        if arm is None:
            sys.exit('M193 CP1 needs an unambiguous M193 CP0 PASS event naming the chosen arm')
    specs = rest_specs(base, a.shard, arm) if phase in REST_OF else shard_specs(phase, a.shard, arm)
    if not specs or int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("no games, or per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ wiring
M186_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, GATE_MARK=CP0_MARK, OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS, PREFIX=PREFIX, PRIMARY=PRIMARY,
                  GUARDS=GUARDS, ROWS=ROWS, FINAL_SEEDS=FINAL_SEEDS, SD=SD, STAGES=STAGES, PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED[NODB], SCAN_BLOCKS=SCAN_BLOCKS,
                  SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
                  ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                  seed_scan=seed_scan, check_side_records=check_side_records)
M173_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP0_MARK, AMEND_A_MARK='M193 has no amendment', OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS,
                  SWEPT=SWEPT, PREFIX=PREFIX, PRIMARY=PRIMARY, GUARDS=GUARDS, ROWS=ROWS, SEEDS={g: FINAL_SEEDS[g] for g in ROWS}, SD=SD, STAGES=STAGES,
                  PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED[NODB], SCAN_BLOCKS=SCAN_BLOCKS, SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT,
                  BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                  committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan, check_side_records=check_side_records)
M85_NAMES = dict(TASK_ID=TASK_ID, roles=roles, model_path=model_path, skill_model_path=skill_model_path, committed_model_sha=committed_model_sha,
                 skill_model_sha=skill_model_sha)
M189_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, PREFIX=PREFIX, PRIMARY=PRIMARY, GUARDS=GUARDS, ROWS=ROWS, FINAL_SEEDS=FINAL_SEEDS,
                  SD=SD, STAGES=STAGES, JOBS=JOBS, ME=ME, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, roles=roles, model_path=model_path,
                  skill_model_path=skill_model_path, committed_model_sha=committed_model_sha, skill_model_sha=skill_model_sha, seed_allowed=seed_allowed,
                  seed_scan=seed_scan, check_side_records=check_side_records)


def bind():
    """M193's names on M189's, M186's and M185's modules, then M186's bind() (M173's names rebuilt from M186's, then M173's REBIND)."""
    for mod, names in ((m189, M189_NAMES), (m186, M186_NAMES), (m85, M85_NAMES)):
        for k, v in names.items():
            if not hasattr(mod, k):
                raise SystemExit(f'M193: {k} is not in {mod.__name__}')
            setattr(mod, k, v)
    m186.NAMES = M173_NAMES
    r = m186.bind()
    if (m173.TASK_ID, m173.cand, m173.seed_allowed, m173.check_side_records, m173.SWEPT) != (TASK_ID, cand, seed_allowed, check_side_records, SWEPT) \
            or m85.model_path is not model_path or m189.cand is not cand:
        raise SystemExit('M193: unexpected wiring')
    return r


bind()


# ------------------------------------------------------------------ load and compute
def load(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M173's loader under M193's names (every layer's pinned record check with THIS ARM's switches, then check_side_records above)."""
    keep = m173.SWITCHES
    m173.SWITCHES = switches_of(who)
    try:
        return m173.load(out_dir, cp, g, who, parents, seeds)
    finally:
        m173.SWITCHES = keep


def _manifest(path):
    return {rel.lstrip('./'): h for h, _, rel in (ln.partition('  ') for ln in pathlib.Path(path).read_text().splitlines())}


def _committed_result(root, task, phase):
    root = pathlib.Path(root)
    if _manifest(root / 'SHA256SUMS').get('result.json') != fec.sha256(root / 'result.json'):
        raise SystemExit(f'{task} result.json is not the committed one')
    r = json.loads((root / 'result.json').read_text())
    if r.get('task') != task or r.get('phase') != phase or r.get('verdict') not in ('SUPPORTED', 'INDETERMINATE', 'FALSIFIED'):
        raise SystemExit(f'not {task}\'s {phase} result')
    return r


def reference(rows=ROWS):
    """The committed comparators on the same seeds: M186's MOVE-stack and SAFE-stack, M189's HYB-stack (all layers on). Values are sorted by (lineage, seed),
    the order of m144.outcomes. Never replayed."""
    r86, r89 = _committed_result(M186_OUT, 'M186', 'final'), _committed_result(M189_OUT, 'M189', 'final')
    out = {}
    for g in rows:
        out[g] = {w: {'values': [int(x) for x in r86['values'][g][w]], 'clears': int(r86['clears'][g][w]),
                      'per_lineage': {str(k): int(v) for k, v in r86['per_lineage'][g][w].items()}, 'table': r86['tables'][g][w]} for w in (MOVE, SAFE)}
        out[g][HYB] = {'values': [int(x) for x in r89['values'][g][HYB]], 'clears': int(r89['clears'][g][HYB]),
                       'per_lineage': {str(k): int(v) for k, v in r89['per_lineage'][g][HYB].items()}, 'table': r89['tables'][g][HYB]}
        for w in (MOVE, SAFE, HYB):
            if len(out[g][w]['values']) != len(PARENTS) * len(FINAL_SEEDS[g]):
                raise SystemExit(f'comparator values of {g}/{w} incomplete')
    return out


def per_1000(table):
    return m189.per_1000(table)


def _arm_row(od, cp, g, who):
    """One (phase, row, arm) block of games -> (episodes, M166's report, M144's outcomes) or None."""
    x = load(od, cp, g, who, seeds=FINAL_SEEDS[g])
    if x is None:
        return None
    for e in x:
        bad = check_side_records(e, who)
        if bad:
            raise RuntimeError(f"record integrity failure in {e['prefix']}: {bad}")
    return x, m166.report(x, g), m144.outcomes(x, g)


def compute_cp0(out_dir=None, ref=None):
    od = pathlib.Path(out_dir or OUT_DIR)
    ref = ref if ref is not None else reference(SCREEN)
    g = SCREEN[0]
    v, c, per, rep, eps_by, gen, db_ok, eff = {g: {}}, {g: {}}, {g: {}}, {g: {}}, {g: {}}, True, True, {}
    for w in ARMS:
        got = _arm_row(od, 'cp0', g, w)
        if got is None:
            return {'verdict': 'INCOMPLETE', 'checkpoint': 'CP0', 'row': g, 'arm': w}
        x, r, o = got
        rep[g][w], eps_by[g][w] = r, x
        v[g][w], c[g][w] = [o[k][1] for k in sorted(o)], r['genuine_clears']
        per[g][w] = {str(k): int(n) for k, n in r['per_lineage_genuine_clears'].items()}
        gen = gen and r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok']
        db_ok = db_ok and not r['anatomy']['db_bad']
        eff[w] = {'episodes': len(x), **{k: sum(switch_effect(e, w)[k] for e in x) for k in ('db_requests', 'hold1_cancellable', 'cancelled', 'suppressed')}}
    for w in (MOVE, SAFE, HYB):
        v[g][w], c[g][w], per[g][w] = ref[g][w]['values'], ref[g][w]['clears'], ref[g][w]['per_lineage']
    out = {'task': TASK_ID, 'phase': 'cp0', **cp0_rule(v, c), 'clears': c, 'per_lineage': per, 'values': v, 'all_clears_genuine': gen, 'db_records_ok': db_ok,
           'switch_effect': eff, 'switches': {w: switches_of(w) for w in ARMS},
           'report_v_hyb': {w: measures(v, c, SCREEN, w, HYB) for w in ARMS}, 'report_v_safe': {w: measures(v, c, SCREEN, w, SAFE) for w in ARMS},
           'tables': {g: {**{w: m166_table(rep[g][w], eps_by[g][w]) for w in ARMS}, **{w: ref[g][w]['table'] for w in (MOVE, SAFE, HYB)}}}}
    out['mechanism'] = {w: per_1000(out['tables'][g][w]) for w in (*ARMS, MOVE, SAFE, HYB)}
    if not (gen and db_ok):
        out['verdict'], out['self_continue'], out['chosen_arm'] = 'INTEGRITY_STOP', False, None
    b = [od / f'budget_{ph}.json' for ph in ('cp0', 'rest0')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


def m166_table(r, eps):
    """One row of M186's side table (report only)."""
    return {'deaths': r['deaths'], 'bombs_by_source': r.get('bombs_by_source'), 'native_bombs_used': r.get('native_bombs_used'),
            'hits_by_killer': r['mechanism_m155'].get('killers_of_hits'), 'endings': r['endings'], 'alive_frames': r.get('alive_frames'),
            'overrides': m170.overrides(eps)}


def compute(out_dir=None, ref=None, arm=None):
    """CP1: the chosen arm's full panel -- S6H from its committed CP0 games, the other rows from the CP1 phase."""
    od = pathlib.Path(out_dir or OUT_DIR)
    arm = arm or cp0_arm(m112._events())
    if arm is None:
        return {'verdict': 'INCOMPLETE', 'checkpoint': 'CP1', 'reason': 'no CP0 PASS event'}
    ref = ref if ref is not None else reference()
    v, c, per, rep, eps_by, low, paired, eff = {}, {}, {}, {}, {}, {}, {}, {}
    gen, db_ok = True, True
    for g in ROWS:
        got = _arm_row(od, 'cp0' if g in SCREEN else 'cp1', g, arm)
        if got is None:
            return {'verdict': 'INCOMPLETE', 'checkpoint': 'CP1', 'row': g, 'arm': arm}
        x, r, o = got
        rep[g], eps_by[g] = {arm: r}, {arm: x}
        v[g] = {arm: [o[k][1] for k in sorted(o)], **{w: ref[g][w]['values'] for w in (MOVE, SAFE, HYB)}}
        c[g] = {arm: r['genuine_clears'], **{w: ref[g][w]['clears'] for w in (MOVE, SAFE, HYB)}}
        per[g] = {arm: {str(k): int(n) for k, n in r['per_lineage_genuine_clears'].items()}, **{w: ref[g][w]['per_lineage'] for w in (MOVE, SAFE, HYB)}}
        low[g] = r['lowest_clear']
        gen = gen and r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok']
        db_ok = db_ok and not r['anatomy']['db_bad']
        paired[g] = o
        eff[g] = {'episodes': len(x), **{k: sum(switch_effect(e, arm)[k] for e in x) for k in ('db_requests', 'hold1_cancellable', 'cancelled', 'suppressed')}}
    rr = {g: m173._replay(od, g, arm, low[g]) for g in PRIMARY}
    out = {'task': TASK_ID, 'phase': 'cp1', 'checkpoint': 'CP1', **final_rule(v, c, per, gen and db_ok, all(x['ok'] for x in rr.values()), arm), 'clears': c,
           'per_lineage': per, 'replays': rr, 'values': v, 'all_clears_genuine': gen, 'db_records_ok': db_ok, 'switch_effect': eff,
           'switches': switches_of(arm), 'chosen_arm': arm}
    out['report_v_hyb'] = {**measures(v, c, PRIMARY, arm, HYB), 'guard': measures(v, c, GUARDS, arm, HYB), 'D_by_lineage': lineage_d(per, arm, HYB)}
    out['report_v_safe'] = {**measures(v, c, PRIMARY, arm, SAFE), 'guard': measures(v, c, GUARDS, arm, SAFE), 'D_by_lineage': lineage_d(per, arm, SAFE)}
    out['report_by_row'] = {g: {'D': int(c[g][arm]) - int(c[g][MOVE]), **measures(v, c, (g,), arm, MOVE)} for g in ROWS}
    out['report_s6l_only'] = measures(v, c, ('s6l',), arm, MOVE)                # the row never seen when the arm was chosen
    no487 = [p for p in PARENTS if p != 48700]
    out['report_without_48700'] = {'D_v_move': sum(lineage_d(per, arm, MOVE, parents=no487).values()),
                                  'D_v_hyb': sum(lineage_d(per, arm, HYB, parents=no487).values()),
                                  'pairs': len(no487) * sum(len(FINAL_SEEDS[g]) for g in PRIMARY)}
    out['tables'] = {g: {**{arm: m166_table(rep[g][arm], eps_by[g][arm])}, **{w: ref[g][w]['table'] for w in (MOVE, SAFE, HYB)}} for g in ROWS}
    out['mechanism_primary'] = {w: {g: per_1000(out['tables'][g][w]) for g in PRIMARY} for w in (arm, MOVE, SAFE, HYB)}
    b = [od / f'budget_{ph}.json' for ph in ('cp0', 'rest0', 'cp1', 'rest1')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    try:
        out['seed_paired_v_hyb'] = {g: {'only_arm': sum(1 for k, (won, _) in paired[g].items() if won and not raw[k]),
                                        'only_hyb': sum(1 for k, (won, _) in paired[g].items() if raw[k] and not won)}
                                    for g in ROWS for raw in [m189_raw_cleared(g)]}
    except FileNotFoundError:
        out['seed_paired_v_hyb'] = None
    return out


def m189_raw_cleared(g):
    """Report only (seed-paired counts): {(lineage, seed): cleared} from M189's raw committed HYB-stack records."""
    root = pathlib.Path(M189_OUT) / 'final' / g
    return {(p, s): bool(json.loads((root / f'{M189_HYB_PREFIX}{p}' / BOMB / f'{s}.json').read_text())['report']['cleared']) for p in PARENTS for s in FINAL_SEEDS[g]}


def _collect(od, phases):
    runners = {}
    for ph in phases:
        if not (RESULTS / JOBS[ph]).exists():
            continue
        base = REST_OF.get(ph, ph)
        _, runners[ph] = fec.collect_outputs(RESULTS / JOBS[ph], ph, od / base)
        (od / base / 'budget.json').replace(od / f'budget_{ph}.json')
    return runners


def cmd_collect_cp0(a):
    od = pathlib.Path(a.out_dir)
    names = sorted(x.name for x in (RESULTS / JOBS['cp0']).iterdir() if x.is_dir())
    if names != sorted(f'cp0-s{i}' for i in range(CP0_SHARDS)):
        sys.exit(f'M193 CP0: shard folders missing or unexpected: {names}')
    runners = _collect(od, ('cp0', 'rest0'))
    r = compute_cp0(od)
    r['runners'] = runners
    (od / 'cp0.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'chosen_arm', 'per_arm', 'clears', 'switch_effect', 'decisions', 'all_clears_genuine')}, default=str, indent=1))
    return 0


def cmd_collect(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    arm = cp0_arm(m112._events())
    if arm is None:
        sys.exit('M193 collect: no unambiguous CP0 PASS event')
    runners = _collect(od, ('cp1', 'rest1'))
    r0 = compute(od, arm=arm)
    if 'replays' not in r0:
        print(json.dumps(r0, default=str, indent=1))
        sys.exit('M193 CP1 episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{arm}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / ('cp0' if g in SCREEN else 'cp1') / g / cand(p, arm) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')],
                         str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od, arm=arm)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'D', 'R', 'guard', 'D_by_lineage', 'conditions', 'clears', 'decisions', 'replays', 'report_s6l_only',
                                              'report_without_48700')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def step0_pass(res):
    ident = res.get('identity') or {}
    pipes = res.get('pipeline') or {}
    ok = bool(ident.get('pass') and not ident.get('side_records_bad') and res['decisions'] <= CHECKS_LIMIT and res['seed_scan']['free']
              and all(x['committed'] is not None and x['committed'] == x['sha256'] for x in res['models'].values()) and len(pipes) == len(ARMS))
    for w in ARMS:
        p = pipes.get(w) or {}
        ok = ok and bool(p.get('cap') == CAP40 and (p.get('swept') or {}).get('independent') and p.get('side_records_bad') == []
                         and (p.get('genuine') is None or p['genuine'][0]) and (p.get('replay') or {}).get('pass') and (p.get('replay') or {}).get('digest_equal'))
    # the records above already prove, per arm, that the switched-off layer is off and never acted; one suppressed firing over the three games is required
    return ok and sum((pipes.get(w) or {}).get('switch_effect', {}).get('suppressed', 0) for w in ARMS) > 0


def cmd_step0(a):
    m93, od, work = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    g0, p0, s0, ref = identity_ref()
    models = {}
    for c in ALL_CANDS:
        for role, path, sha in (('movement', model_path(c), committed_model_sha(c)), ('skill', skill_model_path(c), skill_model_sha(c))):
            models[f'{c}/{role}'] = {'sha256': fec.sha256(path), 'committed': sha}
    res = {'task': TASK_ID, 'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'driver_sha256': fec.sha256(__file__), 'library_sha256': fec.sha256(a.library),
           'cpu': m93.m85_cpu(), 'seed_scan': seed_scan(), 'models': models, 'switches': {w: switches_of(w) for w in WHO},
           'identity_ref': [g0, p0, s0, str(pathlib.Path(ref).relative_to(HERE))]}
    if not res['seed_scan']['free'] or any(x['committed'] is None or x['committed'] != x['sha256'] for x in models.values()):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit(json.dumps({k: res[k] for k in ('seed_scan', 'models')}, indent=1, default=str))
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    idp = out / 'identity' / g0 / cand(p0, ID) / BOMB / str(s0)
    pipe = {w: out / 'pipeline' / PIPE_ROW / cand(P0, w) / BOMB / str(PIPE_SEED[w]) for w in ARMS}

    def stack(pre, c, row, seed, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            ck.run('episode_identity_id' if kw.get('identity') else f'pipeline_{who_of_arm(c)}', m93.episode_cmd(a, c, *SD[row][:2], seed, BOMB, pre, **kw), pre,
                   m173.e9.EPW[SD[row][2]])
    errs = m93.pool_run([lambda: stack(idp, cand(p0, ID), g0, s0, identity=True)]
                        + [lambda w=w: stack(pipe[w], cand(P0, w), PIPE_ROW, PIPE_SEED[w], check=True) for w in ARMS], a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    for w in ARMS:
        rp = out / 'replay' / w / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            ck.run(f'replay_{w}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[w]),
                                        '--out-prefix', str(rp)], rp, m173.e9.EPW[SD[PIPE_ROW][2]])
    ep = load(out, 'identity', g0, ID, [p0], [s0])[0]
    eq = m173.identity_equal(idp, ref, HYB)
    res['identity'] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()),
                       'switch_effect': switch_effect(ep, ID), 'side_records_bad': check_side_records(ep, ID)}
    res['pipeline'] = {}
    for w in ARMS:
        q = load(out, 'pipeline', PIPE_ROW, w, [P0], [PIPE_SEED[w]])[0]
        m112.apply(PIPE_ROW, 'cp1')
        f = pathlib.Path(f'{pipe[w]}.inputs.npz')
        if f.exists():
            f.unlink()                                              # tens of MB; the inputs are not needed here (M189 compared them for the hybrid policy)
        r = json.loads(pathlib.Path(out / 'replay' / w / 'replay.json').read_text())
        won = bool(q['ep']['report'].get('cleared'))
        res['pipeline'][w] = {'seed': PIPE_SEED[w], 'switches': switches_of(w), 'decisions': q['ep']['decisions'], 'cleared': won,
                              'deaths': q['ep']['report']['deaths'], 'frames': q['ep']['report']['frames'], 'cap': q['ep']['cap'],
                              'genuine': m112.genuine(q, PIPE_ROW) if won else None, 'swept': q['swept'], 'skip': q['skip'], 'm186': q['m186'], 'm185': q['m185'],
                              'switch_effect': switch_effect(q, w), 'side_records_bad': check_side_records(q, w), 'overrides': m170.overrides([q]),
                              'endings': m166.endings([q], PIPE_ROW), 'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    jl = json.loads((out / 'budget.json').read_text())
    res['seconds_per_1000_decisions'] = {j['job']: round(1000 * j['wall_s'] / jl['charged'][j['job']], 1) for j in jl['jobs']}
    res['decisions'] = m173.used_before(od)
    res['pass'] = step0_pass(res)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'seconds_per_1000_decisions')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for ph in JOBS:
        m150.add_runner_args(sub.add_parser(f'm193-{ph}'))
    for name in ('step0', 'collect', 'collect-cp0'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
    sub.add_parser('recompute').add_argument('--out-dir', default=str(OUT_DIR))
    for name in ('cp0-stops', 'cp1-stops', 'rest-stops'):
        s = sub.add_parser(name)
        s.add_argument('--used', type=int, required=True)
        if name == 'rest-stops':
            s.add_argument('--phase', choices=('cp0', 'cp1'), required=True)
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('cp0-stops', 'cp1-stops', 'rest-stops'):
        ph = a.phase if a.mode == 'rest-stops' else a.mode[:3]
        arm = cp0_arm(m112._events()) if ph == 'cp1' else None
        if ph == 'cp1' and arm is None:
            sys.exit('M193: CP1 stops need an unambiguous CP0 PASS event')
        r = rest_stops(ph, a.used, arm) if a.mode == 'rest-stops' else stops(ph, a.used, arm)
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        od, out = pathlib.Path(a.out_dir), {}
        for name, fn in (('cp0.json', compute_cp0), ('result.json', compute)):
            if (od / name).exists():
                prev, r = json.loads((od / name).read_text()), fn(od)
                out[name] = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                                for k in ('verdict', 'chosen_arm', 'per_arm', 'D', 'R', 'clears', 'conditions', 'per_lineage', 'values', 'guard', 'D_by_lineage',
                                          'switch_effect'))
        print(json.dumps({'reproduced': out}))
        return 0 if out and all(out.values()) else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m193-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect, 'collect-cp0': cmd_collect_cp0}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
