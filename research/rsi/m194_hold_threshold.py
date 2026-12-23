#!/usr/bin/env python3
"""M194 (lane B, LONG, eval only): how far should the final stack hold its Bombs? The hold threshold as a parameter, on M186's Stage 6 Hard row.

Brief claude/taisei-rsi-worker-brief-20261224.md, lane B 3 (supervisor Cycle 162).
H194: in the current best stack (MOVE policy, all layers on, M186), cancelling a pending Bomb request while ALIVE at stock <= 2, instead of only at stock 1,
  raises genuine clears on the Stage 6 panel. M193 measured the gradient on exactly this row with everything else equal (cancel nothing 18 clears of 72,
  cancel at stock 1 -- the shipped HOLD1 -- 62), and the far end (cancel always) lost to HOLD1 on M152's old rows under the old policy, so the optimum is
  interior and stock <= 2 is its only untested neighbour. M194 plays that neighbour and the far end on one panel and completes the curve.
THIN DRIVER over the pinned M186 driver (m186_move_stack.py 9167612c, never edited; its module names and M173's are rebound below, as M186 rebinds M173's).
  Every arm is M186's MOVE stack, call for call: FULL + LASER (DB + LIFE5 + SWEPT+BODY + AIM + moving lasers) with M166's own installer, M182's MOVE policy
  with M175's input hook and loader on top of M169's skip loader, M173's read-only loaded-policy record, M186's 630-input record.
  THE ONE DIFFERENCE is the Bomb hold: the pinned layer is installed with hold1=False (M152's REF: installed, logs, cancels nothing) and ONE NEW GUARD of this
  driver (install_threshold below, m152.install_hold's pattern) cancels by a THRESHOLD parameter, reading only the agent's own observation -- stock obs
  player[6] through tsb.obs_stock, alive obs skill_state[0] -- no oracle, no hidden state, no pinned file edited.
    ID = threshold 1 (M152's HOLD1 exactly)   -- step 0 identity only, never a counted game.
    HOLD2 = threshold 2 (cancel at stock <= 2, the untested neighbour).     DBONLY = cancel every alive request (M152's DBONLY rule, the far end).
  WHERE THE GUARD SITS, and why: `m152.install_hold` is called by the pinned full_stack.install after install_learned and install_db, so a guard installed
  there sees a request from BOTH sources (the M98 rule and the learned head). This driver therefore wraps that one pinned call (install_hold_wrapper) and
  installs its own guard FIRST and the pinned REF layer ON TOP of it, so the pinned layer's post-super logic runs after the cancellation and its record logs
  exactly the requests that survived -- which keeps the pinned record check (m152.check_hold: executed-while-alive == requested and not cancelled) true and
  self-consistent, with cancelled == [] in it. The new guard's own record <prefix>.hold2.json carries every alive request with its stock and the cancelled
  ones, and check_hold2 ties the two records and the Bomb record together (fail closed).
SEEDS: M186's panel, played once more by these arms (evaluation only, re-used on purpose; same caps, Stage 6 at 40,000): screen / primary S6H 182856-182879,
  primary S6L 182880-182903 (40,000); guards S5L 182904-182911, S5H 182912-182919 (30,000); 3 lineages. Pipelines 187756-187761.
  COMPARATORS = M186's committed MOVE-stack and SAFE-stack games on the same seeds, from its result.json (sha-checked against its manifest); never replayed.
CP0 (screen; the S6H row only, both arms x 72 games): PASS for an arm iff its genuine clears >= 66 of 72 (M186's MOVE-stack has 62, so D >= +4) AND its value
  ratio R >= 1.01 against M186's committed MOVE-stack games on that row. ARM-CHOICE RULE, fixed here: most genuine clears on S6H; tie -> larger R; exact tie
  -> HOLD2. If no arm passes: H194 FALSIFIED at CP0, with the whole curve reported (REF 18 from M193's noh1, HOLD1 62 from M186, HOLD2, DBONLY).
CP1 (the full M186 panel, the chosen arm only): the S6H row is the arm's own CP0 games (same arm, same seeds, same threshold, same library -> the same games;
  re-used, never replayed), the S6L, S5L and S5H rows are played here.
  SUPPORTED iff D >= +8 of 144 (S6H + S6L) v M186's committed MOVE-stack (108 of 144) AND R >= 1.02 AND the guard rows do not fall by more than 2 clears AND
  no lineage falls by more than 3 clears AND every clear genuine AND the lowest-seed clear of each row replays digest-equal.
  FALSIFIED iff D <= 0 OR R < 1.00. Else INDETERMINATE.
  DISCLOSED in the preregistration: the arm is chosen on the S6H row, which is half of the primary comparison, so CP1's D is optimistically biased; the S6L row
  alone (72 games, never seen when the arm was chosen) is reported beside it, and if S6L ALONE goes the other way (its D <= 0 or its ratio < 1.00) the task is
  INDETERMINATE whatever the pooled number does (s6l_contradicts below).
STEP 0 (<= 300,000; two Stage 6 games, not four -- this box costs ~0.23 s per decision with the independent swept recomputation, M193's lesson): pins, model
  gates (every arm's MOVE checkpoint), strict seed scan of 187756-187761;
  (i) IDENTITY, the important one: the new guard at threshold 1 reproduces a committed M186 MOVE-stack game -- the one with the MOST HOLD1 cancellations among
      the games made on an Intel runner -- on every field and record and on its decision count. The hold record itself cannot be byte-equal (the pinned layer
      is REF here and logs only the survivors), so it is compared by the derived equivalence identity_hold_equal(): my hold2 record's alive requests and
      cancelled steps == the committed HOLD1 record's, and my pinned REF record's alive requests == the committed record's minus its cancelled ones.
  (ii) one pipeline game per counted arm (S6H 48600 / 187756-187757), independent swept recomputation on: chain / account / balance clean, every layer's
      record check, replay digest-equal, and at least one request cancelled AT STOCK 2 recorded by the guard's own record (HOLD2's pipeline game; required);
  (iii) the guard's record per arm: the requests it cancelled with their stock, and that no request while the player was not alive was ever cancelled.
BUDGET: step 0 <= 0.3M, CP0 <= 6.0M, CP1 <= 4.5M, total soft 10M, hard 12M. CP0: 18 shards of 8 games, stop = the shard's OWN worst case (M193's lesson: the
  fan-out budget reserves worst case per in-flight job, so a stop below the shard's own worst case can refuse its last game; with label_procs 1 and
  stop = n x worst a refusal is impossible). CP1: 12 shards of 10 games, likewise. Cut games -> `m194-rest0` / `m194-rest1` within the phase cap, else INCOMPLETE.
Modes: episode / replay (children), step0, m194-cp0 / m194-cp1 / m194-rest0 / m194-rest1 (runner entries), cp0-stops, cp1-stops, rest-stops, collect-cp0,
  collect, recompute, seed-scan."""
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
PIN = {'m186_move_stack.py': '9167612cc86b2c9cc14caf03c9c9fe51f66698660bef66a4104e684c2ed3107b',
       'm173_stack_base.py': 'ef21601369b355148e711a2f87b48d7bb0743de19084cc9856303bbcbed6dfcd',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M194: the pinned {_f} differs')
import m186_move_stack as m186  # noqa: E402  (pinned; its import-time bind() is replaced by bind() below)

m82, m173, m175, m170, m166, m150, m112, m144, m98, e9, fec = (m186.m82, m186.m173, m186.m175, m186.m170, m186.m166, m186.m150, m186.m112, m186.m144, m186.m98,
                                                               m186.e9, m186.fec)
m152, tsb = m166.std.m152, m166.tsb                                              # the pinned HOLD layer (its rule, its installer) and the Bomb-guard module
TASK_ID, PREREG_MARK, CP0_MARK, RESULT_MARK = 'M194', 'M194 preregistration', 'M194 CP0', 'M194 result'
OUT_DIR = HERE / 'evidence' / 'm194_hold_threshold_20261224'
M186_OUT = m186.OUT_DIR                                                          # kept before bind() rebinds the module
RESULTS, PARENTS, BOMB, P0, CAP30, CAP40 = m186.RESULTS, list(m186.PARENTS), m186.BOMB, 48600, m186.CAP30, m186.CAP40
ID, HOLD2, DBONLY = 'id', 'hold2', 'dbonly'
WHO, ARMS = (ID, HOLD2, DBONLY), (HOLD2, DBONLY)
SWEPT = WHO                                                                      # every arm is MOVE: every arm reads swept inputs
PREFIX = {w: f'm194_{w}_move_of_' for w in WHO}
THRESH = {ID: 1, HOLD2: 2, DBONLY: None}                                         # None = cancel every alive request (M152's DBONLY); 1 = M152's HOLD1
SCREEN, PRIMARY, GUARDS = ('s6h',), m186.PRIMARY, m186.GUARDS
ROWS = PRIMARY + GUARDS
CP1_ROWS = tuple(g for g in ROWS if g not in SCREEN)                             # the rows played in the CP1 phase (S6H comes from the arm's CP0 games)
FINAL_SEEDS, SD = dict(m186.FINAL_SEEDS), dict(m186.SD)
STAGES = {g: (*SD[g], FINAL_SEEDS[g]) for g in ROWS}
PIPE_ROW = 's6h'
PIPE_SEED = {HOLD2: 187756, DBONLY: 187757}
SCAN_BLOCKS = ((187756, 187761),)
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], m186.LANE_B
USED = [(187500, 187755), (187762, 187999), (42152, 42167), (43000, 43099)]
CHECKS_LIMIT = 300_000
CP0_SHARDS, CP1_SHARDS, REST_SHARDS = 18, 12, 3
BUDGET, CP0_CAP, CP1_CAP, TOTAL_HARD_STOP = 10_000_000, 6_000_000, 4_500_000, 12_000_000
JOBS = {'cp0': 'm194-cp0-20261224', 'cp1': 'm194-cp1-20261224', 'rest0': 'm194-rest0-20261224', 'rest1': 'm194-rest1-20261224'}
REST_OF = {'rest0': 'cp0', 'rest1': 'cp1'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP0_CLEARS, CP0_R = 66, Fraction(101, 100)                                       # PASS iff genuine clears >= 66 of 72 AND R >= 1.01 v M186's MOVE-stack
MIN_D, MIN_R, GUARD_D, LINEAGE_GUARD, FALS_D, FALS_R = 8, Fraction(102, 100), -2, -3, 0, Fraction(1)
ARM_ORDER = (HOLD2, DBONLY)                                                      # exact-tie order of the arm-choice rule
MOVE, SAFE = m186.MOVE, m186.SAFE                                                # the comparators' names in M186's committed result
lineage_of = e9.lineage_of
M186_MOVE_PREFIX, M186_FINAL_JOB = m186.PREFIX[m186.MOVE], m186.JOBS['final']     # M186's own names, kept before bind()


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M194 candidate: {c}')


def model_path(c):
    """Every arm plays M182's MOVE, exactly as M186's MOVE arm does."""
    who_of_arm(c)
    return m82.model_path(m82.cand(lineage_of(c), m82.ARM))


def committed_model_sha(c):
    """M182's gate (file == fit record == manifest == the sha G1 was read with, G1 PASS), as M186's MOVE arm reads it."""
    who_of_arm(c)
    return m82.committed_model_sha(m82.cand(lineage_of(c), m82.ARM))


def threshold_of(c_or_who):
    return THRESH[c_or_who if c_or_who in THRESH else who_of_arm(c_or_who)]


def switches():
    """M186's stack with the pinned hold layer installed as M152's REF (it logs, it cancels nothing); every arm is the same here."""
    return dict(m173.SWITCHES, hold1=False)


def prereg_id(events):
    return next((e['event_id'] for e in events if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK)), None)


def cp0_event(events):
    """Pure. The FIRST 'M194 CP0' measurement event (only the first counts)."""
    return next((e for e in events if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP0_MARK)), None)


def cp0_arm(events):
    """Pure. The arm CP0 chose, or None: the first CP0 event must be an unambiguous PASS and name a counted arm of this task."""
    e = cp0_event(events)
    if e is None or e.get('status') != 'succeeded':
        return None
    m = e.get('metrics') or {}
    return m.get('chosen_arm') if m.get('verdict') == 'PASS' and m.get('chosen_arm') in ARMS else None


def identity_ref():
    """The committed M186 MOVE-stack game with the MOST HOLD1 cancellations among those made on an Intel runner (tie -> fewest decisions, then lowest seed),
    so the identity exercises the layer this task replaces -> (row, lineage, seed, prefix in M186's evidence)."""
    best = None
    for d in sorted(x for x in (RESULTS / M186_FINAL_JOB).iterdir() if x.is_dir()):
        j = json.loads((d / 'runner_job.json').read_text())
        if 'intel' not in json.dumps(j['cpu']).lower():
            continue
        for f in sorted(d.glob(f'final/*/{M186_MOVE_PREFIX}*/{BOMB}/*.json')):
            if not f.stem.isdigit():
                continue
            h = f.with_suffix('.hold.json')
            if not h.exists():
                continue
            hold = json.loads(h.read_text())
            if hold.get('arm') != m152.HOLD1 or not hold.get('cancelled'):
                continue
            e = json.loads(f.read_text())
            k = (-len(hold['cancelled']), int(e['decisions']), int(f.stem))
            if best is None or k < best[0]:
                best = (k, f.parts[-4], lineage_of(f.parts[-3]), int(f.stem))
    if best is None:
        raise SystemExit('M194: no committed M186 MOVE-stack game with a HOLD1 cancellation on an Intel runner')
    _, g, p, s = best
    return (g, p, s, M186_OUT / 'final' / g / f'{M186_MOVE_PREFIX}{p}' / BOMB / str(s))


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


# ------------------------------------------------------------------ the new guard (pure rule + installer)
def hold_n(th, alive, stock):
    """Pure (tested). True iff a pending request of the M98 rule / the learned head is cancelled: only while the player is ALIVE, and then iff the threshold is
    None (cancel always, M152's DBONLY rule, whatever the stock) or the stock is between 1 and the threshold. The agent's own observation only.
    Threshold 1 is therefore EXACTLY M152's HOLD1 (`stock == 1`), which is what the step-0 identity rests on; a stock of 0 is left alone below a threshold
    because there is then no Bomb to hold back (holding one at stock 0 would differ from HOLD1 for no gain), while M152's DBONLY cancels it and is reproduced."""
    if th is not None and int(th) < 1:
        raise ValueError(f'threshold {th}')
    return bool(alive) and (th is None or 1 <= int(stock) <= int(th))


def install_threshold(prefix, who, learned):
    """Inside the episode process, where the pinned m152.install_hold is called (after install_learned and install_db, so a request of either source is
    visible): one more BombGuard subclass + its record <prefix>.hold2.json. `learned` = the record m112.install_learned returned (read only, as M152 reads it:
    the learned head's choice at this decision). The pinned REF layer is installed ON TOP of this one by install_hold_wrapper, so its own record logs exactly
    the requests that survive here."""
    th = THRESH[who]
    rec = {'arm': who, 'threshold': th, 'decisions': 0, 'alive_requests': [], 'cancelled': [], 'not_alive_requests': []}
    hold_n(th, False, 0)                                                        # fail now, not mid-episode, if the threshold is nonsense
    prev = tsb.BombGuard

    class ThresholdGuard(prev):
        def __call__(self, obs, move):
            st = self.state
            n = len(st.requests)
            a = super().__call__(obs, move)
            rec['decisions'] += 1
            alive = bool(obs['skill_state'][0])
            if st.pending:
                i, rule, head = st.decisions - 1, len(st.requests) > n, int(learned['learned'][-1]) == tsb.SKILL_BOMB
                src = 'both' if rule and head else 'rule' if rule else 'learned' if head else None
                if not alive:
                    # Never cancelled, in any arm, and not source-classified: while the player is not alive the pending Bomb is the DEATH-BOMB layer's
                    # business, and M150's layer sits below this guard and sets `pending` itself, with neither the M98 rule nor the learned head as its
                    # source. This is exactly the pinned layer's scope: m152's guard also inspects a pending request only while alive.
                    rec['not_alive_requests'].append([i, src])
                else:
                    if src is None:
                        raise RuntimeError(f'M194 hold: a Bomb is pending while alive at decision {i} with no known source (fail closed)')
                    row, stock = self.inner.rows[-1], tsb.obs_stock(obs)
                    rec['alive_requests'].append([i, src, stock, row[3], row[4], int(bool(row[5]))])
                    if hold_n(th, alive, stock):
                        rec['cancelled'].append(i)
                        st.pending = False
            return a
    tsb.BombGuard = ThresholdGuard
    orig = tsb.make_bomb_env

    def make_bomb_env(base, state, out_path, force_step=None):
        cls = orig(base, state, out_path, force_step)

        class ThresholdRecordEnv(cls):
            def __exit__(self, *exc):
                r = super().__exit__(*exc)
                pathlib.Path(f'{prefix}.hold2.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
                return r
        return ThresholdRecordEnv
    tsb.make_bomb_env = make_bomb_env
    return rec


def install_hold_wrapper(who):
    """The one pinned call this task wraps: full_stack.install's `m152.install_hold(prefix, REF, learned)`. The new guard goes in FIRST (inner), the pinned
    layer ON TOP of it (outer), so the pinned record logs the requests that survived and stays self-consistent (cancelled == [] in it). Returns the previous
    function so a caller can put it back."""
    pinned = m152.install_hold

    def install_hold(prefix, arm, learned):
        if arm != m152.REF:
            sys.exit('M194: the pinned hold layer must be installed as REF (hold1=False); the threshold guard does the cancelling')
        install_threshold(prefix, who, learned)
        return pinned(prefix, arm, learned)
    m152.install_hold = install_hold
    return pinned


# ------------------------------------------------------------------ record checks (tested)
def check_hold2(r, who, decisions, rule_steps, head_steps, bombs, pinned):
    """Pure (tested). The new guard's record against the episode's own records and the pinned REF record -> list of failures (fail closed).
    `pinned` = the pinned hold record of the same episode; `bombs` = x['bomb']['bombs']."""
    bad, th = [], THRESH[who]
    req = {int(q[0]): q for q in r['alive_requests']}
    can = set(int(i) for i in r['cancelled'])
    if r.get('arm') != who or r.get('threshold') != th or int(r['decisions']) != int(decisions) or len(req) != len(r['alive_requests']):
        bad.append('header')
    if can != {i for i, q in req.items() if hold_n(th, True, q[2])}:
        bad.append('cancelled steps are not the rule')
    if not can <= set(req):
        bad.append('a cancelled step is not an alive request')
    if any(int(q[0]) in can for q in r['not_alive_requests']):
        bad.append('a request while not alive was cancelled')
    if any(q[1] != ('both' if i in rule_steps and i in head_steps else 'rule' if i in rule_steps else 'learned' if i in head_steps else None)
           for i, q in req.items()):
        bad.append('source')
    alive_bombs = {int(b['step']) for b in bombs if b['alive'][0]}
    if alive_bombs != set(req) - can:
        bad.append('executed while alive != requested and not cancelled')
    # the pinned layer: REF, cancelled nothing, and saw exactly the requests this guard let through
    if pinned is None or pinned.get('arm') != m152.REF or pinned.get('cancelled'):
        bad.append('pinned hold record is not REF with nothing cancelled')
    elif [q[:3] for q in pinned.get('alive_requests') or []] != [q[:3] for i, q in sorted(req.items()) if i not in can]:
        bad.append('pinned hold record does not match the requests the threshold guard let through')
    return bad


def with_hold2(eps, who):
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.hold2.json").read_text())
        bad = check_hold2(r, who, x['ep']['decisions'], {int(q[0]) for q in x['bomb']['requests']},
                          {int(i) for i in x['learned']['learned_bomb_decisions']}, x['bomb']['bombs'], x.get('hold'))
        if bad:
            raise RuntimeError(f"hold2-record integrity failure in {x['prefix']}: {bad}")
        x['hold2'] = r
    return eps


def check_side_records(x, who):
    """Pure (tested). M186's record checks for a MOVE game (swept inputs answering every decision, the skip layer of this episode's model, the 630-input
    record with add_in) AND this task's: the switch dict of the episode has hold1 off, and the new guard's record exists for this arm's threshold."""
    for k, s_ in (('m186', 'm186'), ('hold2', 'hold2')):
        if k not in x:                                                  # m173's loader calls this check before with_hold2 attaches the record
            f = pathlib.Path(f"{x['prefix']}.{s_}.json")
            x[k] = json.loads(f.read_text()) if f.exists() else None
    bad, sw, sk, mv = [], x.get('swept'), x.get('skip'), x['m186']
    if sw is None or sw['calls'] != x['ep']['decisions'] + 1 or sw['independent_mismatches']:
        bad.append('swept inputs did not answer every decision')
    if sk is None or sk['skip'] is not True or sk['model_sha256'] != x['ep']['model_sha256']:
        bad.append('skip record')
    if mv is None or mv['input_dim'] != m175.N_WIDE or mv['add_in'] is not True or mv['model_sha256'] != x['ep']['model_sha256']:
        bad.append('MOVE input record')
    got, want = x.get('switches'), switches()
    if got is None or any(bool(got.get(k)) != bool(want[k]) for k in ('db', 'hold1', 'life5')):
        bad.append('switch record')
    h2 = x.get('hold2')
    if h2 is None or h2.get('arm') != who or h2.get('threshold') != THRESH[who]:
        bad.append('threshold record')
    return bad


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M186's MOVE child (the same calls in the same order) with the pinned hold layer off and this arm's threshold guard under it."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M194: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M194: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M194 episode: seed / model / gate refused')
    who = who_of_arm(a.cand)
    import m157_swept_inputs as m157
    m175.hook_swept(m157)                                           # the 18 values are appended right after the swept block (MOVE)
    rec = m157.install_swept(independent=bool(a.check))
    import tti_fork2 as f2
    f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    install_hold_wrapper(who)                                       # the new guard, installed where the pinned installer is called
    m166.install(a.stage, a.out_prefix, switches())                 # hold1 off; its first act needs the unpatched env class
    m170.install_swept_record(a.out_prefix, rec)
    import m169_safe_refit as rf
    rf.install_skip_loader()
    m175.install_model()
    m186.install_move_record(a.out_prefix)
    m173.install_skip(a.out_prefix, False)                          # record only: the loaders above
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
                  'conditions': {'clears': int(c[SCREEN[0]][w]) >= CP0_CLEARS, 'R': m['R'] >= CP0_R}}
        per[w]['pass'] = all(per[w]['conditions'].values())
    ok = [w for w in arms if per[w]['pass']]
    chosen = max(ok, key=lambda w: (per[w]['clears'], per[w]['R'], -ARM_ORDER.index(w))) if ok else None
    return {'checkpoint': 'CP0', 'per_arm': per, 'passed': ok, 'chosen_arm': chosen, 'verdict': 'PASS' if chosen else 'MISS',
            'h194': None if chosen else 'FALSIFIED (at CP0)', 'self_continue': bool(chosen),
            'thresholds': {'clears_at_least': CP0_CLEARS, 'of': len(PARENTS) * len(FINAL_SEEDS[SCREEN[0]]), 'move_clears': 62, 'R': float(CP0_R)},
            'arm_choice_rule': 'most genuine clears on S6H; tie -> larger R; exact tie -> hold2, then dbonly'}


def s6l_contradicts(by_row):
    """Pure. The row that was never seen when the arm was chosen goes the other way -> INDETERMINATE whatever the pooled number does (preregistered)."""
    r = by_row.get('s6l') or {}
    return bool(int(r['D']) <= 0 or r['R'] < FALS_R)


def final_rule(v, c, per, all_genuine, replays_ok, arm, by_row):
    """Pure. v / c = {row: {arm, MOVE, SAFE: ...}}; per = {row: {who: {lineage: genuine clears}}}; by_row = {row: measures of the arm v MOVE}."""
    m, gm = measures(v, c, PRIMARY, arm, MOVE), measures(v, c, GUARDS, arm, MOVE)
    lin = lineage_d(per, arm, MOVE)
    contra = s6l_contradicts(by_row)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard_D': gm['D'] >= GUARD_D, 'lineage_guard': all(x >= LINEAGE_GUARD for x in lin.values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok), 's6l_does_not_contradict': not contra}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'arm': arm, 'guard': gm, 'D_by_lineage': lin, 'conditions': cond, 'verdict': o, 's6l_contradicts': contra,
            'thresholds': {'D': MIN_D, 'R': 1.02, 'guard_D': GUARD_D, 'lineage_guard': LINEAGE_GUARD, 'falsified': 'D <= 0 or R < 1.00',
                           's6l_alone': 'D <= 0 or R < 1.00 on S6L alone -> INDETERMINATE whatever the pooled number does'}}


# ------------------------------------------------------------------ queue and budget (tested)
def row_specs(g, phase, arm=None):
    """Seed-major; the (lineage, arm) games of a seed rotated by the seed index (M186's / M193's order). cp0: both counted arms; cp1: the chosen arm only."""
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


REPLAYS = sum(m173.e9.EPW[SD[g][2]] for g in ROWS)                               # the lowest-seed clear of each of the four rows (CP1)


def stops(phase, used, arm=None):
    """A shard's stop is its OWN worst case, provided the phase cap still covers every shard (M193's lesson: a stop below the shard's own worst case can be
    filled by the in-flight worst-case reserves and refuse the shard's last game)."""
    n, cap, res = (CP0_SHARDS, CP0_CAP, 0) if phase == 'cp0' else (CP1_SHARDS, CP1_CAP, REPLAYS)
    st = {i: shard_worst(phase, i, arm) for i in range(n)}
    total = sum(st.values()) + res
    return {'phase': phase, 'ok': total <= cap and min(st.values()) > 0, 'stops': st, 'used': int(used), 'replay_reserve': res, 'total_if_all_stop': total,
            'phase_cap': cap, 'arm': arm, 'stop_is_own_worst_case': True,
            'total_with_other_phases': int(used) + total, 'under_total_hard_stop': int(used) + total <= TOTAL_HARD_STOP}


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
    cap = CP0_CAP if phase == 'cp0' else CP1_CAP
    st = {i: sum(s[-1] for s in rest_specs(phase, i, arm, results)) for i in range(REST_SHARDS)}
    return {'phase': phase, 'ok': sum(st.values()) > 0 and int(used) + sum(st.values()) <= TOTAL_HARD_STOP, 'missing': len(missing_specs(phase, arm, results)),
            'stops': st, 'used': int(used), 'total_if_all_stop': int(used) + sum(st.values()), 'phase_cap': cap}


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    m93 = m112.apply(ROWS[0], 'cp1')
    evs = m112._events()
    if prereg_id(evs) is None or not checks_passed():
        sys.exit('M194 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    base = REST_OF.get(phase, phase)
    arm = None
    if base == 'cp1':
        arm = cp0_arm(evs)
        if arm is None:
            sys.exit('M194 CP1 needs an unambiguous M194 CP0 PASS event naming the chosen arm')
    specs = rest_specs(base, a.shard, arm) if phase in REST_OF else shard_specs(phase, a.shard, arm)
    if not specs or int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("no games, or per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ wiring
M186_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, GATE_MARK=CP0_MARK, OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS, PREFIX=PREFIX, PRIMARY=PRIMARY,
                  GUARDS=GUARDS, ROWS=ROWS, FINAL_SEEDS=FINAL_SEEDS, SD=SD, STAGES=STAGES, PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED[HOLD2], SCAN_BLOCKS=SCAN_BLOCKS,
                  SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
                  ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                  seed_scan=seed_scan, check_side_records=check_side_records)
M173_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP0_MARK, AMEND_A_MARK='M194 has no amendment', OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS,
                  SWEPT=SWEPT, PREFIX=PREFIX, PRIMARY=PRIMARY, GUARDS=GUARDS, ROWS=ROWS, SEEDS={g: FINAL_SEEDS[g] for g in ROWS}, SD=SD, STAGES=STAGES,
                  PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED[HOLD2], SCAN_BLOCKS=SCAN_BLOCKS, SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT,
                  BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                  committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan, check_side_records=check_side_records)


def bind():
    """M194's names on M186's module, then M186's bind() (M173's names rebuilt from them, then M173's REBIND)."""
    for k, v in M186_NAMES.items():
        if not hasattr(m186, k):
            raise SystemExit(f'M194: {k} is not in m186_move_stack')
        setattr(m186, k, v)
    m186.NAMES = M173_NAMES
    r = m186.bind()
    if (m173.TASK_ID, m173.cand, m173.seed_allowed, m173.check_side_records, m173.SWEPT) != (TASK_ID, cand, seed_allowed, check_side_records, SWEPT) \
            or m186.cand is not cand:
        raise SystemExit('M194: unexpected wiring')
    return r


bind()


# ------------------------------------------------------------------ load and compute
def load(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M173's loader under M194's names (every layer's pinned record check with this task's switches: hold1 off), then the new guard's record."""
    keep = m173.SWITCHES
    m173.SWITCHES = switches()
    try:
        eps = m173.load(out_dir, cp, g, who, parents, seeds)
    finally:
        m173.SWITCHES = keep
    return None if eps is None else with_hold2(eps, who)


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
    """The committed comparators on the same seeds: M186's MOVE-stack and SAFE-stack. Values are sorted by (lineage, seed), the order of m144.outcomes.
    Never replayed."""
    r86 = _committed_result(M186_OUT, 'M186', 'final')
    out = {}
    for g in rows:
        out[g] = {w: {'values': [int(x) for x in r86['values'][g][w]], 'clears': int(r86['clears'][g][w]),
                      'per_lineage': {str(k): int(v) for k, v in r86['per_lineage'][g][w].items()}, 'table': r86['tables'][g][w]} for w in (MOVE, SAFE)}
        for w in (MOVE, SAFE):
            if len(out[g][w]['values']) != len(PARENTS) * len(FINAL_SEEDS[g]):
                raise SystemExit(f'comparator values of {g}/{w} incomplete')
    return out


def per_1000(table):
    """Report only: from one M186 side table -- learned / rule Bombs and shield overrides per 1,000 decisions, hits and lives lost per 1,000 alive frames."""
    bs, ov, al = table.get('bombs_by_source') or {}, table.get('overrides') or {}, table.get('alive_frames') or 0
    dec = ov.get('decisions') or 0
    kil = table.get('hits_by_killer') or {}
    hits = sum(kil.values())
    laser = sum(v for k, v in kil.items() if 'laser' in str(k).lower())
    return {'learned_bombs_per_1000_decisions': 1000 * (bs.get('learned', {}).get('confirmed', 0) + bs.get('both', {}).get('confirmed', 0)) / dec if dec else None,
            'rule_bombs_per_1000_decisions': 1000 * bs.get('rule', {}).get('confirmed', 0) / dec if dec else None,
            'shield_overrides_per_1000_decisions': ov.get('per_1000'), 'hits_per_1000_alive': 1000 * hits / al if al else None,
            'laser_hits_per_1000_alive': 1000 * laser / al if al else None,
            'lives_lost_per_1000_alive': 1000 * table.get('deaths', 0) / al if al else None, 'alive_frames': al,
            'bombs_by_source': bs, 'hits_by_killer': kil, 'native_bombs_used': table.get('native_bombs_used')}


def hold_mechanism(eps, window=600):
    """Report only (the brief's mechanism): the new guard's cancellations by stock and by source, and where the held Bombs go -- for each cancelled request,
    whether a Bomb was cast within the next `window` decisions and whether the life survived that window (no hit in it)."""
    out = {'episodes': len(eps), 'decisions': 0, 'alive_requests': 0, 'cancelled': 0, 'not_alive_requests': 0, 'by_stock': {}, 'by_source': {},
           'bomb_within_window': 0, 'hit_within_window': 0, 'neither': 0, 'window': window, 'cancelled_per_episode': None, 'by_seed': {}}
    for x in eps:
        r, n = x['hold2'], 0
        bombs = sorted(int(b['step']) for b in x['bomb']['bombs'])
        hits = sorted(int(h['step']) for h in x['bomb']['life_losses'])
        can = set(int(i) for i in r['cancelled'])
        out['decisions'] += int(r['decisions'])
        out['alive_requests'] += len(r['alive_requests'])
        out['not_alive_requests'] += len(r['not_alive_requests'])
        for q in r['alive_requests']:
            i = int(q[0])
            if i not in can:
                continue
            n += 1
            out['cancelled'] += 1
            out['by_stock'][str(q[2])] = out['by_stock'].get(str(q[2]), 0) + 1
            out['by_source'][q[1]] = out['by_source'].get(q[1], 0) + 1
            b = any(i < s <= i + window for s in bombs)
            h = any(i < s <= i + window for s in hits)
            out['bomb_within_window'] += int(b)
            out['hit_within_window'] += int(h)
            out['neither'] += int(not b and not h)
        out['by_seed'][f"{lineage_of(x['cand'])}/{x['ep']['seed']}"] = n
    out['cancelled_per_episode'] = round(out['cancelled'] / len(eps), 3) if eps else None
    return out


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


def m166_table(r, eps):
    """One row of M186's side table (report only)."""
    return {'deaths': r['deaths'], 'bombs_by_source': r.get('bombs_by_source'), 'native_bombs_used': r.get('native_bombs_used'),
            'hits_by_killer': r['mechanism_m155'].get('killers_of_hits'), 'endings': r['endings'], 'alive_frames': r.get('alive_frames'),
            'overrides': m170.overrides(eps)}


def compute_cp0(out_dir=None, ref=None):
    od = pathlib.Path(out_dir or OUT_DIR)
    ref = ref if ref is not None else reference(SCREEN)
    g = SCREEN[0]
    v, c, per, rep, eps_by, gen, db_ok, hold = {g: {}}, {g: {}}, {g: {}}, {g: {}}, {g: {}}, True, True, {}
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
        hold[w] = hold_mechanism(x)
    for w in (MOVE, SAFE):
        v[g][w], c[g][w], per[g][w] = ref[g][w]['values'], ref[g][w]['clears'], ref[g][w]['per_lineage']
    out = {'task': TASK_ID, 'phase': 'cp0', **cp0_rule(v, c), 'clears': c, 'per_lineage': per, 'values': v, 'all_clears_genuine': gen, 'db_records_ok': db_ok,
           'hold_mechanism': hold, 'switches': switches(), 'thresholds_played': {w: THRESH[w] for w in ARMS},
           'report_v_safe': {w: measures(v, c, SCREEN, w, SAFE) for w in ARMS},
           'tables': {g: {**{w: m166_table(rep[g][w], eps_by[g][w]) for w in ARMS}, **{w: ref[g][w]['table'] for w in (MOVE, SAFE)}}}}
    out['mechanism'] = {w: per_1000(out['tables'][g][w]) for w in (*ARMS, MOVE, SAFE)}
    out['curve'] = {'cancel_nothing_m193_noh1': 18, 'stock_1_hold1_m186_move': int(c[g][MOVE]), **{f'threshold_{THRESH[w]}': int(c[g][w]) for w in ARMS}}
    if not (gen and db_ok):
        out['verdict'], out['self_continue'], out['chosen_arm'] = 'INTEGRITY_STOP', False, None
    b = [od / f'budget_{ph}.json' for ph in ('cp0', 'rest0')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


def compute(out_dir=None, ref=None, arm=None):
    """CP1: the chosen arm's full panel -- S6H from its committed CP0 games, the other rows from the CP1 phase."""
    od = pathlib.Path(out_dir or OUT_DIR)
    arm = arm or cp0_arm(m112._events())
    if arm is None:
        return {'verdict': 'INCOMPLETE', 'checkpoint': 'CP1', 'reason': 'no CP0 PASS event'}
    ref = ref if ref is not None else reference()
    v, c, per, rep, eps_by, low, paired, hold = {}, {}, {}, {}, {}, {}, {}, {}
    gen, db_ok = True, True
    for g in ROWS:
        got = _arm_row(od, 'cp0' if g in SCREEN else 'cp1', g, arm)
        if got is None:
            return {'verdict': 'INCOMPLETE', 'checkpoint': 'CP1', 'row': g, 'arm': arm}
        x, r, o = got
        rep[g], eps_by[g] = {arm: r}, {arm: x}
        v[g] = {arm: [o[k][1] for k in sorted(o)], **{w: ref[g][w]['values'] for w in (MOVE, SAFE)}}
        c[g] = {arm: r['genuine_clears'], **{w: ref[g][w]['clears'] for w in (MOVE, SAFE)}}
        per[g] = {arm: {str(k): int(n) for k, n in r['per_lineage_genuine_clears'].items()}, **{w: ref[g][w]['per_lineage'] for w in (MOVE, SAFE)}}
        low[g] = r['lowest_clear']
        gen = gen and r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok']
        db_ok = db_ok and not r['anatomy']['db_bad']
        paired[g] = o
        hold[g] = hold_mechanism(x)
    rr = {g: m173._replay(od, g, arm, low[g]) for g in ROWS}
    by_row = {g: {'D': int(c[g][arm]) - int(c[g][MOVE]), **measures(v, c, (g,), arm, MOVE)} for g in ROWS}
    out = {'task': TASK_ID, 'phase': 'cp1', 'checkpoint': 'CP1',
           **final_rule(v, c, per, gen and db_ok, all(x['ok'] for x in rr.values()), arm, by_row),
           'clears': c, 'per_lineage': per, 'replays': rr, 'values': v, 'all_clears_genuine': gen, 'db_records_ok': db_ok, 'hold_mechanism': hold,
           'switches': switches(), 'threshold': THRESH[arm], 'chosen_arm': arm, 'report_by_row': by_row}
    out['report_v_safe'] = {**measures(v, c, PRIMARY, arm, SAFE), 'guard': measures(v, c, GUARDS, arm, SAFE), 'D_by_lineage': lineage_d(per, arm, SAFE)}
    out['report_s6l_only'] = by_row['s6l']                                      # the row never seen when the arm was chosen
    no487 = [p for p in PARENTS if p != 48700]
    out['report_without_48700'] = {'D_v_move': sum(lineage_d(per, arm, MOVE, parents=no487).values()),
                                  'pairs': len(no487) * sum(len(FINAL_SEEDS[g]) for g in PRIMARY)}
    out['tables'] = {g: {**{arm: m166_table(rep[g][arm], eps_by[g][arm])}, **{w: ref[g][w]['table'] for w in (MOVE, SAFE)}} for g in ROWS}
    out['mechanism_primary'] = {w: {g: per_1000(out['tables'][g][w]) for g in PRIMARY} for w in (arm, MOVE, SAFE)}
    out['curve'] = {'cancel_nothing_m193_noh1': 18, 'stock_1_hold1_m186_move_s6h': int(c[SCREEN[0]][MOVE]), f'threshold_{THRESH[arm]}_s6h': int(c[SCREEN[0]][arm])}
    try:
        out['seed_paired_v_move'] = {g: {'only_arm': sum(1 for k, (won, _) in paired[g].items() if won and not raw[k]),
                                         'only_move': sum(1 for k, (won, _) in paired[g].items() if raw[k] and not won)}
                                     for g in ROWS for raw in [m186_raw_cleared(g)]}
    except FileNotFoundError:
        out['seed_paired_v_move'] = None
    b = [od / f'budget_{ph}.json' for ph in ('cp0', 'rest0', 'cp1', 'rest1')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


def m186_raw_cleared(g):
    """Report only (seed-paired counts): {(lineage, seed): cleared} from M186's raw committed MOVE-stack records."""
    root = pathlib.Path(M186_OUT) / 'final' / g
    return {(p, s): bool(json.loads((root / f'{M186_MOVE_PREFIX}{p}' / BOMB / f'{s}.json').read_text())['report']['cleared'])
            for p in PARENTS for s in FINAL_SEEDS[g]}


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
        sys.exit(f'M194 CP0: shard folders missing or unexpected: {names}')
    runners = _collect(od, ('cp0', 'rest0'))
    r = compute_cp0(od)
    r['runners'] = runners
    (od / 'cp0.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'chosen_arm', 'per_arm', 'clears', 'curve', 'decisions', 'all_clears_genuine')}, default=str, indent=1))
    return 0


def cmd_collect(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    arm = cp0_arm(m112._events())
    if arm is None:
        sys.exit('M194 collect: no unambiguous CP0 PASS event')
    runners = _collect(od, ('cp1', 'rest1'))
    r0 = compute(od, arm=arm)
    if 'replays' not in r0:
        print(json.dumps(r0, default=str, indent=1))
        sys.exit('M194 CP1 episodes incomplete')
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
                                              'report_without_48700', 'curve')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def identity_hold_equal(pre, ref):
    """Pure given the files. The hold layer cannot be byte-equal (here the pinned layer is REF and logs only the survivors), so it is compared by the derived
    equivalence: the new guard saw and cancelled exactly what the committed HOLD1 layer saw and cancelled, and the pinned REF record holds the survivors."""
    a2 = json.loads(pathlib.Path(f'{pre}.hold2.json').read_text())
    a1 = json.loads(pathlib.Path(f'{pre}.hold.json').read_text())
    b = json.loads(pathlib.Path(f'{ref}.hold.json').read_text())
    can = set(int(i) for i in a2['cancelled'])
    return {'ref_arm_is_hold1': b.get('arm') == m152.HOLD1, 'my_pinned_arm_is_ref': a1.get('arm') == m152.REF, 'my_pinned_cancelled_nothing': not a1['cancelled'],
            'decisions': int(a2['decisions']) == int(b['decisions']) == int(a1['decisions']),
            'alive_requests_equal': [q[:3] for q in a2['alive_requests']] == [q[:3] for q in b['alive_requests']],
            'alive_requests_equal_full': a2['alive_requests'] == b['alive_requests'],
            'cancelled_equal': sorted(can) == sorted(int(i) for i in b['cancelled']),
            'pinned_record_holds_the_survivors': [q[:3] for q in a1['alive_requests']] == [q[:3] for q in b['alive_requests'] if int(q[0]) not in can],
            'cancelled_count': len(can)}


def identity_equal(pre, ref):
    """M173's identity comparison with the hold record replaced by the derived equivalence above (reported raw as well)."""
    eq = m173.identity_equal(pre, ref, ID)
    raw = eq.pop('hold_record', None)
    he = identity_hold_equal(pre, ref)
    eq.update({f'hold_{k}': v for k, v in he.items() if k != 'cancelled_count'})
    return eq, {'hold_record_byte_equal_expected_false': raw, **he}


def step0_pass(res):
    ident = res.get('identity') or {}
    pipes = res.get('pipeline') or {}
    ok = bool(ident.get('pass') and not ident.get('side_records_bad') and ident.get('decisions_equal') and res['decisions'] <= CHECKS_LIMIT
              and res['seed_scan']['free'] and all(x['committed'] is not None and x['committed'] == x['sha256'] for x in res['models'].values())
              and len(pipes) == len(ARMS))
    for w in ARMS:
        p = pipes.get(w) or {}
        ok = ok and bool(p.get('cap') == CAP40 and (p.get('swept') or {}).get('independent') and p.get('side_records_bad') == []
                         and (p.get('genuine') is None or p['genuine'][0]) and (p.get('replay') or {}).get('pass') and (p.get('replay') or {}).get('digest_equal')
                         and not p.get('cancelled_while_not_alive') and p.get('cancelled', 0) > 0)
    # the brief's own condition: HOLD2's pipeline game must show at least one request cancelled AT STOCK 2 (the one thing the shipped layer would not do)
    return ok and int(((pipes.get(HOLD2) or {}).get('cancelled_by_stock') or {}).get('2', 0)) > 0


def cmd_step0(a):
    m93, od, work = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    g0, p0, s0, ref = identity_ref()
    models = {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}
    res = {'task': TASK_ID, 'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'driver_sha256': fec.sha256(__file__), 'library_sha256': fec.sha256(a.library),
           'cpu': m93.m85_cpu(), 'seed_scan': seed_scan(), 'models': models, 'switches': switches(), 'thresholds': THRESH,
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
    eq, hold_detail = identity_equal(idp, ref)
    refdec = int(json.loads(pathlib.Path(f'{ref}.json').read_text())['decisions'])
    res['identity'] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'decisions': ep['ep']['decisions'], 'ref_decisions': refdec,
                       'decisions_equal': int(ep['ep']['decisions']) == refdec, 'equal': eq, 'pass': all(eq.values()), 'hold': hold_detail,
                       'side_records_bad': check_side_records(ep, ID), 'mechanism': hold_mechanism([ep])}
    res['pipeline'] = {}
    for w in ARMS:
        q = load(out, 'pipeline', PIPE_ROW, w, [P0], [PIPE_SEED[w]])[0]
        m112.apply(PIPE_ROW, 'cp1')
        r = json.loads(pathlib.Path(out / 'replay' / w / 'replay.json').read_text())
        won = bool(q['ep']['report'].get('cleared'))
        mech = hold_mechanism([q])
        res['pipeline'][w] = {'seed': PIPE_SEED[w], 'threshold': THRESH[w], 'decisions': q['ep']['decisions'], 'cleared': won,
                              'deaths': q['ep']['report']['deaths'], 'frames': q['ep']['report']['frames'], 'cap': q['ep']['cap'],
                              'genuine': m112.genuine(q, PIPE_ROW) if won else None, 'swept': q['swept'], 'skip': q['skip'], 'm186': q['m186'],
                              'hold2': {k: q['hold2'][k] for k in ('arm', 'threshold', 'decisions')}, 'alive_requests': len(q['hold2']['alive_requests']),
                              'cancelled': len(q['hold2']['cancelled']), 'not_alive_requests': len(q['hold2']['not_alive_requests']),
                              'cancelled_while_not_alive': bool(set(int(i) for i in q['hold2']['cancelled'])
                                                               & {int(x[0]) for x in q['hold2']['not_alive_requests']}),
                              'cancelled_by_stock': mech['by_stock'], 'cancelled_by_source': mech['by_source'], 'mechanism': mech,
                              'pinned_hold': {k: q['hold'][k] for k in ('arm', 'decisions')}, 'pinned_alive_requests': len(q['hold']['alive_requests']),
                              'pinned_cancelled': len(q['hold']['cancelled']), 'side_records_bad': check_side_records(q, w),
                              'overrides': m170.overrides([q]), 'endings': m166.endings([q], PIPE_ROW),
                              'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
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
        m150.add_runner_args(sub.add_parser(f'm194-{ph}'))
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
            sys.exit('M194: CP1 stops need an unambiguous CP0 PASS event')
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
                                          'hold_mechanism', 'curve'))
        print(json.dumps({'reproduced': out}))
        return 0 if out and all(out.values()) else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m194-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect, 'collect-cp0': cmd_collect_cp0}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
