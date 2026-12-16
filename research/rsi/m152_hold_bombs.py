#!/usr/bin/env python3
"""M152 (lane A, LONG, eval only): with the death-bomb rule on, stop spending Bombs early.

Brief claude/taisei-rsi-worker-brief-20261216-e.md, lane A 1 (supervisor Cycle 109).
H152: in the DB stack (M150), holding back proactive Bombs raises genuine clears on the weak rows.

THIN WRAPPER over the pinned M150 driver (m150_death_bomb.py 3cf50043..., which pins m145 and through it m144 / m143 / m139 / fresh_eval_common).
SHORT-143 plays every arm in the M121 ARM stack with the death-bomb rule ON. One layer is added outside M150's guard (install_hold):
  HOLD RULE (fixed, no tuning): at a decision where the player is ALIVE (obs skill_state[0]) and the M98 rule or the learned Bomb head has a Bomb
  pending, the request is cancelled iff
    HOLD1  : the stock (obs player[6]) is exactly 1;
    DBONLY : always.
  REF cancels nothing (the layer is installed but only logs). A request while the player is not alive is never cancelled, in any arm. Movement and
  shield overrides are unchanged. The rule reads the agent's own observation only: no oracle, no hidden state.
  Every request while alive is logged: [step, source, stock, t_chosen, t_new, fallback]; the cancelled ones are listed by step.
ROWS (deterministic, wall mask on; three lineages). Caps 20k; Stages 5 / 6 30k.
  CP1 (choice of the arm; HOLD1 and DBONLY, 192 pairs each, 384 episodes): S3L 180200-180215, S2L 175000-175015, S4L 175200-175215, S5N 185100-185115.
    REF = the committed M150 DB episodes on the same seeds: S3L from M150 CP1; S2L / S4L / S5N from M150 CP2, read only once M150's result event is
    in the ledger (m150_final).
  CP2 = final (NEW seeds, chosen arm and REF, 240 pairs, 480 episodes): S3L 178400-178415, S2L 178420-178435, S4L 178440-178455, S5N 178460-178475,
    S6E 178480-178495. Pipelines 175930-175939. No dev seed, no sealed seed.
STEP 0 (<= 250,000): pins; model gates; seed scan; recount of the M150 CP1 DB S3L episodes (34 / 48); layer disabled = one committed M150 CP1 DB
  episode exact; one HOLD1 and one DBONLY pipeline with at least one cancelled request + digest-equal replays.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = arm - REF genuine clears; R = mean over the rows of the
  mean-value ratio.
  CP1: chosen arm = the higher D (tie -> higher R -> HOLD1). PASS (self-continue) iff chosen arm D >= +12 of 192 AND R >= 1.01 AND every clear
    genuine. FALSIFIED (final) iff both arms D <= 0. Anything else, or an integrity failure -> stop this task.
  INTEGRITY: an episode without a cancelled request equals its REF episode exactly; one with a cancelled request equals it up to the first one; more
    than 5 % mismatches = integrity failure. (M150's rule that every accepted death-bomb is confirmed natively is kept.)
  CP2: SUPPORTED iff D >= +16 of 240 AND R >= 1.02 AND every clear genuine AND the lowest-seed clear of the chosen arm on each row with a clear
    replays digest-equal. FALSIFIED iff D <= 0 or R < 1.00. Else INDETERMINATE. Row claims (CP2 only): D >= 10 % of the row's pairs AND ratio >= 1.03.
  CONSEQUENCE: SUPPORTED -> the chosen arm is the Bomb policy of the standard stack; otherwise M150's DB arm stays.
BUDGET: <= 17M decisions, hard 20M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a
  stop makes the checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m152-cp1 / m152-cp2 (runner entries, --shard i), shard-stops, collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M150_SHA256 = '3cf500432de11b6ae1fe5b895ef8094563ebd3373b2018c698e989972347bd6f'


def check_pins():
    if hashlib.sha256((HERE / 'm150_death_bomb.py').read_bytes()).hexdigest() != M150_SHA256:
        raise SystemExit('M152: the pinned m150_death_bomb.py differs')


check_pins()
import m150_death_bomb as m150  # noqa: E402  (pinned)

m145, m144, fec, e9 = m150.m145, m150.m144, m150.fec, m150.e9
m112, m115, m121, m136, m104, m98, tsb = m150.m112, m150.m115, m150.m121, m150.m136, m150.m104, m150.m98, m150.tsb
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M152', 'M152 preregistration', 'M152 CP1', 'M152 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm152_hold_bombs_20261216'
M150_OUT = m150.OUT_DIR                                                       # before bind(): M150's own evidence directory
RESULTS, PARENTS, BOMB = m150.RESULTS, list(m150.PARENTS), m150.BOMB
DB = m150.ARM                                                                 # M150's key for "death-bomb rule on": true for every M152 episode
REF, HOLD1, DBONLY = 'ref', 'hold1', 'dbonly'
ARMS, WHO = (HOLD1, DBONLY), (REF, HOLD1, DBONLY)
CAP20, CAP30 = m150.CAP20, m150.CAP30
CP1_ROWS, CP2_ROWS = ('s3l', 's2l', 's4l', 's5n'), ('s3l', 's2l', 's4l', 's5n', 's6e')
ROWS = GROUPS = CP2_ROWS
CP1_SEEDS = {'s3l': list(range(180200, 180216)), 's2l': list(range(175000, 175016)), 's4l': list(range(175200, 175216)),
             's5n': list(range(185100, 185116))}
CP2_SEEDS = {'s3l': list(range(178400, 178416)), 's2l': list(range(178420, 178436)), 's4l': list(range(178440, 178456)),
             's5n': list(range(178460, 178476)), 's6e': list(range(178480, 178496))}
SD = {'s3l': (3, 4, CAP20), 's2l': (2, 4, CAP20), 's4l': (4, 4, CAP20), 's5n': (5, 2, CAP30), 's6e': (6, 1, CAP30)}
STAGES = {g: (*SD[g], CP1_SEEDS.get(g, []) + CP2_SEEDS[g]) for g in ROWS}
PIPE = {'s3l': (HOLD1, 175930), 's5n': (DBONLY, 175931)}
SCAN_BLOCKS = ((178400, 178499), (175930, 175939))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 175023), (175100, 175123), (175200, 175223), (175900, 175929), (175990, 178399), (179000, 181999),
        (183000, 186999), (42152, 42167), (43000, 43099)]
PREFIX = {REF: 'm152_db_short143_of_', HOLD1: 'm152_hold1_short143_of_', DBONLY: 'm152_dbonly_short143_of_'}
# committed REF episodes of CP1: row -> (M150 checkpoint, results job); CP2 of M150 only after its result event
REF_SRC = {'s3l': ('cp1', 'm150-cp1-20261216'), **{g: ('cp2', 'm150-cp2-20261216') for g in ('s2l', 's4l', 's5n')}}
REF_S3L_CLEARS = 34                                                           # T-20261128-492
SEED_OWNERS = {'s3l': {'M142', 'M144', 'M145', 'M146', 'M148', 'M149', 'M150'}, 's2l': {'M148', 'M150'}, 's4l': {'M148', 'M150'}, 's5n': {'M150'}}
P0 = 48600
CHECKS_LIMIT, SHARDS = 250_000, {'cp1': 12, 'cp2': 15}
BUDGET, TOTAL_HARD_STOP = 17_000_000, 20_000_000
JOBS = {'cp1': 'm152-cp1-20261216', 'cp2': 'm152-cp2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-e)
CP1_D, CP1_R = 12, Fraction(101, 100)
CP2_D, CP2_R, FALS_R = 16, Fraction(102, 100), Fraction(1)
ROW_SHARE, ROW_R, MISMATCH_MAX = Fraction(1, 10), Fraction(103, 100), Fraction(5, 100)
BURST_GAP = 60                                                                # report only: cancelled requests closer than this are one burst


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
IDENTITY = (cand(P0, REF), *SD['s3l'][:2], 180201)                            # made on an Intel runner; a death-bomb and proactive Bombs at stock 3 / 2 / 1
IDENTITIES = {'ref_s3l': IDENTITY}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M152 candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(lineage_of(c), DB)


def model_path(c):
    return m150.model_path(_c150(c))


def committed_model_sha(c):
    return m150.committed_model_sha(_c150(c))                                 # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ the rule (pure; tested)
def hold_rule(who, alive, stock):
    """True iff a pending request of the M98 rule / learned head is cancelled."""
    if who not in WHO:
        raise ValueError(who)
    return bool(alive) and (who == DBONLY or (who == HOLD1 and int(stock) == 1))


def install_hold(prefix, who, learned):
    """Inside the episode process, after m150.install_db: one more BombGuard subclass + its record <prefix>.hold.json. `learned` = the record that
    m112.install_learned returned (read only: the learned head's choice at this decision)."""
    rec = {'arm': who, 'decisions': 0, 'alive_requests': [], 'cancelled': []}
    hold_rule(who, False, 0)
    prev = tsb.BombGuard

    class HoldGuard(prev):
        def __call__(self, obs, move):
            st = self.state
            n = len(st.requests)
            a = super().__call__(obs, move)
            rec['decisions'] += 1
            alive = bool(obs['skill_state'][0])
            if alive and st.pending:
                i, rule, head = st.decisions - 1, len(st.requests) > n, int(learned['learned'][-1]) == tsb.SKILL_BOMB
                if not (rule or head):
                    raise RuntimeError(f'hold: a Bomb is pending at decision {i} with no known source (fail closed)')
                row, stock = self.inner.rows[-1], tsb.obs_stock(obs)
                rec['alive_requests'].append([i, 'both' if rule and head else 'rule' if rule else 'learned', stock, row[3], row[4], int(bool(row[5]))])
                if hold_rule(who, alive, stock):
                    rec['cancelled'].append(i)
                    st.pending = False
            return a
    tsb.BombGuard = HoldGuard
    orig = tsb.make_bomb_env

    def make_bomb_env(base, state, out_path, force_step=None):
        cls = orig(base, state, out_path, force_step)

        class HoldRecordEnv(cls):
            def __exit__(self, *exc):
                r = super().__exit__(*exc)
                pathlib.Path(f'{prefix}.hold.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
                return r
        return HoldRecordEnv
    tsb.make_bomb_env = make_bomb_env
    return rec


# ------------------------------------------------------------------ pure rules (tested)
def arm_measures(v, c, who, rows):
    """M144's measures for one M152 arm against REF."""
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][who]} for g in rows}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][who]} for g in rows}, rows)


def choose(ms):
    """{arm: measures} -> the arm with the higher D; tie -> higher R -> HOLD1."""
    return max(ARMS, key=lambda w: (ms[w]['D'], ms[w]['R'], w == HOLD1))


def cp1_rule(v, c, all_genuine, integrity_ok):
    ms = {w: arm_measures(v, c, w, CP1_ROWS) for w in ARMS}
    ch = choose(ms)
    m = ms[ch]
    if not (all_genuine and integrity_ok):
        o = 'INTEGRITY_STOP'
    elif all(x['D'] <= 0 for x in ms.values()):
        o = 'FALSIFIED'
    elif m['D'] >= CP1_D and m['R'] >= CP1_R:
        o = 'PASS'
    else:
        o = 'BORDERLINE'
    return {'arms': ms, 'chosen_arm': ch, 'D': m['D'], 'R': m['R'], 'verdict': o, 'self_continue': o == 'PASS',
            'all_reported_clears_genuine': bool(all_genuine), 'integrity_ok': bool(integrity_ok),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': 'both arms D <= 0'}}


def cp2_rule(v, c, who, all_genuine, replays_ok, integrity_ok):
    m = arm_measures(v, c, who, CP2_ROWS)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'arm': who, 'conditions': cond, 'verdict': o, 'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 0 or R < 1'},
            'row_claims': {g: 'ARM_HOLDS' if m['row_D'][g] >= ROW_SHARE * len(v[g][who]) and m['row_ratios'][g] >= ROW_R else 'NOT_SHOWN' for g in CP2_ROWS}}


# ------------------------------------------------------------------ queue and budget (tested)
def cp_rows(cp):
    return {'cp1': CP1_ROWS, 'cp2': CP2_ROWS}[cp]


def cp_seeds(g, cp):
    return {'cp1': CP1_SEEDS, 'cp2': CP2_SEEDS}[cp].get(g, [])


def cp_arms(cp, chosen=None):
    if cp == 'cp1':
        return ARMS
    if chosen not in ARMS:
        raise ValueError('M152 CP2 needs the arm chosen at CP1')
    return (REF, chosen)


def run_specs(cp, chosen=None):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index (mix of rows, arms and lineages)."""
    per = [(g, w, p) for p in PARENTS for g in cp_rows(cp) for w in cp_arms(cp, chosen)]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, w, p = per[(i + k) % len(per)]
            out.append((g, cand(p, w), STAGES[g][0], STAGES[g][1], cp_seeds(g, cp)[i], False, epw(g)))
    return out


def shard_worst(cp, i, chosen=None):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp, chosen), i, SHARDS[cp]))


def shard_stops(cp, used, chosen=None):
    reserve = sum(epw(g) for g in ROWS) if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i, chosen), share) for i in range(SHARDS[cp])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def m150_final(events):
    """M150's result event: its CP2 episodes may be read only after it. The CP1 event does not count."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith('M150') and m.get('task') == 'M150' \
                and m.get('checkpoint') != 'CP1' and m.get('verdict') in ('SUPPORTED', 'FALSIFIED', 'INDETERMINATE'):
            return e['event_id']
    return None


def cp2_arm(events):
    """The arm CP2 is open for, or None. The first M152 CP1 measurement event must be 'succeeded' with metrics.cp1_unambiguous true (the
    preregistered self-continue), or be followed by an experiment_plan 'M152 Amendment A' citing it (supervisor); the arm is its metrics.chosen_arm."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            ok = (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
            return m.get('chosen_arm') if ok and m.get('chosen_arm') in ARMS else None
    return None


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and not a.check
    if a.check:
        return PIPE.get(g) == (w, seed) and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if seed in cp_seeds(g, 'cp1'):
        return w in ARMS                                                      # REF is committed
    ch = cp2_arm(evs)
    return seed in cp_seeds(g, 'cp2') and ch is not None and w in (REF, ch)


NOT_SEED = {('T-20261128-77', 178411): 'decisions_per_candidate.e9_on_of_48500'}   # a decision count, checked to be exactly that metric


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    """The CP1 seeds are replayed on purpose: every file that holds one under a seed-named key must belong to a task excused by name. Reads seed
    values only."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m152_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m152-')[0]]
    out = {}
    for g in CP1_ROWS:
        sd, by = set(CP1_SEEDS[g]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'excused_tasks': sorted(SEED_OWNERS[g]), 'hits_by_task': by, 'ok': set(by) <= SEED_OWNERS[g]}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE={g: x for g, (_, x) in PIPE.items()}, PIPELINE_SEEDS=sorted(x for _, x in PIPE.values()),
              SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_A, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0,
              CP1_JOB_STOP=0, CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M152, after M150's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M152: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M150's DB child (same calls in the same order, rule always on) + install_hold right after install_db."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M152: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M152: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M152 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    learned = m112.install_learned(a.out_prefix)
    m150.install_db(a.out_prefix, True)
    install_hold(a.out_prefix, who_of_arm(a.cand), learned)
    m121.install_comb(a.out_prefix, True)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M152 needs its preregistration and passing step-0 checks')
    ch = cp2_arm(evs) if cp == 'cp2' else None
    if cp == 'cp2' and ch is None:
        sys.exit('M152 CP2 needs an unambiguous M152 CP1 event (or Amendment A)')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard, ch):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp, ch), a.shard, SHARDS[cp]), cp, int(a.shard))


# ------------------------------------------------------------------ load
def check_hold(r, who, decisions, db_requests, bombs, rule_steps, head_steps):
    """Pure (tested). The hold record against the episode's own records -> list of failures."""
    bad, req, can = [], {int(q[0]): q for q in r['alive_requests']}, set(int(i) for i in r['cancelled'])
    if r['arm'] != who or int(r['decisions']) != int(decisions) or len(req) != len(r['alive_requests']):
        bad.append('header')
    if can != {i for i, q in req.items() if hold_rule(who, True, q[2])}:
        bad.append('cancelled steps are not the rule')
    if any(q[1] != ('both' if i in rule_steps and i in head_steps else 'rule' if i in rule_steps else 'learned' if i in head_steps else None)
           for i, q in req.items()):
        bad.append('source')
    al = {int(b['step']) for b in bombs if b['alive'][0]}
    if al != set(req) - can:
        bad.append('executed while alive != requested and not cancelled')
    dead = {int(b['step']) for b in bombs if not b['alive'][0]}
    if not dead <= set(int(i) for i in db_requests) | rule_steps | head_steps or can & (al | dead):
        bad.append('executed Bomb with no source, or cancelled and executed')
    return bad


def with_hold(eps, who):
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.hold.json").read_text())
        bad = check_hold(r, who, x['ep']['decisions'], x['db']['requests'], x['bomb']['bombs'], {int(q[0]) for q in x['bomb']['requests']},
                         {int(i) for i in x['learned']['learned_bomb_decisions']})
        if bad:
            raise RuntimeError(f"hold-record integrity failure in {x['prefix']}: {bad}")
        x['arm'], x['hold'] = who, r
    return eps


def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M150's loader (M112 + comb record + model sha + death-bomb record) under this task's names, then the hold record."""
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    return None if eps is None else with_hold(m150.with_db(eps, DB), who)


_MANIFEST_OK, REF_RERUNS = set(), []                                            # REF_RERUNS: REF episodes no runner delivered (reported)


def load_ref(g, seeds, results=RESULTS, parents=PARENTS):
    """Committed M150 DB episodes, each from the one runner shard that delivered it, or (T-20261128-470 re-run) from M150's evidence directory; manifests
    checked. M150 CP2's only after its result event."""
    cp, job = REF_SRC[g]
    if cp == 'cp2' and m150_final(m112._events()) is None:
        raise RuntimeError('the M150 CP2 episodes may be read only after the M150 result event')
    out, dirs = [], sorted(x for x in (pathlib.Path(results) / job).iterdir() if x.is_dir())
    for p in parents:
        c, got = m150.cand(p, DB), {}
        for d in dirs:
            for x in seeds:
                if (d / cp / g / c / BOMB / f'{x}.json').exists():
                    if x in got:
                        raise RuntimeError(f'M150 {g} {c} {x} delivered twice')
                    got[x] = d
        for x in sorted(set(seeds) - set(got)):                               # not delivered by a runner: the crash rule's re-run, M150's evidence
            if not (M150_OUT / cp / g / c / BOMB / f'{x}.json').exists():
                raise RuntimeError(f'M150 DB episode missing: {g} {c} {x}')
            got[x] = M150_OUT
            if [g, p, x] not in REF_RERUNS:
                REF_RERUNS.append([g, p, x])
        for d in sorted(set(got.values())):
            if d not in _MANIFEST_OK:
                bad = m115.check_manifest(d)
                if bad:
                    raise RuntimeError(f'M150 manifest mismatch in {d}: {bad[:3]}')
                _MANIFEST_OK.add(d)
            out += m150.with_db(m150._load(d, cp, g, 'M150', [c], [x for x in seeds if got[x] == d]), DB)
    for x in out:
        x['arm'], x['hold'] = REF, None                                       # M150 has no hold layer, hence no record
    return out


# ------------------------------------------------------------------ integrity of the pairing
def prefix_equal(arm, ref):
    """No cancelled request: every field equal (M136's comparison incl. the comb record) and the same death-bomb record. Else equal up to the first
    cancelled request: policy move, guard rows, alive and deaths columns, Bombs, hits, learned decisions, death-bomb requests and window rows."""
    can = arm['hold']['cancelled']
    if not can:
        return all(m136.k2_identity_compare(arm['prefix'], ref['prefix']).values()) and arm['db'] == ref['db']
    i = int(can[0])
    ta, tr_, sa, sr = (m150._rows(x, s) for s in ('trace', 'shield') for x in (arm, ref))

    def upto(x):
        return ([b for b in x['bomb']['bombs'] if int(b['step']) < i], [q for q in x['bomb']['life_losses'] if int(q['step']) < i],
                [q for q in x['bomb']['requests'] if int(q[0]) <= i], [q for q in x['learned']['learned_nonzero'] if int(q[0]) <= i],
                [q for q in x['db']['requests'] if int(q) <= i], [w for w in x['db']['window'] if int(w[0]) <= i])
    return len(tr_) > i and ta[:i] == tr_[:i] and ta[i][:4] == tr_[i][:4] and ta[i][5] == tr_[i][5] and sa[:i + 1] == sr[:i + 1] \
        and upto(arm) == upto(ref) and i in {int(b['step']) for b in ref['bomb']['bombs']}


def _key(x):
    return lineage_of(x['cand']), int(x['ep']['seed'])


def pairing(arm, ref):
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_cancelled_request': sum(not x['hold']['cancelled'] for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not prefix_equal(x, k[_key(x)])]}


# ------------------------------------------------------------------ report
def executed_view(x):
    """The episode without its cancelled requests, for the pinned reports (they count requests as if each had been played)."""
    can = set(x['hold']['cancelled']) if x['hold'] else set()
    if not can:
        return x
    lr = x['learned']
    return {**x, 'bomb': {**x['bomb'], 'requests': [q for q in x['bomb']['requests'] if int(q[0]) not in can]},
            'learned': {**lr, **{k: [i for i in lr[k] if int(i) not in can] for k in ('learned_bomb_decisions', 'learned_only_injected', 'both')}}}


def bursts(steps, gap=BURST_GAP):
    """[(first, last)] of runs of steps whose neighbours are at most `gap` apart."""
    out = []
    for s in sorted(int(i) for i in steps):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = s
        else:
            out.append([s, s])
    return [tuple(b) for b in out]


def phase_frames(eps):
    """Report only: decisions spent in each attack of the boss (m56obs columns boss_active, attack index), over the episodes that LEFT the attack
    (a later one was seen, or the stage was cleared), i.e. how long a finished attack took."""
    done = {}
    for x in eps:
        n = {}
        for r in m150._rows(x, 'm56obs'):
            if r[0]:
                n[int(r[1])] = n.get(int(r[1]), 0) + 1
        last = max(n) if n else None
        for k, q in n.items():
            if k != last or x['ep']['report'].get('cleared'):
                done.setdefault(k, []).append(q)
    return {str(k): {'episodes': len(q), 'mean_frames': round(sum(q) / len(q), 1)} for k, q in sorted(done.items())}


def mechanism(eps):
    n = len(eps)
    out = {'episodes': n, 'decisions': sum(int(x['ep']['decisions']) for x in eps), 'proactive_confirmed': {}, 'proactive_stock_before': {},
           'dead_state_confirmed': 0, 'cancelled_requests': 0, 'cancelled_by_source': {}, 'cancelled_by_stock': {}, 'cancelled_bursts': 0,
           'bursts_with_hit_within_60': 0, 'bursts_with_hit_within_400': 0, 'cancelled_no_hit_predicted_in_30': 0, 'stock_at_hit': {}, 'hits': 0,
           'real_losses': 0}

    def inc(d, k):
        out[d][str(k)] = out[d].get(str(k), 0) + 1
    for x in eps:
        rule, head = ({int(q[0]) for q in x['bomb']['requests']}, {int(i) for i in x['learned']['learned_bomb_decisions']})
        for b in x['bomb']['bombs']:
            if int(b['bombs_used_delta']) > 0:
                i = int(b['step'])
                if b['alive'][0]:
                    inc('proactive_confirmed', 'both' if i in rule and i in head else 'rule' if i in rule else 'learned')
                    inc('proactive_stock_before', b['bombs_before'])
                else:
                    out['dead_state_confirmed'] += 1
        hits = [int(h['step']) for h in x['bomb']['life_losses']]
        for h in m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs']):
            out['hits'] += 1
            out['real_losses'] += int(not h['saved'])
            inc('stock_at_hit', h['stock'])
        if x['hold']:
            can = set(x['hold']['cancelled'])
            for q in x['hold']['alive_requests']:
                if int(q[0]) in can:
                    out['cancelled_requests'] += 1
                    inc('cancelled_by_source', q[1])
                    inc('cancelled_by_stock', q[2])
                    out['cancelled_no_hit_predicted_in_30'] += int(q[4] is None or int(q[4]) > tsb.H)
            for a, _ in bursts(can):
                out['cancelled_bursts'] += 1
                for w in (60, 400):
                    out[f'bursts_with_hit_within_{w}'] += int(any(a <= h <= a + w for h in hits))
    out['per_episode'] = {'proactive': round(sum(out['proactive_confirmed'].values()) / n, 3), 'death_bombs': round(out['dead_state_confirmed'] / n, 3),
                          'cancelled_bursts': round(out['cancelled_bursts'] / n, 3), 'hits': round(out['hits'] / n, 3),
                          'real_losses': round(out['real_losses'] / n, 3)}
    out['frames_per_finished_boss_attack'] = phase_frames(eps)
    return out


def report(eps, g):
    return {**m150.report([executed_view(x) for x in eps], g), 'mechanism_m152': mechanism(eps)}


def _replay(out_dir, g, who, low):
    f = pathlib.Path(out_dir) / f'replay_{who}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == who)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir, cp, chosen=None):
    out_dir = pathlib.Path(out_dir)
    arms = [w for w in cp_arms(cp, chosen) if w != REF]
    rep, v, c, pr, boot, pair, per = {}, {}, {}, {w: {} for w in arms}, {w: {} for w in arms}, {w: {} for w in arms}, {}
    gen = stage_ok = db_ok = True
    for g in cp_rows(cp):
        sd = cp_seeds(g, cp)
        by = {w: load_own(out_dir, cp, g, w) for w in arms}
        by[REF] = None if any(x is None for x in by.values()) else load_ref(g, sd) if cp == 'cp1' else load_own(out_dir, cp, g, REF)
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        db_ok = db_ok and not any(rep[g][w]['anatomy']['db_bad'] for w in by)
        for w in arms:
            pair[w][g] = pairing(by[w], by[REF])
            pr[w][g] = m144.paired(o[w], o[REF])
            boot[w][g] = {x: sum(int(o[w][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in sd}
    n = sum(x['pairs'] for w in arms for x in pair[w].values())
    bad = {w: sum(len(x['mismatches']) for x in pair[w].values()) for w in arms}
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok,
             'ok': bool(db_ok and all(bad[w] <= MISMATCH_MAX * sum(x['pairs'] for x in pair[w].values()) for w in arms))}
    out = {'ref_episodes_from_m150_reruns': sorted(REF_RERUNS), 'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ,
           'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_seed_cluster_bootstrap95_report_only': {w: m144.cluster_bootstrap(boot[w], seed=152) for w in arms}}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, c, gen and stage_ok, integ['ok'])
    else:
        rr = {g: _replay(out_dir, g, chosen, rep[g][chosen]['lowest_clear']) for g in CP2_ROWS}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, chosen, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok'])
    out['verdict'] = out['rule']['verdict']
    b = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


SHOW = ('verdict', 'rule', 'genuine_clears', 'per_lineage', 'seed_paired', 'integrity', 'ref_episodes_from_m150_reruns', 'decisions', 'replays', 'replay_decisions',
        'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/<cp>; CP2: replay each row's lowest-seed clear of the chosen arm in a fresh process;
    write <cp>.json. CP1 refuses before M150's result event."""
    m93, od, rdec, evs = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), 0, m112._events()
    if a.cp == 'cp1' and m150_final(evs) is None:
        sys.exit('M152 CP1 needs the M150 result event first')
    ch = cp2_arm(evs) if a.cp == 'cp2' else None
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2', ch)
        if 'replays' not in r0:
            sys.exit('M152 CP2 episodes incomplete')
        for g, r in r0['replays'].items():
            rd = od / f'replay_{ch}_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            sd, p = r['lowest_clear']
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                                   str(od / 'cp2' / g / cand(p, ch) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json'))
    res = compute(od, a.cp, ch)
    res.update(runners=runners, replay_decisions=rdec)
    (od / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    s3l = load_ref('s3l', CP1_SEEDS['s3l'])
    r3 = report(s3l, 's3l')
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['m150_death_bomb.py', 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {pathlib.Path(__file__).name: fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_recount_s3l_m150_cp1': {'episodes': len(s3l), 'genuine_clears': r3['genuine_clears'], 'reported_clears': r3['reported_clears'],
                                        'per_lineage': r3['per_lineage_genuine_clears'], 'mechanism': r3['mechanism_m152']},
           'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'ref_recount': (len(s3l), r3['genuine_clears'], r3['reported_clears']) == (48, REF_S3L_CLEARS, REF_S3L_CLEARS),
                     'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount_s3l_m150_cp1', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M152 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    idp = out / 'identity' / 's3l' / IDENTITY[0] / BOMB / str(IDENTITY[3])
    pipe = {g: out / 'pipeline' / g / cand(P0, w) / BOMB / str(x) for g, (w, x) in PIPE.items()}

    def add(key, g, c, seed, pre, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, epw(g)))
    add('identity_ref_s3l', 's3l', IDENTITY[0], IDENTITY[3], idp, identity=True)
    for g, (w, x) in PIPE.items():
        add(f'pipeline_{w}_{g}', g, cand(P0, w), x, pipe[g], check=True)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = {g: out / 'replay' / g / 'replay' for g in PIPE}
    errs = m93.pool_run([lambda g=g: ck.run(f'replay_{g}', ME + [
        'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[g]), '--out-prefix',
        str(rp[g])], rp[g], epw(g)) for g in PIPE if not pathlib.Path(f'{rp[g]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    ref = next(x for x in s3l if _key(x) == (P0, IDENTITY[3]))
    eq = m136.k2_identity_compare(idp, ref['prefix'])
    mine = load_own(out, 'identity', 's3l', REF, [P0], [IDENTITY[3]])[0]
    eq['db_record'] = mine['db'] == ref['db']
    res['identity'] = {'ref': str(ref['prefix'].relative_to(HERE)), 'equal': eq, 'alive_requests': mine['hold']['alive_requests'],
                       'decisions': mine['ep']['decisions'], 'pass': all(eq.values()) and len(mine['hold']['alive_requests']) > 0}
    res['pipeline'], res['replay'] = {}, {}
    for g, (w, x) in PIPE.items():
        ep = load_own(out, 'pipeline', g, w, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'arm': w, 'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': bool(e['report'].get('cleared')),
                              'cap': e['cap'], 'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'anatomy': m150.anatomy([executed_view(ep)]), 'mechanism': mechanism([ep]), 'cancelled': len(ep['hold']['cancelled']),
                              'bombs_executed': ep['bomb']['bombs'],
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res['identity']['pass'] and all(x['difficulty_ok'] and x['stage_ok'] and x['cancelled'] > 0 and not x['anatomy']['db_bad']
                                                       for x in res['pipeline'].values())
                       and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir, cp):
    return m150.used_before(out_dir, cp)                                      # checks (+ CP1) budgets of OUT_DIR


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m152-cp1', 'm152-cp2'):
        m150.add_runner_args(sub.add_parser(name))
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'collect':
            s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
            s.add_argument('--results-dir', default=str(RESULTS))
    for name in ('recompute', 'shard-stops'):
        s = sub.add_parser(name)
        s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('m152-cp1', 'm152-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    ch = cp2_arm(m112._events()) if getattr(a, 'cp', None) == 'cp2' else None
    if a.mode == 'shard-stops':
        r = shard_stops(a.cp, used_before(a.out_dir, a.cp), ch)
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir, a.cp, ch), json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired', 'integrity'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = {'block': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['block']['free'] and all(x['ok'] for x in r['ref_seed_owners'].values()) else 1
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
