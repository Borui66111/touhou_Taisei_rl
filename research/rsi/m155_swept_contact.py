#!/usr/bin/env python3
"""M155 (lane A, LONG, eval only): give the shield the game's own contact test.

Brief claude/taisei-rsi-worker-brief-20261216-g.md, lane A 1 (supervisor Cycle 111).
H155: in the DB stack, testing contact on the swept segment (and adding enemy bodies) lowers hits and raises genuine clears on the weak rows.

THIN WRAPPER over the pinned M150 driver (m150_death_bomb.py 3cf50043..., which pins m145 and through it m144 / m143 / m139 / fresh_eval_common),
m121_combined_fork.py 4c46d14c... and tti_fork_comb.py 6711c4e3.... SHORT-143 plays every arm in the M121 ARM stack with the death-bomb rule on. One layer is
added after M121's install_comb (install_contact): the shield's 18 predicted first-hit frames come from tti_fork_swept.py.
  REF         tti_fork_comb's frames, unchanged (M150's DB arm; the layer only logs).
  SWEPT       + every enemy projectile's contact on the segment between two frames, under both position models of the combined fork.
  SWEPT+BODY  + enemy bodies and the boss's body.
  The policy's input vector keeps its old time-to-impact values; only the shield and the M98 Bomb rule (which reads the shield's row) change. No margin, no
  tuning, no third variant. The fork reads the agent's own observation (the exported snapshots so far) only.
  Per decision the same shield is also evaluated with the old frames; `changed` lists the decisions where the movement or the M98 rule's Bomb differs.
  MEASUREMENT: at each hit the killer is identified from the snapshots before and after the step (m155_contact_check, the engine's rules) and logged; no
  layer reads it.
ROWS (deterministic, wall mask on; three lineages). Caps 20k; Stages 5 / 6 30k.
  CP1 (choice of the arm; 192 pairs per arm, 384 episodes): S3L 180200-180215, S4L 175200-175215, S5N 185100-185115, S6E 185200-185215.
    REF = the committed M150 DB episodes on the same seeds (34 + 37 + 28 + 12 = 111 of 192).
  CP2 = final (NEW seeds, chosen arm and REF, 240 pairs, 480 episodes): S3L 178500-178515, S4L 178520-178535, S5N 178540-178555, S6E 178560-178575,
    S5H 178600-178615. Pipelines 175940-175949. No dev seed, no sealed seed.
STEP 0 (<= 750,000; brief 700,000, see README): pins; model gates; seed scan; REF recount; contact gate and fork recall on 24 replayed episodes (m155_contact_check); layer disabled = one
  committed M150 DB episode exact; one pipeline per new arm + digest-equal replays.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = arm - REF genuine clears; R = mean over the rows of the
  mean-value ratio.
  CP1: chosen arm = the higher D (tie -> higher R -> SWEPT). PASS (self-continue) iff chosen arm D >= +16 of 192 AND R >= 1.04 AND every clear
    genuine. FALSIFIED (final) iff both arms D <= 0. Anything else, or an integrity failure -> stop this task.
  INTEGRITY: an episode equals its REF episode up to the first decision at which the arm's shield or Bomb output differs from the old fork's; more
    than 5 % mismatches = integrity failure. (M150's rule that every accepted death-bomb is confirmed natively is kept.)
  CP2: SUPPORTED iff D >= +20 of 240 AND R >= 1.04 AND every clear genuine AND the lowest-seed clear of the chosen arm on each row with a clear
    replays digest-equal. FALSIFIED iff D <= 0 or R < 1.00. Else INDETERMINATE. Row claims (CP2 only): D >= 10 % of the row's pairs AND ratio >= 1.03.
  CONSEQUENCE: SUPPORTED -> the chosen fork is the shield of the standard stack and gives the next training task's shield labels and TTI inputs.
BUDGET: <= 17.5M decisions, hard 20M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a
  stop makes the checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, fast-check, m155-cp1 / m155-cp2 (runner entries, --shard i), shard-stops, collect, recompute, seed-scan.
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
PIN = {'m150_death_bomb.py': '3cf500432de11b6ae1fe5b895ef8094563ebd3373b2018c698e989972347bd6f',
       'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
       'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M155: the pinned {f} differs')


check_pins()
import m150_death_bomb as m150  # noqa: E402  (pinned)

m145, m144, fec, e9 = m150.m145, m150.m144, m150.fec, m150.e9
m112, m115, m121, m136, m104, m98, tsb = m150.m112, m150.m115, m150.m121, m150.m136, m150.m104, m150.m98, m150.tsb
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M155', 'M155 preregistration', 'M155 CP1', 'M155 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm155_swept_contact_20261216'
M150_OUT = m150.OUT_DIR                                                       # before bind(): M150's own evidence directory
RESULTS, PARENTS, BOMB = m150.RESULTS, list(m150.PARENTS), m150.BOMB
DB = m150.ARM                                                                 # M150's key for "death-bomb rule on": true for every M155 episode
REF, SWEPT, BODY = 'ref', 'swept', 'body'
ARMS, WHO = (SWEPT, BODY), (REF, SWEPT, BODY)
CAP20, CAP30 = m150.CAP20, m150.CAP30
CP1_ROWS, CP2_ROWS = ('s3l', 's4l', 's5n', 's6e'), ('s3l', 's4l', 's5n', 's6e', 's5h')
ROWS = GROUPS = CP2_ROWS
CP1_SEEDS = {'s3l': list(range(180200, 180216)), 's4l': list(range(175200, 175216)), 's5n': list(range(185100, 185116)),
             's6e': list(range(185200, 185216))}
CP2_SEEDS = {'s3l': list(range(178500, 178516)), 's4l': list(range(178520, 178536)), 's5n': list(range(178540, 178556)),
             's6e': list(range(178560, 178576)), 's5h': list(range(178600, 178616))}
SD = {'s3l': (3, 4, CAP20), 's4l': (4, 4, CAP20), 's5n': (5, 2, CAP30), 's6e': (6, 1, CAP30), 's5h': (5, 3, CAP30)}
STAGES = {g: (*SD[g], CP1_SEEDS.get(g, []) + CP2_SEEDS[g]) for g in ROWS}
PIPE = {'s3l': (SWEPT, 175940), 's6e': (BODY, 175941)}
SCAN_BLOCKS = ((178500, 178575), (178600, 178615), (175940, 175949))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 175223), (175300, 175333), (175900, 175939), (175950, 175959), (175990, 178499), (179000, 181999), (183000, 187499),
        (42152, 42167), (43000, 43099)]
PREFIX = {REF: 'm155_db_short143_of_', SWEPT: 'm155_swept_short143_of_', BODY: 'm155_body_short143_of_'}
REF_SRC = {'s3l': ('cp1', 'm150-cp1-20261216'), **{g: ('cp2', 'm150-cp2-20261216') for g in ('s4l', 's5n', 's6e')}}      # row -> (M150 checkpoint, results job)
REF_CLEARS = {'s3l': 34, 's4l': 37, 's5n': 28, 's6e': 12}                     # brief
SEED_OWNERS = {'s3l': {'M142', 'M144', 'M145', 'M146', 'M148', 'M149', 'M150', 'M152', 'M154'}, 's4l': {'M148', 'M150', 'M152', 'M154'},
               's5n': {'M150', 'M152', 'M154', 'M156'}, 's6e': {'M150', 'M152', 'M154'}}
P0 = 48600
CHECKS_LIMIT, SHARDS = 750_000, {'cp1': 12, 'cp2': 15}                    # brief: 700,000; + room for the corrected S6E replays (written reason: README)
BUDGET, TOTAL_HARD_STOP = 17_500_000, 20_000_000
JOBS = {'cp1': 'm155-cp1-20261216', 'cp2': 'm155-cp2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-g)
CP1_D, CP1_R = 16, Fraction(104, 100)
CP2_D, CP2_R, FALS_R = 20, Fraction(104, 100), Fraction(1)
ROW_SHARE, ROW_R, MISMATCH_MAX = Fraction(1, 10), Fraction(103, 100), Fraction(5, 100)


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
    raise ValueError(f'not an M155 candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(lineage_of(c), DB)


def model_path(c):
    return m150.model_path(_c150(c))


def committed_model_sha(c):
    return m150.committed_model_sha(_c150(c))                                 # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ the layer
def output_changed(row, row_old, stock, bomb_active):
    """Pure (tested). Guard rows [policy move, played move, override, t_chosen, t_new, fallback] -> [old move, new move, old Bomb, new Bomb] of the shield
    and the M98 rule, or None when both outputs are the same."""
    b, b0 = (tsb.bomb_rule(r[5], r[4], stock, bomb_active) for r in (row, row_old))
    return None if (row[1], b) == (row_old[1], b0) else [int(row_old[1]), int(row[1]), int(b0), int(b)]


def install_contact(prefix, who):
    """Inside the episode process, right after m121.install_comb: tti_fork_comb.first_hit (looked up by M121's observer at every observation) returns the
    arm's frames; one more guard subclass compares the outputs with the old frames'; one env subclass names the killer of each hit. Record
    <prefix>.contact.json."""
    import tti_fork_comb as fc
    import tti_fork_swept as fs
    import tti_shield_ext
    import m155_contact_check as cc
    from native_rl import torch_ppo
    if who not in WHO:
        raise ValueError(who)
    m93 = sys.modules['m93_shield_sweep']
    rec = {'arm': who, 'observations': 0, 'decisions': 0, 'changed': [], 'row_differs': 0, 'earlier_frames': 0, 'alarms': 0, 'alarms_old': 0,
           'decisions_with_body': 0, 'killers': []}
    pinned, bodies, olds = fc.first_hit, fs.BodyHistory() if who == BODY else None, {}

    def first_hit(snapshot, history, horizon=fc.HORIZON, actions=None, tele=True):
        old, info = pinned(snapshot, history, horizon=horizon, actions=actions, tele=tele)
        first = old
        if who != REF:
            if bodies is not None:
                bodies.push(snapshot)
            first, extra = fs.first_hit(snapshot, history, bodies, old=old, horizon=horizon, actions=actions)
            rec['decisions_with_body'] += int(extra['n_bodies'] > 0)
            rec['earlier_frames'] += int((first != old).sum())
        olds[rec['observations']] = [int(v) for v in old]
        rec['observations'] += 1
        olds.pop(rec['observations'] - 8, None)
        return first, info
    fc.first_hit = first_hit
    prev = m93.ExtGuard

    class ContactGuard(prev):
        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            i, a = rec['decisions'], super().__call__(obs, move)
            row, old = self.rows[-1], olds[i]
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])[0].tolist()
            a0, over0, inf0 = tti_shield_ext.shield_action_ext(fc.substitute_tti(self.cap.x[0].tolist(), old), lg, int(move), self.h, self.fallback)
            row0 = [int(move), int(a0), int(over0), inf0.get('t_chosen'), inf0.get('t_new'), int(inf0.get('reason') == 'fallback')]
            q = output_changed(row, row0, tsb.obs_stock(obs), tsb.obs_bomb_active(obs))
            if q is not None:
                rec['changed'].append([i, *q])
            rec['row_differs'] += int(row != row0)
            if bool(obs['skill_state'][0]):
                rec['alarms'] += int(row[3] is not None and row[3] <= tsb.H)
                rec['alarms_old'] += int(row0[3] is not None and row0[3] <= tsb.H)
            rec['decisions'] += 1
            return a
    m93.ExtGuard = ContactGuard
    base = torch_ppo.TaiseiEnv

    class KillerEnv(base):
        steps = 0

        def step(self, action):
            before, i = self.prev, KillerEnv.steps
            out = super().step(action)
            KillerEnv.steps += 1
            if before[0].player.alive and not self.prev[0].player.alive:
                pc, bc, lc = cc.projectile_contacts(before, self.prev)[0], cc.body_contacts(before, self.prev), cc.laser_contacts(before, self.prev)
                rec['killers'].append([i, cc.killer(pc, bc, lc)])
            return out

        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.contact.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = KillerEnv
    return rec


# ------------------------------------------------------------------ pure rules (tested)
def arm_measures(v, c, who, rows):
    """M144's measures for one M155 arm against REF."""
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][who]} for g in rows}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][who]} for g in rows}, rows)


def choose(ms):
    """{arm: measures} -> the arm with the higher D; tie -> higher R -> SWEPT."""
    return max(ARMS, key=lambda w: (ms[w]['D'], ms[w]['R'], w == SWEPT))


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
        raise ValueError('M155 CP2 needs the arm chosen at CP1')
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
    """The arm CP2 is open for, or None. The first M155 CP1 measurement event must be 'succeeded' with metrics.cp1_unambiguous true (the
    preregistered self-continue), or be followed by an experiment_plan 'M155 Amendment A' citing it (supervisor); the arm is its metrics.chosen_arm."""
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


NOT_SEED = {}                                                                  # 178592 in the ledger is a decision count; it lies outside the blocks


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    """The CP1 seeds are replayed on purpose: every file that holds one under a seed-named key must belong to a task excused by name. Reads seed
    values only."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m155_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m155-')[0]]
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
    """Point M139's eval driver (hence M112's module names) at M155, after M150's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M155: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M150's DB child (same calls in the same order, rule always on) + install_contact after install_comb."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M155: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M155: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M155 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m150.install_db(a.out_prefix, True)
    m121.install_comb(a.out_prefix, True)
    install_contact(a.out_prefix, who_of_arm(a.cand))
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    q = f.parent / 'fast_check.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass')) and q.exists() and bool(json.loads(q.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M155 needs its preregistration and passing step-0 checks')
    ch = cp2_arm(evs) if cp == 'cp2' else None
    if cp == 'cp2' and ch is None:
        sys.exit('M155 CP2 needs an unambiguous M155 CP1 event (or Amendment A)')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard, ch):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp, ch), a.shard, SHARDS[cp]), cp, int(a.shard))


# ------------------------------------------------------------------ load
def check_contact(r, who, rows, hits):
    """Pure (tested). The contact record against the episode's own guard rows and hits -> list of failures."""
    bad, n = [], len(rows)
    if r['arm'] != who or int(r['decisions']) != n or int(r['observations']) != n + 1:
        bad.append('header')
    ch = [int(q[0]) for q in r['changed']]
    if ch != sorted(set(ch)) or any(not 0 <= i < n for i in ch) or any(int(q[2]) != int(rows[int(q[0])][1]) for q in r['changed']):
        bad.append('changed decisions do not match the guard rows')
    if who == REF and (ch or r['row_differs'] or r['earlier_frames'] or r['decisions_with_body']):
        bad.append('the disabled layer changed something')
    if [int(q[0]) for q in r['killers']] != [int(h) for h in hits]:
        bad.append('killers != hits')
    return bad


def with_contact(eps, who):
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.contact.json").read_text())
        bad = check_contact(r, who, m150._rows(x, 'shield'), [h['step'] for h in x['bomb']['life_losses']])
        if bad:
            raise RuntimeError(f"contact-record integrity failure in {x['prefix']}: {bad}")
        x['arm'], x['contact'] = who, r
    return eps


def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M150's loader (M112 + comb record + model sha + death-bomb record) under this task's names, then the contact record."""
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    return None if eps is None else with_contact(m150.with_db(eps, DB), who)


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
        x['arm'], x['contact'] = REF, None                                    # M150 has no contact layer, hence no record
    return out


# ------------------------------------------------------------------ integrity of the pairing
SAME_FIELDS = ('report', 'decisions', 'value20', 'cap', 'seed', 'stage', 'model_sha256', 'difficulty', 'difficulty_values')


def prefix_equal(arm, ref):
    """No decision with a changed output: the whole episode is equal (report, executed and policy moves, Bombs, hits, learned and death-bomb records; the
    shield's predicted frames may differ). Else equal up to the first changed decision."""
    ch = arm['contact']['changed']
    ta, tr_, sa, sr = (m150._rows(x, s) for s in ('trace', 'shield') for x in (arm, ref))
    if not ch:
        return all(arm['ep'][k] == ref['ep'][k] for k in SAME_FIELDS) and ta == tr_ and [q[:3] for q in sa] == [q[:3] for q in sr] \
            and arm['bomb']['bombs'] == ref['bomb']['bombs'] and arm['bomb']['life_losses'] == ref['bomb']['life_losses'] \
            and arm['learned']['learned_nonzero'] == ref['learned']['learned_nonzero'] and arm['db'] == ref['db']
    i = int(ch[0][0])

    def upto(x):
        return ([b for b in x['bomb']['bombs'] if int(b['step']) < i], [q for q in x['bomb']['life_losses'] if int(q['step']) < i],
                [q for q in x['learned']['learned_nonzero'] if int(q[0]) <= i],
                [q for q in x['db']['requests'] if int(q) < i], [w for w in x['db']['window'] if int(w[0]) < i])
    return len(tr_) > i and ta[:i] == tr_[:i] and ta[i][1] == tr_[i][1] and ta[i][5] == tr_[i][5] and [q[:3] for q in sa[:i]] == [q[:3] for q in sr[:i]] \
        and int(sr[i][1]) == int(ch[0][1]) and sa[i][0] == sr[i][0] and upto(arm) == upto(ref)


def _key(x):
    return lineage_of(x['cand']), int(x['ep']['seed'])


def pairing(arm, ref):
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_changed_output': sum(not x['contact']['changed'] for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not prefix_equal(x, k[_key(x)])]}


# ------------------------------------------------------------------ report
def mechanism(eps):
    """Hits, real life losses, their killers (where logged), Bombs, overrides, fallbacks and changed outputs."""
    n, dec = len(eps), sum(int(x['ep']['decisions']) for x in eps)
    out = {'episodes': n, 'decisions': dec, 'hits': 0, 'real_losses': 0, 'proactive_confirmed': 0, 'death_bombs': 0, 'overrides': 0, 'fallbacks': 0, 'alarm_rows': 0}
    kill, real = {}, {}
    for x in eps:
        for b in x['bomb']['bombs']:
            if int(b['bombs_used_delta']) > 0:
                out['proactive_confirmed' if b['alive'][0] else 'death_bombs'] += 1
        by = {int(i): k for i, k in (x['contact'] or {}).get('killers', [])}
        for h in m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs']):
            out['hits'] += 1
            out['real_losses'] += int(not h['saved'])
            if x['contact']:
                k = by[h['step']]
                kill[k] = kill.get(k, 0) + 1
                real[k] = real.get(k, 0) + int(not h['saved'])
        for r in m150._rows(x, 'shield'):
            out['overrides'] += int(r[2])
            out['fallbacks'] += int(r[5])
            out['alarm_rows'] += int(r[3] is not None and int(r[3]) <= tsb.H)
    out['per_episode'] = {k: round(out[k] / n, 3) for k in ('hits', 'real_losses', 'proactive_confirmed', 'death_bombs')}
    out['per_1000_decisions'] = {k: round(1000 * out[k] / dec, 3) for k in ('hits', 'overrides', 'fallbacks', 'alarm_rows')}
    if all(x['contact'] for x in eps):
        out.update(killers_of_hits=dict(sorted(kill.items())), killers_of_real_losses=dict(sorted(real.items())),
                   changed_outputs=sum(len(x['contact']['changed']) for x in eps), changed_moves=sum(q[1] != q[2] for x in eps for q in x['contact']['changed']),
                   new_rule_bombs=sum(q[4] > q[3] for x in eps for q in x['contact']['changed']),
                   dropped_rule_bombs=sum(q[4] < q[3] for x in eps for q in x['contact']['changed']),
                   alive_alarms_old_fork_same_states=sum(x['contact']['alarms_old'] for x in eps), alive_alarms=sum(x['contact']['alarms'] for x in eps))
    return out


def report(eps, g):
    return {**m150.report(eps, g), 'mechanism_m155': mechanism(eps)}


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
           'D_seed_cluster_bootstrap95_report_only': {w: m144.cluster_bootstrap(boot[w], seed=155) for w in arms}}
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
        sys.exit('M155 CP1 needs the M150 result event first')
    ch = cp2_arm(evs) if a.cp == 'cp2' else None
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2', ch)
        if 'replays' not in r0:
            sys.exit('M155 CP2 episodes incomplete')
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
def ref_recount():
    out = {}
    for g in CP1_ROWS:
        eps = load_ref(g, CP1_SEEDS[g])
        r = report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value'], 'mechanism': r['mechanism_m155']}
    return out


def contact_decisions(out_dir=None):
    return sum(json.loads(f.read_text())['decisions'] for f in sorted((pathlib.Path(out_dir or OUT_DIR) / 'checks').glob('contact*/*/*.json')))   # both attempts


def cmd_step0(a):
    """Needs the 24 outputs of m155_contact_check diag under checks/contact/<row>/<lineage>_<seed>.json."""
    import m155_contact_check as cc
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    per = cc.load_per(a.out_dir)
    want = {g: sorted((p, s) for p in PARENTS for s in cc.SEEDS[g]) for g in cc.SEEDS}
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in ('m155_swept_contact.py', 'm155_contact_check.py', 'tti_fork_swept.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_recount': ref_recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners(), 'contact_check': cc.summarize(per),
           'contact_check_decisions': contact_decisions(a.out_dir)}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'ref_recount': all((x['episodes'], x['genuine_clears'], x['reported_clears']) == (48, REF_CLEARS[g], REF_CLEARS[g])
                                        for g, x in res['ref_recount'].items()),
                     'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values()),
                     'contact_sample': {g: sorted((lineage_of(r['cand']), int(r['seed'])) for r in rs) for g, rs in per.items()} == want,
                     'contact_gate': res['contact_check']['gate']['pass']}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'contact_check', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M155 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT - res['contact_check_decisions']), []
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
    ref = next(x for x in load_ref('s3l', CP1_SEEDS['s3l']) if _key(x) == (P0, IDENTITY[3]))
    eq = m136.k2_identity_compare(idp, ref['prefix'])
    mine = load_own(out, 'identity', 's3l', REF, [P0], [IDENTITY[3]])[0]
    eq['db_record'] = mine['db'] == ref['db']
    res['identity'] = {'ref': str(ref['prefix'].relative_to(HERE)), 'equal': eq, 'decisions': mine['ep']['decisions'], 'pass': all(eq.values())}
    res['pipeline'], res['replay'] = {}, {}
    for g, (w, x) in PIPE.items():
        ep = load_own(out, 'pipeline', g, w, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'arm': w, 'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': bool(e['report'].get('cleared')),
                              'cap': e['cap'], 'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'anatomy': m150.anatomy([ep]), 'mechanism': mechanism([ep]), 'decisions_with_body': ep['contact']['decisions_with_body'],
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = used_before(a.out_dir, 'cp1')
    res['pass'] = bool(res['identity']['pass'] and all(x['difficulty_ok'] and x['stage_ok'] and x['mechanism']['changed_outputs'] > 0
                                                       and not x['anatomy']['db_bad'] for x in res['pipeline'].values())
                       and res['pipeline']['s6e']['decisions_with_body'] > 0 and res['decisions'] <= CHECKS_LIMIT
                       and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def cmd_fast_check(a):
    """The swept test was rewritten to evaluate only pairs that can touch (same result, less time) after the pipelines had run with the dense version. The
    S3L pipeline is played once more with the current module: every file must equal the first run's."""
    m93, out = m112.apply('s3l', 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    (w, x), g = PIPE['s3l'], 's3l'
    old, new = (out / d / g / cand(P0, w) / BOMB / str(x) for d in ('pipeline', 'fast'))
    fec.Checks(m93, out / 'budget_fast.json', epw(g)).run(f'fast_{w}_{g}', m93.episode_cmd(a, cand(P0, w), STAGES[g][0], STAGES[g][1], x, BOMB, new, check=True),
                                                           new, epw(g))
    eq = m136.k2_identity_compare(new, old)
    for suf in ('db', 'contact'):
        eq[f'{suf}_record'] = json.loads(pathlib.Path(f'{new}.{suf}.json').read_text()) == json.loads(pathlib.Path(f'{old}.{suf}.json').read_text())
    b = json.loads((out / 'budget_fast.json').read_text())
    res = {'equal': eq, 'pass': all(eq.values()), 'decisions': sum(b['charged'].values()), 'wall_s': b['jobs'][0]['wall_s'],
           'driver': {f: fec.sha256(HERE / f) for f in ('m155_swept_contact.py', 'm155_contact_check.py', 'tti_fork_swept.py')}}
    (out / 'fast_check.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir, cp):
    f = pathlib.Path(out_dir) / 'checks' / 'fast_check.json'
    extra = json.loads(f.read_text())['decisions'] if f.exists() else 0
    return m150.used_before(out_dir, cp) + contact_decisions(out_dir) + extra # checks (+ CP1) budgets of OUT_DIR + the contact check's replays + the fast check


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m155-cp1', 'm155-cp2'):
        m150.add_runner_args(sub.add_parser(name))
    for name in ('step0', 'fast-check', 'collect'):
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
    if a.mode in ('m155-cp1', 'm155-cp2'):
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
    return {'step0': cmd_step0, 'fast-check': cmd_fast_check, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
