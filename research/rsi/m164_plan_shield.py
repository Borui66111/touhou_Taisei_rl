#!/usr/bin/env python3
"""M164 (lane B, LONG, eval only): a shield that can plan one turn.

Brief claude/taisei-rsi-worker-brief-20261217-d.md, lane B 1 (supervisor Cycle 117).
H164: if the shield's fallback searches plans with one turn (a1 for k frames, then a2) instead of held actions only, it finds real ways out, spends fewer
Bombs, loses fewer lives and clears more on Stages 5 and 6.

THIN WRAPPER over the pinned M155 driver (m155_swept_contact.py 520d71aa..., which pins m150 / m121 / tti_fork_comb). SHORT-143, three lineages, M121 ARM stack,
death-bomb rule on, HOLD1 and LIFE5 off. One layer (install_plan): where the pinned shield's reason is `fallback`, plan_shield.choose picks among the held
actions, the one-turn plans and the rest of the plan being followed; hazards = M155's `body` arm. The row handed to the M98 Bomb rule then holds the chosen
candidate's first hit: free for 30 frames -> no fallback, no rule Bomb; hit within 10 -> Bomb as before. The learned Bomb head, the death-bomb rule and
the policy's input vector are unchanged. The episode's contact record keeps M155's format: `changed` lists the decisions at which the movement or the M98 rule's
Bomb differs from the `body` arm's output in the same state.
  REF  M155's `body` arm (SWEPT+BODY), as played there: CP1 from M155 CP1 (known), CP2 from M155 CP2.
  ARM  REF + one-turn plans.   OFF  the layer switched off (one identity episode only).
ROWS (deterministic, wall mask on; caps 20k, Stages 5 / 6 30k)
  CP1  primary S5N 185100-185115, S6E 185200-185215 (96 pairs); guard S3L 180200-180207, S4L 175200-175207 (48 pairs).
  CP2  S5N 178540-178555, S6E 178560-178575, S5H 178600-178615 (144 pairs).
STEP 0 (<= 0.8M): m164_plan_check.py (mechanism gate: a plan free for 30 frames at >= 30 % of the alarm onsets; the new path code = the pinned `body` frames),
  pins, seed scan, REF recount, layer off = one committed `body` episode exact, one pipeline per row S5N / S6E with a digest-equal open-loop replay, cost of the search.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio.
  CP1 (primary rows): PASS -> self-continue iff D >= +8 of 96 AND R >= 1.03 AND guard D >= -3 of 48 AND every clear genuine. FALSIFIED (final) iff D <= 0 or
    R < 1.00. Else stop.
  CP2 = final: SUPPORTED iff D >= +12 of 144 AND R >= 1.03 AND every clear genuine AND the lowest-seed ARM clear per row replays digest-equal. FALSIFIED iff
    D <= 0 or R < 1.00. Else INDETERMINATE.
  INTEGRITY: a pair is equal up to the first changed output; > 5 % mismatches = failure; M150's death-bomb check kept.
  CONSEQUENCE, fixed now: SUPPORTED -> part of the standard shield ("with v without one-turn plans on SWEPT+BODY"; independent of M155's verdict). If M164 is
    SUPPORTED too, the two are tested together on new seeds before anything uses both.
BUDGET: <= 8M decisions, hard 9.6M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a stop makes the
  checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m164-cp1 / m164-cp2 (runner entries, --shard i), shard-stops, collect, recompute, seed-scan.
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
PIN = {'m155_swept_contact.py': '520d71aa5a3712b529ef2a9fbbf18306a14422ec8c5e7176a3580fb3365a6c0d',
       'm155_contact_check.py': '9fd90faf746595aac8d968407fc2da3def66cf5299d7c799599e1c970b793ef6',
       'tti_fork_swept.py': '1cef4bfff6354e931af2f73e7c16faf20a3e834c672abb85935f391982c201f9',
       'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
       'tti_fork2.py': '3e2597d1986a0f2e95c25d615ed34ac25948229321bcb77672843ede0ff420f9',
       'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b',
       'tti_shield_ext.py': '4690b0129d02af1f6cce4ee45f5e4e71bb39df3a1f2a46b9c301cc256938f2ab',
       'tti_shield_bomb.py': 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M164: the pinned {f} differs')


check_pins()
import m155_swept_contact as m155  # noqa: E402  (pinned; pins m150 / m121 / tti_fork_comb)

m150, m144, m145, fec, e9 = m155.m150, m155.m144, m155.m145, m155.fec, m155.e9
m112, m121, m136, m104, m98, tsb = m155.m112, m155.m121, m155.m136, m155.m104, m155.m98, m155.tsb
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M164', 'M164 preregistration', 'M164 CP1', 'M164 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm164_plan_shield_20261217'
M155_OUT = HERE / 'evidence' / 'm155_swept_contact_20261216'
RESULTS, PARENTS, BOMB, BODY = m150.RESULTS, list(m150.PARENTS), m150.BOMB, m155.BODY
OFF, REF, ARM = 'off', 'ref', 'arm'
CAP20, CAP30 = m150.CAP20, m150.CAP30
PRIMARY1, GUARD1, ROWS2 = ('s5n', 's6e'), ('s3l', 's4l'), ('s5n', 's6e', 's5h')
ROWS = GROUPS = ('s5n', 's6e', 's3l', 's4l', 's5h')
CP_ROWS = {'cp1': (*PRIMARY1, *GUARD1), 'cp2': ROWS2}
CP_PRIMARY = {'cp1': PRIMARY1, 'cp2': ROWS2}
CP_SEEDS = {'cp1': {'s5n': list(range(185100, 185116)), 's6e': list(range(185200, 185216)), 's3l': list(range(180200, 180208)), 's4l': list(range(175200, 175208))},
            'cp2': {'s5n': list(range(178540, 178556)), 's6e': list(range(178560, 178576)), 's5h': list(range(178600, 178616))}}
SD = {'s3l': (3, 4, CAP20), 's4l': (4, 4, CAP20), 's5n': (5, 2, CAP30), 's6e': (6, 1, CAP30), 's5h': (5, 3, CAP30)}
STAGES = {g: (*SD[g], CP_SEEDS['cp1'].get(g, []) + CP_SEEDS['cp2'].get(g, [])) for g in ROWS}
PIPE = {'s5n': 187520, 's6e': 187521}
SCAN_BLOCKS = ((187520, 187529),)
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 181999), (183000, 187519), (187980, 187999), (188000, 188455), (42152, 42167), (43000, 43099)]
PREFIX = {OFF: 'm164_off_short143_of_', ARM: 'm164_plan_short143_of_'}
WHO = (OFF, ARM)
REF_CLEARS = {'s5n': 36, 's6e': 16}                                           # brief (primary rows of CP1)
SEED_OWNERS = {'cp1': {'s5n': {'M150', 'M152', 'M153', 'M154', 'M155', 'M156', 'M160', 'M161', 'STD_'}, 's6e': {'M150', 'M152', 'M154', 'M155', 'M160', 'M161', 'VID6'},
                       's3l': {'M142', 'M144', 'M145', 'M146', 'M148', 'M149', 'M150', 'M152', 'M153', 'M154', 'M155', 'M160', 'M161'},
                       's4l': {'M148', 'M150', 'M152', 'M153', 'M154', 'M155', 'M160'}},
               'cp2': {g: {'M155', 'M160'} for g in ROWS2}}                    # replayed on purpose (brief); M153's stack and M161's identity tests replay them too
P0 = 48600
IDENTITY = (f'{PREFIX[OFF]}{P0}', *SD['s5n'][:2], 185111)                     # the shortest S5N `body` episode of 48600, made on an Intel runner
CHECKS_LIMIT, SHARDS = 800_000, {'cp1': 6, 'cp2': 6}
BUDGET, TOTAL_HARD_STOP = 8_000_000, 9_600_000
JOBS = {'cp1': 'm164-cp1-20261217', 'cp2': 'm164-cp2-20261217'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-17-d)
CP1_D, CP1_R, GUARD_D = 8, Fraction(103, 100), -3
CP2_D, CP2_R, FALS_D, FALS_R = 12, Fraction(103, 100), 0, Fraction(1)
MISMATCH_MAX, COST_MAX = Fraction(5, 100), 0.25


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M164 candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(lineage_of(c), m150.ARM)


def model_path(c):
    return m150.model_path(_c150(c))


def committed_model_sha(c):
    return m150.committed_model_sha(_c150(c))                                 # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ the layer
KINDS = ('held', 'plan', 'rest')                                              # codes 0 / 1 / 2 in the record


def new_row(move, q, t_chosen):
    """Pure (tested). The guard row [policy move, played move, override, t_chosen, t_new, fallback] after the rule's choice q."""
    a = int(q['action'])
    return [int(move), a, int(a != int(move)), t_chosen, q['first'], int(q['first'] is not None and q['first'] <= tsb.H)]


def install_plan(prefix, enabled):
    """Inside the episode process, right after m121.install_comb: tti_fork_comb.first_hit (looked up by M121's observer at every observation) returns the
    `body` arm's frames, as in M155; one more guard subclass applies plan_shield.choose at every `fallback` decision; one env subclass names the killer of each hit
    (measurement, as in M155). Records <prefix>.contact.json (M155's format; its `old` output is the `body` arm's) and <prefix>.plan.json."""
    import time
    import tti_fork_comb as fc
    import tti_fork_swept as fs
    import m155_contact_check as cc
    import plan_shield as ps
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    comb, bodies, last = fc.first_hit, fs.BodyHistory(), {}
    rec = {'arm': BODY, 'observations': 0, 'decisions': 0, 'changed': [], 'row_differs': 0, 'earlier_frames': 0, 'alarms': 0, 'alarms_old': 0,
           'decisions_with_body': 0, 'killers': []}
    plan = {'enabled': bool(enabled), 'decisions': 0, 'fallbacks': 0, 'held_mismatch': 0, 'calls': [], 'search_s': 0.0}

    def body_arm(snapshot, history, horizon=fc.HORIZON, actions=None, tele=True):
        old, info = comb(snapshot, history, horizon=horizon, actions=actions, tele=tele)
        bodies.push(snapshot)
        first, extra = fs.first_hit(snapshot, history, bodies, old=old, horizon=horizon, actions=actions)
        rec['decisions_with_body'] += int(extra['n_bodies'] > 0)
        last.clear()
        last.update(i=rec['observations'], snapshot=snapshot, history=history, first=[int(v) for v in first])
        rec['observations'] += 1
        return first, info
    fc.first_hit = body_arm
    prev = m93.ExtGuard

    class PlanGuard(prev):
        rest = None

        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            i, a = rec['decisions'], super().__call__(obs, move)
            row, rest, self.rest = self.rows[-1], self.rest, None
            if last['i'] != i:
                raise RuntimeError('plan: decision / observation out of sync (fail closed)')
            alive, stock, active = bool(obs['skill_state'][0]), tsb.obs_stock(obs), tsb.obs_bomb_active(obs)
            if row[5]:
                plan['fallbacks'] += 1
            if row[5] and enabled:
                t0 = time.perf_counter()
                lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])[0].tolist()
                hz = ps.Hazards(last['snapshot'], last['history'], bodies)
                plan['held_mismatch'] += int([int(v) for v in ps.held_frames(hz)] != last['first'])
                q = ps.choose(hz, last['first'], lg, rest)
                plan['search_s'] += time.perf_counter() - t0
                if q['plan'] is not None:
                    self.rest = ps.rest_of(q['plan'])
                new = new_row(move, q, row[3])
                plan['calls'].append([i, row[4], KINDS.index(q['kind']), *(q['plan'] or (int(q['action']), 0, int(q['action']))), q['first'], q['n_free'], stock, int(alive)])
                if q['kind'] == 'held' and new != row:
                    raise RuntimeError('plan: the held choice differs from the pinned shield (fail closed)')
                c = m155.output_changed(new, row, stock, active)
                if c is not None:
                    rec['changed'].append([i, *c])
                rec['row_differs'] += int(new != row)
                self.rows[-1], a = new, new[1]
            if alive:
                al = int(row[3] is not None and row[3] <= tsb.H)
                rec['alarms'] += al
                rec['alarms_old'] += al
            rec['decisions'] += 1
            plan['decisions'] += 1
            return a
    m93.ExtGuard = PlanGuard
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
            plan['search_s'] = round(plan['search_s'], 2)
            for k, r in (('contact', rec), ('plan', plan)):
                pathlib.Path(f'{prefix}.{k}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = KillerEnv
    return rec, plan


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows):
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][ARM]} for g in rows}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][ARM]} for g in rows}, rows)


def cp1_rule(v, c, all_genuine, integrity_ok):
    m = measures(v, c, PRIMARY1)
    gd = sum(int(c[g][ARM]) - int(c[g][REF]) for g in GUARD1)
    cond = {'D': m['D'] >= CP1_D, 'R': m['R'] >= CP1_R, 'guard': gd >= GUARD_D, 'all_clears_genuine': bool(all_genuine), 'integrity': bool(integrity_ok)}
    o = 'INTEGRITY_STOP' if not (all_genuine and integrity_ok) else 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'PASS' if all(cond.values()) else 'BORDERLINE'
    return {**m, 'guard_D': gd, 'conditions': cond, 'verdict': o, 'self_continue': o == 'PASS',
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'guard_D': GUARD_D, 'falsified': 'D <= 0 or R < 1'}}


def cp2_rule(v, c, all_genuine, replays_ok, integrity_ok):
    m = measures(v, c, ROWS2)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 0 or R < 1'}}


# ------------------------------------------------------------------ queue and budget (tested)
def cp_seeds(g, cp):
    return CP_SEEDS[cp].get(g, [])


def run_specs(cp):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)], ARM only; the order rotates with the seed index (mix of rows and lineages)."""
    per = [(g, p) for p in PARENTS for g in CP_ROWS[cp]]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(i + k) % len(per)]
            if i < len(cp_seeds(g, cp)):
                out.append((g, cand(p, ARM), STAGES[g][0], STAGES[g][1], cp_seeds(g, cp)[i], False, epw(g)))
    return out


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used):
    reserve = sum(epw(g) for g in ROWS2) if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i), share) for i in range(SHARDS[cp])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def m155_final(events):
    """M155's result event: its CP2 episodes (this task's CP2 REF) may be read only after it. The CP1 event does not count."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith('M155') and m.get('task') == 'M155' \
                and m.get('checkpoint') != 'CP1' and m.get('verdict') in ('SUPPORTED', 'FALSIFIED', 'INDETERMINATE'):
            return e['event_id']
    return None


def cp2_open(events):
    """The first M164 CP1 measurement event must be 'succeeded' with metrics.cp1_unambiguous true (the preregistered self-continue), or be followed by an
    experiment_plan 'M164 Amendment A' citing it (supervisor)."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            return (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
    return False


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and not a.check
    if w != ARM:
        return False
    if a.check:
        return PIPE.get(g) == seed and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    return seed in cp_seeds(g, 'cp1') or (seed in cp_seeds(g, 'cp2') and cp2_open(evs))


NOT_SEED = {}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    """The paired seeds are replayed on purpose: every file that holds one under a seed-named key must belong to a task excused by name. Reads seed values
    only, never an outcome."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m164_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix=m155.JOBS['cp2'])[0] if not f.startswith('m164-')]
    out = {}
    for cp, rows in SEED_OWNERS.items():
        for g, own in rows.items():
            sd, by = set(cp_seeds(g, cp)), {}
            for f, v in vals:
                if v in sd:
                    t = f.split('/')[1][:4].upper()
                    by[t] = by.get(t, 0) + 1
            out[f'{cp}_{g}'] = {'excused_tasks': sorted(own), 'hits_by_task': by, 'ok': set(by) <= own}
    return out


# ------------------------------------------------------------------ binding
REBIND = {**m155.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES,
                                GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_B, USED=USED,
                                IDENTITIES={'off_s5n': IDENTITY}, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
                                WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                                committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    """Point M139's eval driver (hence M112's module names) at M164, after M155's own import-time bind."""
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M155's child with install_plan in the place of install_contact."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M164: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M164: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M164 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m150.install_db(a.out_prefix, True)
    m121.install_comb(a.out_prefix, True)
    install_plan(a.out_prefix, who_of_arm(a.cand) == ARM)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M164 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not cp2_open(evs):
        sys.exit('M164 CP2 needs an unambiguous M164 CP1 event (or Amendment A)')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard))


# ------------------------------------------------------------------ load
def check_plan(r, enabled, contact, rows):
    """Pure (tested). The plan record against the contact record and the episode's own guard rows -> list of failures."""
    bad, n, calls = [], len(rows), {int(c[0]): c for c in r['calls']}
    if r['enabled'] != bool(enabled) or int(r['decisions']) != n or int(r['held_mismatch']) or len(calls) != len(r['calls']):
        bad.append('header')
    if not enabled:
        if calls or contact['changed'] or contact['row_differs']:
            bad.append('the disabled layer changed something')
        return bad
    if len(calls) != int(r['fallbacks']) or {int(q[0]) for q in contact['changed']} - set(calls) or {i for i, q in enumerate(rows) if q[5]} - set(calls):
        bad.append('a fallback or a change without a search')
    for i, (_, held, kind, a1, k, a2, first, _, _, _) in calls.items():
        w = rows[i]
        if int(w[1]) != int(a1 if k > 0 else a2) or w[4] != first or int(w[5]) != int(first is not None and first <= tsb.H) \
                or (first is not None and held is not None and first < held) or (kind == 0 and first != held):
            bad.append(f'row {i}')
        if kind == 2:
            p = calls.get(i - 1)
            if p is None or p[2] == 0 or [int(a1), int(k), int(a2)] != [int(p[3]), max(int(p[4]) - 1, 0), int(p[5])]:
                bad.append(f'rest {i}')
    return bad


def load_own(out_dir, cp, g, who=ARM, parents=PARENTS, seeds=None):
    """M155's loader (M112 + comb record + model sha + death-bomb record + contact record) under this task's names, then the plan record."""
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    if eps is None:
        return None
    eps = m155.with_contact(m150.with_db(eps, m150.ARM), BODY)
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.plan.json").read_text())
        bad = check_plan(r, who == ARM, x['contact'], m150._rows(x, 'shield'))
        if bad:
            raise RuntimeError(f"plan-record integrity failure in {x['prefix']}: {bad}")
        x['plan'] = r
    return eps


def load_ref(g, cp, seeds=None, parents=PARENTS):
    """M155's `body` episodes from its evidence directory (collected there with every runner manifest checked). CP2 only after M155's result event."""
    if cp == 'cp2' and m155_final(m112._events()) is None:
        raise RuntimeError('the M155 CP2 episodes may be read only after the M155 result event')
    return m155.load_own(M155_OUT, cp, g, BODY, parents, cp_seeds(g, cp) if seeds is None else seeds)


_key = m155._key


def pairing(arm, ref):
    """M155's comparison: equal up to the first decision at which the arm's movement or Bomb output differs from the `body` arm's in the same state."""
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_changed_output': sum(not x['contact']['changed'] for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not m155.prefix_equal(x, k[_key(x)])]}


def stock_at_losses(eps):
    """Report only: Bombs in stock at each real life loss."""
    out = {}
    for x in eps:
        for h in m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs']):
            if not h['saved']:
                out[str(h['stock'])] = out.get(str(h['stock']), 0) + 1
    return dict(sorted(out.items()))


def onsets(steps, quiet=30):
    """The first of every group of alarms (none in the `quiet` decisions before)."""
    return [i for q, i in enumerate(steps) if q == 0 or i - steps[q - 1] > quiet]


def plan_mechanism(eps):
    """Report only. Alarms as the Bomb rule sees them (fallback, first hit <= 10), what the searches chose, and what became of the plans that were started."""
    out = {'alarms': 0, 'alarm_onsets': 0, 'alarms_at_stock_0': 0, 'searches': 0, 'chosen': {k: 0 for k in KINDS}, 'free30_found': 0, 'later_than_held': 0,
           'plans_started': 0, 'followed_to_the_turn': 0, 'followed_to_the_turn_without_a_hit': 0, 'starts_hit_within_30': 0, 'search_s_per_episode': None}
    if any(x.get('plan') is None for x in eps):                               # M155's episodes: alarms only
        out = {k: out[k] for k in ('alarms', 'alarm_onsets')}
    for x in eps:
        al = [i for i, r in enumerate(m150._rows(x, 'shield')) if r[5] and r[4] is not None and int(r[4]) <= tsb.T_BOMB]
        out['alarms'] += len(al)
        out['alarm_onsets'] += len(onsets(al))
        if x.get('plan') is None:
            continue
        calls, hits = {int(c[0]): c for c in x['plan']['calls']}, [int(q['step']) for q in x['bomb']['life_losses']]
        out['searches'] += len(calls)
        for i, c in calls.items():
            out['chosen'][KINDS[c[2]]] += 1
            out['free30_found'] += int(c[7] > 0)
            out['later_than_held'] += int(c[2] > 0 and (c[6] is None or c[6] > c[1]))
            out['alarms_at_stock_0'] += int(i in set(al) and c[8] == 0)
            if c[2] != 1:
                continue
            out['plans_started'] += 1
            end = i + int(c[4])                                               # the decision of the turn
            ok = all(j in calls and calls[j][2] == 2 for j in range(i + 1, end + 1))
            out['followed_to_the_turn'] += int(ok)
            out['followed_to_the_turn_without_a_hit'] += int(ok and not any(i <= h <= end for h in hits))
            out['starts_hit_within_30'] += int(any(0 <= h - i < 30 for h in hits))
    if 'searches' in out:
        out['search_s_per_episode'] = round(sum(x['plan']['search_s'] for x in eps) / len(eps), 1)
    return out


def report(eps, g):
    return {**m155.report(eps, g), 'stock_at_real_losses': stock_at_losses(eps), 'plan_mechanism': plan_mechanism(eps)}


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir, cp):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, pair, per = {}, {}, {}, {}, {}, {}, {}
    gen = stage_ok = db_ok = True
    for g in CP_ROWS[cp]:
        arm = load_own(out_dir, cp, g)
        if arm is None:
            return {'verdict': 'INCOMPLETE'}
        by = {ARM: arm, REF: load_ref(g, cp)}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        db_ok = db_ok and not any(rep[g][w]['anatomy']['db_bad'] for w in by)
        pair[g], pr[g] = pairing(arm, by[REF]), m144.paired(o[ARM], o[REF])
        if g in CP_PRIMARY[cp]:
            boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in cp_seeds(g, cp)}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok, 'ok': bool(db_ok and bad <= MISMATCH_MAX * n)}
    out = {'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ,
           'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=164)}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, c, gen and stage_ok, integ['ok'])
    else:
        rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS2}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok'])
    out['verdict'] = out['rule']['verdict']
    b = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


SHOW = ('verdict', 'rule', 'genuine_clears', 'per_lineage', 'seed_paired', 'integrity', 'decisions', 'replays', 'replay_decisions',
        'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/<cp>; CP2: replay each row's lowest-seed ARM clear in a fresh process; write <cp>.json."""
    m93, od, rdec = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), 0
    if a.cp == 'cp2' and m155_final(m112._events()) is None:
        sys.exit('M164 CP2 needs the M155 result event first (its REF)')
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2')
        if 'replays' not in r0:
            sys.exit('M164 CP2 episodes incomplete')
        for g, r in r0['replays'].items():
            rd = od / f'replay_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            sd, p = r['lowest_clear']
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                                   str(od / 'cp2' / g / cand(p, ARM) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json'))
    res = compute(od, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (od / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def ref_recount():
    out = {}
    for g in CP_ROWS['cp1']:
        eps = load_ref(g, 'cp1')
        r = report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value'], 'mechanism': r['mechanism_m155'],
                  'stock_at_real_losses': r['stock_at_real_losses']}
    return out


def plan_check(out_dir=None):
    """The step-0 measurement: 24 passing replays + the mechanism gate (m164_plan_check.py); at least one episode per row compared at every decision."""
    import m164_plan_check as pc
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    eps = pc.load(d / 'plan')
    s = pc.summarize(eps)
    ev = sorted({e['row'] for e in eps if e['every']})
    return {'episodes': len(eps), 'all_pass': all(x['pass'] for x in eps), 'decisions': sum(x['decisions'] for x in eps), 'gate': s['gate'], 'onset': s['onset'],
            'pre_hit': s['pre_hit'], 'equality_rows': ev, 'held_compared': sum(x['counts']['held_compared'] for x in eps),
            'ok': len(eps) == 24 and all(x['pass'] for x in eps) and s['gate']['pass'] and 's5n' in ev}


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m155.PIN, 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in ('m164_plan_shield.py', 'm164_plan_check.py', 'plan_shield.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_recount': ref_recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners(), 'plan_check': plan_check(a.out_dir),
           'm155_cp2_unread': m155_final(m112._events()) is None and not (M155_OUT / 'cp2').exists()}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'ref_recount': all(x['episodes'] == 3 * len(cp_seeds(g, 'cp1')) and x['genuine_clears'] == x['reported_clears'] == REF_CLEARS.get(g, x['genuine_clears'])
                                        for g, x in res['ref_recount'].items()),
                     'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values()),
                     'plan_check': res['plan_check']['ok']}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'plan_check', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M164 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT - plan_decisions(a.out_dir)), []
    idp = out / 'identity' / 's5n' / IDENTITY[0] / BOMB / str(IDENTITY[3])
    pipe = {g: out / 'pipeline' / g / cand(P0, ARM) / BOMB / str(x) for g, x in PIPE.items()}

    def add(key, g, c, seed, pre, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, epw(g)))
    add('identity_off_s5n', 's5n', IDENTITY[0], IDENTITY[3], idp, identity=True)
    for g, x in PIPE.items():
        add(f'pipeline_{g}', g, cand(P0, ARM), x, pipe[g], check=True)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = {g: out / 'replay' / g / 'replay' for g in PIPE}
    errs = m93.pool_run([lambda g=g: ck.run(f'replay_{g}', ME + [
        'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[g]), '--out-prefix',
        str(rp[g])], rp[g], epw(g)) for g in PIPE if not pathlib.Path(f'{rp[g]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    ref = load_ref('s5n', 'cp1', [IDENTITY[3]], [P0])[0]
    eq = m136.k2_identity_compare(idp, ref['prefix'])
    mine = load_own(out, 'identity', 's5n', OFF, [P0], [IDENTITY[3]])[0]
    eq['db_record'] = mine['db'] == ref['db']
    eq['killers'] = mine['contact']['killers'] == ref['contact']['killers']
    res['identity'] = {'ref': str(ref['prefix'].relative_to(HERE)), 'equal': eq, 'decisions': mine['ep']['decisions'], 'pass': all(eq.values())}
    res['pipeline'], res['replay'] = {}, {}
    for g, x in PIPE.items():
        ep = load_own(out, 'pipeline', g, ARM, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': bool(e['report'].get('cleared')), 'cap': e['cap'],
                              'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'anatomy': m150.anatomy([ep]), 'mechanism': m155.mechanism([ep]), 'plan_mechanism': plan_mechanism([ep]),
                              'cost': cost(ep),
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = used_before(a.out_dir, 'cp1')
    res['pass'] = bool(res['identity']['pass'] and all(x['difficulty_ok'] and x['stage_ok'] and x['mechanism']['changed_outputs'] > 0
                                                       and not x['anatomy']['db_bad'] and x['cost']['extra_share'] <= COST_MAX for x in res['pipeline'].values())
                       and res['decisions'] <= CHECKS_LIMIT and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def plan_decisions(out_dir):
    """The 24 replays + any other native plumbing that is in no budget file (checks/plumbing.json, if there is any)."""
    d = pathlib.Path(out_dir) / 'checks'
    return sum(json.loads(f.read_text())['decisions'] for f in (d / 'plan').glob('*/*.json')) + \
        (json.loads((d / 'plumbing.json').read_text())['decisions'] if (d / 'plumbing.json').exists() else 0)


def cost(ep):
    """Seconds spent in the searches against the rest of the episode's wall time (brief: <= 25 %)."""
    s, w = float(ep['plan']['search_s']), float(ep['ep']['wall_s'])
    return {'search_s': s, 'wall_s': w, 'searches': len(ep['plan']['calls']), 'extra_share': round(s / max(w - s, 1e-9), 4)}


def used_before(out_dir, cp):
    return m150.used_before(out_dir, cp) + plan_decisions(out_dir)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m164-cp1', 'm164-cp2'):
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
    if a.mode in ('m164-cp1', 'm164-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'shard-stops':
        r = shard_stops(a.cp, used_before(a.out_dir, a.cp))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir, a.cp), json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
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
