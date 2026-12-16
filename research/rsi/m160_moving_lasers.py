#!/usr/bin/env python3
"""M160 (lane A, LONG, eval only): let the shield see moving lasers.

Brief claude/taisei-rsi-worker-brief-20261217-b.md, lane A 1 (supervisor Cycle 115).
H160: adding the moving-laser hazard to SWEPT+BODY lowers laser hits and raises genuine clears on Stages 5 and 6.

THIN WRAPPER over the pinned M155 driver (m155_swept_contact.py 520d71aa..., which pins m150 / m121 / tti_fork_comb). SHORT-143, three lineages, M121 ARM stack,
death-bomb rule on, HOLD1 and LIFE5 off. One layer (install_moving): the shield's 18 predicted first-hit frames are those of M155's `body` arm combined with
the contacts of moving lasers (tti_fork_moving_laser.py, member ltc, chosen in step 0: motion matched by laser time, growing head, game's radius). It re-uses M155's installer: the `old` frames of its
record are the `body` arm's, its `arm` frames are body + moving lasers, so `changed` lists the decisions at which the movement or the M98 rule's Bomb differs
from the `body` arm's output in the same state. The policy's input vector keeps its old values.
  REF  M155's `body` arm (SWEPT+BODY), as played there: CP1 from M155 CP1 (known), CP2 from M155 CP2 (unread at the preregistration).
  ARM  REF + moving lasers.   OFF  the layer with no member (one identity episode only).
ROWS (deterministic, wall mask on; caps 20k, Stages 5 / 6 30k)
  CP1  primary S5N 185100-185115, S6E 185200-185215 (96 pairs); guard S3L 180200-180207, S4L 175200-175207 (48 pairs).
  CP2  S5N 178540-178555, S6E 178560-178575, S5H 178600-178615 (144 pairs).
STEP 0 (<= 0.8M): m160_laser_check.py (mechanism gate, choice of the member; attempt 1 missed, the motion model was corrected once as the brief allows), pins, seed scan, REF recount, member off = one committed `body` episode exact,
  one pipeline per row S5N / S6E with a digest-equal open-loop replay.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio.
  CP1 (primary rows): PASS -> self-continue iff D >= +8 of 96 AND R >= 1.03 AND guard D >= -3 of 48 AND every clear genuine. FALSIFIED (final) iff D <= 0 or
    R < 1.00. Else stop.
  CP2 = final: SUPPORTED iff D >= +12 of 144 AND R >= 1.03 AND every clear genuine AND the lowest-seed ARM clear per row replays digest-equal. FALSIFIED iff
    D <= 0 or R < 1.00. Else INDETERMINATE.
  INTEGRITY: a pair is equal up to the first changed output; > 5 % mismatches = failure; M150's death-bomb check kept.
  CONSEQUENCE, fixed now: SUPPORTED -> part of the standard shield ("with v without moving lasers on SWEPT+BODY"; independent of M155's final verdict).
BUDGET: <= 8M decisions, hard 9.6M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a stop makes the
  checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m160-cp1 / m160-cp2 (runner entries, --shard i), shard-stops, collect, recompute, seed-scan.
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
       'tti_fork_lasermo.py': '03ba83159b01699a6a67bd9e191b9f97a0d97d19f569828b4cf5cf957e490cc3'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M160: the pinned {f} differs')


check_pins()
import m155_swept_contact as m155  # noqa: E402  (pinned; pins m150 / m121 / tti_fork_comb)

m150, m144, m145, fec, e9 = m155.m150, m155.m144, m155.m145, m155.fec, m155.e9
m112, m121, m136, m104, m98 = m155.m112, m155.m121, m155.m136, m155.m104, m155.m98
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M160', 'M160 preregistration', 'M160 CP1', 'M160 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm160_moving_lasers_20261217'
M155_OUT = HERE / 'evidence' / 'm155_swept_contact_20261216'
RESULTS, PARENTS, BOMB, BODY = m150.RESULTS, list(m150.PARENTS), m150.BOMB, m155.BODY
MEMBER = 'ltc'                                                                # chosen in step 0 (checks/members.json), fixed before any episode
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
PIPE = {'s5n': 175982, 's6e': 175983}
SCAN_BLOCKS = ((175982, 175989),)
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 175223), (175300, 175333), (175900, 175969), (175990, 178575), (178600, 178695), (179000, 181999), (183000, 187519),
        (188000, 188455), (42152, 42167), (43000, 43099)]
PREFIX = {OFF: 'm160_off_short143_of_', ARM: f'm160_{MEMBER}_short143_of_'}
WHO = (OFF, ARM)
REF_CLEARS = {'s5n': 36, 's6e': 16}                                           # brief (primary rows of CP1)
SEED_OWNERS = {'cp1': {'s5n': {'M150', 'M152', 'M154', 'M155', 'M156', 'STD_'}, 's6e': {'M150', 'M152', 'M154', 'M155', 'VID6'},
                       's3l': {'M142', 'M144', 'M145', 'M146', 'M148', 'M149', 'M150', 'M152', 'M154', 'M155'}, 's4l': {'M148', 'M150', 'M152', 'M154', 'M155'}},
               'cp2': {g: {'M155'} for g in ROWS2}}                            # replayed on purpose
P0 = 48600
IDENTITY = (f'{PREFIX[OFF]}{P0}', *SD['s5n'][:2], 185111)                     # the shortest S5N `body` episode of 48600, made on an Intel runner
CHECKS_LIMIT, SHARDS = 800_000, {'cp1': 6, 'cp2': 6}
BUDGET, TOTAL_HARD_STOP = 8_000_000, 9_600_000
JOBS = {'cp1': 'm160-cp1-20261217', 'cp2': 'm160-cp2-20261217'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-17-b)
CP1_D, CP1_R, GUARD_D = 8, Fraction(103, 100), -3
CP2_D, CP2_R, FALS_D, FALS_R = 12, Fraction(103, 100), 0, Fraction(1)
MISMATCH_MAX = Fraction(5, 100)


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M160 candidate: {c}')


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
def install_moving(prefix, member):
    """Inside the episode process, right after m121.install_comb. member None = off. Records <prefix>.contact.json (M155's record; its `old` frames are the
    `body` arm's here) and <prefix>.moving.json."""
    import tti_fork_comb as fc
    import tti_fork_moving_laser as fm
    import tti_fork_swept as fs
    from native_rl import obs_tskill3 as t3
    from native_rl import torch_ppo
    comb, swept, bodies, lasers = fc.first_hit, fs.first_hit, fs.BodyHistory(), fm.LaserHistory()
    rec = {'member': member, 'observations': 0, 'with_moving_laser': 0, 'earlier_frames': 0}

    def body_arm(snapshot, history, horizon=fc.HORIZON, actions=None, tele=True):
        old, info = comb(snapshot, history, horizon=horizon, actions=actions, tele=tele)
        bodies.push(snapshot)
        return swept(snapshot, history, bodies, old=old, horizon=horizon, actions=actions)[0], info

    def with_lasers(snapshot, history, _bodies, old=None, horizon=fc.HORIZON, actions=None):
        rec['observations'] += 1
        if member is None:
            return old, {'n_bodies': 0}
        lasers.push(snapshot)
        st, _ = snapshot
        paths = t3.player_paths(st.player.position.x, st.player.position.y, horizon)
        hit, n = fm.moving_hits(paths if actions is None else paths[list(actions)], snapshot, lasers, member)
        first = fc.combine(old, fs.first_of(hit))
        rec['with_moving_laser'] += int(n['n_moving'] > 0)
        rec['earlier_frames'] += int((first != old).sum())
        return first, {'n_bodies': 0}
    fc.first_hit, fs.first_hit = body_arm, with_lasers
    out = m155.install_contact(prefix, BODY)
    base = torch_ppo.TaiseiEnv

    class MovingEnv(base):
        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.moving.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = MovingEnv
    return out, rec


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
    """The first M160 CP1 measurement event must be 'succeeded' with metrics.cp1_unambiguous true (the preregistered self-continue), or be followed by an
    experiment_plan 'M160 Amendment A' citing it (supervisor)."""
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
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    """The paired seeds are replayed on purpose: every file that holds one under a seed-named key must belong to a task excused by name. Reads seed values
    only, and no file of M155's CP2."""
    import m72_s1_pickup_ppo as m72
    if (M155_OUT / 'cp2').exists():
        raise SystemExit('M160 step 0 runs before M155 CP2 is collected')
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m160_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix=m155.JOBS['cp2'])[0] if not f.startswith('m160-')]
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
                                GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_A, USED=USED,
                                IDENTITIES={'off_s5n': IDENTITY}, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
                                WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                                committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    """Point M139's eval driver (hence M112's module names) at M160, after M155's own import-time bind."""
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M155's child with install_moving in the place of install_contact."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M160: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M160: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M160 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m150.install_db(a.out_prefix, True)
    m121.install_comb(a.out_prefix, True)
    install_moving(a.out_prefix, MEMBER if who_of_arm(a.cand) == ARM else None)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M160 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not cp2_open(evs):
        sys.exit('M160 CP2 needs an unambiguous M160 CP1 event (or Amendment A)')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard))


# ------------------------------------------------------------------ load
def check_moving(r, member, contact):
    """Pure (tested). The moving-laser record against the contact record -> list of failures."""
    bad = []
    if r['member'] != member or int(r['observations']) != int(contact['observations']) or int(r['earlier_frames']) != int(contact['earlier_frames']):
        bad.append('header')
    if member is None and (contact['changed'] or contact['row_differs'] or r['earlier_frames'] or r['with_moving_laser']):
        bad.append('the disabled layer changed something')
    return bad


def load_own(out_dir, cp, g, who=ARM, parents=PARENTS, seeds=None):
    """M155's loader (M112 + comb record + model sha + death-bomb record + contact record) under this task's names, then the moving-laser record."""
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    if eps is None:
        return None
    eps = m155.with_contact(m150.with_db(eps, m150.ARM), BODY)
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.moving.json").read_text())
        bad = check_moving(r, MEMBER if who == ARM else None, x['contact'])
        if bad:
            raise RuntimeError(f"moving-laser record integrity failure in {x['prefix']}: {bad}")
        x['moving'] = r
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


def report(eps, g):
    return {**m155.report(eps, g), 'stock_at_real_losses': stock_at_losses(eps)}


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
    out = {'member': MEMBER, 'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ,
           'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=160)}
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


SHOW = ('verdict', 'member', 'rule', 'genuine_clears', 'per_lineage', 'seed_paired', 'integrity', 'decisions', 'replays', 'replay_decisions',
        'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/<cp>; CP2: replay each row's lowest-seed ARM clear in a fresh process; write <cp>.json."""
    m93, od, rdec = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), 0
    if a.cp == 'cp2' and m155_final(m112._events()) is None:
        sys.exit('M160 CP2 needs the M155 result event first (its REF)')
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2')
        if 'replays' not in r0:
            sys.exit('M160 CP2 episodes incomplete')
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


def laser_check(out_dir=None):
    """The step-0 measurement: 24 passing replays + the members' gate (m160_laser_check.py)."""
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    eps = [json.loads(f.read_text()) for f in sorted((d / 'laser').glob('*/*.json'))]
    mem = json.loads((d / 'members.json').read_text())['summary']
    return {'episodes': len(eps), 'all_pass': all(x['pass'] for x in eps), 'decisions': sum(x['decisions'] for x in eps), 'gate': mem['gate'], 'recall': mem['recall']['all'],
            'rows': mem['rows'], 'ok': len(eps) == 24 and all(x['pass'] for x in eps) and mem['gate']['pass'] and mem['gate']['chosen'] == MEMBER}


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m155.PIN, 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in ('m160_moving_lasers.py', 'm160_laser_check.py', 'tti_fork_moving_laser.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library), 'member': MEMBER,
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_recount': ref_recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners(), 'laser_check': laser_check(a.out_dir),
           'm155_cp2_unread': m155_final(m112._events()) is None and not (M155_OUT / 'cp2').exists()}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'ref_recount': all(x['episodes'] == 3 * len(cp_seeds(g, 'cp1')) and x['genuine_clears'] == x['reported_clears'] == REF_CLEARS.get(g, x['genuine_clears'])
                                        for g, x in res['ref_recount'].items()),
                     'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values()),
                     'laser_check': res['laser_check']['ok'], 'm155_cp2_unread': res['m155_cp2_unread']}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'laser_check', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M160 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT - laser_decisions(a.out_dir)), []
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
                              'anatomy': m150.anatomy([ep]), 'mechanism': m155.mechanism([ep]), 'moving': ep['moving'],
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = used_before(a.out_dir, 'cp1')
    res['pass'] = bool(res['identity']['pass'] and all(x['difficulty_ok'] and x['stage_ok'] and x['mechanism']['changed_outputs'] > 0
                                                       and not x['anatomy']['db_bad'] and x['moving']['with_moving_laser'] > 0 for x in res['pipeline'].values())
                       and res['decisions'] <= CHECKS_LIMIT and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def laser_decisions(out_dir):
    """The 24 replays + the four replays of a first start that a path bug stopped before they wrote their results (checks/plumbing.json)."""
    d = pathlib.Path(out_dir) / 'checks'
    return sum(json.loads(f.read_text())['decisions'] for f in (d / 'laser').glob('*/*.json')) + json.loads((d / 'plumbing.json').read_text())['decisions']


def used_before(out_dir, cp):
    return m150.used_before(out_dir, cp) + laser_decisions(out_dir)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m160-cp1', 'm160-cp2'):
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
    if a.mode in ('m160-cp1', 'm160-cp2'):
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
