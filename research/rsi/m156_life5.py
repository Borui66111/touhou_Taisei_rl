#!/usr/bin/env python3
"""M156 (lane A, single run, eval only): take the free life on Stage 5.

Brief claude/taisei-rsi-worker-brief-20261216-g.md, lane A 3 (supervisor Cycle 111).
H156: a full extra LIFE falls in every Stage 5 episode (M154: frame 3,936 on S5N, 13 of 15 lost). Walking under it when the shield sees no danger adds a
life and a refilled stock of 3 Bombs, and so raises genuine clears on Stage 5.

THIN WRAPPER over the pinned M150 driver (m150_death_bomb.py 3cf50043..., which pins m145 and through it m144 / m143 / m139 / fresh_eval_common).
SHORT-143 plays in the M121 ARM stack with the death-bomb rule on (M150's DB arm). One layer is added after M121's install_comb (install_life5): the
rule LIFE5 of life5_layer.py (its docstring is the rule). It reads the agent's own observation (obs['items'], the LIFE type only) and the frames of
the active shield (tti_fork_comb, pinned). No frame, place or stage is hard-coded. Bomb rules, shield and policy are unchanged.
  REF = M150's / M151's committed DB episodes (the layer off). ARM = LIFE5 on.
STEP 0: pins; model gates; seed scan; REF recount 42 / 28 / 3 / 2; the item on S5E, S5H and S5L (first 4,400 frames of one committed episode each);
  rule off = one committed episode exact; MECHANISM GATE on 48 pairs of short episodes (S5E 175300-175303, S5N 175310-175313, S5H 175320-175323, S5L
  175330-175333, x 3 lineages, cap 4,400, rule on and off): the life is collected in >= 60 % of the ARM episodes in which the item appears with the player alive,
  AND hits before frame 4,400 at most +0.25 per episode over rule off. Fail -> stop.
TEST = final (ARM only, 192 pairs, 30k): S5E 185000-185015, S5N 185100-185115 (REF M150 DB), S5H 186000-186015, S5L 186200-186215 (REF M151);
  REF = 42 + 28 + 3 + 2 = 75 of 192. No dev seed, no sealed seed.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the
  mean-value ratio. SUPPORTED iff D >= +14 AND R >= 1.04 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays
  digest-equal. FALSIFIED iff D <= +2 or R < 1.00. Else INDETERMINATE. An episode equals its REF episode up to the first changed action; > 5 % mismatches =
  integrity failure (then not SUPPORTED).
  Report: D without S5N 185100-185104 (the seeds on which the item was found), the share collected, hits while seeking.
BUDGET: <= 4M decisions, hard 5M. A shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a stop makes
  the test INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay / look (children), m156-gate (runner entry: the 96 short episodes, before the preregistration), step0, m156-cp1 (runner entry,
  --shard i), shard-stops, collect, recompute, seed-scan.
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
            raise SystemExit(f'M156: the pinned {f} differs')


check_pins()
import m150_death_bomb as m150  # noqa: E402  (pinned)

m145, m144, fec, e9 = m150.m145, m150.m144, m150.fec, m150.e9
m112, m115, m121, m136, m104, m98, tsb = m150.m112, m150.m115, m150.m121, m150.m136, m150.m104, m150.m98, m150.tsb
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M156', 'M156 preregistration', 'M156 CP1', 'M156 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm156_life5_20261216'
M150_OUT = m150.OUT_DIR                                                       # before bind(): M150's own evidence directory
RESULTS, PARENTS, BOMB = m150.RESULTS, list(m150.PARENTS), m150.BOMB
DB = m150.ARM                                                                 # M150's key for "death-bomb rule on": true for every M156 episode
REF, ARM = 'ref', 'life5'
WHO = (REF, ARM)
CAP30, SHORT_CAP = m150.CAP30, 4400
ROWS = GROUPS = ('s5e', 's5n', 's5h', 's5l')
SEEDS = {'s5e': list(range(185000, 185016)), 's5n': list(range(185100, 185116)), 's5h': list(range(186000, 186016)), 's5l': list(range(186200, 186216))}
SD = {'s5e': (5, 1, CAP30), 's5n': (5, 2, CAP30), 's5h': (5, 3, CAP30), 's5l': (5, 4, CAP30)}
STAGES = {g: (*SD[g], SEEDS[g]) for g in ROWS}
PIPE_SEEDS = {'s5e': list(range(175300, 175304)), 's5n': list(range(175310, 175314)), 's5h': list(range(175320, 175324)), 's5l': list(range(175330, 175334))}
SCAN_BLOCKS = ((175300, 175333), (175950, 175959))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 175223), (175900, 175949), (175990, 178575), (178600, 178615), (179000, 181999), (183000, 187499), (42152, 42167),
        (43000, 43099)]
PREFIX = {REF: 'm156_db_short143_of_', ARM: 'm156_life5_short143_of_'}
# row -> (checkpoint, results job, task, candidate prefix) of the committed DB episodes
REF_SRC = {**{g: ('cp2', 'm150-cp2-20261216', 'M150', m150.ARM_PREFIX) for g in ('s5e', 's5n')},
           **{g: ('cp1', 'm151-cp1-20261216', 'M151', 'm151_db_short143_of_') for g in ('s5h', 's5l')}}
REF_CLEARS = {'s5e': 42, 's5n': 28, 's5h': 3, 's5l': 2}                       # brief
SEED_OWNERS = {'s5e': {'M150', 'M154'}, 's5n': {'M150', 'M152', 'M154', 'M155'}, 's5h': {'M151'}, 's5l': {'M151'}}
FOUND_ON = ('s5n', range(185100, 185105))                                     # the seeds on which M154 found the item
P0 = 48600
CHECKS_LIMIT, SHARDS = 500_000, {'cp1': 6, 'gate': 4}
BUDGET, TOTAL_HARD_STOP = 4_000_000, 5_000_000
JOBS = {'cp1': 'm156-cp1-20261216', 'gate': 'm156-gate-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-g)
MIN_D, MIN_R, FALS_D, FALS_R = 14, Fraction(104, 100), 2, Fraction(1)
MISMATCH_MAX, GATE_COLLECTED, GATE_HITS = Fraction(5, 100), Fraction(60, 100), Fraction(1, 4)


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
IDENTITY = (cand(P0, REF), *SD['s5n'][:2], 185100)                            # the lowest committed S5N seed of 48600; made on an Intel runner
IDENTITIES = {'ref_s5n': IDENTITY}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M156 candidate: {c}')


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
def install_life5(prefix, enabled):
    """Inside the episode process, right after m121.install_comb: one more guard subclass that applies life5_layer.choose to the shield's output, and an env
    subclass that logs the LIFE items and the lives. Record <prefix>.life5.json."""
    import life5_layer as ll
    import tti_fork_comb as fc
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    rec = {'enabled': bool(enabled), 'observations': 0, 'decisions': 0, 'changed': [], 'seek': [], 'reasons': {}, 'items': []}
    pinned, frames = fc.first_hit, {}

    def first_hit(*args, **kw):
        first, info = pinned(*args, **kw)
        frames[rec['observations']] = [int(v) for v in first]
        rec['observations'] += 1
        frames.pop(rec['observations'] - 8, None)
        return first, info
    fc.first_hit = first_hit
    prev = m93.ExtGuard

    class Life5Guard(prev):
        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            i, a = rec['decisions'], super().__call__(obs, move)
            rec['decisions'] += 1
            row = self.rows[-1]
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])[0].tolist()
            b, why = ll.choose(obs, move, frames[i], lg)
            if b is None:
                if why != 'no item':
                    rec['reasons'][why] = rec['reasons'].get(why, 0) + 1
                return a
            if int(a) != int(move) or row[2]:
                raise RuntimeError('life5: the shield acted although it predicts no hit for the policy action (fail closed)')
            rec['seek'].append(i)
            if b != int(a):
                rec['changed'].append([i, int(a), int(b)])
                if rec['enabled']:
                    self.rows[-1] = [int(move), int(b), 1, row[3], None, 0]
                    return int(b)
            return a
    m93.ExtGuard = Life5Guard
    base = torch_ppo.TaiseiEnv

    class Life5Env(base):
        steps = 0

        def step(self, action):
            before, i = self.prev, Life5Env.steps
            out = super().step(action)
            Life5Env.steps += 1
            track_life_items(rec['items'], i, before, self.prev)
            return out

        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.life5.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Life5Env
    return rec


def track_life_items(log, i, before, after):
    """Measurement only (tested). One entry per LIFE item: [spawn id, first step, x, y, player alive then, last step, collected]. Collected = it vanished in a
    step in which the lives counter rose."""
    def lives(s):
        return {int(z.spawn_id): (z.position.x, z.position.y) for z in s[1]['items'] if int(z.item_type) == 10}
    a, b = lives(before), lives(after)
    known = {q[0]: q for q in log}
    for k, (x, y) in b.items():
        if k not in known:
            log.append([k, i, round(x, 1), round(y, 1), int(bool(after[0].player.alive)), None, None])
            known[k] = log[-1]
    gone = [k for k in a if k not in b]
    up = int(after[0].player.lives) - int(before[0].player.lives)
    for n, k in enumerate(gone):
        known.setdefault(k, [k, i, *a[k], 1, None, None])[5:7] = [i, int(n < up)]


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c):
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][ARM]} for g in ROWS}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][ARM]} for g in ROWS}, ROWS)


def final_rule(v, c, all_genuine, replays_ok, integrity_ok):
    m = measures(v, c)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': f'D <= {FALS_D} or R < 1'}}


def gate_rule(pairs):
    """pairs = [{'appeared_alive', 'collected', 'hits_on', 'hits_off'}] of the short episodes -> the mechanism gate."""
    ap = [x for x in pairs if x['appeared_alive']]
    share = Fraction(sum(x['collected'] for x in ap), len(ap)) if ap else Fraction(0)
    extra = Fraction(sum(x['hits_on'] - x['hits_off'] for x in pairs), len(pairs))
    return {'pairs': len(pairs), 'appeared_with_player_alive': len(ap), 'collected': sum(x['collected'] for x in ap), 'collected_share': share,
            'extra_hits_per_episode': extra, 'collected_ok': share >= GATE_COLLECTED, 'hits_ok': extra <= GATE_HITS,
            'pass': bool(ap) and share >= GATE_COLLECTED and extra <= GATE_HITS}


# ------------------------------------------------------------------ queue and budget (tested)
def cp_seeds(g, cp):
    if cp != 'cp1':
        raise ValueError('M156 has one test')
    return SEEDS[g]


def run_specs():
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index (mix of rows and lineages)."""
    per = [(g, p) for p in PARENTS for g in ROWS]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(i + k) % len(per)]
            out.append((g, cand(p, ARM), STAGES[g][0], STAGES[g][1], SEEDS[g][i], False, epw(g)))
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS['cp1']))


def shard_stops(used):
    reserve = sum(epw(g) for g in ROWS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS['cp1']
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS['cp1'])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and not a.check
    if a.check:
        return seed in PIPE_SEEDS[g]                                          # short episodes, both arms
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and w == ARM and seed in SEEDS[g]


NOT_SEED = {}                                                                  # 178592 in the ledger is a decision count; it lies outside the blocks


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    """The CP1 seeds are replayed on purpose: every file that holds one under a seed-named key must belong to a task excused by name. Reads seed
    values only."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m156_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m156-')[0]]
    out = {}
    for g in ROWS:
        sd, by = set(SEEDS[g]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'excused_tasks': sorted(SEED_OWNERS[g]), 'hits_by_task': by, 'ok': set(by) <= SEED_OWNERS[g]}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE={g: x[0] for g, x in PIPE_SEEDS.items()}, PIPELINE_SEEDS=sorted(s for x in PIPE_SEEDS.values() for s in x),
              SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_A, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0,
              CP1_JOB_STOP=0, CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M156, after M150's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M156: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M150's DB child (same calls in the same order, rule always on) + install_life5 after install_comb."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M156: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M156: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M156 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m150.install_db(a.out_prefix, True)
    m121.install_comb(a.out_prefix, True)
    install_life5(a.out_prefix, who_of_arm(a.cand) == ARM)
    if a.check:                                                               # short episodes of the mechanism gate
        sys.modules['m93_shield_sweep'].CAP = SHORT_CAP
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M156 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS['cp1']), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load
def check_life5(r, who, rows):
    """Pure (tested). The rule's record against the episode's own guard rows -> list of failures."""
    bad, n = [], len(rows)
    if r['enabled'] != (who == ARM) or int(r['decisions']) != n or int(r['observations']) != n + 1:
        bad.append('header')
    if not {int(q[0]) for q in r['changed']} <= {int(i) for i in r['seek']}:
        bad.append('changed outside the rule')
    if any(not 0 <= int(i) < n or (int(rows[int(i)][1]) != (int(b) if who == ARM else int(a))) or int(rows[int(i)][0]) != int(a) for i, a, b in r['changed']):
        bad.append('changed decisions do not match the guard rows')
    return bad


def with_life5(eps, who):
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.life5.json").read_text())
        bad = check_life5(r, who, m150._rows(x, 'shield'))
        if bad:
            raise RuntimeError(f"life5-record integrity failure in {x['prefix']}: {bad}")
        x['arm'], x['life5'] = who, r
    return eps


def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M150's loader (M112 + comb record + model sha + death-bomb record) under this task's names, then the LIFE5 record."""
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    return None if eps is None else with_life5(m150.with_db(eps, DB), who)


_MANIFEST_OK = set()


def load_ref(g, seeds, results=RESULTS, parents=PARENTS):
    """Committed DB episodes of M150 CP2 / M151, each from the one runner shard that delivered it; manifests checked."""
    cp, job, task, pre = REF_SRC[g]
    out, dirs = [], sorted(x for x in (pathlib.Path(results) / job).iterdir() if x.is_dir())
    for p in parents:
        c, got = f'{pre}{p}', {}
        for d in dirs:
            for x in seeds:
                if (d / cp / g / c / BOMB / f'{x}.json').exists():
                    if x in got:
                        raise RuntimeError(f'{task} {g} {c} {x} delivered twice')
                    got[x] = d
        if sorted(got) != sorted(seeds):
            raise RuntimeError(f'{task} REF episodes missing: {g} {c}')
        for d in sorted(set(got.values())):
            if d not in _MANIFEST_OK:
                bad = m115.check_manifest(d)
                if bad:
                    raise RuntimeError(f'{task} manifest mismatch in {d}: {bad[:3]}')
                _MANIFEST_OK.add(d)
            out += m150.with_db(m150._load(d, cp, g, task, [c], [x for x in seeds if got[x] == d]), DB)
    for x in out:
        x['arm'], x['life5'] = REF, None                                      # no such layer there, hence no record
    return out


# ------------------------------------------------------------------ integrity of the pairing
def prefix_equal(arm, ref):
    """No changed action: every field equal (M136's comparison incl. the comb record) and the same death-bomb record. Else equal up to the first changed
    action."""
    ch = arm['life5']['changed']
    if not ch:
        return all(m136.k2_identity_compare(arm['prefix'], ref['prefix']).values()) and arm['db'] == ref['db']
    i = int(ch[0][0])
    ta, tr_, sa, sr = (m150._rows(x, s) for s in ('trace', 'shield') for x in (arm, ref))

    def upto(x):
        return ([b for b in x['bomb']['bombs'] if int(b['step']) < i], [q for q in x['bomb']['life_losses'] if int(q['step']) < i],
                [q for q in x['bomb']['requests'] if int(q[0]) < i], [q for q in x['learned']['learned_nonzero'] if int(q[0]) <= i],
                [q for q in x['db']['requests'] if int(q) < i], [w for w in x['db']['window'] if int(w[0]) < i])
    return len(tr_) > i and ta[:i] == tr_[:i] and ta[i][1] == tr_[i][1] and ta[i][5] == tr_[i][5] and sa[:i] == sr[:i] \
        and int(sr[i][1]) == int(ch[0][1]) and upto(arm) == upto(ref)


def _key(x):
    return lineage_of(x['cand']), int(x['ep']['seed'])


def pairing(arm, ref):
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_changed_action': sum(not x['life5']['changed'] for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not prefix_equal(x, k[_key(x)])]}


# ------------------------------------------------------------------ report
def life_summary(eps):
    """Items and collection, per episode, from the LIFE5 records (ARM / rule-off short episodes only)."""
    out = {'episodes': len(eps), 'appeared': 0, 'appeared_with_player_alive': 0, 'collected': 0, 'first_seen': {}, 'seek_decisions': 0, 'changed_actions': 0,
           'hits_while_seeking': 0}
    for x in eps:
        r = x['life5']
        out['appeared'] += int(bool(r['items']))
        al = [q for q in r['items'] if q[4]]
        out['appeared_with_player_alive'] += int(bool(al))
        out['collected'] += int(any(q[6] for q in al))
        for q in r['items']:
            k = f'{q[1]}@{round(q[2])},{round(q[3])}'
            out['first_seen'][k] = out['first_seen'].get(k, 0) + 1
        seek = {int(i) for i in r['seek']}
        out['seek_decisions'] += len(seek)
        out['changed_actions'] += len(r['changed'])
        out['hits_while_seeking'] += sum(int(h['step']) in seek for h in x['bomb']['life_losses'])
    return out


def mechanism(eps):
    """Hits, real life losses, Bombs and lives left, with the LIFE items where logged."""
    n = len(eps)
    out = {'episodes': n, 'hits': 0, 'real_losses': 0, 'proactive_confirmed': 0, 'death_bombs': 0, 'alive_at_cap': 0}
    for x in eps:
        for b in x['bomb']['bombs']:
            if int(b['bombs_used_delta']) > 0:
                out['proactive_confirmed' if b['alive'][0] else 'death_bombs'] += 1
        hs = m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs'])
        out['hits'] += len(hs)
        out['real_losses'] += sum(not h['saved'] for h in hs)
        out['alive_at_cap'] += int(not x['ep']['report'].get('cleared') and int(x['obs']['final']['game_over']) == 0)
    out['per_episode'] = {k: round(out[k] / n, 3) for k in ('hits', 'real_losses', 'proactive_confirmed', 'death_bombs')}
    if all(x['life5'] for x in eps):
        out['life'] = life_summary(eps)
    return out


def report(eps, g):
    return {**m150.report(eps, g), 'mechanism_m156': mechanism(eps)}


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, pair, per = {}, {}, {}, {}, {}, {}, {}
    gen = stage_ok = db_ok = True
    for g in ROWS:
        arm = load_own(out_dir, 'cp1', g, ARM)
        if arm is None:
            return {'verdict': 'INCOMPLETE'}
        by = {REF: load_ref(g, SEEDS[g]), ARM: arm}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        db_ok = db_ok and not any(rep[g][w]['anatomy']['db_bad'] for w in by)
        pair[g], pr[g] = pairing(by[ARM], by[REF]), m144.paired(o[ARM], o[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok, 'ok': bool(db_ok and bad <= MISMATCH_MAX * n)}
    rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS}
    out = {'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ, 'replays': rr,
           'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_without_the_seeds_the_item_was_found_on': sum(d for g in ROWS for x, d in boot[g].items() if not (g == FOUND_ON[0] and x in FOUND_ON[1])),
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=156)}
    out['rule'] = final_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok'])
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


SHOW = ('verdict', 'rule', 'genuine_clears', 'per_lineage', 'seed_paired', 'integrity', 'decisions', 'replays', 'replay_decisions',
        'D_without_the_seeds_the_item_was_found_on', 'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay each row's lowest-seed ARM clear in a fresh process; write cp1.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M156 episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{ARM}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'cp1' / g / cand(p, ARM) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_look(a):
    """Open-loop replay of the first 4,400 frames of one committed episode: which LIFE items appear, and does the agent's own observation hold them?"""
    import life5_layer as ll
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = pathlib.Path(a.episode_prefix)
    ep, trace = json.loads(pathlib.Path(f'{pre}.json').read_text()), m98.read_gz(f'{pre}.trace.jsonl.gz')[:SHORT_CAP]
    bs, log, in_obs = set(json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())['bomb_steps']), [], 0
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False,
                    max_frames=int(ep['cap']), **REWARD_PRESETS['v2.1'])
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=int(ep['seed']))
        for i, row in enumerate(trace):
            before = env.prev
            obs, _, term, trunc, _ = env.step((int(row[0]), 1 if i in bs else 0))
            track_life_items(log, i, before, env.prev)
            in_obs += int(bool(ll.life_items(obs)))
            if term or trunc:
                break
    res = {'episode': str(pre.relative_to(HERE)), 'seed': ep['seed'], 'steps': i + 1, 'decisions': i + 1, 'life_items': log, 'observations_with_the_item_on_screen': in_obs}
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


def ref_recount():
    out = {}
    for g in ROWS:
        eps = load_ref(g, SEEDS[g])
        r = report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value'], 'mechanism': r['mechanism_m156']}
    return out


def gate_specs():
    """[(group, cand, stage, diff, seed, dev, worst)]: rule on and off next to each other."""
    return [(g, cand(p, w), STAGES[g][0], STAGES[g][1], PIPE_SEEDS[g][i], False, SHORT_CAP + m98.EP_SLACK)
            for i in range(4) for g in ROWS for p in PARENTS for w in WHO]


def cmd_gate(a):
    """Runner entry: one shard of the 96 short episodes (check seeds, cap 4,400, no preregistration needed)."""
    m93 = m112.apply(ROWS[0], 'cp1')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs, orig = fec.shard_of(gate_specs(), a.shard, SHARDS['gate']), m93.episode_cmd
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    m93.episode_cmd = lambda *q, dev=False, **kw: orig(*q, check=True, **kw)
    return fec.run_shard(a, m93, specs, 'gate', int(a.shard))


def short_prefix(out, g, who, p, x):
    return pathlib.Path(out) / 'gate' / g / cand(p, who) / BOMB / str(x)


def load_short(out, g, who, p, x):
    pre = short_prefix(out, g, who, p, x)
    e, b = (json.loads(pathlib.Path(f'{pre}{s}').read_text()) for s in ('.json', '.bomb.json'))
    ep = {'prefix': pre, 'ep': e, 'bomb': b, 'cand': cand(p, who)}
    if e['cap'] != SHORT_CAP or e['seed'] != x or e['model_sha256'] != committed_model_sha(cand(p, who)) or e['difficulty_values'] != [STAGES[g][1]] \
            or e['guard_rows']['inconsistent']:
        raise RuntimeError(f'integrity failure in {pre}')
    return with_life5([ep], who)[0]


def gate_pairs(out):
    rows = {}
    for g in ROWS:
        for x in PIPE_SEEDS[g]:
            for p in PARENTS:
                on, off = load_short(out, g, ARM, p, x), load_short(out, g, REF, p, x)
                ch, ta, tr_ = on['life5']['changed'], m150._rows(on, 'trace'), m150._rows(off, 'trace')
                k = int(ch[0][0]) if ch else min(len(ta), len(tr_))
                al = [q for q in on['life5']['items'] if q[4]]
                rows.setdefault(g, []).append({
                    'lineage': p, 'seed': x, 'appeared_alive': bool(al), 'collected': any(q[6] for q in al), 'collected_off': any(q[6] for q in off['life5']['items']),
                    'hits_on': len(on['bomb']['life_losses']), 'hits_off': len(off['bomb']['life_losses']), 'items': on['life5']['items'],
                    'changed': len(ch), 'equal_up_to_first_change': ta[:k] == tr_[:k] and (bool(ch) or ta == tr_),
                    'hits_while_seeking': sum(int(h['step']) in set(on['life5']['seek']) for h in on['bomb']['life_losses'])})
    return rows


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in ('m156_life5.py', 'life5_layer.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_recount': ref_recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'ref_recount': all((x['episodes'], x['genuine_clears'], x['reported_clears']) == (48, REF_CLEARS[g], REF_CLEARS[g])
                                        for g, x in res['ref_recount'].items()),
                     'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M156 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    for g in ('s5e', 's5h', 's5l'):
        ref, pre = load_ref(g, SEEDS[g][:1], parents=[P0])[0], out / 'look' / g
        if not pathlib.Path(f'{pre}.json').exists():
            jobs.append(lambda g=g, ref=ref, pre=pre: ck.run(f'look_{g}', ME + ['look', '--library', a.library, '--resource-path', a.resource_path,
                                                                                 '--episode-prefix', str(ref['prefix']), '--out-prefix', str(pre)], pre, SHORT_CAP))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'look replays failed: {errs}')
    res['look'] = {g: json.loads((out / 'look' / f'{g}.json').read_text()) for g in ('s5e', 's5h', 's5l')}
    save()
    print(json.dumps(res['look']), flush=True)
    jobs, idp = [], out / 'identity' / 's5n' / IDENTITY[0] / BOMB / str(IDENTITY[3])

    def add(key, g, c, seed, pre, worst, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, worst))
    add('identity_ref_s5n', 's5n', IDENTITY[0], IDENTITY[3], idp, epw('s5n'), identity=True)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    ref = load_ref('s5n', [IDENTITY[3]], parents=[P0])[0]
    eq = m136.k2_identity_compare(idp, ref['prefix'])
    mine = load_own(out, 'identity', 's5n', REF, [P0], [IDENTITY[3]])[0]
    eq['db_record'] = mine['db'] == ref['db']
    res['identity'] = {'ref': str(ref['prefix'].relative_to(HERE)), 'equal': eq, 'decisions': mine['ep']['decisions'], 'would_have_changed': len(mine['life5']['changed']),
                       'pass': all(eq.values())}
    charged, res['gate_runners'] = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['gate'], 'gate', out / 'gate')
    if len(charged) != len(gate_specs()):
        sys.exit('gate episodes incomplete')
    res['gate_pairs'] = gate_pairs(out)
    allp = [x for v in res['gate_pairs'].values() for x in v]
    res['mechanism_gate'] = {**gate_rule(allp), 'per_row': {g: gate_rule(v) for g, v in res['gate_pairs'].items()}, 'prefix_equal': all(x['equal_up_to_first_change'] for x in allp),
                             'collected_with_the_rule_off': sum(x['collected_off'] for x in allp)}
    res['decisions'] = used_before(a.out_dir)
    res['pass'] = bool(res['identity']['pass'] and res['mechanism_gate']['pass'] and res['mechanism_gate']['prefix_equal'])
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'mechanism_gate')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir):
    gate = pathlib.Path(out_dir) / 'checks' / 'gate' / 'budget.json'             # checks: local children + the gate's runner shards
    return m150.used_before(out_dir, 'cp1') + sum(json.loads(gate.read_text())['charged'].values())


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('replay', 'look'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
            s.add_argument(f'--{k}', required=True)
    for name in ('m156-cp1', 'm156-gate'):
        m150.add_runner_args(sub.add_parser(name))
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--results-dir', default=str(RESULTS))
    for name in ('recompute', 'shard-stops'):
        sub.add_parser(name).add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired', 'integrity'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = {'block': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['block']['free'] and all(x['ok'] for x in r['ref_seed_owners'].values()) else 1
    return {'look': cmd_look, 'm156-gate': cmd_gate, 'm156-cp1': cmd_runner, 'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
