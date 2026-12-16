#!/usr/bin/env python3
"""M150 (lane B, LONG, eval only): use the Bomb that is still in stock when the player is hit (death-bomb rule).

Brief claude/taisei-rsi-worker-brief-20261216-d.md, lane B 1 (supervisor Cycle 107).
H150: in the current best stack, requesting a Bomb at the first decision after a hit, whenever the game allows one, turns many life
losses into Bombs and raises genuine clears on every row.

THIN WRAPPER over the pinned M145 driver (m145_short_fresh.py 23191890..., which pins m144 / m143 and through them m139 and fresh_eval_common).
SHORT-143 plays both arms in the M121 ARM stack (M139's ARM child: M112 harness + M104 stage observer + M112 learned-request layer +
m121.install_comb). One layer is added on top of the learned-request guard (install_db):
  DB RULE (fixed, no tuning): at a decision where the player is NOT alive AND death_timer > 0 (obs timing[1]; alive = obs skill_state[0]) AND
  torch_ppo.skill_action_mask(obs) allows a Bomb AND no other layer has a Bomb pending -> request a Bomb. Movement, shield, M98 rule and
  learned Bomb head are unchanged. If the game refuses, the rule asks again at the next decision while the conditions hold. It reads the
  policy's own observation only: no oracle, no hidden state.
  * ARM = DB (rule on). REF = the same child with the layer installed but disabled (it only logs what it would have asked for).
ROWS (deterministic, wall mask on, Bombs allowed; three lineages). Caps 20k; Stages 5 / 6 30k.
  CP1, 192 pairs, DB played here, REF = the committed M145 ARM episodes: S3H 169200-169215, S4H 169300-169315, S4N 168000-168015, S3L 180200-180215.
  CP2 = final, 552 pairs: the other 16 M145 seeds of these rows (192; DB only); S2L 175000-175023, S2H 175100-175123, S4L 175200-175223 (216; DB only,
  REF = lane A's committed M148 COMB episodes, read only once M148's result event is in the ledger); NEW seeds, both arms: S5E 185000-185015,
  S5N 185100-185115, S6E 185200-185215 (144). Pipelines 185990-185999. No dev seed, no sealed seed.
STEP 0 (<= 200,000): pins; model gates; seed scan; REF recount 51 / 39 / 79 / 32 of 96 and the share of real life losses with a Bomb in stock;
  wrapper disabled = one committed M145 episode exact; two DB pipelines with an accepted death-bomb + replays; cause of the refused requests.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = DB - REF genuine clears; R = mean over the rows of the
  mean-value ratio.
  CP1: PASS iff D >= +24 AND R >= 1.08 AND every clear genuine (self-continue). FALSIFIED (final) iff D <= +4 OR R < 1.02. Anything else, or an
  integrity failure -> stop this task.
  INTEGRITY: every accepted death-bomb is confirmed natively; an episode with no DB request equals its REF episode exactly, one with a request
  equals it up to the first request; more than 5 % mismatches = integrity failure.
  CP2: SUPPORTED iff D >= +60 of 552 AND R >= 1.08 AND every clear genuine AND the lowest-seed DB clear of each row with a clear replays
  digest-equal. FALSIFIED iff D <= +15 OR R < 1.02. Else INDETERMINATE. Row claims (CP1 and CP2 together): DB holds a row iff its D >= 10 % of
  the row's pairs AND its ratio >= 1.03. S6E first capability iff DB >= 3/48 genuine.
BUDGET: <= 17M decisions, hard 20M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a
  stop makes the checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m150-cp1 / m150-cp2 (runner entries, --shard i), shard-stops, collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M145_SHA256 = '2319189039a563304fcbeeedea40980a01400a6c14820413220bf08a5db57247'


def check_pins():
    if hashlib.sha256((HERE / 'm145_short_fresh.py').read_bytes()).hexdigest() != M145_SHA256:
        raise SystemExit('M150: the pinned m145_short_fresh.py differs')


check_pins()
import m145_short_fresh as m145  # noqa: E402  (pinned; pins m144 / m143 and through them m139 / fresh_eval_common)

m144, fec, e9, tr = m145.m144, m145.fec, m145.e9, m145.tr
m112, m115, m121, m136, m104, m98 = m144.m112, m144.m115, m144.m121, m144.m136, m144.m104, m144.m98
tsb = m112.tsb
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M150', 'M150 preregistration', 'M150 CP1', 'M150 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm150_death_bomb_20261216'
RESULTS, PARENTS, BOMB = m144.RESULTS, list(m144.PARENTS), m144.BOMB
REF, ARM, WHO = m144.REF, m144.ARM, m144.WHO                                  # ARM = DB
CAP20, CAP30 = m144.CAP20, m144.CAP30
OLD_ROWS, COMB_ROWS, NEW_ROWS = ('s3h', 's4h', 's4n', 's3l'), ('s2l', 's2h', 's4l'), ('s5e', 's5n', 's6e')
CP1_ROWS, ROWS = OLD_ROWS, OLD_ROWS + COMB_ROWS + NEW_ROWS
GROUPS = ROWS
STAGES = {**{g: m144.STAGES[g] for g in OLD_ROWS},
          's2l': (2, 4, CAP20, list(range(175000, 175024))), 's2h': (2, 3, CAP20, list(range(175100, 175124))),
          's4l': (4, 4, CAP20, list(range(175200, 175224))), 's5e': (5, 1, CAP30, list(range(185000, 185016))),
          's5n': (5, 2, CAP30, list(range(185100, 185116))), 's6e': (6, 1, CAP30, list(range(185200, 185216)))}
CP1_N = 16
PIPE = {'s2h': 185990, 's5n': 185991}
SCAN_BLOCKS = ((185000, 185299), (185990, 185999))
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 181999), (183000, 184999), (186000, 186399), (42152, 42167), (43000, 43099)]
ARM_PREFIX, REF_PREFIX = 'm150_db_short143_of_', 'm150_ref_short143_of_'
# committed REF episodes: row -> (results job, task, checkpoint dir, candidate prefix)
REF_SRC = {**{g: ('m145-cp1-20261216', 'M145', 'cp1', m145.ARM_PREFIX) for g in OLD_ROWS},
           **{g: ('m148-cp1-20261216', 'M148', 'cp1', 'm148_short143comb_of_') for g in COMB_ROWS}}
REF_CLEARS = {'s3h': 51, 's4h': 39, 's4n': 79, 's3l': 32}                     # T-20261128-479 / brief
SEED_OWNERS = {'s3h': {'M141', 'M144', 'M145', 'M146', 'M148', 'M149'}, 's4h': {'M141', 'M144', 'M145', 'M148', 'M149'},
               's4n': {'M140', 'M144', 'M145', 'M148'}, 's3l': {'M142', 'M144', 'M145', 'M146', 'M148', 'M149'}}
P0 = 48600
CHECKS_LIMIT, SHARDS = 200_000, {'cp1': 12, 'cp2': 18}
BUDGET, TOTAL_HARD_STOP = 17_000_000, 20_000_000
JOBS = {'cp1': 'm150-cp1-20261216', 'cp2': 'm150-cp2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
WINDOW = 12                                                                   # native death-bomb window (frames)
# criteria (brief 2026-12-16-d)
CP1_D, CP1_R, CP1_FALS_D, FALS_R = 24, Fraction(108, 100), 4, Fraction(102, 100)
CP2_D, CP2_R, CP2_FALS_D = 60, Fraction(108, 100), 15
ROW_SHARE, ROW_R, S6E_FIRST, MISMATCH_MAX = Fraction(1, 10), Fraction(103, 100), 3, Fraction(5, 100)


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
ID_SRC = RESULTS / 'm145-cp1-20261216'
IDENTITY = (cand(P0, REF), *STAGES['s3h'][:2], 169200)                        # three hits with two Bombs in stock: the layer logs, never acts
IDENTITIES = {'ref_s3h': IDENTITY}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M150 candidate: {c}')


def model_path(c):
    who_of_arm(c)
    return tr.model_file(lineage_of(c), tr.SHORT)


def committed_model_sha(c):
    who_of_arm(c)
    return m145.committed_model_sha(m145.cand(lineage_of(c), m145.ARM))       # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ the rule (pure; tested)
def db_rule(alive, death_timer, bomb_allowed, pending):
    return (not bool(alive)) and float(death_timer) > 0 and bool(bomb_allowed) and not bool(pending)


def install_db(prefix, enabled):
    """Inside the episode process, after m112.install_learned: one more BombGuard subclass + its record <prefix>.db.json."""
    from native_rl import torch_ppo
    rec = {'enabled': bool(enabled), 'decisions': 0, 'window': [], 'requests': []}
    prev = tsb.BombGuard

    class DeathBombGuard(prev):
        def __call__(self, obs, move):
            a = super().__call__(obs, move)
            st, i = self.state, self.state.decisions - 1
            rec['decisions'] += 1
            alive, timer = obs['skill_state'][0], obs['timing'][1]
            if not bool(alive) and float(timer) > 0:
                allowed = bool(torch_ppo.skill_action_mask(obs)[1])
                rec['window'].append([i, int(round(float(timer) * 120)), tsb.obs_stock(obs), int(allowed), int(bool(st.pending))])
                if db_rule(alive, timer, allowed, st.pending):
                    rec['requests'].append(i)
                    if rec['enabled']:
                        st.pending = True
            return a
    tsb.BombGuard = DeathBombGuard
    orig = tsb.make_bomb_env

    def make_bomb_env(base, state, out_path, force_step=None):
        cls = orig(base, state, out_path, force_step)

        class DbRecordEnv(cls):
            def __exit__(self, *exc):
                r = super().__exit__(*exc)
                pathlib.Path(f'{prefix}.db.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
                return r
        return DbRecordEnv
    tsb.make_bomb_env = make_bomb_env
    return rec


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(v, c, all_genuine, integrity_ok):
    m = m144.measures(v, c, CP1_ROWS)
    if not (all_genuine and integrity_ok):
        o = 'INTEGRITY_STOP'
    elif m['D'] <= CP1_FALS_D or m['R'] < FALS_R:
        o = 'FALSIFIED'
    elif m['D'] >= CP1_D and m['R'] >= CP1_R:
        o = 'PASS'
    else:
        o = 'BORDERLINE'
    return {**m, 'verdict': o, 'self_continue': o == 'PASS', 'all_reported_clears_genuine': bool(all_genuine), 'integrity_ok': bool(integrity_ok),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': f'D <= {CP1_FALS_D} or R < {float(FALS_R)}'}}


def cp2_rule(v, c, all_genuine, replays_ok, integrity_ok):
    m = m144.measures(v, c, ROWS)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= CP2_FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o,
            'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': f'D <= {CP2_FALS_D} or R < {float(FALS_R)}'}}


def row_claims(v, c):
    """Over the row's CP1 and CP2 episodes together."""
    out = {}
    for g in v:
        n, d, r = len(v[g][ARM]), int(c[g][ARM]) - int(c[g][REF]), e9.ratio(v[g][ARM], v[g][REF])
        out[g] = {'pairs': n, 'D': d, 'ratio': r, 'claim': 'DB_HOLDS' if d >= ROW_SHARE * n and r >= ROW_R else 'NOT_SHOWN'}
    return out


def hit_anatomy(life_losses, bombs):
    """Pure. One entry per hit (alive 1 -> 0): a hit is SAVED iff a Bomb requested while not alive is confirmed within the native window and leaves
    the player alive; every other hit is a real life loss. -> [{'step', 'stock', 'saved', 'bomb_step', 'cost'}]."""
    out = []
    for q in life_losses:
        i = int(q['step'])
        sv = [b for b in bombs if i < int(b['step']) <= i + WINDOW and not b['alive'][0] and b['alive'][1] and int(b['bombs_used_delta']) > 0]
        out.append({'step': i, 'stock': int(q['stock_before']), 'saved': bool(sv), 'bomb_step': int(sv[0]['step']) if sv else None,
                    'cost': [int(sv[0]['bombs_before']), int(sv[0]['bombs_after'])] if sv else None})
    return out


def expected_stock_after(n):
    return max(0, int(n) - 2)                                                 # 3 -> 1, 2 -> 0, 1 -> 0 (committed accidental death-bombs)


def db_bomb_ok(b):
    """An accepted death-bomb: confirmed natively, player alive afterwards, stock as expected."""
    return int(b['bombs_used_delta']) > 0 and b['alive'] == [False, True] and int(b['bombs_after']) == expected_stock_after(b['bombs_before'])


# ------------------------------------------------------------------ queue and budget (tested)
def cp_seeds(g, cp):
    s = STAGES[g][3]
    if g in OLD_ROWS:
        return s[:CP1_N] if cp == 'cp1' else s[CP1_N:]
    return [] if cp == 'cp1' else list(s)


def run_specs(cp):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index (mix of rows, arms and lineages)."""
    rows = [g for g in ROWS if cp_seeds(g, cp)]
    per = [(g, w, p) for p in PARENTS for g in rows for w in (WHO if g in NEW_ROWS else (ARM,))]
    out = []
    for i in range(max(len(cp_seeds(g, cp)) for g in rows)):
        for k in range(len(per)):
            g, w, p = per[(i + k) % len(per)]
            if i < len(cp_seeds(g, cp)):
                out.append((g, cand(p, w), STAGES[g][0], STAGES[g][1], cp_seeds(g, cp)[i], False, epw(g)))
    return out


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used):
    reserve = sum(epw(g) for g in ROWS) if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i), share) for i in range(SHARDS[cp])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve,
            'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def cp2_open(events):
    """The first M150 CP1 measurement event must be 'succeeded' with metrics.cp1_unambiguous true (the preregistered self-continue), or be followed
    by an experiment_plan 'M150 Amendment A' citing it (supervisor)."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            return (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
    return False


def m148_final(events):
    """M148's result event: the committed COMB episodes of S2L / S2H / S4L may be read only after it."""
    for e in events:
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith('M148') \
                and (e.get('metrics') or {}).get('task') == 'M148' and (e.get('metrics') or {}).get('verdict') in (
                    'SUPPORTED', 'FALSIFIED', 'INDETERMINATE'):
            return e['event_id']
    return None


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and not a.check
    if a.check:
        return seed == PIPE.get(g) and w == ARM and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None or (w == REF and g not in NEW_ROWS):
        return False
    return seed in cp_seeds(g, 'cp1') or (seed in cp_seeds(g, 'cp2') and cp2_open(evs))


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m150_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m150-')[0]]
    out = {}
    for g in OLD_ROWS:
        sd, by = set(STAGES[g][3]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'excused_tasks': sorted(SEED_OWNERS[g]), 'hits_by_task': by, 'ok': 'M145' in by and set(by) <= SEED_OWNERS[g]}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK,
              LANE_A=LANE_B, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0,
              CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M150, after M145's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M150: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M145's child (M139's ARM sequence, same calls in the same order) + install_db after the learned-request layer."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit(f'{e9.TASK_ID}: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit(f'{e9.TASK_ID}: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit(f'{e9.TASK_ID} episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    install_db(a.out_prefix, e9.who_of_arm(a.cand) == ARM)
    m121.install_comb(a.out_prefix, True)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(ROWS[0], 'cp1')
    evs = m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M150 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not cp2_open(evs):
        sys.exit('M150 CP2 needs an unambiguous M150 CP1 event (or Amendment A)')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard))


# ------------------------------------------------------------------ load
def _load(d, cp, g, task, cs, seeds):
    """M112's loader (all its integrity checks) on one row of one directory, under the playing task's id and names; then M144's comb-record and
    model-sha checks."""
    with m115.rebound(TASK_ID=task, GROUPS=(g,), ALL_CANDS=list(cs), STAGES={g: (*e9.STAGES[g][:3], list(seeds))},
                      DEV_SEEDS=list(seeds), who_of=lambda c: e9._PRISTINE['B89']):
        eps = m112.load(d, cp)
    return None if eps is None else m144._tag(eps[g], None, m144.COMB, m145.SHORT_SHA)


def with_db(eps, who):
    """Attach and check the death-bomb record: logged for every decision, requests = the window decisions the rule selects, each request executed
    iff the layer was enabled, and no executed Bomb without a known source."""
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.db.json").read_text())
        steps = {int(b['step']) for b in x['bomb']['bombs']}
        want = [w[0] for w in r['window'] if w[3] and not w[4]]
        if r['enabled'] != (who == ARM) or r['decisions'] != x['ep']['decisions'] or r['requests'] != want \
                or (who == ARM and not set(r['requests']) <= steps):
            raise RuntimeError(f"death-bomb record integrity failure in {x['prefix']}")
        x['who'], x['db'] = who, r
    return eps


def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    eps = _load(out_dir, cp, g, e9.TASK_ID, [e9.cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    return None if eps is None else with_db(eps, who)


_MANIFEST_OK = set()


def load_ref(g, seeds, results=RESULTS):
    """Committed REF episodes of one row, each from the one runner shard that delivered it (manifest checked). M148's only after its result."""
    job, task, cp, pre = REF_SRC[g]
    if task == 'M148' and m148_final(m112._events()) is None:
        raise RuntimeError('the M148 COMB episodes may be read only after the M148 result event')
    out, dirs = [], sorted(x for x in (pathlib.Path(results) / job).iterdir() if x.is_dir())
    for p in PARENTS:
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
            out += _load(d, cp, g, task, [c], [x for x in seeds if got[x] == d])
    for x in out:
        x['who'] = REF
    return out


def load_pair(out_dir, cp, g):
    arm = load_own(out_dir, cp, g, ARM)
    if arm is None:
        return None
    ref = load_own(out_dir, cp, g, REF) if g in NEW_ROWS else load_ref(g, cp_seeds(g, cp))
    return None if ref is None else {REF: ref, ARM: arm}


# ------------------------------------------------------------------ integrity of the pairing
def _rows(x, suf):
    return m98.read_gz(f"{x['prefix']}.{suf}.jsonl.gz")


def prefix_equal(arm, ref):
    """No DB request: every field equal (M136's comparison incl. the comb record). Else equal up to the first request: policy move, guard rows, alive
    and deaths columns, Bombs, hits and learned decisions."""
    req = arm['db']['requests']
    if not req:
        return all(m136.k2_identity_compare(arm['prefix'], ref['prefix']).values())
    i = int(req[0])
    ta, tr_, sa, sr = _rows(arm, 'trace'), _rows(ref, 'trace'), _rows(arm, 'shield'), _rows(ref, 'shield')

    def upto(x):
        return ([b for b in x['bomb']['bombs'] if int(b['step']) < i], [q for q in x['bomb']['life_losses'] if int(q['step']) < i],
                [q for q in x['learned']['learned_nonzero'] if int(q[0]) <= i])
    return len(tr_) > i and ta[:i] == tr_[:i] and ta[i][:4] == tr_[i][:4] and ta[i][5] == tr_[i][5] and sa[:i + 1] == sr[:i + 1] \
        and upto(arm) == upto(ref)


def pairing(arm, ref):
    k = {(lineage_of(x['cand']), int(x['ep']['seed'])): x for x in ref}
    if len(k) != len(arm) or set(k) != {(lineage_of(x['cand']), int(x['ep']['seed'])) for x in arm}:
        raise RuntimeError('unpaired episodes')
    bad = [f"{lineage_of(x['cand'])}/{x['ep']['seed']}" for x in arm if not prefix_equal(x, k[(lineage_of(x['cand']), int(x['ep']['seed']))])]
    return {'pairs': len(arm), 'without_request': sum(not x['db']['requests'] for x in arm), 'mismatches': bad}


# ------------------------------------------------------------------ report
def anatomy(eps):
    """Report only: hits, saved hits, real life losses and the share of them with a Bomb in stock, next hit, Bomb sources."""
    out = {'episodes': len(eps), 'hits': 0, 'saved': 0, 'real_losses': 0, 'real_losses_with_stock': 0, 'stock_cost': {}, 'deaths_counter': 0,
           'db_requests': 0, 'db_accepted': 0, 'db_refused': [], 'db_bad': [], 'confirmed_bombs': {'rule': 0, 'learned': 0, 'both': 0, 'db': 0},
           'window_bomb_not_allowed': 0, 'saved_then_hit_within_150': [], 'max_db_in_one_episode': 0}
    nxt_saved, nxt_real = [], []
    for x in eps:
        key = f"{lineage_of(x['cand'])}/{x['ep']['seed']}"
        hs = hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs'])
        for k, h in enumerate(hs):
            nx = hs[k + 1]['step'] - (h['bomb_step'] or h['step']) if k + 1 < len(hs) else None
            out['hits'] += 1
            if h['saved']:
                out['saved'] += 1
                c = f"{h['cost'][0]}->{h['cost'][1]}"
                out['stock_cost'][c] = out['stock_cost'].get(c, 0) + 1
                if nx is not None:
                    nxt_saved.append(nx)
                    if nx < 150:
                        out['saved_then_hit_within_150'].append([key, h['bomb_step'], nx])
            else:
                out['real_losses'] += 1
                out['real_losses_with_stock'] += int(h['stock'] > 0)
                if nx is not None:
                    nxt_real.append(nx)
        out['deaths_counter'] += int(x['ep']['report']['deaths'])
        db = set((x.get('db') or {}).get('requests', [])) if x['who'] == ARM else set()
        out['db_requests'] += len(db)
        out['window_bomb_not_allowed'] += sum(1 for w in (x.get('db') or {}).get('window', []) if w[2] > 0 and not w[3])
        tr_ = _rows(x, 'trace') if db else []
        n_ok, steps = 0, {int(b['step']) for b in x['bomb']['bombs']}
        for b in x['bomb']['bombs']:
            if int(b['step']) in db:
                j = int(b['step'])
                if int(b['bombs_used_delta']) <= 0:
                    out['db_refused'].append([key, j, b['bombs_before'], j - 1 in steps])      # last: key already held (the game needs a new press)
                    continue
                n_ok += 1
                if not db_bomb_ok(b) or (j + 1 < len(tr_) and tr_[j + 1][5] != tr_[j][5]):
                    out['db_bad'].append([key, j, b])
        out['db_accepted'] += n_ok
        out['confirmed_bombs']['db'] += n_ok
        out['max_db_in_one_episode'] = max(out['max_db_in_one_episode'], n_ok)
        for s, q in m112.bomb_sources(without_db(x)['bomb'], x['learned']).items():
            out['confirmed_bombs'][s] += q['confirmed']
    out['real_losses_with_stock_share'] = round(out['real_losses_with_stock'] / out['real_losses'], 4) if out['real_losses'] else None
    out['real_losses_per_episode'] = round(out['real_losses'] / len(eps), 4)
    out['frames_to_next_hit_median'] = {'after_saved': statistics.median(nxt_saved) if nxt_saved else None,
                                        'after_real_loss': statistics.median(nxt_real) if nxt_real else None}
    return out


def without_db(x):
    """The episode with the DB rule's Bombs taken out of the Bomb list, for the pinned reports (they know two sources only and fail closed)."""
    db = set(x['db']['requests']) if x['who'] == ARM else set()
    return x if not db else {**x, 'bomb': {**x['bomb'], 'bombs': [b for b in x['bomb']['bombs'] if int(b['step']) not in db]}}


def report(eps, g):
    """M144's report (its life-loss counts are HITS, saved or not) + the hit anatomy."""
    r = m144.report([without_db(x) for x in eps], g)
    return {**r, 'anatomy': anatomy(eps), 'note': "life-loss fields outside 'anatomy' count hits, saved ones included"}


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and e9.who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir, cp):
    out_dir = pathlib.Path(out_dir)
    rows = CP1_ROWS if cp == 'cp1' else ROWS
    rep, v, c, pr, boot, pair, per = {}, {}, {}, {}, {}, {}, {}
    gen = stage_ok = db_ok = True
    for g in rows:
        by = load_pair(out_dir, cp, g)
        if by is None:
            return {'verdict': 'INCOMPLETE'}
        pair[g] = pairing(by[ARM], by[REF])
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        db_ok = db_ok and not rep[g][ARM]['anatomy']['db_bad']
        pr[g] = m144.paired(o[ARM], o[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in cp_seeds(g, cp)}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok, 'ok': bool(db_ok and bad <= MISMATCH_MAX * n)}
    out = {'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ,
           'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=150)}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, c, gen and stage_ok, integ['ok'])
    else:
        prev = compute(out_dir, 'cp1')
        if 'rule' not in prev:
            return {'verdict': 'INCOMPLETE'}
        v2, c2, low = {}, {}, {}
        for g in rows:
            v2[g], c2[g] = {w: list(v[g][w]) for w in WHO}, dict(c[g])
            lows = [rep[g][ARM]['lowest_clear']]
            if g in CP1_ROWS:
                for w in WHO:
                    v2[g][w] += prev['values'][g][w]
                    c2[g][w] += prev['genuine_clears'][g][w]
                lows.append(prev['report'][g][ARM]['lowest_clear'])
            lows = [x for x in lows if x]
            low[g] = min(lows) if lows else None
        rr = {g: _replay(out_dir, g, low[g]) for g in rows}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok'])
        out['row_claims_cp1_and_cp2'] = row_claims(v2, c2)
        out['s6e_first_capability'] = {'genuine_clears_of_48': c['s6e'][ARM], 'ref': c['s6e'][REF],
                                       'verdict': 'SUPPORTED' if c['s6e'][ARM] >= S6E_FIRST and rr['s6e']['ok'] else 'NOT_SUPPORTED'}
    out['values'] = v
    out['verdict'] = out['rule']['verdict']
    b = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/<cp>; CP2: replay each row's lowest-seed DB clear in a fresh process; write <cp>.json."""
    m93, od, rdec = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), 0
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2')
        if 'replays' not in r0:
            sys.exit('M150 CP2 episodes incomplete')
        for g, r in r0['replays'].items():
            rd = od / f'replay_{ARM}_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            sd, p = r['lowest_clear']
            pre = od / ('cp1' if sd in cp_seeds(g, 'cp1') else 'cp2') / g / cand(p, ARM) / BOMB / str(sd)
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pre),
                                   '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json'))
    res = compute(od, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (od / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


SHOW = ('verdict', 'rule', 'genuine_clears', 'per_lineage', 'seed_paired', 'integrity', 'decisions', 'replays', 'replay_decisions',
        'row_claims_cp1_and_cp2', 's6e_first_capability', 'D_seed_cluster_bootstrap95_report_only')


# ------------------------------------------------------------------ step 0
def ref_recount():
    out = {}
    for g in OLD_ROWS:
        eps = load_ref(g, STAGES[g][3])
        m112.apply(g, 'cp1')
        r, h = m112.arm_report(eps, g), anatomy(eps)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value'],
                  **{k: h[k] for k in ('hits', 'saved', 'real_losses', 'real_losses_with_stock', 'real_losses_with_stock_share', 'stock_cost')}}
    return out


COMMITTED_TASKS = tuple(f'm{i}_' for i in range(140, 148))


def committed_hits(tasks=COMMITTED_TASKS):
    """Every committed M140-M147 counted episode (evidence/<task>/cp*/<row>/<cand>/bomb/*.bomb.json; M148 not read): the brief's table recounted,
    and every request refused inside the window with the boss state at that decision."""
    rows, refused, n = {}, [], 0
    for d in sorted(x for x in (HERE / 'evidence').iterdir() if x.name.startswith(tasks)):
        for f in sorted(d.glob('cp*/*/*/bomb/*.bomb.json')):
            b, n, g = json.loads(f.read_text()), n + 1, f.parents[2].name
            r = rows.setdefault(g, {'hits': 0, 'saved': 0, 'real_losses': 0, 'real_losses_with_stock': 0})
            for h in hit_anatomy(b['life_losses'], b['bombs']):
                r['hits'] += 1
                r['saved' if h['saved'] else 'real_losses'] += 1
                r['real_losses_with_stock'] += int(not h['saved'] and h['stock'] > 0)
                for q in b['bombs']:
                    if h['step'] < int(q['step']) <= h['step'] + WINDOW and not q['alive'][0] and int(q['bombs_used_delta']) <= 0:
                        obs = m98.read_gz(str(f)[:-len('.bomb.json')] + '.m56obs.jsonl.gz')
                        refused.append({'episode': str(f.relative_to(HERE / 'evidence'))[:-len('.bomb.json')], 'step': int(q['step']),
                                        'frames_after_hit': int(q['step']) - h['step'], 'stock': q['bombs_before'],
                                        'boss_active_phase': obs[int(q['step'])][:2],
                                        'key_held_since_previous_step': int(q['step']) - 1 in {int(z['step']) for z in b['bombs']}})
    for r in rows.values():
        r['real_losses_with_stock_share'] = round(r['real_losses_with_stock'] / r['real_losses'], 4) if r['real_losses'] else None
    return {'episodes': n, 'rows': dict(sorted(rows.items())), 'refused_in_window': refused}


def cmd_step0(a):
    from native_rl import torch_ppo
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['m145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {pathlib.Path(__file__).name: fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_recount': ref_recount(), 'committed_hits': committed_hits(), 'extra_phase_code': int(torch_ppo.SKILL_EXTRA_PHASE),
           'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'ref_recount': {g: r['genuine_clears'] for g, r in res['ref_recount'].items()} == REF_CLEARS
        and all(r['episodes'] == 96 and r['reported_clears'] == r['genuine_clears'] for r in res['ref_recount'].values()),
        'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount', 'committed_hits', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M150 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    idp = out / 'identity' / 's3h' / IDENTITY[0] / BOMB / str(IDENTITY[3])
    pipe = {g: out / 'pipeline' / g / cand(P0, ARM) / BOMB / str(x) for g, x in PIPE.items()}

    def add(key, g, c, seed, pre, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, epw(g)))
    add('identity_ref_s3h', 's3h', IDENTITY[0], IDENTITY[3], idp, identity=True)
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
    ref = next(x for x in load_ref('s3h', [IDENTITY[3]]) if lineage_of(x['cand']) == P0)
    eq = m136.k2_identity_compare(idp, ref['prefix'])
    mine = load_own(out, 'identity', 's3h', REF, [P0], [IDENTITY[3]])[0]
    res['identity'] = {'ref': str(ref['prefix'].relative_to(HERE)), 'equal': eq, 'would_have_requested_at': mine['db']['requests'],
                       'decisions': mine['ep']['decisions'], 'pass': all(eq.values()) and len(mine['db']['requests']) > 0}
    res['pipeline'], res['replay'] = {}, {}
    for g, x in PIPE.items():
        ep = load_own(out, 'pipeline', g, ARM, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e, h = ep['ep'], anatomy([ep])
        res['pipeline'][g] = {'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': bool(e['report'].get('cleared')),
                              'cap': e['cap'], 'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]), 'anatomy': h,
                              'db_bombs': [b for b in ep['bomb']['bombs'] if int(b['step']) in ep['db']['requests']],
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res['identity']['pass'] and all(x['difficulty_ok'] and x['stage_ok'] and x['anatomy']['db_accepted'] > 0
                                                       and not x['anatomy']['db_bad'] for x in res['pipeline'].values())
                       and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir, cp):
    o = pathlib.Path(out_dir)
    n = sum(json.loads((o / 'checks' / 'budget.json').read_text())['charged'].values())
    return n + (sum(json.loads((o / 'cp1' / 'budget.json').read_text())['charged'].values()) if cp == 'cp2' else 0)


def add_runner_args(s):
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, required=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m150-cp1', 'm150-cp2'):
        add_runner_args(sub.add_parser(name))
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
    if a.mode in ('m150-cp1', 'm150-cp2'):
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
