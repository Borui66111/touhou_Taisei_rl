#!/usr/bin/env python3
"""M166 (lane B, single run, eval only): moving lasers on the complete stack, with a cap that does not cut.

Brief claude/taisei-rsi-worker-brief-20261217-f.md, lane B 1 (supervisor Cycle 121).
H166: on the complete stack the moving-laser hazard raises genuine clears on the rows that are still open.
DISCLOSED: designed after 4 of 6 shards of M160 CP1 had been read (there S6E was cut by the 30k cap); every seed counted here is new.

THIN WRAPPER, no new rule and no copy of one. SHORT-143, three lineages.
  REF = FULL = DB + HOLD1 + LIFE5 + SWEPT+BODY (full_stack.install, contact 'body') + AIM (m159_stage6_life.install_aim, aim_layer.py).
  ARM = FULL + LASER = the same with contact 'ltc' (M160's member).
ORDER contact -> LIFE5 -> AIM, as in M162: both rules' safety tests read the frames the shield plays with.
MEASUREMENT ONLY (ARM, install_compare): at every decision the output (move, the M98 rule's Bomb) that the same stack would have given with REF's frames in the
  same state. Its first difference is where a pair may part. (The contact record of M155 compares the shield's output only; LIFE5 and AIM read the frames too.)
ROWS  primary S6N 182000-182023, S6H 182100-182123 (40k), S5L 182200-182223 (30k), both arms = 216 pairs; guard S6E 182300-182307 (40k), both arms = 24 pairs;
  capability S6L 182400-182415 (40k), REF only = 48 episodes.
STEP 0 (<= 600,000): pins; model gates; seed scan; identities (contact old + AIM = an M162 ARM episode; 'ltc' with HOLD1, LIFE5, AIM off = an M160 CP1 ARM
  episode; AIM off = an M155 `body` episode); one S6N pipeline per arm on the same seed + digest-equal replays, the two checked as a pair. Every child is started
  with LANG=C.UTF-8 and without PYTHONUTF8 (the fault that stopped M161's first launch).
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the primary rows of the mean-value ratio.
  SUPPORTED iff D >= +18 of 216 AND R >= 1.03 AND guard D >= -3 of 24 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays
  digest-equal. FALSIFIED iff D <= +2 or R < 1.00. Else INDETERMINATE. Pairs equal up to the first changed output, > 5 % mismatches = integrity failure (then not
  SUPPORTED). Separate claims, REF alone: S6H >= 8 of 72; S6L >= 5 of 48 (with a digest-equal replay of the lowest-seed clear); otherwise NOT_SHOWN.
CONSEQUENCE, fixed: SUPPORTED -> LASER joins the standard shield; otherwise it stays off for good and SWEPT+BODY is final.
BUDGET: <= 13M decisions, hard 15M. `main` = the primary rows, 16 shards of 27 (18 Stage 6 first, then 9 S5L); `side` = guard + S6L, 3 shards of 32 (S6E first).
  A shard's stop = its phase's share. An episode cut by a stop is played later, unchanged, from what the other shards left (mode `rest`), inside the hard stop; if
  that is not possible the test is INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m166-main / m166-side / m166-rest (runner entries), shard-stops, collect, recompute, seed-scan.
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
PIN = {'full_stack.py': 'f8cc323c580acdaeebdf63c56375559347723d5e01cd9f62f8f882102dd193e9',
       'm160_moving_lasers.py': 'dd7b86fa9d718c83155c53430ad5df35a6c13663eecd7bf6fd396c2773cb8c67', 'tti_fork_moving_laser.py': '4cf06be00f2eb6852c30c5040417ec4f4442adcdbf30a164c8f8dead9b078817',
       'm159_stage6_life.py': 'ce69d6a4be5c30b8a95e6b078c1f3e7739718cc5333b0eeb3d97b66890725e4c',
       'aim_layer.py': '0d5c9e8e2fcd25eec545839526d4b75c1e5e3da41b960a347586d3fec5c0a389',
       'cap40.py': '32aa6e78062f4b4211468a72e758ca330401a56de9e7503eaf2462e509c085e5'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M166: the pinned {f} differs')


check_pins()
import full_stack as full  # noqa: E402  (pinned; pins std_stack, through m160 also m155 / m150 / m121 / the forks)
import m159_stage6_life as m159  # noqa: E402  (pinned; installs cap40)

std, m150, m152, m155, m156, m160 = full.std, full.m150, full.m152, full.m155, full.m156, full.m160
m112, m121, m104, m98, e9, fec = full.m112, full.m121, full.m104, full.m98, full.e9, full.fec
m144, m136, tsb = m159.m144, m159.m136, m159.tsb
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M166', 'M166 preregistration', 'M166 CP1', 'M166 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm166_full_lasers_20261217'
RESULTS, PARENTS, BOMB, P0 = m150.RESULTS, list(m150.PARENTS), m150.BOMB, 48600
REF, ARM = 'full', 'laser'
CAP30, CAP40 = m150.CAP30, m159.CAP40
PRIMARY, GUARD, CAPABILITY = ('s6n', 's6h', 's5l'), 's6e', 's6l'
ROWS = (*PRIMARY, GUARD, CAPABILITY)
SEEDS = {'s6n': list(range(182000, 182024)), 's6h': list(range(182100, 182124)), 's5l': list(range(182200, 182224)), 's6e': list(range(182300, 182308)),
         's6l': list(range(182400, 182416))}
SD = {'s6n': (6, 2, CAP40), 's6h': (6, 3, CAP40), 's5l': (5, 4, CAP30), 's6e': (6, 1, CAP40), 's6l': (6, 4, CAP40), 's5n': (5, 2, CAP30)}      # s5n: identities only
STAGES = {g: (*SD[g], SEEDS.get(g, [])) for g in SD}
GROUPS = tuple(SD)
ARMS_OF = {**{g: (REF, ARM) for g in (*PRIMARY, GUARD)}, CAPABILITY: (REF,)}
PHASE_ROWS = {'main': PRIMARY, 'side': (GUARD, CAPABILITY)}
PIPE_ROW, PIPE_SEED = 's6n', 187540                                            # both arms on one seed: also a test of the pairing
SCAN_BLOCKS = ((182000, 182023), (182100, 182123), (182200, 182223), (182300, 182307), (182400, 182415), (187540, 187549))
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 181999), (183000, 187539), (187980, 187999), (188000, 188455), (42152, 42167), (43000, 43099)]
# arm or identity -> the switches of the one installer below
STACK = dict(db=True, hold1=True, life5=True)
DB_ONLY = dict(db=True, hold1=False, life5=False)
SWITCHES = {REF: dict(**STACK, contact=m155.BODY, aim=True), ARM: dict(**STACK, contact=m160.MEMBER, aim=True),
            'id162': dict(**STACK, contact=None, aim=True), 'id160': dict(**DB_ONLY, contact=m160.MEMBER, aim=False), 'id155': dict(**DB_ONLY, contact=m155.BODY, aim=False)}
PREFIX = {w: f'm166_{w}_short143_of_' for w in SWITCHES}
WHO = tuple(SWITCHES)
# identity -> (row, lineage, seed, committed prefix): short episodes made on Intel runners in which every switched layer acts
IDENTITY = {'id162': ('s6h', 48700, 188212, 'fanout/results/m162-cp1-20261217/cp1-s5/cp1/s6h/m162_aim_short143_of_48700/bomb/188212'),
            'id160': ('s5n', 48600, 185113, 'fanout/results/m160-cp1-20261217/cp1-s1/cp1/s5n/m160_ltc_short143_of_48600/bomb/185113'),
            'id155': ('s5n', 48600, 185111, 'evidence/m155_swept_contact_20261216/cp1/s5n/m155_body_short143_of_48600/bomb/185111')}
CHECKS_LIMIT, SHARDS = 600_000, {'main': 16, 'side': 3}
BUDGET, TOTAL_HARD_STOP = 13_000_000, 15_000_000
JOBS = {'main': 'm166-main-20261217', 'side': 'm166-side-20261217', 'rest': 'm166-rest-20261217'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-17-f)
MIN_D, MIN_R, GUARD_D, FALS_D, FALS_R = 18, Fraction(103, 100), -3, 2, Fraction(1)
CLAIMS = {'s6h': 8, 's6l': 5}
MISMATCH_MAX, CUT_NOTE = Fraction(5, 100), Fraction(5, 100)
lineage_of = e9.lineage_of


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M166 candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(lineage_of(c), m150.ARM)


def model_path(c):
    return m150.model_path(_c150(c))


def committed_model_sha(c):
    return m150.committed_model_sha(_c150(c))                                 # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ the stack
def install(stage, prefix, sw):
    """The pinned installers in the fixed order contact -> LIFE5 -> AIM; with 'ltc' the measurement layer last."""
    full.install(stage, prefix, db=sw['db'], hold1=sw['hold1'], life5=sw['life5'], contact=sw['contact'])
    if sw['aim']:
        m159.install_aim(prefix, m159.AIM)
    if sw['contact'] == m160.MEMBER:
        install_compare(prefix, sw['life5'], sw['aim'])


def ref_output(obs, move, first, lg, shield, stock, bomb_active, life5, aim, bigs):
    """Pure (tested). (move, Bomb) of the stack with the frames `first`: shield = its own row [policy move, played, override, t_chosen, t_new, fallback] with those
    frames; then LIFE5, then AIM, each only when the shield did nothing (the pinned guards fail closed on that)."""
    import aim_layer as al
    import life5_layer as ll
    q = ll.choose(obs, move, first, lg)[0] if life5 else None
    if q is None and aim:
        q = al.choose(obs, move, first, lg, bigs)[0]
    if q is None or q == shield[1]:
        return int(shield[1]), int(tsb.bomb_rule(shield[5], shield[4], stock, bomb_active))
    if shield[1] != int(move) or shield[2]:
        raise RuntimeError('compare: LIFE5 / AIM would act although the shield acted (fail closed)')
    return int(q), 0


def install_compare(prefix, life5, aim):
    """Measurement only, after every other layer. REF's frames are what m160's layer receives as `old` (M155's `body` frames). Record <prefix>.compare.json:
    changed = [decision, REF's move, played move, REF's Bomb, the rule's Bomb]."""
    import aim_layer as al
    import tti_fork_comb as fc
    import tti_fork_swept as fs
    import tti_shield_ext
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    rec, body, bigs = {'observations': 0, 'body_frames': 0, 'decisions': 0, 'changed': []}, {}, {}
    lasers, outer = fs.first_hit, fc.first_hit

    def tap(snapshot, history, bodies, old=None, **kw):
        body[rec['body_frames']] = [int(v) for v in old]
        rec['body_frames'] += 1
        return lasers(snapshot, history, bodies, old=old, **kw)

    def first_hit(snapshot, *args, **kw):
        out, i = outer(snapshot, *args, **kw), rec['observations']
        bigs[i] = al.big_enemies(snapshot)
        rec['observations'] += 1
        for d in (body, bigs):
            d.pop(i - 8, None)
        return out
    fs.first_hit, fc.first_hit = tap, first_hit
    prev = m93.ExtGuard

    class CompareGuard(prev):
        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            i, a = rec['decisions'], super().__call__(obs, move)
            rec['decisions'] += 1
            row, first, stock, active = self.rows[-1], body[i], tsb.obs_stock(obs), tsb.obs_bomb_active(obs)
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])[0].tolist()
            a0, over, inf = tti_shield_ext.shield_action_ext(fc.substitute_tti(self.cap.x[0].tolist(), first), lg, int(move), self.h, self.fallback)
            shield = [int(move), int(a0), int(over), inf.get('t_chosen'), inf.get('t_new'), int(inf.get('reason') == 'fallback')]
            r = ref_output(obs, move, first, lg, shield, stock, active, life5, aim, bigs[i])
            mine = (int(a), int(tsb.bomb_rule(row[5], row[4], stock, active)))
            if r != mine:
                rec['changed'].append([i, r[0], mine[0], r[1], mine[1]])
            return a
    m93.ExtGuard = CompareGuard
    base = torch_ppo.TaiseiEnv

    class CompareEnv(base):
        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.compare.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = CompareEnv
    return rec


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows):
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][ARM]} for g in rows}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][ARM]} for g in rows}, rows)


def final_rule(v, c, all_genuine, replays_ok, integrity_ok):
    m = measures(v, c, PRIMARY)
    gd = int(c[GUARD][ARM]) - int(c[GUARD][REF])
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard': gd >= GUARD_D, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'guard_D': gd, 'conditions': cond, 'verdict': o,
            'thresholds': {'D': MIN_D, 'R': MIN_R, 'guard_D': GUARD_D, 'falsified': f'D <= {FALS_D} or R < 1'}}


def claims(c, n, ref_genuine, replays):
    """REF alone. {row: genuine clears}, {row: episodes}."""
    return {g: {'genuine_clears': int(c[g]), 'episodes': n[g], 'bar': bar, 'wilson95': fec.wilson(int(c[g]), n[g]),
                'verdict': 'SUPPORTED' if int(c[g]) >= bar and ref_genuine and replays[g] else 'NOT_SHOWN'} for g, bar in CLAIMS.items()}


# ------------------------------------------------------------------ queue and budget (tested)
def row_specs(g):
    """Seed-major, the two arms of a pair next to each other."""
    return [(g, cand(p, w), SD[g][0], SD[g][1], x, False, epw(g)) for x in SEEDS[g] for p in PARENTS for w in ARMS_OF[g]]


def _main(i):
    """Pair j of a row goes to shards 2k and 2k+1 (k = j mod 8); which of the two gets REF alternates with j // 8."""
    out, n = {}, SHARDS['main'] // 2
    for g in PRIMARY:
        s = row_specs(g)
        out[g] = [s[2 * j + ((i % 2) ^ (j // n % 2))] for j in range(len(s) // 2) if j % n == i // 2]
    return [x for ab in zip(out['s6n'], out['s6h']) for x in ab] + out['s5l']


def shard_specs(phase, i):
    if not 0 <= int(i) < SHARDS[phase]:
        raise ValueError('shard out of range')
    if phase == 'main':
        return _main(int(i))
    return [x for g in PHASE_ROWS['side'] for x in fec.shard_of(row_specs(g), i, SHARDS['side'])]


def all_specs(phase):
    return [x for i in range(SHARDS[phase]) for x in shard_specs(phase, i)]


def shard_worst(phase, i):
    return sum(s[-1] for s in shard_specs(phase, i))


REPLAYS = 2 * CAP40 + sum(SD[g][2] for g in (*PRIMARY, GUARD)) + 6 * 15         # ARM: 4 rows; REF: the two claims
SIDE_STOP = 920_000


def shard_stops(used):
    """side: fixed; main: equal shares of the rest of the hard stop."""
    main = (TOTAL_HARD_STOP - int(used) - REPLAYS - SHARDS['side'] * SIDE_STOP) // SHARDS['main']
    st = {'main': {i: min(main, shard_worst('main', i)) for i in range(SHARDS['main'])}, 'side': {i: min(SIDE_STOP, shard_worst('side', i)) for i in range(SHARDS['side'])}}
    total = int(used) + REPLAYS + sum(sum(x.values()) for x in st.values())
    return {'ok': main > 0 and total <= TOTAL_HARD_STOP, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g is None:
        return False
    w, p = who_of_arm(a.cand), lineage_of(a.cand)
    if a.identity:
        return not a.check and w in IDENTITY and (g, p, seed) == IDENTITY[w][:3]
    if w not in (REF, ARM):
        return False
    if a.check:
        return (g, p, seed) == (PIPE_ROW, P0, PIPE_SEED)
    return g in ROWS and w in ARMS_OF[g] and seed in SEEDS[g] and m112.prereg_id(m112._events() if events is None else events) is not None


NOT_SEED = {}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ binding
REBIND = {**m159.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS,
                                PIPE={PIPE_ROW: PIPE_SEED}, PIPELINE_SEEDS=[PIPE_SEED], SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_B, USED=USED, IDENTITIES={},
                                CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS,
                                cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                                seed_scan=seed_scan)}


def bind():
    """Point M139's eval driver (hence M112's module names) at M166, after the pinned drivers' import-time binds."""
    for k, v in REBIND.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M166: {k} is not in m139_hard_eval')
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child and runner
def cmd_episode(argv):
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M166: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M166: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M166 episode: seed / model / gate refused')
    install(a.stage, a.out_prefix, SWITCHES[who_of_arm(a.cand)])
    return m98.cmd_episode(argv)


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def missing_specs(results=RESULTS):
    """Counted episodes that no committed shard has delivered (after every main and side shard has ended)."""
    have = set()
    for ph in ('main', 'side'):
        for d in sorted(x for x in (pathlib.Path(results) / JOBS[ph]).iterdir() if x.is_dir()):
            have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'{ph}/*/*/{BOMB}/*.json') if f.stem.isdigit()}
    return [s for ph in ('main', 'side') for s in all_specs(ph) if (s[0], s[1], s[4]) not in have]


def cmd_runner(a, phase):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M166 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = missing_specs() if phase == 'rest' else shard_specs(phase, a.shard)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ load
def check_compare(r, rows, contact, acted):
    """Pure (tested). The measurement record against the guard rows and M155's contact record. acted = LIFE5 / AIM never spoke in this episode -> False: then the
    two records must be the same."""
    bad, n, ch = [], len(rows), [int(q[0]) for q in r['changed']]
    if int(r['decisions']) != n or int(r['observations']) != n + 1 or int(r['body_frames']) != n + 1:
        bad.append('header')
    if ch != sorted(set(ch)) or any(not 0 <= i < n for i in ch) or any(int(q[2]) != int(rows[int(q[0])][1]) for q in r['changed']):
        bad.append('changed decisions do not match the guard rows')
    if not acted and r['changed'] != contact['changed']:
        bad.append('differs from the contact record although no rule spoke')
    return bad


def attach(eps, sw):
    """Every layer's own pinned record check (fail closed), then the comparison record."""
    for x in eps:
        rows, hits = m150._rows(x, 'shield'), [h['step'] for h in x['bomb']['life_losses']]
        std.attach([x], db=sw['db'], hold1=sw['hold1'], life5=sw['life5'])
        bad, moved, spoke = [], list(x['life5']['changed']) if sw['life5'] else [], bool(x['life5']['seek'] or x['life5']['reasons']) and sw['life5']
        x['aim'] = x['contact'] = x['moving'] = x['compare'] = None
        if sw['aim']:
            x['aim'] = json.loads(pathlib.Path(f"{x['prefix']}.aim.json").read_text())
            bad += m159.check_aim(x['aim'], m159.AIM, rows, x['bomb']['bombs'], x['life5']['seek'])
            moved, spoke = sorted(moved + x['aim']['changed']), spoke or bool(x['aim']['active'] or x['aim']['reasons'])
        if sw['contact'] is not None:
            x['contact'] = json.loads(pathlib.Path(f"{x['prefix']}.contact.json").read_text())
            bad += full.check_contact(x['contact'], rows, hits, moved)
        if sw['contact'] == m160.MEMBER:
            x['moving'], x['compare'] = (json.loads(pathlib.Path(f"{x['prefix']}.{k}.json").read_text()) for k in ('moving', 'compare'))
            bad += m160.check_moving(x['moving'], m160.MEMBER, x['contact']) + check_compare(x['compare'], rows, x['contact'], spoke)
        if bad:
            raise RuntimeError(f"record integrity failure in {x['prefix']}: {bad}")
    return eps


def load(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], SEEDS[g] if seeds is None else seeds)
    if eps is None:
        return None
    for x in attach(eps, SWITCHES[who]):
        x['arm'] = who
    return eps


# ------------------------------------------------------------------ integrity of the pairing
def prefix_equal(arm, ref):
    """No changed output: the whole episode is equal (M155's fields; the shield's predicted frames may differ). Else equal up to the first changed output, and REF
    played there what the comparison says."""
    ch = arm['compare']['changed']
    ta, tr_, sa, sr = (m150._rows(x, s) for s in ('trace', 'shield') for x in (arm, ref))
    i = int(ch[0][0]) if ch else len(ta)

    def upto(x):
        return ([b for b in x['bomb']['bombs'] if int(b['step']) < i], [q for q in x['bomb']['life_losses'] if int(q['step']) < i],
                [q for q in x['learned']['learned_nonzero'] if int(q[0]) <= i], [q for q in x['db']['requests'] if int(q) < i],
                [w for w in x['db']['window'] if int(w[0]) < i], [q[:3] for q in x['hold']['alive_requests'] if int(q[0]) < i],
                [q for q in x['hold']['cancelled'] if int(q) < i], [q for q in x['life5']['changed'] if int(q[0]) < i], [q for q in x['aim']['changed'] if int(q[0]) < i])
    same = ta[:i] == tr_[:i] and [q[:3] for q in sa[:i]] == [q[:3] for q in sr[:i]] and upto(arm) == upto(ref)
    if not ch:
        return same and len(ta) == len(tr_) and all(arm['ep'][k] == ref['ep'][k] for k in m155.SAME_FIELDS)
    return same and len(tr_) > i and ta[i][1] == tr_[i][1] and ta[i][5] == tr_[i][5] and sa[i][0] == sr[i][0] and int(sr[i][1]) == int(ch[0][1])


def _key(x):
    return lineage_of(x['cand']), int(x['ep']['seed'])


def pairing(arm, ref):
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_changed_output': sum(not x['compare']['changed'] for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not prefix_equal(x, k[_key(x)])]}


# ------------------------------------------------------------------ report
def endings(eps, g):
    """Report only. How the episodes end: cleared / lost all lives / alive when cut, frames of the clears."""
    won = sorted(int(x['ep']['report']['frames']) for x in eps if x['ep']['report'].get('cleared'))
    cut = [f'{_key(x)[0]}/{_key(x)[1]}' for x in eps if not x['ep']['report'].get('cleared') and int(x['obs']['final']['game_over']) == 0]
    return {'episodes': len(eps), 'cleared': len(won), 'alive_when_cut': len(cut), 'lost': len(eps) - len(won) - len(cut), 'cut_episodes': cut,
            'share_cut_above_5_percent': len(cut) > CUT_NOTE * len(eps), 'clear_frames': {'min': won[0], 'median': won[len(won) // 2], 'max': won[-1]} if won else None,
            'clears_by_30000': sum(f < CAP30 for f in won)}


def report(eps, g):
    return {**m159.report(eps, g), 'mechanism_m155': m155.mechanism(eps), 'stock_at_real_losses': m160.stock_at_losses(eps), 'endings': endings(eps, g),
            'changed_outputs_v_ref_frames': sum(len(x['compare']['changed']) for x in eps) if eps[0]['compare'] else None}


def _replay(out_dir, g, who, low):
    f = pathlib.Path(out_dir) / f'replay_{who}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == who)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir):
    od = pathlib.Path(out_dir)
    rep, v, c, pr, boot, pair, per = ({} for _ in range(7))
    gen = {REF: True, ARM: True}
    db_ok = True
    for g in ROWS:
        by = {w: load(od, 'cp1', g, w) for w in ARMS_OF[g]}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g], per[g] = {w: rep[g][w]['genuine_clears'] for w in by}, {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        for w in by:
            gen[w] = gen[w] and rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] and rep[g][w]['all_episodes_stage_ok']
            db_ok = db_ok and not rep[g][w]['anatomy']['db_bad']
        if ARM in by:
            pair[g], pr[g] = pairing(by[ARM], by[REF]), m144.paired(o[ARM], o[REF])
        if g in PRIMARY:
            boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok, 'ok': bool(db_ok and bad <= MISMATCH_MAX * n)}
    rr = {ARM: {g: _replay(od, g, ARM, rep[g][ARM]['lowest_clear']) for g in (*PRIMARY, GUARD)}, REF: {g: _replay(od, g, REF, rep[g][REF]['lowest_clear']) for g in CLAIMS}}
    out = {'report': rep, 'genuine_clears': c, 'per_lineage': per, 'endings': {g: {w: rep[g][w]['endings'] for w in rep[g]} for g in ROWS}, 'seed_paired': pr, 'pairing': pair,
           'integrity': integ, 'replays': rr, 'all_clears_genuine': gen, 'values': v, 'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=166),
           'rule': final_rule(v, c, all(gen.values()), all(x['ok'] for x in rr[ARM].values()), integ['ok']),
           'claims_ref_alone': claims({g: c[g][REF] for g in CLAIMS}, {g: len(PARENTS) * len(SEEDS[g]) for g in CLAIMS}, gen[REF], {g: rr[REF][g]['ok'] for g in CLAIMS})}
    out['verdict'] = out['rule']['verdict']
    b = [od / f for f in ('budget_main.json', 'budget_side.json', 'budget_rest.json')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


SHOW = ('verdict', 'rule', 'claims_ref_alone', 'genuine_clears', 'per_lineage', 'endings', 'seed_paired', 'integrity', 'decisions', 'replays', 'replay_decisions',
        'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) of every phase -> OUT_DIR/cp1; replays in fresh processes; cp1.json."""
    m93, od, runners = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), {}
    for ph in JOBS:
        if ph == 'rest' and not (RESULTS / JOBS[ph]).exists():
            continue
        _, runners[ph] = fec.collect_outputs(RESULTS / JOBS[ph], ph, od / 'cp1')
        (od / 'cp1' / 'budget.json').replace(od / f'budget_{ph}.json')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M166 episodes incomplete')
    for w, rows in r0['replays'].items():
        for g, r in rows.items():
            rd = od / f'replay_{w}_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            sd, p = r['lowest_clear']
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                                   str(od / 'cp1' / g / cand(p, w) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def compare_identity(pre, ref, who):
    """Every field of M136's comparison and every record the committed episode has."""
    eq = m136.k2_identity_compare(pre, ref)
    for s in ('db', 'hold', 'life5', 'aim', 'contact', 'moving'):
        a, b = pathlib.Path(f'{pre}.{s}.json'), pathlib.Path(f'{ref}.{s}.json')
        if b.exists():
            eq[f'{s}_record'] = a.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


def cmd_step0(a):
    if os.environ.get('LANG') != 'C.UTF-8' or os.environ.get('PYTHONUTF8') or os.environ.get('LC_ALL'):
        sys.exit('M166 step 0 runs under `env -u PYTHONUTF8 -u LC_ALL LANG=C.UTF-8`, as a runner without the workflow fix would')
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m160.PIN, *m155.PIN, *std.PIN, 'std_stack.py']}, 'driver': {'m166_full_lasers.py': fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}, 'library_sha256': fec.sha256(a.library),
           'locale_env': {'LANG': os.environ['LANG'], 'python_utf8_mode': sys.flags.utf8_mode}, 'cpu': m93.m85_cpu(), 'seed_scan': seed_scan(),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    ok = all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()) and res['seed_scan']['free'] and sys.flags.utf8_mode == 0
    print(json.dumps({'static': ok, 'utf8_mode': sys.flags.utf8_mode, 'seed_scan': {k: x['free'] for k, x in res['seed_scan']['blocks'].items()}}), flush=True)
    if not ok:
        sys.exit(f"M166 static checks failed: {res['seed_scan']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    idp = {w: out / 'identity' / g / cand(p, w) / BOMB / str(x) for w, (g, p, x, _) in IDENTITY.items()}
    pipe = {w: out / 'pipeline' / PIPE_ROW / cand(P0, w) / BOMB / str(PIPE_SEED) for w in (REF, ARM)}
    for w, (g, p, x, pre, kw) in {**{w: (*IDENTITY[w][:3], idp[w], {'identity': True}) for w in IDENTITY}, **{w: (PIPE_ROW, P0, PIPE_SEED, pipe[w], {'check': True}) for w in pipe}}.items():
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, cand(p, w), *SD[g][:2], x, BOMB, pre, **kw)
            jobs.append(lambda w=w, g=g, cm=cm, pre=pre: ck.run(f'episode_{w}', cm, pre, epw(g)))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = {w: out / 'replay' / w / 'replay' for w in pipe}
    errs = m93.pool_run([lambda w=w: ck.run(f'replay_{w}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[w]),
                                                                 '--out-prefix', str(rp[w])], rp[w], epw(PIPE_ROW)) for w in pipe if not pathlib.Path(f'{rp[w]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for w, (g, p, x, ref) in IDENTITY.items():
        ep = load(out, 'identity', g, w, [p], [x])[0]
        eq = compare_identity(idp[w], HERE / ref, w)
        res['identity'][w] = {'ref': ref, 'switches': SWITCHES[w], 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()),
                              'acted': {k: len(ep[k]['changed']) for k in ('life5', 'aim', 'contact', 'compare') if ep[k]}}
    by = {w: load(out, 'pipeline', PIPE_ROW, w, [P0], [PIPE_SEED]) for w in pipe}
    res['pipeline'] = {}
    for w, eps in by.items():
        x = eps[0]
        m112.apply(PIPE_ROW, 'cp1')
        e, r, won = x['ep'], json.loads(pathlib.Path(f'{rp[w]}.json').read_text()), bool(x['ep']['report'].get('cleared'))
        mech = m155.mechanism(eps)                                             # the pinned row reports need all three lineages
        res['pipeline'][w] = {'seed': PIPE_SEED, 'decisions': e['decisions'], 'cap': e['cap'], 'cleared': won, 'frames': e['report']['frames'], 'deaths': e['report']['deaths'],
                              'stage_ok': m104.stage_ok(m104._stage_rec(x['prefix']), x['obs'], 6), 'difficulty_ok': e['difficulty_values'] == [2],
                              'genuine': m112.genuine(x, PIPE_ROW) if won else None, 'db_bad': m150.anatomy([m152.executed_view(x)])['db_bad'], 'endings': endings(eps, PIPE_ROW), 'mechanism': mech,
                              'stock_at_real_losses': m160.stock_at_losses(eps), 'life': m156.life_summary(eps), 'stage6': m159.stage6_mechanism(eps),
                              'changed_outputs': len(x['compare']['changed']) if x['compare'] else None, 'moving': x['moving'],
                              'contact_changed': len(x['contact']['changed']), 'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    res['pair'] = {**pairing(by[ARM], by[REF]), 'first_changed_output': by[ARM][0]['compare']['changed'][:1]}
    jl = json.loads((out / "budget.json").read_text())["jobs"]
    res['seconds_per_1000_decisions'] = {x['job']: round(1000 * x['wall_s'] / json.loads((out / 'budget.json').read_text())['charged'][x['job']], 1) for x in jl}
    res['decisions'] = used_before(a.out_dir)
    res['pass'] = bool(all(x['pass'] for x in res['identity'].values()) and not res['pair']['mismatches'] and res['decisions'] <= CHECKS_LIMIT and all(
        x['stage_ok'] and x['difficulty_ok'] and x['cap'] == CAP40 and (x['genuine'] is None or x['genuine'][0]) and not x['db_bad'] and x['replay']['pass']
        and x['replay']['digest_equal'] for x in res['pipeline'].values()) and res['pipeline'][ARM]['moving']['with_moving_laser'] > 0)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'pair', 'seconds_per_1000_decisions')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir):
    f = pathlib.Path(out_dir) / 'checks' / 'budget.json'
    return sum(json.loads(f.read_text())['charged'].values()) if f.exists() else 0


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
        m150.add_runner_args(sub.add_parser(f'm166-{ph}'))
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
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
                   for k in ('rule', 'claims_ref_alone', 'genuine_clears', 'endings', 'seed_paired', 'integrity'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m166-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
