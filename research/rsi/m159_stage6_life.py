#!/usr/bin/env python3
"""M159 (lane B, LONG, eval only): take the Stage 6 life, and stop cutting Stage 6 games short.

Brief claude/taisei-rsi-worker-brief-20261217.md, lane B 3 (supervisor Cycle 114).
H159: standing under the first big fairy of Stage 6 until it dies, then taking the life it drops, raises genuine Stage 6 clears.

THIN WRAPPER over lane A's std_stack.py (pinned; it pins m150 / m152 / m156 and through them everything else), with the 40,000-frame cap of cap40.py. SHORT-143,
three lineages, in the standard stack
  DB (M150's death-bomb rule) + HOLD1 (M152: the last Bomb is kept for a death-bomb) + LIFE5 (M156: walk under a LIFE item), old shield.
One layer is added after LIFE5 (install_aim): the rule AIM (or AIMB) of aim_layer.py; its docstring is the rule.
  REF = the rule off (the layer only logs). ARM = the gated rule on.
CAP 40,000 frames in both arms; every table also gives the clears by frame 30,000.
STEP 0 (<= 1,500,000): pins; seed scan; (a) cap check (m159_cap_check.py, report); (b) MECHANISM GATE on 36 short pairs stopped at frame 1,500 (S6E
  188300-188303, S6N 188310-188313, S6H 188320-188323, x 3 lineages, rule on and off): the life is collected in >= 60 % of the rule-on episodes AND hits before
  frame 1,500 at most +0.25 per episode over rule off. AIM first; if it fails on collection only, AIMB once on the same seeds; else stop. (c) rule off at cap
  30,000 = one committed HOLD1 Stage 6 Easy episode exact; one pipeline of the chosen arm per row + digest-equal replay (187510-187512). (d) boss-alignment
  diagnosis (m159_boss_alignment.py, report).
TEST = final (both arms, new seeds, 144 pairs, 288 episodes): S6E 188000-188015, S6N 188100-188115, S6H 188200-188215. No dev seed, no sealed seed.
CRITERIA (brief, verbatim in substance). Value = 40,000 if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value
  ratio. SUPPORTED iff D >= +14 of 144 AND R >= 1.03 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal.
  FALSIFIED iff D <= +2 OR R < 1.00. Else INDETERMINATE. First-capability claims (separate): S6N and S6H, ARM >= 5 of 48 at 40k.
  INTEGRITY: pairs are equal up to the first changed action; > 5 % mismatches = integrity failure (then not SUPPORTED).
OUTCOME OF STEP 0 (b): AIM failed the gate on hits (+0.81 per episode; collected 30 of 36), so no arm was chosen, AIMB was not opened and the paired TEST is not
  played. The brief's fallback for a failed gate is played instead:
MAP (preregistered; --shard i of 6): the REF stack alone at cap 40,000 on the TEST seeds, 144 episodes. First-capability claims, bar as briefed (>= 5 of 48
  genuine clears at 40k AND the row's lowest-seed clear replays digest-equal): S6N and S6H. Everything else, incl. Stage 6 Easy, is a description.
BUDGET: <= 10M decisions, hard 12M. A shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a stop makes
  the test INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m159-map / m159-cp1 (runner entries, --shard i), shard-stops, collect, recompute, collect-map, recompute-map, seed-scan.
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
PIN = {'std_stack.py': 'fe281b1cd0f1ede5f9204ec0eb0e91ca5575adbc2b0b62c973808361d07281e3'}        # it pins m150 / m152 / m156 / life5_layer itself


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M159: the pinned {f} differs')


check_pins()
import cap40  # noqa: E402
import std_stack as std  # noqa: E402  (pinned)

m152, m156, m150, e9, fec = std.m152, std.m156, std.m150, std.e9, std.fec
m144 = m152.m144
m112, m121, m136, m104, m98, tsb = m152.m112, m152.m121, m152.m136, m152.m104, m152.m98, m152.tsb
cap40.install(e9)
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M159', 'M159 preregistration', 'M159 CP1', 'M159 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm159_stage6_life_20261217'
RESULTS, PARENTS, BOMB, HOLD1 = m152.RESULTS, list(m152.PARENTS), m152.BOMB, m152.HOLD1
REF, AIM, AIMB = 'ref', 'aim', 'aimb'
ARMS, WHO = (AIM, AIMB), (REF, AIM, AIMB)
CAP40, CAP30, SHORT_CAP = cap40.CAP40, cap40.CAP30, 1500
ROWS = GROUPS = ('s6e', 's6n', 's6h')
SEEDS = {'s6e': list(range(188000, 188016)), 's6n': list(range(188100, 188116)), 's6h': list(range(188200, 188216))}
SD = {'s6e': (6, 1, CAP40), 's6n': (6, 2, CAP40), 's6h': (6, 3, CAP40)}
STAGES = {g: (*SD[g], SEEDS[g]) for g in ROWS}
GATE_SEEDS = {'s6e': list(range(188300, 188304)), 's6n': list(range(188310, 188314)), 's6h': list(range(188320, 188324))}
PIPE = {'s6e': 187510, 's6n': 187511, 's6h': 187512}
SCAN_BLOCKS = ((188000, 188015), (188100, 188115), (188200, 188215), (188300, 188323), (187510, 187519))
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 181999), (183000, 187509), (187980, 187983), (187990, 187999), (42152, 42167), (43000, 43099)]
PREFIX = {REF: 'm159_std_short143_of_', AIM: 'm159_aim_short143_of_', AIMB: 'm159_aimb_short143_of_'}
P0 = 48600
STEP0_LIMIT, CHECKS_LIMIT, SHARDS = 1_500_000, 550_000, {'cp1': 12, 'map': 6}           # checks: gate 2 (3) x 36 x 1,515 + identity + pipelines + replays; + cap + (d)
BUDGET, TOTAL_HARD_STOP = 10_000_000, 12_000_000
JOBS = {'cp1': 'm159-cp1-20261217', 'map': 'm159-map-20261217'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-17)
MIN_D, MIN_R, FALS_D, FALS_R = 14, Fraction(103, 100), 2, Fraction(1)
FIRST, FIRST_ROWS, MISMATCH_MAX = 5, ('s6n', 's6h'), Fraction(5, 100)
GATE_COLLECTED, GATE_HITS = Fraction(60, 100), Fraction(1, 4)


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
IDENTITY = (cand(P0, REF), 6, 1, 178486)                                      # M152 CP2 HOLD1 Stage 6 Easy, made on an Intel runner, cleared at 29,179
IDENTITIES = {'ref_s6e': IDENTITY}
IDENTITY_SRC = RESULTS / 'm152-cp2-20261216'
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M159 candidate: {c}')


def _c152(c):
    who_of_arm(c)
    return m152.cand(lineage_of(c), HOLD1)


def model_path(c):
    return m152.model_path(_c152(c))


def committed_model_sha(c):
    return m152.committed_model_sha(_c152(c))                                 # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ the layer
def runs(steps):
    """Sorted steps -> [[first, last]] of consecutive runs."""
    out = []
    for s in steps:
        if out and s == out[-1][1] + 1:
            out[-1][1] = s
        else:
            out.append([s, s])
    return out


def install_aim(prefix, who):
    """Inside the episode process, right after m156.install_life5: the fork hook also keeps each observation's big enemies; one more guard subclass applies
    aim_layer.choose to the stack's output; for AIMB one more BombGuard subclass asks for its single Bomb. Record <prefix>.aim.json."""
    import aim_layer as al
    import tti_fork_comb as fc
    from native_rl import torch_ppo
    if who not in WHO:
        raise ValueError(who)
    m93 = sys.modules['m93_shield_sweep']
    rec = {'arm': who, 'observations': 0, 'decisions': 0, 'active': [], 'changed': [], 'reasons': {}, 'enemies': [], 'bombs': []}
    pinned, frames, bigs, log, first_seen = fc.first_hit, {}, {}, {}, {}

    def first_hit(snapshot, *args, **kw):
        first, info = pinned(snapshot, *args, **kw)
        i = rec['observations']
        frames[i], bigs[i] = [int(v) for v in first], al.big_enemies(snapshot)
        for e in bigs[i]:
            first_seen.setdefault(e[0], i)
            track_enemy(log, i, e, (snapshot[0].player.position.x, snapshot[0].player.position.y))
        rec['observations'] += 1
        for d in (frames, bigs):
            d.pop(rec['observations'] - 8, None)
        return first, info
    fc.first_hit = first_hit
    prev = m93.ExtGuard

    class AimGuard(prev):
        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            i, a = rec['decisions'], super().__call__(obs, move)
            rec['decisions'] += 1
            row = self.rows[-1]
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])[0].tolist()
            b, why = al.choose(obs, move, frames[i], lg, bigs[i])
            if b is None:
                if why != 'no enemy':
                    rec['reasons'][why] = rec['reasons'].get(why, 0) + 1
                return a
            if int(a) != int(move) or row[2]:
                raise RuntimeError('aim: the stack changed the action although the shield predicts no hit and no LIFE item is on screen (fail closed)')
            rec['active'].append(i)
            if b != int(a):
                rec['changed'].append([i, int(a), int(b)])
                if who != REF:
                    self.rows[-1] = [int(move), int(b), 1, row[3], None, 0]
                    return int(b)
            return a
    m93.ExtGuard = AimGuard
    if who == AIMB:
        prev_bomb, served = tsb.BombGuard, set()

        class AimBombGuard(prev_bomb):
            def __call__(self, obs, move):
                a, st = super().__call__(obs, move), self.state
                i = st.decisions - 1
                k = al.bomb_wanted(obs, tsb.obs_stock(obs), bigs[i], first_seen, served, i)
                if k is not None and not st.pending and not tsb.obs_bomb_active(obs):
                    served.add(k)
                    rec['bombs'].append([i, k, tsb.obs_stock(obs)])
                    st.pending = True
                return a
        tsb.BombGuard = AimBombGuard
    base = torch_ppo.TaiseiEnv

    class AimEnv(base):
        def __exit__(self, *exc):
            rec['active'], rec['enemies'] = runs(rec['active']), [log[k] for k in sorted(log)]
            pathlib.Path(f'{prefix}.aim.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = AimEnv
    return rec


BANDS = (15, 30, 60)


def track_enemy(log, i, e, player):
    """Measurement only (tested). Per big enemy: where and when it was seen, its HP, and the damage it took by the player's horizontal distance."""
    k, x, y, hp, max_hp, dmg = e
    q = log.get(k)
    dx = abs(player[0] - x)
    band = next((str(b) for b in BANDS if dx <= b), 'far')
    if q is None:
        q = log[k] = {'id': k, 'max_hp': max_hp, 'first': i, 'at': [round(x, 1), round(y, 1)], 'damageable_frames': 0, 'frames_by_dx': {}, 'damage_by_dx': {},
                      'last_hp': hp}
    q['frames_by_dx'][band] = q['frames_by_dx'].get(band, 0) + int(bool(dmg))
    q['damage_by_dx'][band] = round(q['damage_by_dx'].get(band, 0.0) + max(0.0, q['last_hp'] - hp), 1)
    q['damageable_frames'] += int(bool(dmg))
    q.update(last=i, last_at=[round(x, 1), round(y, 1)], last_hp=hp)


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, who):
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][who]} for g in ROWS}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][who]} for g in ROWS}, ROWS)


def final_rule(v, c, who, all_genuine, replays_ok, integrity_ok):
    m = measures(v, c, who)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'arm': who, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': f'D <= {FALS_D} or R < 1'},
            'first_capability': {g: {'genuine_clears_of_48': int(c[g][who]), 'verdict': 'SUPPORTED' if int(c[g][who]) >= FIRST and all_genuine else 'NOT_SHOWN'}
                                 for g in FIRST_ROWS}}


def gate_rule(pairs):
    """pairs = [{'collected', 'hits_on', 'hits_off'}] -> the mechanism gate (the share is of ALL rule-on episodes)."""
    n = len(pairs)
    share, extra = Fraction(sum(bool(x['collected']) for x in pairs), n), Fraction(sum(x['hits_on'] - x['hits_off'] for x in pairs), n)
    return {'pairs': n, 'collected': sum(bool(x['collected']) for x in pairs), 'collected_share': share, 'extra_hits_per_episode': extra,
            'collected_ok': share >= GATE_COLLECTED, 'hits_ok': extra <= GATE_HITS, 'pass': share >= GATE_COLLECTED and extra <= GATE_HITS}


def next_arm(gates):
    """{arm: gate_rule} so far -> ('play', arm) | ('chosen', arm) | ('stop', None). AIMB only after AIM failed on collection only."""
    if AIM not in gates:
        return 'play', AIM
    if gates[AIM]['pass']:
        return 'chosen', AIM
    if gates[AIM]['collected_ok'] or not gates[AIM]['hits_ok']:
        return 'stop', None
    if AIMB not in gates:
        return 'play', AIMB
    return ('chosen', AIMB) if gates[AIMB]['pass'] else ('stop', None)


# ------------------------------------------------------------------ queue and budget (tested)
def cp_seeds(g, cp):
    if cp not in ('cp1', 'map'):
        raise ValueError('M159 has one test and one map')
    return SEEDS[g]


def run_specs(chosen):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index (mix of rows, arms and lineages)."""
    if chosen not in ARMS:
        raise ValueError('M159 needs the gated arm')
    per = [(g, p) for p in PARENTS for g in ROWS]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(i + k) % len(per)]
            for w in ((REF, chosen), (chosen, REF))[i // 2 % 2]:               # so that every shard holds as many REF as ARM episodes
                out.append((g, cand(p, w), STAGES[g][0], STAGES[g][1], SEEDS[g][i], False, epw(g)))
    return out


def map_specs():
    """The REF arm alone, seed-major, rotated."""
    per = [(g, p) for p in PARENTS for g in ROWS]
    return [(g, cand(p, REF), STAGES[g][0], STAGES[g][1], SEEDS[g][i], False, epw(g)) for i in range(16) for k in range(len(per))
            for g, p in [per[(i + k) % len(per)]]]


def map_stops(used):
    reserve, n = sum(epw(g) for g in ROWS), SHARDS['map']
    share = (TOTAL_HARD_STOP - int(used) - reserve) // n
    stops = {i: min(sum(s[-1] for s in fec.shard_of(map_specs(), i, n)), share) for i in range(n)}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


def shard_worst(i, chosen):
    return sum(s[-1] for s in fec.shard_of(run_specs(chosen), i, SHARDS['cp1']))


def shard_stops(used, chosen):
    reserve = sum(epw(g) for g in ROWS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS['cp1']
    stops = {i: min(shard_worst(i, chosen), share) for i in range(SHARDS['cp1'])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def checks_file(out_dir=None):
    return pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'


def checks_passed(out_dir=None):
    """The chosen arm if step 0 passed, else None."""
    f = checks_file(out_dir)
    r = json.loads(f.read_text()) if f.exists() else {}
    return r.get('chosen_arm') if r.get('pass') and r.get('chosen_arm') in ARMS else None


def map_open(out_dir=None):
    """The map replaces the paired test: step 0 finished, its gate chose no arm, and the REF-only checks passed."""
    f = checks_file(out_dir)
    r = json.loads(f.read_text()) if f.exists() else {}
    return bool(r.get('map_pass')) and r.get('chosen_arm') is None


def seed_allowed(a, events=None, chosen=None, mapped=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and not a.check
    if a.check:
        return seed in GATE_SEEDS[g] or (seed == PIPE[g] and lineage_of(a.cand) == P0)
    ch = checks_passed() if chosen is None else chosen
    evs = m112._events() if events is None else events
    arms = (REF, ch) if ch is not None else (REF,) if (map_open() if mapped is None else mapped) else ()
    return m112.prereg_id(evs) is not None and w in arms and seed in SEEDS[g]


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS,
              PIPE=PIPE, PIPELINE_SEEDS=sorted([*PIPE.values(), *(s for x in GATE_SEEDS.values() for s in x)]), SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_B, USED=USED,
              IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0, CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
              JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind(**over):
    """Point M139's eval driver (hence M112's module names) at M159, after the pinned drivers' import-time binds."""
    for k, v in {**REBIND, **over}.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M159: {k} is not in m139_hard_eval')
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """The standard stack's child (std_stack.install) + AIM after LIFE5."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M159: no forced Bomb steps')
    bind(**({'STAGES': {g: (*SD[g][:2], CAP30, SEEDS[g]) for g in ROWS}} if a.identity else {}))      # the committed episode was played at 30k
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M159: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M159 episode: seed / model / gate refused')
    std.install(a.stage, a.out_prefix, **std.STANDARD)
    install_aim(a.out_prefix, who_of_arm(a.cand))
    if a.check and int(a.seed) in GATE_SEEDS[g]:                              # short episodes of the mechanism gate
        sys.modules['m93_shield_sweep'].CAP = SHORT_CAP
    return m98.cmd_episode(argv)


def cmd_runner(a):
    m93, evs, ch = m112.apply(ROWS[0], 'cp1'), m112._events(), checks_passed()
    if m112.prereg_id(evs) is None or ch is None:
        sys.exit('M159 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard, ch):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(ch), a.shard, SHARDS['cp1']), 'cp1', int(a.shard))


def cmd_map_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not map_open():
        sys.exit('the M159 map needs its preregistration and passing REF-only checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = fec.shard_of(map_specs(), a.shard, SHARDS['map'])
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, 'map', int(a.shard))


# ------------------------------------------------------------------ load
def check_aim(r, who, rows, bombs, life_seek):
    """Pure (tested). The rule's record against the episode's own guard rows and Bombs -> list of failures."""
    bad, n = [], len(rows)
    act = {i for a, b in r['active'] for i in range(int(a), int(b) + 1)}
    if r['arm'] != who or int(r['decisions']) != n or int(r['observations']) != n + 1:
        bad.append('header')
    if not {int(q[0]) for q in r['changed']} <= act or act & {int(i) for i in life_seek}:
        bad.append('changed outside the rule, or active together with LIFE5')
    if any(not 0 <= int(i) < n or int(rows[int(i)][0]) != int(a) or int(rows[int(i)][1]) != int(b if who != REF else a) for i, a, b in r['changed']):
        bad.append('changed decisions do not match the guard rows')
    steps = {int(b['step']): b for b in bombs}
    if (r['bombs'] and who != AIMB) or len({q[1] for q in r['bombs']}) != len(r['bombs']) \
            or any(int(i) not in steps or int(steps[int(i)]['bombs_used_delta']) != 1 or int(s) < 2 for i, _, s in r['bombs']):
        bad.append('AIMB Bomb not executed once, or requested by another arm')
    return bad


def with_aim(eps, who):
    """DB, hold and LIFE5 records checked by their own drivers (std_stack.attach), then the AIM record. AIMB's own Bombs are taken out of the Bomb list first (kept in
    x['aim_bombs']): the pinned checks and reports know the other sources only and fail closed."""
    for x in eps:
        r = json.loads(pathlib.Path(f"{x['prefix']}.aim.json").read_text())
        own, x['aim_bombs'] = {int(q[0]) for q in r['bombs']}, []
        full = x['bomb']['bombs']
        if own:
            x['aim_bombs'] = [b for b in full if int(b['step']) in own]
            x['bomb'] = {**x['bomb'], 'bombs': [b for b in full if int(b['step']) not in own]}
        std.attach([x], **std.STANDARD)
        bad = check_aim(r, who, m150._rows(x, 'shield'), full, x['life5']['seek'])
        if bad:
            raise RuntimeError(f"aim-record integrity failure in {x['prefix']}: {bad}")
        x['arm'], x['aim'] = who, r
    return eps


def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], SEEDS[g] if seeds is None else seeds)
    return None if eps is None else with_aim(eps, who)


# ------------------------------------------------------------------ integrity of the pairing
def first_change(arm):
    """First decision at which ARM can leave REF: its first changed action or its own Bomb."""
    q = [int(c[0]) for c in arm['aim']['changed'][:1]] + [int(b[0]) for b in arm['aim']['bombs'][:1]]
    return min(q) if q else None


def prefix_equal(arm, ref):
    """No change: every field equal (M136's comparison incl. the comb record) and the same DB, hold and LIFE5 records. Else equal up to the first change."""
    i = first_change(arm)
    if i is None:
        return all(m136.k2_identity_compare(arm['prefix'], ref['prefix']).values()) and all(arm[k] == ref[k] for k in ('db', 'hold', 'life5'))
    ta, tr_, sa, sr = (m150._rows(x, s) for s in ('trace', 'shield') for x in (arm, ref))

    def upto(x):
        return ([b for b in x['bomb']['bombs'] if int(b['step']) < i], [q for q in x['bomb']['life_losses'] if int(q['step']) < i],
                [q for q in x['bomb']['requests'] if int(q[0]) < i], [q for q in x['learned']['learned_nonzero'] if int(q[0]) <= i],
                [q for q in x['db']['requests'] if int(q) < i], [w for w in x['db']['window'] if int(w[0]) < i],
                [q for q in x['hold']['alive_requests'] if int(q[0]) < i], [q for q in x['life5']['changed'] if int(q[0]) < i])
    return len(tr_) > i and ta[:i] == tr_[:i] and ta[i][1] == tr_[i][1] and ta[i][5] == tr_[i][5] and sa[:i] == sr[:i] and upto(arm) == upto(ref)


def _key(x):
    return lineage_of(x['cand']), int(x['ep']['seed'])


def pairing(arm, ref):
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_change': sum(first_change(x) is None for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not prefix_equal(x, k[_key(x)])]}


# ------------------------------------------------------------------ report
def lives_of(x):
    """(first LIFE item's first step, collected step) of one episode; None when absent."""
    al = x['life5']['items']
    got = [q[5] for q in al if q[6]]
    return (al[0][1] if al else None), (got[0] if got else None)


def stage6_mechanism(eps):
    out = {'episodes': len(eps), 'life_dropped': 0, 'life_collected': 0, 'drop_steps': [], 'frames_active': 0, 'changed_actions': 0, 'hits_while_active': 0,
           'aim_bombs': 0, 'reasons': {}, 'clears_after_3_or_more_lost_lives': 0, 'clears_by_30000': 0, 'alive_at_cap': 0,
           'first_enemy': {'seen': 0, 'mean_damage_share': None, 'frames_by_dx': {}, 'damage_by_dx': {}}}
    share = []
    for x in eps:
        d, c = lives_of(x)
        out['life_dropped'] += int(d is not None)
        out['life_collected'] += int(c is not None)
        out['drop_steps'] += [] if d is None else [d]
        act = {i for a, b in x['aim']['active'] for i in range(a, b + 1)}
        out['frames_active'] += len(act)
        out['changed_actions'] += len(x['aim']['changed'])
        out['hits_while_active'] += sum(int(h['step']) in act for h in x['bomb']['life_losses'])
        out['aim_bombs'] += len(x['aim']['bombs'])
        for k, n in x['aim']['reasons'].items():
            out['reasons'][k] = out['reasons'].get(k, 0) + n
        hs = m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs'])
        won = bool(x['ep']['report'].get('cleared'))
        out['clears_after_3_or_more_lost_lives'] += int(won and sum(not h['saved'] for h in hs) >= 3)
        out['clears_by_30000'] += int(cap40.cleared_by(x['ep']))
        out['alive_at_cap'] += int(not won and int(x['obs']['final']['game_over']) == 0)
        if x['aim']['enemies']:
            e, f = x['aim']['enemies'][0], out['first_enemy']
            f['seen'] += 1
            share.append(1.0 if d is not None else 1 - max(0.0, e['last_hp']) / e['max_hp'])
            for k in ('frames_by_dx', 'damage_by_dx'):
                for b, n in e[k].items():
                    f[k][b] = round(f[k].get(b, 0) + n, 1)
    out['drop_steps'].sort()
    out['first_enemy']['mean_damage_share'] = round(sum(share) / len(share), 4) if share else None
    return out


def report(eps, g):
    return {**m152.report(eps, g), 'life': m156.life_summary(eps), 'mechanism_m159': stage6_mechanism(eps)}


def _replay(out_dir, g, who, low):
    f = pathlib.Path(out_dir) / f'replay_{who}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == who)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir):
    out_dir, ch = pathlib.Path(out_dir), checks_passed(out_dir)
    rep, v, c, c30, pr, boot, pair, per = ({} for _ in range(8))
    gen = stage_ok = db_ok = True
    for g in ROWS:
        by = {w: load_own(out_dir, 'cp1', g, w) for w in (REF, ch)}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        c30[g] = {w: rep[g][w]['mechanism_m159']['clears_by_30000'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        db_ok = db_ok and not any(rep[g][w]['anatomy']['db_bad'] for w in by)
        pair[g], pr[g] = pairing(by[ch], by[REF]), m144.paired(o[ch], o[REF])
        boot[g] = {x: sum(int(o[ch][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok, 'ok': bool(db_ok and bad <= MISMATCH_MAX * n)}
    rr = {g: _replay(out_dir, g, ch, rep[g][ch]['lowest_clear']) for g in ROWS}
    out = {'chosen_arm': ch, 'report': rep, 'genuine_clears': c, 'clears_by_frame_30000': c30, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair,
           'integrity': integ, 'replays': rr, 'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=159)}
    out['rule'] = final_rule(v, c, ch, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok'])
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


SHOW = ('verdict', 'chosen_arm', 'rule', 'genuine_clears', 'clears_by_frame_30000', 'per_lineage', 'seed_paired', 'integrity', 'decisions', 'replays',
        'replay_decisions', 'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay each row's lowest-seed ARM clear in a fresh process; write cp1.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M159 episodes incomplete')
    ch = r0['chosen_arm']
    for g, r in r0['replays'].items():
        rd = od / f'replay_{ch}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'cp1' / g / cand(p, ch) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ the map (REF alone)
def map_claims(c, all_genuine, replays):
    """Pure (tested). {row: genuine clears of 48} -> the two first-capability claims."""
    return {g: {'genuine_clears_of_48': int(c[g]), 'wilson95': fec.wilson(int(c[g]), 48),
                'verdict': 'SUPPORTED' if int(c[g]) >= FIRST and all_genuine and replays[g] else 'NOT_SHOWN'} for g in FIRST_ROWS}


def compute_map(out_dir):
    od, rep, v = pathlib.Path(out_dir), {}, {}
    for g in ROWS:
        eps = load_own(od, 'map', g, REF)
        if eps is None:
            return {'verdict': 'INCOMPLETE'}
        rep[g], o = report(eps, g), m144.outcomes(eps, g)
        v[g] = {f'{p}/{x}': o[(p, x)][1] for p in PARENTS for x in SEEDS[g]}
    gen = all(r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok'] and not r['anatomy']['db_bad'] for r in rep.values())
    rr = {g: _replay(od, g, REF, rep[g]['lowest_clear']) for g in ROWS}
    c = {g: rep[g]['genuine_clears'] for g in ROWS}
    b = od / 'map' / 'budget.json'
    return {'genuine_clears': c, 'clears_by_frame_30000': {g: rep[g]['mechanism_m159']['clears_by_30000'] for g in ROWS}, 'clear_rate_wilson95': {
        g: fec.wilson(c[g], 48) for g in ROWS}, 'per_lineage': {g: rep[g]['per_lineage_genuine_clears'] for g in ROWS}, 'alive_at_cap': {
        g: rep[g]['mechanism_m159']['alive_at_cap'] for g in ROWS}, 'values': v, 'report': rep, 'replays': rr, 'all_clears_genuine': gen,
            'claims': map_claims(c, gen, {g: rr[g]['ok'] for g in ROWS}), 'decisions': sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None}


MAP_SHOW = ('claims', 'genuine_clears', 'clears_by_frame_30000', 'clear_rate_wilson95', 'per_lineage', 'alive_at_cap', 'replays', 'all_clears_genuine', 'decisions',
            'replay_decisions')


def cmd_collect_map(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['map'], 'map', od / 'map')
    r0 = compute_map(od)
    if 'replays' not in r0:
        sys.exit('M159 map episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{REF}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'map' / g / cand(p, REF) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute_map(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob(f'replay_{REF}_*/replay.json')))
    (od / 'map.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in MAP_SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def load_short(out, g, who, p, x):
    """One short episode (M156's loader: cap 1,500, no value check), with every record check."""
    pre = pathlib.Path(out) / 'gate' / g / cand(p, who) / BOMB / str(x)
    e, b, lr = (json.loads(pathlib.Path(f'{pre}{s}').read_text()) for s in ('.json', '.bomb.json', '.learned.json'))
    if e['cap'] != SHORT_CAP or e['seed'] != x or e['model_sha256'] != committed_model_sha(cand(p, who)) or e['difficulty_values'] != [STAGES[g][1]] \
            or e['guard_rows']['inconsistent']:
        raise RuntimeError(f'integrity failure in {pre}')
    return with_aim([{'prefix': pre, 'ep': e, 'bomb': b, 'learned': lr, 'cand': cand(p, who)}], who)[0]


def gate_pairs(out, who):
    rows = {}
    for g in ROWS:
        for x in GATE_SEEDS[g]:
            for p in PARENTS:
                on, off = load_short(out, g, who, p, x), load_short(out, g, REF, p, x)
                ta, tr_ = m150._rows(on, 'trace'), m150._rows(off, 'trace')
                k = first_change(on)
                n = min(len(ta), len(tr_)) if k is None else k
                (d1, c1), (d0, c0) = lives_of(on), lives_of(off)
                rows.setdefault(g, []).append({
                    'lineage': p, 'seed': x, 'dropped': d1, 'collected': c1 is not None, 'collected_step': c1, 'dropped_off': d0, 'collected_off': c0 is not None,
                    'hits_on': len(on['bomb']['life_losses']), 'hits_off': len(off['bomb']['life_losses']), 'bombs': on['aim']['bombs'],
                    'enemy_on': on['aim']['enemies'][:1], 'enemy_off': off['aim']['enemies'][:1], 'reasons_on': on['aim']['reasons'],
                    'changed': len(on['aim']['changed']), 'equal_up_to_first_change': ta[:n] == tr_[:n] and (k is not None or ta == tr_)})
    return rows



def cmd_step0(a):
    """Resumable: finished children are kept; every stage writes checks.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *std.PIN, 'm145_short_fresh.py', *m150.m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in ('m159_stage6_life.py', 'aim_layer.py', 'cap40.py', 'm159_cap_check.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}, 'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}, 'seed_scan': seed_scan()}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'seed_block_free': res['seed_scan']['free']}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps(res['static']), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M159 static checks failed: {res['seed_scan']}")
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)

    def play(specs):
        """[(key, group, cand, seed, prefix, worst, kw)]"""
        jobs = []
        for key, g, c, x, pre, worst, kw in specs:
            if not pathlib.Path(f'{pre}.json').exists():
                m112.apply(g, 'cp1')
                cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], x, BOMB, pre, **kw)
                jobs.append(lambda key=key, cm=cm, pre=pre, worst=worst: ck.run(key, cm, pre, worst))
        errs = m93.pool_run(jobs, a.nproc)
        if errs:
            sys.exit(f'checks episodes failed: {errs}')

    def short(who):
        return [(f'gate_{g}_{who}_{p}_{x}', g, cand(p, who), x, out / 'gate' / g / cand(p, who) / BOMB / str(x), SHORT_CAP + m98.EP_SLACK, {'check': True})
                for i in range(4) for g in ROWS for p in PARENTS for x in GATE_SEEDS[g][i:i + 1]]
    idp = out / 'identity' / 's6e' / IDENTITY[0] / BOMB / str(IDENTITY[3])
    play(short(REF))
    gates, res['gate'] = {}, {}
    while True:
        do, arm = next_arm(gates)
        if do != 'play':
            break
        play(short(arm))
        pairs = gate_pairs(out, arm)
        allp = [x for v in pairs.values() for x in v]
        gates[arm] = gate_rule(allp)
        res['gate'][arm] = {**gates[arm], 'per_row': {g: gate_rule(v) for g, v in pairs.items()}, 'prefix_equal': all(x['equal_up_to_first_change'] for x in allp),
                            'dropped': sum(x['dropped'] is not None for x in allp), 'dropped_off': sum(x['dropped_off'] is not None for x in allp),
                            'collected_off': sum(x['collected_off'] for x in allp), 'pairs_detail': pairs}
        save()
        print(json.dumps({arm: {k: v for k, v in res['gate'][arm].items() if k != 'pairs_detail'}}, default=str), flush=True)
    res['chosen_arm'] = arm
    save()
    if do == 'stop':
        res['pass'] = False
        print('M159 mechanism gate FAIL: no arm is chosen; the paired test is not played', flush=True)
        save()
    if a.gate_only:
        return int(do == 'stop')
    stopped, arm = do == 'stop', arm or REF                                   # after a failed gate the checks go on for the REF stack alone (the map)
    play([('identity_ref_s6e', 's6e', IDENTITY[0], IDENTITY[3], idp, CAP30 + m98.EP_SLACK, {'identity': True})]
         + [(f'pipeline_{arm}_{g}', g, cand(P0, arm), PIPE[g], out / 'pipeline' / g / cand(P0, arm) / BOMB / str(PIPE[g]), epw(g), {'check': True}) for g in ROWS])
    pipe, rp = {g: out / 'pipeline' / g / cand(P0, arm) / BOMB / str(PIPE[g]) for g in ROWS}, {g: out / 'replay' / g / 'replay' for g in ROWS}
    errs = m93.pool_run([lambda g=g: ck.run(f'replay_{g}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[g]),
                                                                 '--out-prefix', str(rp[g])], rp[g], epw(g))
                         for g in ROWS if not pathlib.Path(f'{rp[g]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = identity(idp)
    res['pipeline'], res['replay'] = {}, {}
    for g in ROWS:
        ep = load_own(out, 'pipeline', g, arm, [P0], [PIPE[g]])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'seed': PIPE[g], 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': bool(e['report'].get('cleared')), 'cap': e['cap'],
                              'frames': e['report']['frames'], 'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None, 'mechanism': stage6_mechanism([ep])}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions_checks'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['decisions_step0'] = used_before(a.out_dir)
    ok = bool(res['identity']['pass'] and all(x['prefix_equal'] for x in res['gate'].values())
                       and all(x['difficulty_ok'] and x['stage_ok'] and x['cap'] == CAP40 and (x['genuine'] is None or x['genuine'][0]) for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    res['pass'], res['map_pass'] = ok and not stopped, ok and stopped
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'map_pass', 'chosen_arm', 'decisions_checks', 'decisions_step0', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if ok else 1


def identity(idp):
    """Rule off, cap 30k = the committed M152 CP2 HOLD1 episode on every field, incl. the hold and death-bomb records."""
    c = m152.cand(P0, HOLD1)
    hit = [d for d in sorted(IDENTITY_SRC.iterdir()) if (d / 'cp2' / 's6e' / c / BOMB / f'{IDENTITY[3]}.json').exists()]
    if len(hit) != 1 or m152.m115.check_manifest(hit[0]):
        raise RuntimeError('identity source')
    ref = hit[0] / 'cp2' / 's6e' / c / BOMB / str(IDENTITY[3])
    eq = m136.k2_identity_compare(idp, ref)
    for k in ('db', 'hold'):
        eq[f'{k}_record'] = json.loads(pathlib.Path(f'{idp}.{k}.json').read_text()) == json.loads(pathlib.Path(f'{ref}.{k}.json').read_text())
    life, aim = (json.loads(pathlib.Path(f'{idp}.{k}.json').read_text()) for k in ('life5', 'aim'))
    return {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'life_items': life['items'], 'life5_changed': len(life['changed']),
            'aim_would_have_changed': len(aim['changed']), 'pass': all(eq.values())}


def used_before(out_dir):
    """Every step-0 decision: local checks, the cap check's runner shards, the alignment replays."""
    od, n = pathlib.Path(out_dir), 0
    for f in (od / 'checks' / 'budget.json', od / 'cap' / 'budget.json'):
        n += sum(json.loads(f.read_text())['charged'].values()) if f.exists() else 0
    f = od / 'alignment.json'
    return n + (int(json.loads(f.read_text())['decisions']) if f.exists() else 0)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m159-cp1', 'm159-map'):
        m150.add_runner_args(sub.add_parser(name))
    for name in ('step0', 'collect', 'collect-map'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--results-dir', default=str(RESULTS))
        s.add_argument('--gate-only', action='store_true')
    for name in ('recompute', 'recompute-map', 'shard-stops'):
        sub.add_parser(name).add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'shard-stops':
        r = map_stops(used_before(a.out_dir)) if map_open(a.out_dir) else shard_stops(used_before(a.out_dir), checks_passed(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'clears_by_frame_30000', 'seed_paired', 'integrity'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'recompute-map':
        r, prev = compute_map(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'map.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True) for k in MAP_SHOW[:-1])
        print(json.dumps({'map_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'m159-cp1': cmd_runner, 'm159-map': cmd_map_runner, 'step0': cmd_step0, 'collect': cmd_collect, 'collect-map': cmd_collect_map}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
