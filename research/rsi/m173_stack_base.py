#!/usr/bin/env python3
"""M173 (lane B, single run, eval only): which policy is the base of the final stack -- SHORT-143 v OWN-215 v SAFE-215, all under FULL + LASER, fresh seeds.

Brief claude/taisei-rsi-worker-brief-20261218-d.md, lane B 2 (supervisor Cycle 126).
H173a: OWN-215 under FULL + LASER clears more than SHORT-143 under FULL + LASER on fresh Stage 6 Hard / Lunatic seeds (M170's candidate, new seeds, guards).
H173b: the same for SAFE-215.
THIN DRIVER over M170's pinned driver (m170_own_stack.py, never edited), which is itself a thin wrapper over M166's: no new rule and no copy of a layer. Every
arm plays FULL + LASER = DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers with M166's own installer (its measurement-only comparison layer included), each
with its own Bomb head.
  REF  = SHORT-143 (old 18 time-to-impact inputs, as in M166 / M170).
  OWN  = OWN-215 with its swept inputs (m157_swept_inputs.install_swept + M170's sync-check answer), as in M170.
  SAFE = SAFE-215 with its swept inputs exactly as OWN, and its 18 x 18 skip layer loaded by M169's pinned loader (m169_safe_refit.install_skip_loader);
         every episode records whether the loaded policy carries the layer (`<prefix>.skip.json`, checked on load: present iff SAFE).
GAMES (three lineages, every arm plays every seed; caps Stage 6 40,000, Stage 5 30,000; value = cap if cleared else alive frames)
  primary  S6H 182496-182511, S6L 182512-182527: 16 seeds x 3 lineages = 96 pairs per comparison.
  guards   S5L 182528-182535, S6N 182536-182543, S5H 182544-182551: 8 seeds x 3 lineages = 72 pairs per comparison.   504 games.
CRITERIA (brief, verbatim in substance), for OWN and SAFE separately against REF. D = ARM - REF genuine clears over the primary rows (of 96);
  R = mean over the two primary rows of the mean-value ratio; guard D = ARM - REF genuine clears over the three guard rows (of 72).
  SUPPORTED iff D >= +10 AND R >= 1.04 AND guard D >= -3 AND every clear genuine AND the lowest-seed ARM clear of each primary row replays digest-equal.
  FALSIFIED iff D <= 0 OR R < 1.00. Else INDETERMINATE.
  BASE RULE (declared before any game): both SUPPORTED -> the one with the larger primary D becomes the stack base (tie -> larger R; exact tie -> OWN-215,
  M170's candidate); one SUPPORTED -> that one; none -> SHORT-143 stays.
  Report only: SAFE v OWN head to head, lives lost, hits by killer, overrides per 1,000, each lineage, lineage-dropped D, seed-cluster bootstrap of D.
STEP 0 (<= 400,000): pins, model gates, seed scan; REF = one committed M166 LASER episode on every field and record (M170's identity); OWN = one committed M170
  OWN episode on every field and record (swept record included); SAFE in the stack and SAFE alone (M169's evaluation child, skip loader included) on one Stage 6
  Hard pipeline seed: every input vector and movement logit equal up to and including the first decision at which a layer acts; skip layer present; replay.
BUDGET <= 12.5M soft, hard 14M. `main` = 24 shards of 21 games (each: its S6H and S6L games first, then S6N, S5L, S5H). A shard's stop = its equal share of
  what is left below the hard stop after step 0 and the replay reserve. An episode cut by a stop (or crashed) is played later, unchanged, by `rest`
  (3 shards over the missing list) from what is left below the hard stop; if that is not possible the cut rows are INCOMPLETE.
Modes: episode / replay / alone (children), step0, m173-main / m173-rest (runner entries), shard-stops, rest-stops, collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m170_own_stack.py': 'c548aab505b8283b660efb0a8bf25fcd3312a483046ce4981d284b88addb9cdf',
       'm169_safe_refit.py': '7eb0b7a28936a444fe5f81407996f167065764764bbe4877977cdd5c4733f5f1',
       'm169_safe_eval.py': '8ebf80a9d4f51950d14fd6506653c6d279ea3c6a5f2c7a9dd0695fa5bf68f3e0'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M173: the pinned {_f} differs')
import m170_own_stack as m170  # noqa: E402  (pinned; its import-time bind is replaced by bind() below)

m166, m165, m150, m112, m144, m98, e9, fec, m145, m149 = m170.m166, m170.m165, m170.m150, m170.m112, m170.m144, m170.m98, m170.e9, m170.fec, m170.m145, m170.m149
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M173', 'M173 preregistration', 'M173 CP1', 'M173 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm173_stack_base_20261218'
RESULTS, PARENTS, BOMB, P0, CAP30, CAP40 = m166.RESULTS, list(m166.PARENTS), m166.BOMB, 48600, m166.CAP30, m166.CAP40
REF, OWN, SAFE = 'ref', 'own', 'safe'
WHO, ARMS = (REF, OWN, SAFE), (OWN, SAFE)
SWEPT = (OWN, SAFE)
PREFIX = {REF: 'm173_ref_short143_of_', OWN: 'm173_own_own215_of_', SAFE: 'm173_safe_safe215_of_'}
SWITCHES = m166.SWITCHES[m166.ARM]                                      # FULL + LASER for every arm
PRIMARY, GUARDS = ('s6h', 's6l'), ('s6n', 's5l', 's5h')
ROWS = PRIMARY + GUARDS
SEEDS = {'s6h': list(range(182496, 182512)), 's6l': list(range(182512, 182528)), 's5l': list(range(182528, 182536)), 's6n': list(range(182536, 182544)),
         's5h': list(range(182544, 182552))}
SD = {'s6h': (6, 3, CAP40), 's6l': (6, 4, CAP40), 's6n': (6, 2, CAP40), 's5l': (5, 4, CAP30), 's5h': (5, 3, CAP30)}
STAGES = {g: (*SD[g], SEEDS[g]) for g in ROWS}
PIPE_ROW, PIPE_SEED = 's6h', 187560
SCAN_BLOCKS = ((182496, 182551), (187560, 187569))
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 182495), (183000, 187559), (187980, 188455), (42152, 42167), (43000, 43099)]
# identity -> (row, lineage, seed, committed episode prefix): REF = M170's own identity (an M166 LASER episode made on an Intel runner); OWN = the shortest
# M170 OWN episode of an Intel runner (main-s3 / main-s8)
IDENTITY = {REF: ('s6h', 48500, 182123, m166.OUT_DIR / 'cp1' / 's6h' / f'{m166.PREFIX[m166.ARM]}48500' / BOMB / '182123'),
            OWN: ('s6h', 48500, 182122, m170.OUT_DIR / 'cp1' / 's6h' / f'{m170.PREFIX[m170.ARM]}48500' / BOMB / '182122')}
CHECKS_LIMIT, SHARDS, REST_SHARDS = 400_000, 24, 3
BUDGET, TOTAL_HARD_STOP = 12_500_000, 14_000_000
JOBS = {'main': 'm173-main-20261218', 'rest': 'm173-rest-20261218'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
MIN_D, MIN_R, GUARD_D, FALS_D, FALS_R = 10, Fraction(104, 100), -3, 0, Fraction(1)
SAFE_JOB = 'm169-train-20261218'
SAFE_TRAIN = HERE / 'evidence' / 'm169_safe_refit_20261218' / 'train' / 'train.json'
lineage_of = e9.lineage_of


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M173 candidate: {c}')


def safe_path(p):
    return RESULTS / SAFE_JOB / f'train-safe-{p}' / f'm169_safe_of_{p}' / 'cp1_model_phase215.pt'


def model_path(c):
    w, p = who_of_arm(c), lineage_of(c)
    return {REF: lambda: m170.model_path(m170.cand(p, m170.REF)), OWN: lambda: m170.own_path(p), SAFE: lambda: safe_path(p)}[w]()


def committed_model_sha(c):
    """REF, OWN: M170's gates. SAFE: M169's gate (phase-215 state == runner manifest) AND M169's passing training report."""
    w, p = who_of_arm(c), lineage_of(c)
    if w != SAFE:
        return m170.committed_model_sha(m170.cand(p, m170.REF if w == REF else m170.ARM))
    f = safe_path(p)
    if not f.exists() or not SAFE_TRAIN.exists() or json.loads(SAFE_TRAIN.read_text()).get('pass') is not True:
        return None
    h = m149._gated_sha(f, 215)
    return h if h is not None and fec.sha256(f) == h else None


def epw(g):
    return e9.EPW[SD[g][2]]


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g is None:
        return False
    w, p = who_of_arm(a.cand), lineage_of(a.cand)
    if a.identity:
        return not a.check and w in IDENTITY and (g, p, seed) == IDENTITY[w][:3]
    if a.check:
        return w == SAFE and (g, p, seed) == (PIPE_ROW, P0, PIPE_SEED)
    return g in ROWS and seed in SEEDS[g] and m112.prereg_id(m112._events() if events is None else events) is not None


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


REBIND = {**m170.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=ROWS,
                                PIPE={PIPE_ROW: PIPE_SEED}, PIPELINE_SEEDS=[PIPE_SEED], SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET,
                                TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                                committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    for k, v in REBIND.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M173: {k} is not in m139_hard_eval')
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ children
def install_skip(prefix, safe):
    """SAFE: M169's pinned skip loader. Every arm: a read-only record of the loaded policy (skip layer present, its weight digest, the checkpoint's sha)."""
    import numpy as np
    from native_rl import torch_ppo
    if safe:
        import m169_safe_refit as rf
        rf.install_skip_loader()
    inner = torch_ppo.load_policy

    def load_policy(path, device='cpu'):
        model, meta = inner(path, device)
        w = getattr(model, 'skip', None)
        rec = {'skip': w is not None, 'model_sha256': fec.sha256(path), 'class': type(model).__name__,
               'skip_weight_sha256': None if w is None else hashlib.sha256(np.ascontiguousarray(w.weight.detach().numpy()).tobytes()).hexdigest()}
        pathlib.Path(f'{prefix}.skip.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
        return model, meta
    torch_ppo.load_policy = load_policy


def cmd_episode(argv):
    """M166's child with the model of the candidate; OWN and SAFE read swept inputs (as in M170); SAFE loads its skip layer."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M173: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M173: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M173 episode: seed / model / gate refused')
    w = who_of_arm(a.cand)
    if w in SWEPT:
        import m157_swept_inputs as m157
        rec = m157.install_swept(independent=bool(a.check))         # rebinds the observation block only, not the env class
        import tti_fork2 as f2
        f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    m166.install(a.stage, a.out_prefix, SWITCHES)                   # its first act needs the unpatched env class
    if w in SWEPT:
        m170.install_swept_record(a.out_prefix, rec)
    install_skip(a.out_prefix, w == SAFE)
    if a.check:
        m170.install_inputs(f'{a.out_prefix}.inputs.npz')
    return m98.cmd_episode(argv)


def cmd_alone(argv):
    """Step 0 only: SAFE-215 alone through M169's pinned evaluation child (skip loader included) on the pipeline seed (Stage 6 Hard added to its row table,
    cap 30,000), every input and movement logit recorded."""
    import m169_safe_eval as e169
    ev63, ev = e169.ev63, e169.ev
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    c = e169.cand(P0, e169.SAFE)
    for m in (ev63, ev):
        m.SD = dict(m.SD, **{PIPE_ROW: SD[PIPE_ROW][:2]})
        m.seed_allowed = lambda cc, g, s, mode, events=None: (cc, g, int(s)) == (c, PIPE_ROW, PIPE_SEED)
    ev63.CAPS = dict(ev63.CAPS, **{PIPE_ROW: 30_000})
    real = ev.install_window_recorder
    if real is not e169.install_recorders:
        sys.exit('M173 alone: unexpected recorder hook (the skip loader would be missing)')

    def recorders(prefix):
        real(prefix)
        install_skip(prefix, False)                                 # record only: the loader above is M169's own
        m170.install_inputs(f'{prefix}.inputs.npz')
    ev.install_window_recorder = recorders
    return ev63.cmd_episode(['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', c, '--row', PIPE_ROW, '--seed', str(PIPE_SEED),
                             '--model-sha256', str(e169.committed_model_sha(c)), '--out-prefix', a.out_prefix, '--set', 'run'])


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, arm, rows):
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][arm]} for g in rows}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][arm]} for g in rows}, rows)


def final_rule(v, c, arm, all_genuine, replays_ok):
    m, gm = measures(v, c, arm, PRIMARY), measures(v, c, arm, GUARDS)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard_D': gm['D'] >= GUARD_D, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'guard': gm, 'conditions': cond, 'verdict': o,
            'thresholds': {'D': MIN_D, 'R': MIN_R, 'guard_D': GUARD_D, 'falsified': f'D <= {FALS_D} or R < 1'}}


def base_rule(r):
    """r = {OWN: final_rule, SAFE: final_rule} -> the base of the stack (declared before any game)."""
    ok = [w for w in ARMS if r[w]['verdict'] == 'SUPPORTED']
    if not ok:
        return {'base': 'SHORT-143', 'who': REF, 'supported': []}
    best = max(ok, key=lambda w: (r[w]['D'], r[w]['R'], w == OWN))
    return {'base': {OWN: 'OWN-215', SAFE: 'SAFE-215'}[best], 'who': best, 'supported': ok}


def head_to_head(v, c, rows):
    """Report only: SAFE v OWN with OWN as reference."""
    return m144.measures({g: {m144.REF: v[g][OWN], m144.ARM: v[g][SAFE]} for g in rows}, {g: {m144.REF: c[g][OWN], m144.ARM: c[g][SAFE]} for g in rows}, rows)


def lineage_dropped(per, arm, rows=PRIMARY):
    """Report only. per = {row: {who: {lineage: genuine clears}}} -> primary D with each lineage left out."""
    return {str(q): sum(int(per[g][arm][str(p)]) - int(per[g][REF][str(p)]) for g in rows for p in PARENTS if p != q) for q in PARENTS}


# ------------------------------------------------------------------ queue and budget (tested)
def row_specs(g):
    """Seed-major; the nine (lineage, arm) games of a seed rotated by the seed index (as M169's run_specs), so that every shard mixes the arms."""
    per = [(p, w) for p in PARENTS for w in WHO]
    return [(g, cand(p, w), SD[g][0], SD[g][1], x, False, epw(g)) for i, x in enumerate(SEEDS[g]) for p, w in (per[(7 * i + k) % len(per)] for k in range(len(per)))]


def all_specs():
    return [s for g in ROWS for s in row_specs(g)]


def shard_specs(i):
    """Shard i: every SHARDS-th game of each row, primary rows first."""
    return [s for g in ROWS for s in fec.shard_of(row_specs(g), i, SHARDS)]


def shard_worst(i):
    return sum(s[-1] for s in shard_specs(i))


REPLAYS = len(ARMS) * len(PRIMARY) * (CAP40 + 15)


def shard_stops(used):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // SHARDS
    st = {i: min(share, shard_worst(i)) for i in range(SHARDS)}
    return {'ok': share > 0, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': int(used) + REPLAYS + sum(st.values())}


def delivered(results=RESULTS, phases=('main', 'rest')):
    have = set()
    for ph in phases:
        root = pathlib.Path(results) / JOBS[ph]
        if not root.exists():
            continue
        for d in sorted(x for x in root.iterdir() if x.is_dir()):
            have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'{ph}/*/*/{BOMB}/*.json') if f.stem.isdigit()}
    return have


def missing_specs(results=RESULTS):
    """Counted games that no committed `main` shard delivered (read after every main shard has ended)."""
    have = delivered(results, ('main',))
    return [s for s in all_specs() if (s[0], s[1], s[4]) not in have]


def rest_specs(i, results=RESULTS):
    return fec.shard_of(missing_specs(results), i, REST_SHARDS)


def rest_stops(used, results=RESULTS):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // REST_SHARDS
    st = {i: min(share, sum(s[-1] for s in rest_specs(i, results))) for i in range(REST_SHARDS)}
    return {'ok': share > 0, 'missing': len(missing_specs(results)), 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS,
            'total_if_all_stop': int(used) + REPLAYS + sum(st.values())}


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M173 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = rest_specs(a.shard) if phase == 'rest' else shard_specs(a.shard)
    if not specs or int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("no games, or per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ load
@contextlib.contextmanager
def model_shas(who):
    """m150._load compares every episode's model with M145's pinned SHORT-143 shas; for OWN / SAFE: their committed ones."""
    keep = m145.SHORT_SHA
    if who != REF:
        m145.SHORT_SHA = {p: committed_model_sha(cand(p, who)) for p in PARENTS}
    try:
        yield
    finally:
        m145.SHORT_SHA = keep


def check_side_records(x, who):
    """Pure (tested). The swept-input record exists iff OWN / SAFE and answered every decision; the skip record says SAFE iff SAFE, for this episode's model."""
    bad, sw, sk = [], x.get('swept'), x.get('skip')
    if (sw is not None) != (who in SWEPT):
        bad.append('swept record presence')
    elif sw is not None and (sw['calls'] != x['ep']['decisions'] + 1 or sw['independent_mismatches']):
        bad.append('swept inputs did not answer every decision')
    if sk is None or sk['skip'] != (who == SAFE) or sk['model_sha256'] != x['ep']['model_sha256']:
        bad.append('skip record')
    return bad


def load(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """This task's episodes; every layer's own pinned record check runs (fail closed), then the swept and skip records."""
    seeds = SEEDS[g] if seeds is None else seeds
    with model_shas(who):
        eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], seeds)
    if eps is None:
        return None
    for x in m166.attach(eps, SWITCHES):
        x['arm'] = who
        f, k = pathlib.Path(f"{x['prefix']}.swept.json"), pathlib.Path(f"{x['prefix']}.skip.json")
        x['swept'] = json.loads(f.read_text()) if f.exists() else None
        x['skip'] = json.loads(k.read_text()) if k.exists() else None
        bad = check_side_records(x, who)
        if bad:
            raise RuntimeError(f"record integrity failure in {x['prefix']}: {bad}")
    return eps


def _replay(out_dir, g, who, low):
    f = pathlib.Path(out_dir) / f'replay_{who}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == who)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


def compute(out_dir):
    od = pathlib.Path(out_dir)
    rep, v, c, per, over, boot, pr = ({} for _ in range(7))
    gen = {w: True for w in WHO}
    db_ok, missing = True, {}
    for g in ROWS:
        by = {w: load(od, 'cp1', g, w) for w in WHO}
        missing[g] = [w for w, x in by.items() if x is None]
        if missing[g]:
            continue
        rep[g] = {w: m166.report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g], per[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}, {w: rep[g][w]['per_lineage_genuine_clears'] for w in WHO}
        v[g], over[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in WHO}, {w: m170.overrides(x) for w, x in by.items()}
        for w in WHO:
            gen[w] = gen[w] and rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] and rep[g][w]['all_episodes_stage_ok']
            db_ok = db_ok and not rep[g][w]['anatomy']['db_bad']
        pr[g] = {f'{w}_v_ref': m144.paired(o[w], o[REF]) for w in ARMS}
        pr[g]['safe_v_own'] = m144.paired(o[SAFE], o[OWN])
        boot[g] = {w: {x: sum(int(o[w][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]} for w in ARMS}
    if any(missing.values()):
        return {'verdict': 'INCOMPLETE', 'missing': missing}
    rr = {w: {g: _replay(od, g, w, rep[g][w]['lowest_clear']) for g in PRIMARY} for w in ARMS}
    rules = {w: final_rule(v, c, w, gen[REF] and gen[w] and db_ok, all(x['ok'] for x in rr[w].values())) for w in ARMS}
    out = {'task': TASK_ID, 'rules': rules, 'base': base_rule(rules), 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'overrides': over, 'replays': rr,
           'all_clears_genuine': gen, 'db_bombs_ok': db_ok,
           'head_to_head_safe_v_own': {'primary': head_to_head(v, c, PRIMARY), 'guards': head_to_head(v, c, GUARDS)},
           'lineage_dropped_D': {w: lineage_dropped(per, w) for w in ARMS},
           'D_seed_cluster_bootstrap95_report_only': {w: m144.cluster_bootstrap({g: boot[g][w] for g in PRIMARY}, seed=173) for w in ARMS},
           'lives_lost': {g: {w: rep[g][w]['deaths'] for w in WHO} for g in ROWS},
           'hits_by_killer': {g: {w: rep[g][w]['mechanism_m155'].get('killers_of_hits') for w in WHO} for g in ROWS},
           'endings': {g: {w: rep[g][w]['endings'] for w in WHO} for g in ROWS}, 'values': v, 'report': rep}
    out['verdict'] = {w: rules[w]['verdict'] for w in ARMS}
    b = [od / f for f in ('budget_main.json', 'budget_rest.json')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


SHOW = ('verdict', 'base', 'rules', 'genuine_clears', 'per_lineage', 'lineage_dropped_D', 'head_to_head_safe_v_own', 'lives_lost', 'hits_by_killer', 'endings',
        'seed_paired', 'overrides', 'decisions', 'replays', 'replay_decisions', 'D_seed_cluster_bootstrap95_report_only', 'missing')


def cmd_collect(a):
    m93, od, runners = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), {}
    for ph in JOBS:
        if not (RESULTS / JOBS[ph]).exists():
            continue
        _, runners[ph] = fec.collect_outputs(RESULTS / JOBS[ph], ph, od / 'cp1')
        (od / 'cp1' / 'budget.json').replace(od / f'budget_{ph}.json')
    r0 = compute(od)
    if 'replays' not in r0:
        print(json.dumps(r0, default=str, indent=1))
        sys.exit('M173 episodes incomplete')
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
    (od / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def used_before(out_dir):
    f = pathlib.Path(out_dir) / 'checks' / 'budget.json'
    return sum(json.loads(f.read_text())['charged'].values()) if f.exists() else 0


def identity_equal(pre, ref, who):
    """Every field of M136's comparison and every record the committed episode has (M166's), plus the comparison and the swept-input records."""
    eq = m166.compare_identity(pre, ref, who)
    for s in ('compare', 'swept'):
        b = pathlib.Path(f'{ref}.{s}.json')
        if b.exists():
            a = pathlib.Path(f'{pre}.{s}.json')
            eq[f'{s}_record'] = a.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


def cmd_step0(a):
    import numpy as np
    m93, od, work = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    res = {'task': TASK_ID, 'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m170.PIN, *m166.PIN]}, 'driver_sha256': fec.sha256(__file__), 'library_sha256': fec.sha256(a.library),
           'cpu': m93.m85_cpu(), 'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}, 'LANG': os.environ.get('LANG'),
           'seed_scan': seed_scan(), 'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    if not res['seed_scan']['free'] or any(x['committed'] is None or x['committed'] != x['sha256'] for x in res['models'].values()):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit(json.dumps({k: res[k] for k in ('seed_scan', 'models')}, indent=1, default=str))
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    idp = {w: out / 'identity' / IDENTITY[w][0] / cand(IDENTITY[w][1], w) / BOMB / str(IDENTITY[w][2]) for w in IDENTITY}
    pipe = out / 'pipeline' / PIPE_ROW / cand(P0, SAFE) / BOMB / str(PIPE_SEED)
    alone, rp = work / 'alone' / str(PIPE_SEED), out / 'replay' / 'replay'

    def stack(pre, c, row, seed, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            ck.run(f"episode_{'identity_' + who_of_arm(c) if kw.get('identity') else 'pipeline'}", m93.episode_cmd(a, c, *SD[row][:2], seed, BOMB, pre, **kw), pre, epw(row))

    def solo():
        if not pathlib.Path(f'{alone}.report.jsonl.gz').exists():
            if not ck.bud.reserve('alone', 30_015):
                raise RuntimeError('checks budget')
            alone.parent.mkdir(parents=True, exist_ok=True)
            rc, wall = m93._run(ME + ['alone', '--library', a.library, '--resource-path', a.resource_path, '--out-prefix', str(alone)], f'{alone}.log')
            n = len(np.load(f'{alone}.inputs.npz')['x']) if rc == 0 else 30_015
            ck.bud.settle('alone', n, {'job': 'alone', 'rc': rc, 'wall_s': wall})
            if rc:
                raise RuntimeError(f'alone rc {rc}')
    jobs = [lambda w=w: stack(idp[w], cand(IDENTITY[w][1], w), IDENTITY[w][0], IDENTITY[w][2], identity=True) for w in IDENTITY]
    errs = m93.pool_run([lambda: stack(pipe, cand(P0, SAFE), PIPE_ROW, PIPE_SEED, check=True), solo, *jobs], a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    if not pathlib.Path(f'{rp}.json').exists():
        ck.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe), '--out-prefix', str(rp)], rp, epw(PIPE_ROW))
    res['identity'] = {}
    for w, (g, p, x, ref) in IDENTITY.items():
        ep = load(out, 'identity', g, w, [p], [x])[0]
        eq = identity_equal(idp[w], ref, w)
        res['identity'][w] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()),
                              'acted': {k: len(ep[k]['changed']) for k in ('life5', 'aim', 'contact', 'compare')}, 'skip': ep['skip']}
    q = load(out, 'pipeline', PIPE_ROW, SAFE, [P0], [PIPE_SEED])[0]
    m112.apply(PIPE_ROW, 'cp1')
    tr, sh = m150._rows(q, 'trace'), m150._rows(q, 'shield')
    f = pathlib.Path(f'{pipe}.inputs.npz')
    if f.exists():
        (work / 'stack.inputs.npz').write_bytes(f.read_bytes())     # tens of MB: compared here, not committed
        f.unlink()
    z, y = np.load(work / 'stack.inputs.npz'), np.load(f'{alone}.inputs.npz')
    solo_rows = m150._rows({'prefix': str(alone)}, 'tti')
    first = m170.first_acting(tr, {int(b['step']) for b in q['bomb']['bombs']}, solo_rows)
    solo_skip = json.loads(pathlib.Path(f'{alone}.skip.json').read_text())
    r, won = json.loads(pathlib.Path(f'{rp}.json').read_text()), bool(q['ep']['report'].get('cleared'))
    res['pipeline'] = {'seed': PIPE_SEED, 'decisions': q['ep']['decisions'], 'cleared': won, 'deaths': q['ep']['report']['deaths'], 'frames': q['ep']['report']['frames'],
                       'cap': q['ep']['cap'], 'genuine': m112.genuine(q, PIPE_ROW) if won else None, 'swept': q['swept'], 'skip': q['skip'], 'skip_alone': solo_skip,
                       'overrides': m170.overrides([q]), 'endings': m166.endings([q], PIPE_ROW), 'first_shield_override': next((i for i, s in enumerate(sh) if s[2]), None),
                       'inputs_v_alone': m170.inputs_prefix((z['x'], z['lg']), (y['x'], y['lg']), first), 'alone_decisions': len(y['x']),
                       'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    jl = json.loads((out / 'budget.json').read_text())
    res['seconds_per_1000_decisions'] = {j['job']: round(1000 * j['wall_s'] / jl['charged'][j['job']], 1) for j in jl['jobs']}
    res['decisions'] = used_before(od)
    pl = res['pipeline']
    same_skip = pl['skip']['skip'] and solo_skip['skip'] and pl['skip']['skip_weight_sha256'] == solo_skip['skip_weight_sha256']
    res['pass'] = bool(all(x['pass'] for x in res['identity'].values()) and pl['inputs_v_alone']['equal'] and pl['inputs_v_alone']['compared'] > 100 and pl['cap'] == CAP40
                       and pl['swept']['independent'] and same_skip and (pl['genuine'] is None or pl['genuine'][0]) and pl['replay']['pass'] and pl['replay']['digest_equal']
                       and res['decisions'] <= CHECKS_LIMIT)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'seconds_per_1000_decisions')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'alone':
        return cmd_alone(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for ph in JOBS:
        m150.add_runner_args(sub.add_parser(f'm173-{ph}'))
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
    sub.add_parser('recompute').add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('shard-stops').add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('rest-stops')
    s.add_argument('--used', type=int, required=True)
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'rest-stops':
        r = rest_stops(a.used)
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rules', 'base', 'genuine_clears', 'endings', 'seed_paired', 'overrides', 'lives_lost', 'hits_by_killer'))
        print(json.dumps({'verdict': r.get('verdict'), 'result_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m173-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
