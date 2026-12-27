#!/usr/bin/env python3
"""M186 (lane B): MOVE (M182's refit, 630 inputs) as the policy inside the final stack (FULL + LASER, unchanged) v the stack with SAFE-215.

Brief claude/taisei-rsi-worker-brief-20261222-b.md, lane B item 4 (supervisor Cycle 146; replaces M184).
H186: MOVE inside the final stack clears more Stage 6 Hard / Lunatic than the stack with SAFE-215.
THIN DRIVER over M173's pinned driver (m173_stack_base.py, never edited; its module names are rebound below, as M173 rebinds M170's): every arm plays FULL + LASER =
  DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers with M166's own installer, each with its own Bomb head, swept inputs and M169's skip loader.
  SAFE = SAFE-215 exactly as M173's SAFE arm.
  MOVE = M182's MOVE with M182's input hook: M175's 18 appended moving-laser hit times (m175.hook_swept around M157's install_swept) and M175's model loader
         (630 inputs, add_in), installed on top of M169's skip loader, under M173's read-only loaded-policy record; `<prefix>.m186.json` records the input width.
GATE (known seeds; only MOVE is played): S6H 182496-182511, S6L 182512-182527 (40,000), 16 seeds x 3 lineages = 96 MOVE games v M173's committed SAFE-215 games
  on the same seeds (evidence/m173_stack_base_20261218/result.json, sha-checked). D = MOVE - SAFE genuine clears (of 96); R = mean over the two rows of the
  mean-value ratio. PASS iff D >= +5 AND R >= 1.00 AND every MOVE clear genuine AND the death-bomb records clean. A miss = H186 FALSIFIED at the gate. Never a claim.
FINAL (fresh seeds, both arms played, interleaved; only after an unambiguous 'M186 gate' PASS event): primary S6H 182856-182879, S6L 182880-182903 (40,000):
  24 seeds x 3 lineages = 144 pairs; guards S5L 182904-182911, S5H 182912-182919 (30,000): 48 pairs.
  SUPPORTED iff D >= +12 of 144 AND R >= 1.03 AND guard D >= -3 AND no lineage below SAFE - 3 clears on the primary rows AND every clear genuine AND the lowest-seed
  MOVE clear of each primary row replays digest-equal. FALSIFIED iff D <= 0 OR R < 1.00. Else INDETERMINATE.
  Report: lives lost, hits by killer, Bombs (all / before a hit / death-bombs), shield overrides, endings, per lineage.
STEP 0 (<= 300,000): pins, model gates, seed scan of the pipelines 187710-187719 and of the final block 182856-182919;
  (a) SAFE-215 path = a committed M173 SAFE game on every field and record (M166's identity comparison + compare / swept records);
  (b) MOVE in the stack on the pipeline seed S6H 48600 / 187710 (cap 40,000; independent swept recomputation, inputs recorded) and MOVE alone through M182's CP1 child
      on the same seed (cap 30,000): every input vector and movement logit equal up to and including the first decision at which a layer acts; input width 630 in both;
      digest-equal replay of the stack game. MOVE alone in M182's child = a committed M182 CP1 MOVE game is M185 step 0's identity (same child), required to pass.
BUDGET soft 15M, hard 17M in all. gate: 8 shards of 12 MOVE games, stop = own worst case; final: 24 shards of 16 games, stop = equal share of what is left below
  the hard stop after step 0, the gate and the replay reserve; cut final games -> `m186-rest` (3 shards).
Modes: episode / replay / alone (children), step0, m186-gate / m186-final / m186-rest (runner entries), final-stops, rest-stops, collect-gate, collect, recompute, seed-scan."""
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
PIN = {'m173_stack_base.py': 'ef21601369b355148e711a2f87b48d7bb0743de19084cc9856303bbcbed6dfcd',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M186: the pinned {_f} differs')
import m182_cp1_eval as m82  # noqa: E402  (first: imports m175 before any installer, as M182 does)
import m173_stack_base as m173  # noqa: E402  (pinned; its names are rebound below)

m175, m170, m166, m150, m112, m144, m98, e9, fec, m149 = m82.m175, m173.m170, m173.m166, m173.m150, m173.m112, m173.m144, m173.m98, m173.e9, m173.fec, m173.m149
TASK_ID, PREREG_MARK, GATE_MARK = 'M186', 'M186 preregistration', 'M186 gate'
OUT_DIR = HERE / 'evidence' / 'm186_move_stack_20261222'
M173_OUT = m173.OUT_DIR
RESULTS, PARENTS, BOMB, P0, CAP30, CAP40 = m173.RESULTS, list(m173.PARENTS), m173.BOMB, 48600, m173.CAP30, m173.CAP40
SAFE, MOVE = 'safe', 'move'
WHO, ARMS = (SAFE, MOVE), (MOVE,)
PREFIX = {SAFE: 'm186_safe_safe215_of_', MOVE: 'm186_move_move_of_'}
PRIMARY, GUARDS = ('s6h', 's6l'), ('s5l', 's5h')
ROWS = PRIMARY + GUARDS
GATE_SEEDS = {'s6h': list(range(182496, 182512)), 's6l': list(range(182512, 182528))}
FINAL_SEEDS = {'s6h': list(range(182856, 182880)), 's6l': list(range(182880, 182904)), 's5l': list(range(182904, 182912)), 's5h': list(range(182912, 182920))}
SD = {'s6h': (6, 3, CAP40), 's6l': (6, 4, CAP40), 's5l': (5, 4, CAP30), 's5h': (5, 3, CAP30)}
STAGES = {g: (*SD[g], GATE_SEEDS.get(g, []) + FINAL_SEEDS[g]) for g in ROWS}
PIPE_ROW, PIPE_SEED = 's6h', 187710
SCAN_BLOCKS = ((182856, 182919), (187710, 187719))
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 182855), (183000, 187709), (187720, 188455), (42152, 42167), (43000, 43099)]
IDENTITY = {SAFE: ('s6h', 48600, None, None)}                               # filled by identity_ref(): a committed M173 SAFE game made on an Intel runner
CHECKS_LIMIT, GATE_SHARDS, FINAL_SHARDS, REST_SHARDS = 300_000, 8, 24, 3
BUDGET, TOTAL_HARD_STOP = 15_000_000, 17_000_000
JOBS = {'gate': 'm186-gate-20261222', 'final': 'm186-final-20261222', 'rest': 'm186-rest-20261222'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
GATE_D, GATE_R = 5, Fraction(1)
MIN_D, MIN_R, GUARD_D, LINEAGE_GUARD, FALS_D, FALS_R = 12, Fraction(103, 100), -3, -3, 0, Fraction(1)
M185_CHECKS = HERE / 'evidence' / 'm185_move_bomb_swap_20261222' / 'checks' / 'checks.json'
lineage_of = e9.lineage_of
M173_SAFE_PREFIX, M173_MAIN_JOB = m173.PREFIX[m173.SAFE], m173.JOBS['main']     # M173's own names, kept before bind() rebinds the module


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M186 candidate: {c}')


def model_path(c):
    w, p = who_of_arm(c), lineage_of(c)
    return m173.safe_path(p) if w == SAFE else m82.model_path(m82.cand(p, m82.ARM))


def committed_model_sha(c):
    """SAFE: M173's gate for SAFE-215 (phase-215 state == runner manifest, M169's passing training report) and the pinned SAFE-215 sha of M174.
    MOVE: M182's gate (file == fit record == manifest == the sha G1 was read with, G1 PASS)."""
    w, p = who_of_arm(c), lineage_of(c)
    if w == MOVE:
        return m82.committed_model_sha(m82.cand(p, m82.ARM))
    f = m173.safe_path(p)
    if not f.exists() or not m173.SAFE_TRAIN.exists() or json.loads(m173.SAFE_TRAIN.read_text()).get('pass') is not True:
        return None
    h = m149._gated_sha(f, 215)
    return h if h is not None and fec.sha256(f) == h == m82.c74.SAFE215_SHA[p] else None


def phase_of(g, seed):
    s = int(seed)
    return 'gate' if s in GATE_SEEDS.get(g, []) else 'final' if s in FINAL_SEEDS.get(g, []) else None


def prereg_id(events):
    return next((e['event_id'] for e in events if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK)), None)


def gate_passed(events):
    """Pure. The FIRST 'M186 gate' measurement event is an unambiguous PASS."""
    for e in events:
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(GATE_MARK):
            return e.get('status') == 'succeeded' and (e.get('metrics') or {}).get('verdict') == 'PASS'
    return False


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g is None:
        return False
    w, p = who_of_arm(a.cand), lineage_of(a.cand)
    if a.identity:
        r = identity_ref()
        return not a.check and w == SAFE and (g, p, seed) == r[:3]
    if a.check:
        return w == MOVE and (g, p, seed) == (PIPE_ROW, P0, PIPE_SEED)
    ph = phase_of(g, seed)
    evs = m112._events() if events is None else events
    if ph is None or prereg_id(evs) is None:
        return False
    return w == MOVE if ph == 'gate' else gate_passed(evs)


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'gate_seeds_are_m173s': [182496, 182527]}


def identity_ref():
    """The shortest committed M173 SAFE S6H game of lineage 48600 made on an Intel runner -> (row, lineage, seed, prefix)."""
    best = None
    for d in sorted((RESULTS / M173_MAIN_JOB).iterdir()):
        j = json.loads((d / 'runner_job.json').read_text())
        if 'intel' not in json.dumps(j['cpu']).lower():
            continue
        for f in sorted(d.glob(f"main/s6h/{M173_SAFE_PREFIX}{P0}/{BOMB}/*.json")):
            if f.stem.isdigit():
                e = json.loads(f.read_text())
                if best is None or (e['decisions'], int(f.stem)) < best[0]:
                    best = ((e['decisions'], int(f.stem)), int(f.stem))
    s = best[1]
    return ('s6h', P0, s, M173_OUT / 'cp1' / 's6h' / f'{M173_SAFE_PREFIX}{P0}' / BOMB / str(s))


# ------------------------------------------------------------------ children
def install_move_record(prefix):
    """Read-only: the loaded MOVE policy has the 18 appended inputs (630) and its add_in layer."""
    from native_rl import torch_ppo
    inner = torch_ppo.load_policy

    def load_policy(path, device='cpu'):
        model, meta = inner(path, device)
        pathlib.Path(f'{prefix}.m186.json').write_text(json.dumps({'input_dim': meta.get('input_dim'), 'add_in': hasattr(model, 'add_in'),
                                                                   'class': type(model).__name__, 'model_sha256': fec.sha256(path)}, sort_keys=True) + '\n')
        return model, meta
    torch_ppo.load_policy = load_policy


def cmd_episode(argv):
    """M173's child (the same calls in the same order) for both arms; MOVE adds M182's input hook and M175's loader on top of M169's skip loader."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M186: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M186: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M186 episode: seed / model / gate refused')
    w = who_of_arm(a.cand)
    import m157_swept_inputs as m157
    if w == MOVE:
        m175.hook_swept(m157)                                       # the 18 values are appended right after the swept block
    rec = m157.install_swept(independent=bool(a.check))
    import tti_fork2 as f2
    f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    m166.install(a.stage, a.out_prefix, m173.SWITCHES)
    m170.install_swept_record(a.out_prefix, rec)
    if w == MOVE:
        import m169_safe_refit as rf
        rf.install_skip_loader()
        m175.install_model()
        install_move_record(a.out_prefix)
        m173.install_skip(a.out_prefix, False)                      # record only: the loaders above
    else:
        m173.install_skip(a.out_prefix, True)
    if a.check:
        m170.install_inputs(f'{a.out_prefix}.inputs.npz')
    return m98.cmd_episode(argv)


def cmd_alone(argv):
    """Step 0 only: MOVE alone through M182's pinned CP1 child (M175's patches, skip loader) on the pipeline seed (S6H added to its row table, cap 30,000), every
    input and movement logit recorded."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    m82.rebind()
    c74 = m82.c74
    ev63, ev = c74.ev63, c74.ev
    c = m82.cand(P0, m82.ARM)
    for m in (ev63, ev):
        m.SD = dict(m.SD, **{PIPE_ROW: SD[PIPE_ROW][:2]})
        m.seed_allowed = lambda cc, g, s, mode, events=None: (cc, g, int(s), mode) == (c, PIPE_ROW, PIPE_SEED, 'run')
    ev63.CAPS = dict(ev63.CAPS, **{PIPE_ROW: 30_000})
    real = ev.install_window_recorder

    def recorders(prefix):
        real(prefix)
        m170.install_inputs(f'{prefix}.inputs.npz')
    ev.install_window_recorder = recorders
    return m82.cmd_episode(['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', c, '--row', PIPE_ROW, '--seed', str(PIPE_SEED),
                            '--model-sha256', str(m82.committed_model_sha(c)), '--out-prefix', a.out_prefix, '--set', 'run'])


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows):
    """v / c = {row: {SAFE: ..., MOVE: ...}} -> M144's D, R (REF = SAFE)."""
    return m144.measures({g: {m144.REF: v[g][SAFE], m144.ARM: v[g][MOVE]} for g in rows}, {g: {m144.REF: c[g][SAFE], m144.ARM: c[g][MOVE]} for g in rows}, rows)


def gate_rule(v, c, all_genuine, db_ok):
    m = measures(v, c, PRIMARY)
    cond = {'D': m['D'] >= GATE_D, 'R': m['R'] >= GATE_R, 'all_move_clears_genuine': bool(all_genuine), 'db_records_ok': bool(db_ok)}
    return {**m, 'conditions': cond, 'verdict': 'PASS' if all(cond.values()) else 'MISS', 'h186': None if all(cond.values()) else 'FALSIFIED (at the gate)',
            'thresholds': {'D': GATE_D, 'R': 1.0}}


def final_rule(v, c, per, all_genuine, replays_ok):
    """per = {row: {who: {lineage: genuine clears}}} on the primary rows."""
    m, gm = measures(v, c, PRIMARY), measures(v, c, GUARDS)
    lin = {str(p): sum(int(per[g][MOVE][str(p)]) - int(per[g][SAFE][str(p)]) for g in PRIMARY) for p in PARENTS}
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard_D': gm['D'] >= GUARD_D, 'lineage_guard': all(x >= LINEAGE_GUARD for x in lin.values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'guard': gm, 'D_by_lineage': lin, 'conditions': cond, 'verdict': o,
            'thresholds': {'D': MIN_D, 'R': 1.03, 'guard_D': GUARD_D, 'lineage_guard': LINEAGE_GUARD, 'falsified': 'D <= 0 or R < 1.00'}}


def check_side_records(x, who):
    """Pure (tested). Both arms: swept record answering every decision, skip layer present for this episode's model; MOVE: input width 630 with add_in."""
    if 'm186' not in x:
        f = pathlib.Path(f"{x['prefix']}.m186.json")
        x['m186'] = json.loads(f.read_text()) if f.exists() else None
    bad, sw, sk, mv = [], x.get('swept'), x.get('skip'), x['m186']
    if sw is None or sw['calls'] != x['ep']['decisions'] + 1 or sw['independent_mismatches']:
        bad.append('swept inputs did not answer every decision')
    if sk is None or sk['skip'] is not True or sk['model_sha256'] != x['ep']['model_sha256']:
        bad.append('skip record')
    if (mv is not None) != (who == MOVE) or (mv is not None and (mv['input_dim'] != m175.N_WIDE or mv['add_in'] is not True or mv['model_sha256'] != x['ep']['model_sha256'])):
        bad.append('MOVE input record')
    return bad


# ------------------------------------------------------------------ queue and budget (tested)
def row_specs(g, phase):
    """Seed-major; the (lineage, arm) games of a seed rotated by the seed index (M173's order). gate: MOVE only."""
    who = ARMS if phase == 'gate' else WHO
    seeds = GATE_SEEDS[g] if phase == 'gate' else FINAL_SEEDS[g]
    per = [(p, w) for p in PARENTS for w in who]
    return [(g, cand(p, w), SD[g][0], SD[g][1], x, False, m173.e9.EPW[SD[g][2]]) for i, x in enumerate(seeds) for p, w in (per[(7 * i + k) % len(per)] for k in range(len(per)))]


def phase_rows(phase):
    return PRIMARY if phase == 'gate' else ROWS


def all_specs(phase):
    return [s for g in phase_rows(phase) for s in row_specs(g, phase)]


def shard_specs(phase, i):
    n = GATE_SHARDS if phase == 'gate' else FINAL_SHARDS
    return [s for g in phase_rows(phase) for s in fec.shard_of(row_specs(g, phase), i, n)]


def shard_worst(phase, i):
    return sum(s[-1] for s in shard_specs(phase, i))


REPLAYS = len(PRIMARY) * (CAP40 + 15)


def final_stops(used):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // FINAL_SHARDS
    st = {i: min(share, shard_worst('final', i)) for i in range(FINAL_SHARDS)}
    return {'ok': share > 0, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': int(used) + REPLAYS + sum(st.values())}


def delivered(phase, results=RESULTS):
    have = set()
    root = pathlib.Path(results) / JOBS[phase]
    for d in sorted(x for x in root.iterdir() if x.is_dir()) if root.exists() else []:
        have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'{phase}/*/*/{BOMB}/*.json') if f.stem.isdigit()}
    return have


def missing_specs(results=RESULTS):
    have = delivered('final', results)
    return [s for s in all_specs('final') if (s[0], s[1], s[4]) not in have]


def rest_specs(i, results=RESULTS):
    return fec.shard_of(missing_specs(results), i, REST_SHARDS)


def rest_stops(used, results=RESULTS):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // REST_SHARDS
    st = {i: min(share, sum(s[-1] for s in rest_specs(i, results))) for i in range(REST_SHARDS)}
    return {'ok': share > 0, 'missing': len(missing_specs(results)), 'stops': st, 'used': int(used), 'total_if_all_stop': int(used) + REPLAYS + sum(st.values())}


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    m93 = m112.apply(ROWS[0], 'cp1')
    evs = m112._events()
    if prereg_id(evs) is None or not checks_passed():
        sys.exit('M186 needs its preregistration and passing step-0 checks')
    if phase in ('final', 'rest') and not gate_passed(evs):
        sys.exit('M186 final needs an unambiguous M186 gate PASS event')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = rest_specs(a.shard) if phase == 'rest' else shard_specs(phase, a.shard)
    if not specs or int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("no games, or per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ wiring
NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=GATE_MARK, AMEND_A_MARK='M186 has no amendment', OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS, SWEPT=WHO,
             PREFIX=PREFIX, PRIMARY=PRIMARY, GUARDS=GUARDS, ROWS=ROWS, SEEDS={g: STAGES[g][3] for g in ROWS}, SD=SD, STAGES=STAGES, PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED,
             SCAN_BLOCKS=SCAN_BLOCKS, SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
             ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
             seed_scan=seed_scan, check_side_records=check_side_records)


def bind():
    """M186's names on M173's module, then M173's REBIND (rebuilt from them) onto M170's / M139's."""
    for k, v in NAMES.items():
        if not hasattr(m173, k):
            raise SystemExit(f'M186: {k} is not in m173_stack_base')
        setattr(m173, k, v)
    m173.REBIND = {**m170.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=GATE_MARK, AMEND_A_MARK='M186 has no amendment', OUT_DIR=OUT_DIR, STAGES=STAGES,
                                         GROUPS=ROWS, PIPE={PIPE_ROW: PIPE_SEED}, PIPELINE_SEEDS=[PIPE_SEED], SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT,
                                         BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm,
                                         model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)}
    return m173.bind()


bind()


# ------------------------------------------------------------------ load and compute
def load(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M173's loader under M186's names (every layer's pinned record check), plus the MOVE input record."""
    return m173.load(out_dir, cp, g, who, parents, seeds)


def _m186_records(eps):
    for x in eps:
        f = pathlib.Path(f"{x['prefix']}.m186.json")
        x['m186'] = json.loads(f.read_text()) if f.exists() else None
    return eps


def m173_safe_reference(rows=PRIMARY):
    """M173's committed SAFE-215 games on the gate seeds: values and genuine clears from its result.json (file sha-checked against its manifest)."""
    f = M173_OUT / 'result.json'
    man = {rel.lstrip('./'): h for h, _, rel in (ln.partition('  ') for ln in (M173_OUT / 'SHA256SUMS').read_text().splitlines())}
    if man.get('result.json') != fec.sha256(f):
        raise SystemExit('M173 result.json is not the committed one')
    r = json.loads(f.read_text())
    return {g: {'values': [int(x) for x in r['values'][g][m173.SAFE]], 'clears': int(r['genuine_clears'][g][m173.SAFE]),
                'per_lineage': {str(k): int(v) for k, v in r['per_lineage'][g][m173.SAFE].items()},
                'reported_clears': int(r['report'][g][m173.SAFE]['reported_clears'])} for g in rows}


def side_tables(eps_by, rep):
    """Report only: lives lost, Bombs, hits by killer per arm and row."""
    return {g: {w: {'deaths': rep[g][w]['deaths'], 'bombs_by_source': rep[g][w].get('bombs_by_source'), 'native_bombs_used': rep[g][w].get('native_bombs_used'),
                    'hits_by_killer': rep[g][w]['mechanism_m155'].get('killers_of_hits'), 'endings': rep[g][w]['endings'], 'alive_frames': rep[g][w].get('alive_frames'),
                    'overrides': m170.overrides(eps_by[g][w])} for w in eps_by[g]} for g in eps_by}


def compute_gate(out_dir=None):
    od = pathlib.Path(out_dir or OUT_DIR)
    ref, v, c, rep, eps_by, gen, db_ok = m173_safe_reference(), {}, {}, {}, {}, True, True
    for g in PRIMARY:
        x = load(od, 'gate', g, MOVE, seeds=GATE_SEEDS[g])
        if x is None:
            return {'verdict': 'INCOMPLETE', 'row': g}
        _m186_records(x)
        for e in x:
            bad = check_side_records(e, MOVE)
            if bad:
                raise RuntimeError(f"record integrity failure in {e['prefix']}: {bad}")
        r = m166.report(x, g)
        o = m144.outcomes(x, g)
        rep[g], eps_by[g] = {MOVE: r}, {MOVE: x}
        v[g] = {MOVE: [o[k][1] for k in sorted(o)], SAFE: ref[g]['values']}
        c[g] = {MOVE: r['genuine_clears'], SAFE: ref[g]['clears']}
        gen = gen and r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok']
        db_ok = db_ok and not r['anatomy']['db_bad']
    out = {'task': TASK_ID, 'phase': 'gate', **gate_rule(v, c, gen, db_ok), 'clears': c, 'reference': 'M173 SAFE-215 committed games (result.json)',
           'per_lineage': {g: {MOVE: rep[g][MOVE]['per_lineage_genuine_clears'], SAFE: ref[g]['per_lineage']} for g in PRIMARY}, 'values': v,
           'tables': side_tables(eps_by, rep)}
    b = od / 'budget_gate.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def compute_final(out_dir=None):
    od = pathlib.Path(out_dir or OUT_DIR)
    v, c, per, rep, eps_by, low = {}, {}, {}, {}, {}, {}
    gen, db_ok = True, True
    for g in ROWS:
        by = {w: load(od, 'final', g, w, seeds=FINAL_SEEDS[g]) for w in WHO}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE', 'row': g}
        for w, x in by.items():
            _m186_records(x)
            for e in x:
                bad = check_side_records(e, w)
                if bad:
                    raise RuntimeError(f"record integrity failure in {e['prefix']}: {bad}")
        rep[g] = {w: m166.report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        eps_by[g] = by
        v[g], c[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in WHO}, {w: rep[g][w]['genuine_clears'] for w in WHO}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in WHO}
        low[g] = rep[g][MOVE]['lowest_clear']
        for w in WHO:
            gen = gen and rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] and rep[g][w]['all_episodes_stage_ok']
            db_ok = db_ok and not rep[g][w]['anatomy']['db_bad']
    rr = {g: m173._replay(od, g, MOVE, low[g]) for g in PRIMARY}
    out = {'task': TASK_ID, 'phase': 'final', **final_rule(v, c, {g: per[g] for g in PRIMARY}, gen and db_ok, all(x['ok'] for x in rr.values())), 'clears': c,
           'per_lineage': per, 'replays': rr, 'values': v, 'tables': side_tables(eps_by, rep),
           'seed_paired': {g: m144.paired(m144.outcomes(eps_by[g][MOVE], g), m144.outcomes(eps_by[g][SAFE], g)) for g in ROWS}}
    b = [od / f'budget_{ph}.json' for ph in ('final', 'rest')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


def _collect_phase(od, phases):
    runners = {}
    for ph in phases:
        if not (RESULTS / JOBS[ph]).exists():
            continue
        _, runners[ph] = fec.collect_outputs(RESULTS / JOBS[ph], ph, od / (ph if ph != 'rest' else 'final'))
        (od / (ph if ph != 'rest' else 'final') / 'budget.json').replace(od / f'budget_{ph}.json')
    return runners


def cmd_collect_gate(a):
    od = pathlib.Path(a.out_dir)
    names = sorted(x.name for x in (RESULTS / JOBS['gate']).iterdir() if x.is_dir())
    if names != sorted(f'gate-s{i}' for i in range(GATE_SHARDS)):
        sys.exit(f'M186 gate: shard folders missing or unexpected: {names}')
    runners = _collect_phase(od, ('gate',))
    r = compute_gate(od)
    r['runners'] = runners
    (od / 'gate.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'D', 'R', 'clears', 'conditions', 'per_lineage', 'decisions')}, default=str, indent=1))
    return 0


def cmd_collect(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    runners = _collect_phase(od, ('final', 'rest'))
    r0 = compute_final(od)
    if 'replays' not in r0:
        print(json.dumps(r0, default=str, indent=1))
        sys.exit('M186 final episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{MOVE}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'final' / g / cand(p, MOVE) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute_final(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'D', 'R', 'guard', 'D_by_lineage', 'conditions', 'clears', 'decisions', 'replays')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def step0_pass(res):
    pl = res.get('pipeline') or {}
    ident = res.get('identity') or {}
    return bool(ident.get('pass') and pl.get('inputs_v_alone', {}).get('equal') and pl.get('inputs_v_alone', {}).get('compared', 0) > 100 and pl.get('cap') == CAP40
                and (pl.get('swept') or {}).get('independent') and pl.get('move_record_ok') and pl.get('alone_input_dim') == m175.N_WIDE
                and (pl.get('genuine') is None or pl['genuine'][0]) and (pl.get('replay') or {}).get('pass') and (pl.get('replay') or {}).get('digest_equal')
                and res.get('m185_identity_pass') is True and res['decisions'] <= CHECKS_LIMIT and res['seed_scan']['free'])


def cmd_step0(a):
    import numpy as np
    m93, od, work = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    g0, p0, s0, ref = identity_ref()
    m185 = json.loads(M185_CHECKS.read_text()) if M185_CHECKS.exists() else {}
    res = {'task': TASK_ID, 'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m173.PIN]}, 'driver_sha256': fec.sha256(__file__), 'library_sha256': fec.sha256(a.library),
           'cpu': m93.m85_cpu(), 'seed_scan': seed_scan(), 'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'm185_identity_pass': bool(m185.get('pass')) and (m185.get('identity') or {}).get('idm', {}).get('files', {}).get('record') is True,
           'identity_ref': [g0, p0, s0, str(pathlib.Path(ref).relative_to(HERE))]}
    if not res['seed_scan']['free'] or any(x['committed'] is None or x['committed'] != x['sha256'] for x in res['models'].values()):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit(json.dumps({k: res[k] for k in ('seed_scan', 'models')}, indent=1, default=str))
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    idp = out / 'identity' / g0 / cand(p0, SAFE) / BOMB / str(s0)
    pipe = out / 'pipeline' / PIPE_ROW / cand(P0, MOVE) / BOMB / str(PIPE_SEED)
    alone, rp = work / 'alone' / str(PIPE_SEED), out / 'replay' / 'replay'

    def stack(pre, c, row, seed, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            ck.run('episode_identity_safe' if kw.get('identity') else 'pipeline', m93.episode_cmd(a, c, *SD[row][:2], seed, BOMB, pre, **kw), pre, m173.e9.EPW[SD[row][2]])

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
    errs = m93.pool_run([lambda: stack(pipe, cand(P0, MOVE), PIPE_ROW, PIPE_SEED, check=True), solo,
                         lambda: stack(idp, cand(p0, SAFE), g0, s0, identity=True)], a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    if not pathlib.Path(f'{rp}.json').exists():
        ck.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe), '--out-prefix', str(rp)], rp,
               m173.e9.EPW[SD[PIPE_ROW][2]])
    ep = load(out, 'identity', g0, SAFE, [p0], [s0])[0]
    eq = m173.identity_equal(idp, ref, SAFE)
    res['identity'] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()), 'skip': ep['skip']}
    q = load(out, 'pipeline', PIPE_ROW, MOVE, [P0], [PIPE_SEED])[0]
    _m186_records([q])
    m112.apply(PIPE_ROW, 'cp1')
    tr, sh = m150._rows(q, 'trace'), m150._rows(q, 'shield')
    f = pathlib.Path(f'{pipe}.inputs.npz')
    if f.exists():
        (work / 'stack.inputs.npz').write_bytes(f.read_bytes())     # tens of MB: compared here, not committed
        f.unlink()
    z, y = np.load(work / 'stack.inputs.npz'), np.load(f'{alone}.inputs.npz')
    solo_rows = m150._rows({'prefix': str(alone)}, 'tti')
    first = m170.first_acting(tr, {int(b['step']) for b in q['bomb']['bombs']}, solo_rows)
    r, won = json.loads(pathlib.Path(f'{rp}.json').read_text()), bool(q['ep']['report'].get('cleared'))
    res['pipeline'] = {'seed': PIPE_SEED, 'decisions': q['ep']['decisions'], 'cleared': won, 'deaths': q['ep']['report']['deaths'], 'frames': q['ep']['report']['frames'],
                       'cap': q['ep']['cap'], 'genuine': m112.genuine(q, PIPE_ROW) if won else None, 'swept': q['swept'], 'skip': q['skip'], 'm186': q['m186'],
                       'move_record_ok': not check_side_records(q, MOVE), 'alone_input_dim': int(y['x'].shape[1]), 'stack_input_dim': int(z['x'].shape[1]),
                       'overrides': m170.overrides([q]), 'endings': m166.endings([q], PIPE_ROW), 'first_shield_override': next((i for i, s in enumerate(sh) if s[2]), None),
                       'first_acting': first, 'inputs_v_alone': m170.inputs_prefix((z['x'], z['lg']), (y['x'], y['lg']), first), 'alone_decisions': len(y['x']),
                       'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    jl = json.loads((out / 'budget.json').read_text())
    res['seconds_per_1000_decisions'] = {j['job']: round(1000 * j['wall_s'] / jl['charged'][j['job']], 1) for j in jl['jobs']}
    res['decisions'] = m173.used_before(od)
    res['pass'] = step0_pass(res)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'seconds_per_1000_decisions', 'm185_identity_pass')}, default=str, indent=1))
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
        m150.add_runner_args(sub.add_parser(f'm186-{ph}'))
    for name in ('step0', 'collect', 'collect-gate'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
    sub.add_parser('recompute').add_argument('--out-dir', default=str(OUT_DIR))
    for name in ('final-stops', 'rest-stops'):
        sub.add_parser(name).add_argument('--used', type=int, required=True)
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('final-stops', 'rest-stops'):
        r = (final_stops if a.mode == 'final-stops' else rest_stops)(a.used)
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        od = pathlib.Path(a.out_dir)
        out = {}
        for name, fn in (('gate.json', compute_gate), ('result.json', compute_final)):
            if (od / name).exists():
                prev, r = json.loads((od / name).read_text()), fn(od)
                out[name] = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                                for k in ('verdict', 'D', 'R', 'clears', 'conditions', 'per_lineage', 'values', 'guard', 'D_by_lineage'))
        print(json.dumps({'reproduced': out}))
        return 0 if out and all(out.values()) else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m186-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect, 'collect-gate': cmd_collect_gate}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
