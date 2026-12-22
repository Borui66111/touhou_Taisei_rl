#!/usr/bin/env python3
"""M189 (lane B): HYB-M inside the final stack -- the stack's learned policy = M185's hybrid (movement network MOVE, skill / Bomb head LATE-251) v M186's MOVE stack.

Brief claude/taisei-rsi-worker-brief-20261222-d.md, lane B 4 (supervisor Cycle 151).
H189: the final stack with HYB-M as its learned policy (movement network = MOVE, skill / Bomb head = LATE-251, both networks on every decision on their own inputs =
  M185's child) clears more than the final stack with MOVE (M186).
THIN DRIVER over the pinned M186 driver (m186_move_stack.py 9167612c, never edited; its module names are rebound below, as M186 rebinds M173's) and M185's hybrid
  loader (m185_move_bomb_swap.install_hybrid, dd385c2b, never edited; its module names are rebound for M189's candidates).
  HYB-STACK = M186's MOVE stack path (FULL + LASER = DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers, M166's installer, all six stack layers and rules unchanged;
  M182's input hook = M175's 18 appended moving-laser hit times, M169's skip loader, M175's wide loader, the MOVE input record, M173's read-only skip record) with the
  policy object replaced by M185's hybrid: the loader order is skip loader -> M175's loader -> M185's hybrid loader -> M186's MOVE input record -> M173's skip record,
  so both networks are read by the same loaders as in M185 / M187 (LATE-251's 612-input checkpoint -> add_in = 0) and `<prefix>.m185.json` records both roles and shas.
SEEDS (M186's final seeds, played once more by this new arm only; comparators = M186's COMMITTED MOVE-stack and SAFE-stack games, not replayed): primary S6H 182856-182879,
  S6L 182880-182903 (40,000); guard S5L 182904-182911, S5H 182912-182919 (30,000); 3 lineages -> 192 games. These seeds were never used to choose HYB-M
  (chosen on M182's seeds). Pipelines 187730-187739.
PRIMARY (HYB-STACK v MOVE-stack; D = genuine clears of 144 on S6H + S6L; R = mean over the two rows of the mean-value ratio):
  SUPPORTED iff D >= +10 AND R >= 1.02 AND guard D >= -3 (of 48) AND no lineage D < -3 (primary rows) AND every clear genuine (and the death-bomb records clean) AND the
  lowest-seed HYB-STACK clear of each primary row replays digest-equal.   FALSIFIED iff D <= 0 or R < 1.00.   Else INDETERMINATE.
  MOVE-stack / SAFE-stack values, genuine clears and per-lineage clears = M186's committed result.json (sha-checked against M186's manifest).
REPORT: v SAFE-stack (D, R, rows, lineages); learned-head Bombs, rule Bombs, shield overrides per 1,000 decisions; hits and lives lost per 1,000 alive; without 48700;
  seed-paired clears against M186's raw records (report only).
STEP 0 (<= 150,000; Intel, the reference was made on an Intel runner): pins, model gates (both networks of every lineage), seed scan of 187730-187739;
  (i) the HYB-STACK child with both roles = MOVE (candidate idm) reproduces a committed M186 MOVE-stack game on every field and record (M173's identity_equal);
  (ii) the HYB-STACK pipeline game S6H 48600 / 187730 (independent swept recomputation): on its first 200 decisions the skill logits equal LATE-251 alone and the
       movement logits equal MOVE alone on the same recorded inputs (each network loaded alone by the same loaders, batch 1, bit for bit); input width 630;
  (iii) the pipeline game replays digest-equal.
BUDGET soft 6.5M, hard 8M in all: 24 shards of 8 games (3 S6H, 3 S6L, 1 S5L, 1 S5H), stop = min(own worst case, equal share of what the hard stop leaves after
  step 0 and the replay reserve); cut games -> `m189-rest` within the hard stop, else INCOMPLETE.
Modes: episode / replay / alone-logits (children), step0, m189-final / m189-rest (runner entries), final-stops, rest-stops, collect, recompute, seed-scan."""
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
PIN = {'m186_move_stack.py': '9167612cc86b2c9cc14caf03c9c9fe51f66698660bef66a4104e684c2ed3107b',
       'm185_move_bomb_swap.py': 'dd385c2b631433bb9c3eb456116faf745edeae72a0a88bcd58a8d75cd18d912e',
       'm173_stack_base.py': 'ef21601369b355148e711a2f87b48d7bb0743de19084cc9856303bbcbed6dfcd',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M189: the pinned {_f} differs')
import m186_move_stack as m186  # noqa: E402  (pinned; first, as M186 imports M182's driver before any installer)
import m185_move_bomb_swap as m85  # noqa: E402  (pinned; only its hybrid loader is used, with M189's names)

m82, m173, m175, m170, m166, m150, m112, m144, m98, e9, fec, m149 = (m186.m82, m186.m173, m186.m175, m186.m170, m186.m166, m186.m150, m186.m112, m186.m144,
                                                                       m186.m98, m186.e9, m186.fec, m186.m149)
TASK_ID, PREREG_MARK, RESULT_MARK = 'M189', 'M189 preregistration', 'M189 result'
OUT_DIR = HERE / 'evidence' / 'm189_hyb_stack_20261222'
M186_OUT = m186.OUT_DIR
RESULTS, PARENTS, BOMB, P0, CAP30, CAP40 = m186.RESULTS, list(m186.PARENTS), m186.BOMB, 48600, m186.CAP30, m186.CAP40
HYB, IDM = 'hyb', 'idm'
MOVE, SAFE = m186.MOVE, m186.SAFE                                               # M186's arms (comparators)
NMOVE, NLATE = m82.ARM, m82.REF                                                 # M182's network names 'move', 'base' (= LATE-251)
ROLES = {HYB: (NMOVE, NLATE), IDM: (NMOVE, NMOVE)}                              # (movement network, skill / Bomb network)
PREFIX = {HYB: 'm189_hyb_hybm_of_', IDM: 'm189_idm_move_of_'}
WHO, ARMS, SWEPT = (HYB,), (HYB,), (HYB, IDM)
PRIMARY, GUARDS = m186.PRIMARY, m186.GUARDS
ROWS = PRIMARY + GUARDS
FINAL_SEEDS, SD = dict(m186.FINAL_SEEDS), dict(m186.SD)
STAGES = {g: (*SD[g], FINAL_SEEDS[g]) for g in ROWS}
PIPE_ROW, PIPE_SEED = 's6h', 187730
SCAN_BLOCKS = ((187730, 187739),)
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], m186.LANE_B
USED = [(187500, 187729), (42152, 42167), (43000, 43099)]
CHECKS_LIMIT, FINAL_SHARDS, REST_SHARDS = 150_000, 24, 3
BUDGET, TOTAL_HARD_STOP = 6_500_000, 8_000_000
JOBS = {'final': 'm189-final-20261222', 'rest': 'm189-rest-20261222'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
MIN_D, MIN_R, GUARD_D, LINEAGE_GUARD, FALS_D, FALS_R = 10, Fraction(102, 100), -3, -3, 0, Fraction(1)
ALONE_N = 200
lineage_of = e9.lineage_of
M186_MOVE_PREFIX, M186_SAFE_PREFIX, M186_FINAL_JOB = m186.PREFIX[MOVE], m186.PREFIX[SAFE], m186.JOBS['final']   # M186's own names, kept before bind()


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in (HYB, IDM) for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M189 candidate: {c}')


def roles(c):
    w = who_of_arm(c)
    return {'movement': ROLES[w][0], 'skill': ROLES[w][1], 'lineage': lineage_of(c)}


def net_path(p, net):
    return m82.model_path(m82.cand(p, net))


def net_sha(p, net):
    """MOVE: M182's gate (file == fit record == manifest == G1's sha, G1 PASS); LATE-251: M181's gate (through M182's CP1 driver)."""
    return m82.committed_model_sha(m82.cand(p, net))


def model_path(c):
    """The movement network's file: the episode's --model (the policy object the stack loads)."""
    r = roles(c)
    return net_path(r['lineage'], r['movement'])


def skill_model_path(c):
    r = roles(c)
    return net_path(r['lineage'], r['skill'])


def committed_model_sha(c):
    r = roles(c)
    return net_sha(r['lineage'], r['movement'])


def skill_model_sha(c):
    r = roles(c)
    return net_sha(r['lineage'], r['skill'])


def prereg_id(events):
    return next((e['event_id'] for e in events if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK)), None)


def identity_ref():
    """The shortest committed M186 MOVE-stack final game of lineage 48600 made on an Intel runner -> (row, lineage, seed, prefix in M186's evidence)."""
    best = None
    for d in sorted(x for x in (RESULTS / M186_FINAL_JOB).iterdir() if x.is_dir()):
        j = json.loads((d / 'runner_job.json').read_text())
        if 'intel' not in json.dumps(j['cpu']).lower():
            continue
        for f in sorted(d.glob(f'final/*/{M186_MOVE_PREFIX}{P0}/{BOMB}/*.json')):
            if f.stem.isdigit():
                e = json.loads(f.read_text())
                if best is None or (e['decisions'], int(f.stem)) < best[0]:
                    best = ((e['decisions'], int(f.stem)), f.parts[-4], int(f.stem))
    _, g, s = best
    return (g, P0, s, M186_OUT / 'final' / g / f'{M186_MOVE_PREFIX}{P0}' / BOMB / str(s))


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g is None:
        return False
    w, p = who_of_arm(a.cand), lineage_of(a.cand)
    if a.identity:
        return not a.check and w == IDM and (g, p, seed) == identity_ref()[:3]
    if a.check:
        return w == HYB and (g, p, seed) == (PIPE_ROW, P0, PIPE_SEED)
    evs = m112._events() if events is None else events
    return w == HYB and g in FINAL_SEEDS and seed in FINAL_SEEDS[g] and prereg_id(evs) is not None


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'final_seeds_reused_on_purpose': [182856, 182919]}


def check_side_records(x, who):
    """Pure (tested). Swept record answering every decision; skip layer present for this episode's (movement) model; MOVE's input record (630, add_in);
    M185's hybrid record: this candidate, its roles, both gated shas, >= 1 hybrid load and no other policy load."""
    for k, s in (('m186', 'm186'), ('m185', 'm185')):
        if k not in x:
            f = pathlib.Path(f"{x['prefix']}.{s}.json")
            x[k] = json.loads(f.read_text()) if f.exists() else None
    bad, sw, sk, mv, hy = [], x.get('swept'), x.get('skip'), x['m186'], x['m185']
    if sw is None or sw['calls'] != x['ep']['decisions'] + 1 or sw['independent_mismatches']:
        bad.append('swept inputs did not answer every decision')
    if sk is None or sk['skip'] is not True or sk['model_sha256'] != x['ep']['model_sha256']:
        bad.append('skip record')
    if mv is None or mv['input_dim'] != m175.N_WIDE or mv['add_in'] is not True or mv['model_sha256'] != x['ep']['model_sha256']:
        bad.append('MOVE input record')
    c = x['ep'].get('cand')
    if hy is None or c is None or (hy.get('cand'), hy.get('movement'), hy.get('skill'), hy.get('movement_model_sha256')) != (c, *ROLES[who], x['ep']['model_sha256']) \
            or hy.get('skill_model_sha256') != skill_model_sha(c) or int(hy.get('hybrid_loads', 0)) < 1 or hy.get('other_loads'):
        bad.append('hybrid record')
    return bad


# ------------------------------------------------------------------ children
def install_hybrid_inputs(path):
    """Read-only (step 0): per decision of the HYBRID policy object (batch 1) its input vector, movement logits and skill logits (the inner skill network's own
    forward is not recorded: it has no `_m185_skill`)."""
    import numpy as np
    import torch
    from native_rl import torch_ppo
    xs, ls, ss = [], [], []

    def hook(mod, inp, out):
        if getattr(mod, '_m185_skill', None) is not None and inp[0].shape[0] == 1:
            xs.append(inp[0].detach()[0].numpy().copy())
            ls.append(out[0].detach()[0].numpy().copy())
            ss.append(out[1].detach()[0].numpy().copy())
    torch.nn.modules.module.register_module_forward_hook(hook)

    class Inputs(torch_ppo.TaiseiEnv):
        def __exit__(self, *exc):
            np.savez(path, x=np.stack(xs), lg=np.stack(ls), sk=np.stack(ss))
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Inputs


def cmd_episode(argv):
    """M186's MOVE child (the same calls in the same order) for every M189 candidate, with M185's hybrid loader between M175's loader and M186's MOVE input record."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M189: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M189: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M189 episode: seed / model / gate refused')
    who_of_arm(a.cand)
    import m157_swept_inputs as m157
    m175.hook_swept(m157)                                           # the 18 values are appended right after the swept block
    rec = m157.install_swept(independent=bool(a.check))
    import tti_fork2 as f2
    f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    m166.install(a.stage, a.out_prefix, m173.SWITCHES)
    m170.install_swept_record(a.out_prefix, rec)
    import m169_safe_refit as rf
    rf.install_skip_loader()
    m175.install_model()
    m85.install_hybrid(a.cand, a.out_prefix)                        # M189: the hybrid policy object (both networks gated by sha)
    m186.install_move_record(a.out_prefix)
    m173.install_skip(a.out_prefix, False)                          # record only: the loaders above
    if a.check:
        install_hybrid_inputs(f'{a.out_prefix}.inputs.npz')
    return m98.cmd_episode(argv)


def cmd_alone_logits(argv):
    """Step 0 only: MOVE alone and LATE-251 alone (each loaded alone by the same loaders: skip loader + M175's wide loader) on the first ALONE_N recorded inputs of
    the pipeline game, batch 1 -> movement logits of MOVE and skill logits of LATE-251, compared bit for bit with the hybrid's recorded logits."""
    ap = argparse.ArgumentParser()
    for k in ('inputs', 'out'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    import numpy as np
    import torch
    from native_rl import torch_ppo
    import m169_safe_refit as rf
    import m61_stage3_ppo as m61
    torch.set_num_threads(1)
    m61._install()                                                  # the recipe's input layer (as M182's load_base), then the stack's two loaders
    rf.install_skip_loader()
    m175.install_model()
    z = np.load(a.inputs)
    n = min(ALONE_N, len(z['x']))
    out = {'compared': n, 'input_dim': int(z['x'].shape[1])}
    for key, net, col in (('move', NMOVE, 'lg'), ('skill', NLATE, 'sk')):
        f = net_path(P0, net)
        if fec.sha256(f) != net_sha(P0, net):
            sys.exit(f'{net}: model gate failed')
        model, _ = torch_ppo.load_policy(str(f), 'cpu')
        model.eval()
        with torch.no_grad():
            y = np.stack([model(torch.as_tensor(z['x'][i:i + 1]))[0 if key == 'move' else 1][0].numpy() for i in range(n)])
        ref = z[col][:n]
        if key == 'move':                                           # report: MOVE's own skill logits on the same inputs (the hybrid must not be using them)
            with torch.no_grad():
                own = np.stack([model(torch.as_tensor(z['x'][i:i + 1]))[1][0].numpy() for i in range(n)])
            out['move_own_skill_rows_equal_to_recorded'] = int(sum(np.array_equal(own[i], z['sk'][i]) for i in range(n)))
        out[key] = {'network': net, 'model_sha256': fec.sha256(f), 'equal': bool(np.array_equal(y, ref)), 'max_abs_difference': float(np.abs(y - ref).max()) if n else None,
                    'first_difference': next((i for i in range(n) if not np.array_equal(y[i], ref[i])), None)}
    out['equal'] = bool(n == ALONE_N and out['move']['equal'] and out['skill']['equal'])
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    return 0 if out['equal'] else 1


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows, a, b):
    """v / c = {row: {who: ...}} -> M144's D, R of arm a against arm b."""
    return m144.measures({g: {m144.REF: v[g][b], m144.ARM: v[g][a]} for g in rows}, {g: {m144.REF: c[g][b], m144.ARM: c[g][a]} for g in rows}, rows)


def lineage_d(per, a, b, rows=PRIMARY, parents=PARENTS):
    return {str(p): sum(int(per[g][a][str(p)]) - int(per[g][b][str(p)]) for g in rows) for p in parents}


def final_rule(v, c, per, all_genuine, replays_ok):
    """Pure. v / c = {row: {HYB, MOVE, SAFE: ...}}; per = {row: {who: {lineage: genuine clears}}}."""
    m, gm = measures(v, c, PRIMARY, HYB, MOVE), measures(v, c, GUARDS, HYB, MOVE)
    lin = lineage_d(per, HYB, MOVE)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard_D': gm['D'] >= GUARD_D, 'lineage_guard': all(x >= LINEAGE_GUARD for x in lin.values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'guard': gm, 'D_by_lineage': lin, 'conditions': cond, 'verdict': o,
            'thresholds': {'D': MIN_D, 'R': 1.02, 'guard_D': GUARD_D, 'lineage_guard': LINEAGE_GUARD, 'falsified': 'D <= 0 or R < 1.00'}}


# ------------------------------------------------------------------ queue and budget (tested)
def row_specs(g):
    """Seed-major; the lineages of a seed rotated by the seed index (M186's order); HYB only."""
    per = [(p, HYB) for p in PARENTS]
    return [(g, cand(p, w), SD[g][0], SD[g][1], x, False, m173.e9.EPW[SD[g][2]]) for i, x in enumerate(FINAL_SEEDS[g])
            for p, w in (per[(7 * i + k) % len(per)] for k in range(len(per)))]


def all_specs():
    return [s for g in ROWS for s in row_specs(g)]


def shard_specs(i):
    return [s for g in ROWS for s in fec.shard_of(row_specs(g), i, FINAL_SHARDS)]


def shard_worst(i):
    return sum(s[-1] for s in shard_specs(i))


REPLAYS = len(PRIMARY) * (CAP40 + 15)


def final_stops(used):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // FINAL_SHARDS
    st = {i: min(share, shard_worst(i)) for i in range(FINAL_SHARDS)}
    total = int(used) + REPLAYS + sum(st.values())
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total}


def delivered(results=RESULTS):
    have = set()
    for ph in ('final', 'rest'):
        root = pathlib.Path(results) / JOBS[ph]
        for d in sorted(x for x in root.iterdir() if x.is_dir()) if root.exists() else []:
            have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'{ph}/*/*/{BOMB}/*.json') if f.stem.isdigit()}
    return have


def missing_specs(results=RESULTS):
    have = delivered(results)
    return [s for s in all_specs() if (s[0], s[1], s[4]) not in have]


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
    if prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M189 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None or skill_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = rest_specs(a.shard) if phase == 'rest' else shard_specs(a.shard)
    if not specs or int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("no games, or per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ wiring
M186_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, GATE_MARK='M189 has no gate', OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS, PREFIX=PREFIX, PRIMARY=PRIMARY,
                  GUARDS=GUARDS, ROWS=ROWS, FINAL_SEEDS=FINAL_SEEDS, SD=SD, STAGES=STAGES, PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED, SCAN_BLOCKS=SCAN_BLOCKS,
                  SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, ALL_CANDS=ALL_CANDS,
                  cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan,
                  check_side_records=check_side_records)
M173_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M189 has no gate', AMEND_A_MARK='M189 has no amendment', OUT_DIR=OUT_DIR, WHO=WHO, ARMS=ARMS,
                  SWEPT=SWEPT, PREFIX=PREFIX, PRIMARY=PRIMARY, GUARDS=GUARDS, ROWS=ROWS, SEEDS={g: FINAL_SEEDS[g] for g in ROWS}, SD=SD, STAGES=STAGES,
                  PIPE_ROW=PIPE_ROW, PIPE_SEED=PIPE_SEED, SCAN_BLOCKS=SCAN_BLOCKS, SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET,
                  TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                  committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan, check_side_records=check_side_records)
M85_NAMES = dict(TASK_ID=TASK_ID, roles=roles, model_path=model_path, skill_model_path=skill_model_path, committed_model_sha=committed_model_sha,
                 skill_model_sha=skill_model_sha)


def bind():
    """M189's names on M186's module and on M185's (its hybrid loader reads them), then M186's bind() (M173's names rebuilt from M186's, then M173's REBIND)."""
    for mod, names in ((m186, M186_NAMES), (m85, M85_NAMES)):
        for k, v in names.items():
            if not hasattr(mod, k):
                raise SystemExit(f'M189: {k} is not in {mod.__name__}')
            setattr(mod, k, v)
    m186.NAMES = M173_NAMES
    r = m186.bind()
    if (m173.TASK_ID, m173.cand, m173.seed_allowed, m173.check_side_records, m173.SWEPT) != (TASK_ID, cand, seed_allowed, check_side_records, SWEPT) \
            or m85.model_path is not model_path:
        raise SystemExit('M189: unexpected wiring')
    return r


bind()


# ------------------------------------------------------------------ load and compute
def load(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    """M173's loader under M189's names (every layer's pinned record check, then check_side_records above)."""
    return m173.load(out_dir, cp, g, who, parents, seeds)


def _manifest(path):
    return {rel.lstrip('./'): h for h, _, rel in (ln.partition('  ') for ln in pathlib.Path(path).read_text().splitlines())}


def m186_reference(root=None):
    """M186's committed final: values (sorted by (lineage, seed), = m144.outcomes order), genuine clears, per-lineage genuine clears, side tables of MOVE and SAFE,
    from its result.json (sha-checked against M186's manifest; recounted by the supervisor, Cycle 151)."""
    root = pathlib.Path(root or M186_OUT)
    if _manifest(root / 'SHA256SUMS').get('result.json') != fec.sha256(root / 'result.json'):
        raise SystemExit('M186 result.json is not the committed one')
    r = json.loads((root / 'result.json').read_text())
    if r.get('task') != 'M186' or r.get('phase') != 'final' or r.get('verdict') not in ('SUPPORTED', 'INDETERMINATE', 'FALSIFIED'):
        raise SystemExit('not M186\'s final result')
    out = {}
    for g in ROWS:
        out[g] = {w: {'values': [int(x) for x in r['values'][g][w]], 'clears': int(r['clears'][g][w]), 'per_lineage': {str(k): int(v) for k, v in r['per_lineage'][g][w].items()},
                      'table': r['tables'][g][w]} for w in (MOVE, SAFE)}
        if any(len(out[g][w]['values']) != len(PARENTS) * len(FINAL_SEEDS[g]) for w in (MOVE, SAFE)):
            raise SystemExit(f'M186 values of {g} incomplete')
    return out


def m186_raw_cleared(g, who, root=None):
    """Report only (seed-paired counts): {(lineage, seed): cleared} from M186's raw final records."""
    root = pathlib.Path(root or M186_OUT) / 'final' / g
    pre = M186_MOVE_PREFIX if who == MOVE else M186_SAFE_PREFIX
    return {(p, s): bool(json.loads((root / f'{pre}{p}' / BOMB / f'{s}.json').read_text())['report']['cleared']) for p in PARENTS for s in FINAL_SEEDS[g]}


def per_1000(table):
    """Report only: from one M166 side table: learned / rule Bombs and shield overrides per 1,000 decisions, hits and lives lost per 1,000 alive frames."""
    bs, ov, al = table.get('bombs_by_source') or {}, table.get('overrides') or {}, table.get('alive_frames') or 0
    dec = ov.get('decisions') or 0
    hits = sum((table.get('hits_by_killer') or {}).values())
    return {'learned_bombs_per_1000_decisions': 1000 * (bs.get('learned', {}).get('confirmed', 0) + bs.get('both', {}).get('confirmed', 0)) / dec if dec else None,
            'rule_bombs_per_1000_decisions': 1000 * bs.get('rule', {}).get('confirmed', 0) / dec if dec else None,
            'shield_overrides_per_1000_decisions': ov.get('per_1000'), 'hits_per_1000_alive': 1000 * hits / al if al else None,
            'lives_lost_per_1000_alive': 1000 * table.get('deaths', 0) / al if al else None, 'bombs_by_source': bs, 'hits_by_killer': table.get('hits_by_killer')}


def compute(out_dir=None, ref=None):
    od = pathlib.Path(out_dir or OUT_DIR)
    ref = ref if ref is not None else m186_reference()
    v, c, per, rep, eps_by, low, paired = {}, {}, {}, {}, {}, {}, {}
    gen, db_ok = True, True
    for g in ROWS:
        x = load(od, 'final', g, HYB, seeds=FINAL_SEEDS[g])
        if x is None:
            return {'verdict': 'INCOMPLETE', 'row': g}
        for e in x:
            bad = check_side_records(e, HYB)
            if bad:
                raise RuntimeError(f"record integrity failure in {e['prefix']}: {bad}")
        r = m166.report(x, g)
        o = m144.outcomes(x, g)
        rep[g], eps_by[g] = {HYB: r}, {HYB: x}
        v[g] = {HYB: [o[k][1] for k in sorted(o)], MOVE: ref[g][MOVE]['values'], SAFE: ref[g][SAFE]['values']}
        c[g] = {HYB: r['genuine_clears'], MOVE: ref[g][MOVE]['clears'], SAFE: ref[g][SAFE]['clears']}
        per[g] = {HYB: {str(k): int(n) for k, n in r['per_lineage_genuine_clears'].items()}, MOVE: ref[g][MOVE]['per_lineage'], SAFE: ref[g][SAFE]['per_lineage']}
        low[g] = r['lowest_clear']
        gen = gen and r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok']
        db_ok = db_ok and not r['anatomy']['db_bad']
        paired[g] = o
    rr = {g: m173._replay(od, g, HYB, low[g]) for g in PRIMARY}
    out = {'task': TASK_ID, 'phase': 'final', **final_rule(v, c, per, gen and db_ok, all(x['ok'] for x in rr.values())), 'clears': c, 'per_lineage': per, 'replays': rr,
           'values': v, 'all_clears_genuine': gen, 'db_records_ok': db_ok}
    sv, sg = measures(v, c, PRIMARY, HYB, SAFE), measures(v, c, GUARDS, HYB, SAFE)
    out['report_v_safe'] = {**sv, 'guard': sg, 'D_by_lineage': lineage_d(per, HYB, SAFE)}
    no487 = [p for p in PARENTS if p != 48700]
    out['report_without_48700'] = {'D_v_move': sum(lineage_d(per, HYB, MOVE, parents=no487).values()), 'D_v_safe': sum(lineage_d(per, HYB, SAFE, parents=no487).values()),
                                   'pairs': len(no487) * sum(len(FINAL_SEEDS[g]) for g in PRIMARY)}
    hyb_tables = m186.side_tables(eps_by, rep)
    out['tables'] = {g: {HYB: hyb_tables[g][HYB], MOVE: ref[g][MOVE]['table'], SAFE: ref[g][SAFE]['table']} for g in ROWS}
    out['mechanism_primary'] = {w: {g: per_1000(out['tables'][g][w]) for g in PRIMARY} for w in (HYB, MOVE, SAFE)}
    b = [od / f'budget_{ph}.json' for ph in ('final', 'rest')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    try:
        out['seed_paired_report'] = {g: {w: {'only_hyb': sum(1 for k, (won, _) in paired[g].items() if won and not raw[k]),
                                             'only_other': sum(1 for k, (won, _) in paired[g].items() if raw[k] and not won)}
                                         for w, raw in ((MOVE, m186_raw_cleared(g, MOVE)), (SAFE, m186_raw_cleared(g, SAFE)))} for g in ROWS}
    except FileNotFoundError:
        out['seed_paired_report'] = None
    return out


def _collect(od):
    runners = {}
    for ph in ('final', 'rest'):
        if not (RESULTS / JOBS[ph]).exists():
            continue
        _, runners[ph] = fec.collect_outputs(RESULTS / JOBS[ph], ph, od / 'final')
        (od / 'final' / 'budget.json').replace(od / f'budget_{ph}.json')
    return runners


def cmd_collect(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    names = sorted(x.name for x in (RESULTS / JOBS['final']).iterdir() if x.is_dir())
    if names != sorted(f'final-s{i}' for i in range(FINAL_SHARDS)):
        sys.exit(f'M189: shard folders missing or unexpected: {names}')
    runners = _collect(od)
    r0 = compute(od)
    if 'replays' not in r0:
        print(json.dumps(r0, default=str, indent=1))
        sys.exit('M189 final episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{HYB}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'final' / g / cand(p, HYB) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'D', 'R', 'guard', 'D_by_lineage', 'conditions', 'clears', 'decisions', 'replays', 'report_without_48700')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def step0_pass(res):
    pl, ident = res.get('pipeline') or {}, res.get('identity') or {}
    al = pl.get('alone') or {}
    return bool(ident.get('pass') and not ident.get('side_records_bad') and al.get('equal') and al.get('compared') == ALONE_N and al.get('input_dim') == m175.N_WIDE
                and pl.get('cap') == CAP40 and (pl.get('swept') or {}).get('independent') and pl.get('side_records_bad') == []
                and (pl.get('genuine') is None or pl['genuine'][0]) and (pl.get('replay') or {}).get('pass') and (pl.get('replay') or {}).get('digest_equal')
                and res['decisions'] <= CHECKS_LIMIT and res['seed_scan']['free'] and all(x['committed'] is not None and x['committed'] == x['sha256'] for x in res['models'].values()))


def cmd_step0(a):
    m93, od, work = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    g0, p0, s0, ref = identity_ref()
    models = {}
    for c in ALL_CANDS:
        for role, path, sha in (('movement', model_path(c), committed_model_sha(c)), ('skill', skill_model_path(c), skill_model_sha(c))):
            models[f'{c}/{role}'] = {'sha256': fec.sha256(path), 'committed': sha}
    res = {'task': TASK_ID, 'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'driver_sha256': fec.sha256(__file__), 'library_sha256': fec.sha256(a.library),
           'cpu': m93.m85_cpu(), 'seed_scan': seed_scan(), 'models': models, 'identity_ref': [g0, p0, s0, str(pathlib.Path(ref).relative_to(HERE))]}
    if not res['seed_scan']['free'] or any(x['committed'] is None or x['committed'] != x['sha256'] for x in models.values()):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit(json.dumps({k: res[k] for k in ('seed_scan', 'models')}, indent=1, default=str))
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    idp = out / 'identity' / g0 / cand(p0, IDM) / BOMB / str(s0)
    pipe = out / 'pipeline' / PIPE_ROW / cand(P0, HYB) / BOMB / str(PIPE_SEED)
    rp = out / 'replay' / 'replay'

    def stack(pre, c, row, seed, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            ck.run('episode_identity_idm' if kw.get('identity') else 'pipeline', m93.episode_cmd(a, c, *SD[row][:2], seed, BOMB, pre, **kw), pre, m173.e9.EPW[SD[row][2]])
    errs = m93.pool_run([lambda: stack(pipe, cand(P0, HYB), PIPE_ROW, PIPE_SEED, check=True), lambda: stack(idp, cand(p0, IDM), g0, s0, identity=True)], a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    if not pathlib.Path(f'{rp}.json').exists():
        ck.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe), '--out-prefix', str(rp)], rp,
               m173.e9.EPW[SD[PIPE_ROW][2]])
    ep = load(out, 'identity', g0, IDM, [p0], [s0])[0]
    eq = m173.identity_equal(idp, ref, MOVE)
    res['identity'] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()), 'skip': ep['skip'],
                       'm185': ep['m185'], 'side_records_bad': check_side_records(ep, IDM)}
    q = load(out, 'pipeline', PIPE_ROW, HYB, [P0], [PIPE_SEED])[0]
    m112.apply(PIPE_ROW, 'cp1')
    f = pathlib.Path(f'{pipe}.inputs.npz')
    if f.exists():
        (work / 'stack.inputs.npz').write_bytes(f.read_bytes())     # tens of MB: compared here, not committed
        f.unlink()
    al = work / 'alone.json'
    rc, _ = m93._run(ME + ['alone-logits', '--inputs', str(work / 'stack.inputs.npz'), '--out', str(al)], str(work / 'alone.log'))
    r, won = json.loads(pathlib.Path(f'{rp}.json').read_text()), bool(q['ep']['report'].get('cleared'))
    res['pipeline'] = {'seed': PIPE_SEED, 'decisions': q['ep']['decisions'], 'cleared': won, 'deaths': q['ep']['report']['deaths'], 'frames': q['ep']['report']['frames'],
                       'cap': q['ep']['cap'], 'genuine': m112.genuine(q, PIPE_ROW) if won else None, 'swept': q['swept'], 'skip': q['skip'], 'm186': q['m186'], 'm185': q['m185'],
                       'side_records_bad': check_side_records(q, HYB), 'overrides': m170.overrides([q]), 'endings': m166.endings([q], PIPE_ROW),
                       'alone_rc': rc, 'alone': json.loads(al.read_text()) if al.exists() else None,
                       'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    jl = json.loads((out / 'budget.json').read_text())
    res['seconds_per_1000_decisions'] = {j['job']: round(1000 * j['wall_s'] / jl['charged'][j['job']], 1) for j in jl['jobs']}
    res['decisions'] = m173.used_before(od)
    res['pass'] = step0_pass(res)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'seconds_per_1000_decisions')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'alone-logits':
        return cmd_alone_logits(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for ph in JOBS:
        m150.add_runner_args(sub.add_parser(f'm189-{ph}'))
    for name in ('step0', 'collect'):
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
        prev, r = json.loads((od / 'result.json').read_text()), compute(od)
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('verdict', 'D', 'R', 'clears', 'conditions', 'per_lineage', 'values', 'guard', 'D_by_lineage', 'report_v_safe'))
        print(json.dumps({'reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m189-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
