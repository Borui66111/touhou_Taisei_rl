#!/usr/bin/env python3
"""M170 (lane B, single run, eval only): OWN-215, the best policy alone, as the base of the final stack.

Brief claude/taisei-rsi-worker-brief-20261218-b.md, lane B 2 (supervisor Cycle 123).
H170: with OWN-215 instead of SHORT-143 under the final stack, Stage 6 Hard and Lunatic are cleared more often.
THIN WRAPPER over M166's pinned driver: no new rule, no copy of a layer. Both arms play FULL + LASER = DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers, with
M166's own installer, including its measurement-only comparison layer.
  REF = SHORT-143 (old 18 time-to-impact inputs, as in M166).   ARM = OWN-215 with its swept inputs (m157_swept_inputs.install_swept, as in its training and its
  learned-only games). Each policy's own Bomb head. These are two agents, not one factor.
GAMES (cap 40,000; three lineages)  S6H 182100-182123, 72 pairs: ARM played here, REF = M166's committed LASER games (35 of 72, known).
  S6L 182400-182415, 48 pairs: both played here (there M166 played only FULL). 168 games.
CRITERIA (brief). Value = cap if cleared else alive frames; D = ARM - REF genuine clears of 120; R = mean over the two rows of the mean-value ratio.
  SUPPORTED iff D >= +12 AND R >= 1.04 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. FALSIFIED iff D <= 0 OR
  R < 1.00. Else INDETERMINATE. SUPPORTED makes OWN-215 a CANDIDATE only (fresh seeds with S5L, S6N and S5H as guards come first).
  Separate claim, REF alone: S6L >= 8 of 48 (every clear genuine; the row's lowest-seed clear replays digest-equal).
STEP 0 (<= 300,000): SHORT-143 through this driver = one committed M166 LASER episode on every field and record; OWN-215 in the stack and OWN-215 alone (M169's
  evaluation child) on one Stage 6 Hard pipeline seed: every input vector and movement logit equal up to and including the first decision at which a layer acts; replay.
BUDGET <= 5M, hard 6M. 9 shards, S6L first; an episode cut by a shard's stop is played later, unchanged (mode `rest`), inside the hard stop, else INCOMPLETE.
Modes: episode / replay / alone (children), step0, m170-main / m170-rest (runner entries), shard-stops, collect, recompute, seed-scan.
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
PIN = {'m166_full_lasers.py': '3bc68facd2d78847afae055078b7548de92740e084a558202845dda06678a7de', 'm157_swept_inputs.py': '74ac9b78549b4bbaac4abe164126bf0517ad39b64d2878bfe65bc26adf53c3f0', 'm165_own_eval.py': 'ff1905d9b1cac00465b68fb964b43305701b2ed44c479e4035ff6565b27c3976'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M170: the pinned {_f} differs')
import m166_full_lasers as m166  # noqa: E402  (pinned; its import-time bind is replaced by bind() below)
import m165_own_moves as m165  # noqa: E402  (pinned by m165_own_eval; names and paths only)

m150, m155, m160, m112, m144, m98, e9, fec, m145 = m166.m150, m166.m155, m166.m160, m166.m112, m166.m144, m166.m98, m166.e9, m166.fec, m166.m150.m145
m149 = m165.m149
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M170', 'M170 preregistration', 'M170 CP1', 'M170 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm170_own_stack_20261218'
RESULTS, PARENTS, BOMB, P0, CAP40 = m166.RESULTS, m166.PARENTS, m166.BOMB, 48600, m166.CAP40
REF, ARM, OLD = 'ref', 'own', 'm166'                                # OLD: M166's committed LASER games (REF on S6H)
WHO = (REF, ARM)
PREFIX = {REF: 'm170_ref_short143_of_', ARM: 'm170_own_own215_of_', OLD: m166.PREFIX[m166.ARM]}
SWITCHES = m166.SWITCHES[m166.ARM]
ROWS = ('s6h', 's6l')
SEEDS = {g: list(m166.SEEDS[g]) for g in ROWS}
SD = {g: m166.SD[g] for g in ROWS}
STAGES = {g: (*SD[g], SEEDS[g]) for g in ROWS}
PLAYED = {'s6l': (REF, ARM), 's6h': (ARM,)}
PIPE_ROW, PIPE_SEED = 's6h', 187552
SCAN_BLOCK, LANE_B = (187552, 187553), (180000, 189999)
USED = [(180000, 182415), (183000, 187549), (187980, 188455)]
IDENTITY = ('s6h', 48500, 182123)                                   # M166 LASER, 22,881 decisions, made on an Intel runner; LIFE5 (22), AIM (174) and the lasers (923) all act there
CHECKS_LIMIT, SHARDS = 300_000, 9
BUDGET, TOTAL_HARD_STOP = 5_000_000, 6_000_000
JOBS = {'main': 'm170-main-20261218', 'rest': 'm170-rest-20261218'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
MIN_D, MIN_R, FALS_D, FALS_R, CLAIM = 12, Fraction(104, 100), 0, Fraction(1), {'s6l': 8}
lineage_of = e9.lineage_of


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M170 candidate: {c}')


def own_path(p):
    return m165.chain_dir(p) / 'cp1_model_phase215.pt'


def model_path(c):
    return own_path(lineage_of(c)) if who_of_arm(c) == ARM else m166.m150.model_path(m150.cand(lineage_of(c), m150.ARM))


def committed_model_sha(c):
    if who_of_arm(c) != ARM:
        return m150.committed_model_sha(m150.cand(lineage_of(c), m150.ARM))        # SHORT-143: M143's gate AND the pinned sha
    f = own_path(lineage_of(c))
    h = m149._gated_sha(f, 215)
    ok = json.loads((m165.OUT_DIR / 'train' / 'train.json').read_text()).get('pass') is True
    return h if ok and h is not None and fec.sha256(f) == h else None


def epw(g):
    return e9.EPW[SD[g][2]]


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g is None:
        return False
    w, p = who_of_arm(a.cand), lineage_of(a.cand)
    if a.identity:
        return not a.check and w == REF and (g, p, seed) == IDENTITY
    if a.check:
        return w == ARM and (g, p, seed) == (PIPE_ROW, P0, PIPE_SEED)
    return w in PLAYED.get(g, ()) and seed in SEEDS[g] and m112.prereg_id(m112._events() if events is None else events) is not None


def seed_scan():
    return fec.seed_scan(SCAN_BLOCK, LANE_B, USED, TASK_ID, m112._events())


REBIND = {**m166.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=ROWS,
                                PIPE={PIPE_ROW: PIPE_SEED}, PIPELINE_SEEDS=[PIPE_SEED], SCAN_BLOCK=SCAN_BLOCK, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET,
                                TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
                                committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    for k, v in REBIND.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M170: {k} is not in m139_hard_eval')
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ children
def install_inputs(path):
    """Read-only (step 0): every input vector and movement logit of the policy network, one row per forward pass of batch 1."""
    import numpy as np
    import torch
    from native_rl import torch_ppo
    xs, ls = [], []

    def hook(mod, inp, out):
        if isinstance(mod, torch_ppo.SkillActorCritic) and inp[0].shape[0] == 1:
            xs.append(inp[0].detach()[0].numpy().copy())
            ls.append(out[0].detach()[0].numpy().copy())
    torch.nn.modules.module.register_module_forward_hook(hook)

    class Inputs(torch_ppo.TaiseiEnv):
        def __exit__(self, *exc):
            np.savez(path, x=np.stack(xs), lg=np.stack(ls))
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Inputs


def cmd_episode(argv):
    """M166's child with the model of the candidate; OWN-215 reads swept inputs."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M170: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M170: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M170 episode: seed / model / gate refused')
    if who_of_arm(a.cand) == ARM:
        import m157_swept_inputs as m157
        rec = m157.install_swept(independent=bool(a.check))         # rebinds the observation block only, not the env class
        import tti_fork2 as f2
        f2.first_hit = swept_sync_check(f2.first_hit, m157.brute_first)
    m166.install(a.stage, a.out_prefix, SWITCHES)                   # its first act needs the unpatched env class
    if who_of_arm(a.cand) == ARM:
        install_swept_record(a.out_prefix, rec)
    if a.check:
        install_inputs(f'{a.out_prefix}.inputs.npz')
    return m98.cmd_episode(argv)


def swept_sync_check(real, brute):
    """Pure (tested). M121's comb guard recomputes the policy's 18 first-hit frames from the snapshot on every 10th observation and fails closed if they are not the ones in
    its input. Its recomputation (tti_fork2.first_hit, no history, mode 'v1') is the OLD contact test; OWN-215's input holds the swept one, so for this arm the same call
    answers with M157's independent recomputation of the swept frames from the raw snapshot. Every other call is untouched: the shield's own frames do not change."""
    def first_hit(snapshot, history, mode, *args, **kw):
        if history is None and mode == 'v1':
            if args or kw:
                raise RuntimeError('unexpected sync-check call (fail closed)')
            return brute(snapshot), {'n_proj': 0, 'n_fd1': 0, 'n_fd2': 0}
        return real(snapshot, history, mode, *args, **kw)
    return first_hit


def install_swept_record(prefix, rec):
    from native_rl import torch_ppo
    base = torch_ppo.TaiseiEnv

    class SweptRecord(base):
        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.swept.json').write_text(json.dumps({'calls': rec.calls, 'independent': rec.independent, 'independent_mismatches': rec.brute_bad},
                                                                       sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = SweptRecord


def cmd_alone(argv):
    """Step 0 only: OWN-215 alone through M165's evaluation child on the pipeline seed (Stage 6 Hard added to its row table, cap 30,000), inputs recorded."""
    import m165_own_eval as ev65
    ev63, ev = ev65.ev63, ev65.ev
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    c = ev65.cand(P0, ev65.ARM)
    for m in (ev63, ev):
        m.SD = dict(m.SD, **{PIPE_ROW: SD[PIPE_ROW][:2]})
        m.seed_allowed = lambda cc, g, s, mode, events=None: (cc, g, int(s)) == (c, PIPE_ROW, PIPE_SEED)
    ev63.CAPS = dict(ev63.CAPS, **{PIPE_ROW: 30_000})
    real = ev.install_window_recorder

    def recorders(prefix):
        real(prefix)
        install_inputs(f'{prefix}.inputs.npz')
    ev.install_window_recorder = recorders
    return ev63.cmd_episode(['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', c, '--row', PIPE_ROW, '--seed', str(PIPE_SEED),
                             '--model-sha256', str(ev.committed_model_sha(c)), '--out-prefix', a.out_prefix, '--set', 'run'])


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows=ROWS):
    return m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][ARM]} for g in rows}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][ARM]} for g in rows}, rows)


def final_rule(v, c, all_genuine, replays_ok):
    m = measures(v, c)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': f'D <= {FALS_D} or R < 1'}}


def claim_rule(k, n, genuine, replay_ok):
    bar = CLAIM['s6l']
    return {'genuine_clears': int(k), 'episodes': n, 'bar': bar, 'wilson95': fec.wilson(int(k), n), 'verdict': 'SUPPORTED' if k >= bar and genuine and replay_ok else 'NOT_SHOWN'}


def first_acting(trace, bombs, alone):
    """Pure (tested). First decision at which the stack executed another move than the policy alone, or a Bomb where the policy alone requested none (or the reverse).
    trace rows [executed move, ...]; bombs = decisions of accepted Bombs in the stack; alone rows [k, move, skill, ...]."""
    return next((i for i, (u, w) in enumerate(zip(trace, alone)) if int(u[0]) != int(w[1]) or (i in bombs) != (int(w[2]) == 1)), None)


def inputs_prefix(a, b, first):
    """Pure (tested). a / b = (inputs, logits) per decision of the stack child and of the child alone; first = first decision at which a layer acted in the stack (None:
    never). Rows 0..first must be equal bit for bit: at `first` the state is still common."""
    import numpy as np
    n = min(len(a[0]), len(b[0])) if first is None else first + 1
    ok = len(a[0]) >= n <= len(b[0]) and all(np.array_equal(x[:n], y[:n]) for x, y in zip(a, b))
    diff = next((i for i in range(min(len(a[0]), len(b[0]))) if not np.array_equal(a[0][i], b[0][i])), None)
    return {'first_acting_decision': first, 'compared': n, 'equal': bool(ok), 'first_input_difference': diff}


# ------------------------------------------------------------------ queue and budget (tested)
def all_specs():
    """S6L first; seed-major, the arms of a pair next to each other."""
    return [(g, cand(p, w), SD[g][0], SD[g][1], x, False, epw(g)) for g in ('s6l', 's6h') for x in SEEDS[g] for p in PARENTS for w in PLAYED[g]]


def shard_specs(i):
    return [s for g in ('s6l', 's6h') for s in fec.shard_of([x for x in all_specs() if x[0] == g], i, SHARDS)]


def shard_worst(i):
    return sum(s[-1] for s in shard_specs(i))


REPLAYS = 3 * (CAP40 + 15)


def shard_stops(used):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // SHARDS
    st = {i: min(share, shard_worst(i)) for i in range(SHARDS)}
    return {'ok': share > 0, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': int(used) + REPLAYS + sum(st.values())}


def missing_specs(results=RESULTS):
    have = set()
    for d in sorted(x for x in (pathlib.Path(results) / JOBS['main']).iterdir() if x.is_dir()):
        have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'main/*/*/{BOMB}/*.json') if f.stem.isdigit()}
    return [s for s in all_specs() if (s[0], s[1], s[4]) not in have]


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M170 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = missing_specs() if phase == 'rest' else shard_specs(a.shard)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, phase, int(a.shard))


# ------------------------------------------------------------------ load
@contextlib.contextmanager
def model_shas(who):
    """m150._load compares every episode's model with M145's pinned SHORT-143 shas; for the ARM: OWN-215's committed ones."""
    keep = m145.SHORT_SHA
    if who == ARM:
        m145.SHORT_SHA = {p: committed_model_sha(cand(p, ARM)) for p in PARENTS}
    try:
        yield
    finally:
        m145.SHORT_SHA = keep


def load(out_dir, cp, g, who, parents=PARENTS, seeds=None, old=False):
    """This task's episodes, or M166's committed LASER episodes (old=True); every layer's own pinned record check runs (fail closed)."""
    seeds = SEEDS[g] if seeds is None else seeds
    with model_shas(who):
        eps = m150._load(m166.OUT_DIR if old else out_dir, cp, g, 'M166' if old else TASK_ID, [cand(p, OLD if old else who) for p in parents], seeds)
    if eps is None:
        return None
    for x in m166.attach(eps, SWITCHES):
        x['arm'], x['swept'] = who, None
        f = pathlib.Path(f"{x['prefix']}.swept.json")
        if f.exists() != (who == ARM):
            raise RuntimeError(f"swept-input record wrong in {x['prefix']}")
        if who == ARM:
            x['swept'] = json.loads(f.read_text())
            if x['swept']['calls'] != x['ep']['decisions'] + 1 or x['swept']['independent_mismatches']:
                raise RuntimeError(f"swept inputs did not answer every decision in {x['prefix']}")
    return eps


def overrides(eps):
    """Report only. Shield overrides per 1,000 decisions (rows of the shield: [policy move, played, override, ...])."""
    rows = [m150._rows(x, 'shield') for x in eps]
    n = sum(len(r) for r in rows)
    return {'decisions': n, 'overrides': sum(int(q[2]) for r in rows for q in r), 'per_1000': 1000 * sum(int(q[2]) for r in rows for q in r) / n,
            'fallbacks_per_1000': 1000 * sum(int(q[5]) for r in rows for q in r) / n}


def _replay(out_dir, g, who, low):
    f = pathlib.Path(out_dir) / f'replay_{who}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == who)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


def compute(out_dir):
    od = pathlib.Path(out_dir)
    rep, v, c, pr, boot, per, over = ({} for _ in range(7))
    gen = {w: True for w in WHO}
    db_ok = True
    for g in ROWS:
        by = {ARM: load(od, 'cp1', g, ARM), REF: load(od, 'cp1', g, REF, old=g == 's6h')}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: m166.report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g], per[g] = {w: rep[g][w]['genuine_clears'] for w in by}, {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        v[g], over[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}, {w: overrides(x) for w, x in by.items()}
        for w in by:
            gen[w] = gen[w] and rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] and rep[g][w]['all_episodes_stage_ok']
            db_ok = db_ok and not rep[g][w]['anatomy']['db_bad']
        pr[g] = m144.paired(o[ARM], o[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]}
    rr = {ARM: {g: _replay(od, g, ARM, rep[g][ARM]['lowest_clear']) for g in ROWS}, REF: {'s6l': _replay(od, 's6l', REF, rep['s6l'][REF]['lowest_clear'])}}
    ok = all(gen.values()) and db_ok
    out = {'task': TASK_ID, 'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'overrides': over, 'replays': rr, 'all_clears_genuine': gen, 'db_bombs_ok': db_ok,
           'endings': {g: {w: rep[g][w]['endings'] for w in rep[g]} for g in ROWS}, 'values': v, 'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=170),
           'rule': final_rule(v, c, ok, all(x['ok'] for x in rr[ARM].values())),
           'claim_ref_alone_s6l': claim_rule(c['s6l'][REF], len(PARENTS) * len(SEEDS['s6l']), gen[REF], rr[REF]['s6l']['ok'])}
    out['verdict'] = out['rule']['verdict']
    b = [od / f for f in ('budget_main.json', 'budget_rest.json')]
    out['decisions'] = sum(sum(json.loads(f.read_text())['charged'].values()) for f in b if f.exists())
    return out


SHOW = ('verdict', 'rule', 'claim_ref_alone_s6l', 'genuine_clears', 'per_lineage', 'endings', 'seed_paired', 'overrides', 'decisions', 'replays', 'replay_decisions',
        'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    m93, od, runners = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), {}
    for ph in JOBS:
        if ph == 'rest' and not (RESULTS / JOBS[ph]).exists():
            continue
        _, runners[ph] = fec.collect_outputs(RESULTS / JOBS[ph], ph, od / 'cp1')
        (od / 'cp1' / 'budget.json').replace(od / f'budget_{ph}.json')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M170 episodes incomplete')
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
def used_before(out_dir):
    f = pathlib.Path(out_dir) / 'checks' / 'budget.json'
    return sum(json.loads(f.read_text())['charged'].values()) if f.exists() else 0


def cmd_step0(a):
    import numpy as np
    m93, od, work = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    res = {'task': TASK_ID, 'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m166.PIN]}, 'driver_sha256': fec.sha256(__file__), 'library_sha256': fec.sha256(a.library), 'cpu': m93.m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}, 'LANG': os.environ.get('LANG'), 'seed_scan': seed_scan(),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    if not res['seed_scan']['free'] or any(x['committed'] != x['sha256'] for x in res['models'].values()):
        sys.exit(json.dumps({k: res[k] for k in ('seed_scan', 'models')}, indent=1))
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    g, p, x = IDENTITY
    idp = out / 'identity' / g / cand(p, REF) / BOMB / str(x)
    pipe = out / 'pipeline' / PIPE_ROW / cand(P0, ARM) / BOMB / str(PIPE_SEED)
    alone, rp = work / 'alone' / str(PIPE_SEED), out / 'replay' / 'replay'

    def stack(pre, c, seed, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            ck.run(f"episode_{'identity' if kw.get('identity') else 'pipeline'}", m93.episode_cmd(a, c, *SD['s6h'][:2], seed, BOMB, pre, **kw), pre, epw('s6h'))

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
    errs = m93.pool_run([lambda: stack(idp, cand(p, REF), x, identity=True), lambda: stack(pipe, cand(P0, ARM), PIPE_SEED, check=True), solo], a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    if not pathlib.Path(f'{rp}.json').exists():
        ck.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe), '--out-prefix', str(rp)], rp, epw('s6h'))
    ep = load(out, 'identity', g, REF, [p], [x])[0]
    ref = m166.OUT_DIR / 'cp1' / g / cand(p, OLD) / BOMB / str(x)
    eq = m166.compare_identity(idp, ref, REF)
    for s in ('compare',):
        eq[f'{s}_record'] = json.loads(pathlib.Path(f'{idp}.{s}.json').read_text()) == json.loads(pathlib.Path(f'{ref}.{s}.json').read_text())
    res['identity'] = {'ref': str(ref.relative_to(HERE)), 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()),
                       'acted': {k: len(ep[k]['changed']) for k in ('life5', 'aim', 'contact', 'compare')}}
    q = load(out, 'pipeline', PIPE_ROW, ARM, [P0], [PIPE_SEED])[0]
    m112.apply(PIPE_ROW, 'cp1')
    tr, sh = m150._rows(q, 'trace'), m150._rows(q, 'shield')
    f = pathlib.Path(f'{pipe}.inputs.npz')
    if f.exists():
        (work / 'stack.inputs.npz').write_bytes(f.read_bytes())     # tens of MB: compared here, not committed
        f.unlink()
    z, y = np.load(work / 'stack.inputs.npz'), np.load(f'{alone}.inputs.npz')
    solo_rows = m150._rows({'prefix': str(alone)}, 'tti')
    # first decision at which the stack played another move or skill than the policy alone did in the same state
    first = first_acting(tr, {int(b['step']) for b in q['bomb']['bombs']}, solo_rows)
    r, won = json.loads(pathlib.Path(f'{rp}.json').read_text()), bool(q['ep']['report'].get('cleared'))
    res['pipeline'] = {'seed': PIPE_SEED, 'decisions': q['ep']['decisions'], 'cleared': won, 'deaths': q['ep']['report']['deaths'], 'frames': q['ep']['report']['frames'], 'cap': q['ep']['cap'],
                       'genuine': m112.genuine(q, PIPE_ROW) if won else None, 'swept': q['swept'], 'overrides': overrides([q]), 'endings': m166.endings([q], PIPE_ROW),
                       'first_shield_override': next((i for i, s in enumerate(sh) if s[2]), None), 'inputs_v_alone': inputs_prefix((z['x'], z['lg']), (y['x'], y['lg']), first),
                       'alone_decisions': len(y['x']), 'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    jl = json.loads((out / 'budget.json').read_text())
    res['seconds_per_1000_decisions'] = {j['job']: round(1000 * j['wall_s'] / jl['charged'][j['job']], 1) for j in jl['jobs']}
    res['decisions'] = used_before(od)
    pl = res['pipeline']
    res['pass'] = bool(res['identity']['pass'] and pl['inputs_v_alone']['equal'] and pl['inputs_v_alone']['compared'] > 100 and pl['cap'] == CAP40 and pl['swept']['independent']
                       and (pl['genuine'] is None or pl['genuine'][0]) and pl['replay']['pass'] and pl['replay']['digest_equal'] and res['decisions'] <= CHECKS_LIMIT)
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
        m150.add_runner_args(sub.add_parser(f'm170-{ph}'))
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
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
                   for k in ('rule', 'claim_ref_alone_s6l', 'genuine_clears', 'endings', 'seed_paired', 'overrides'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode.startswith('m170-'):
        return cmd_runner(a, a.mode[5:])
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
