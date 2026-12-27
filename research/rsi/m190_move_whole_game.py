#!/usr/bin/env python3
"""M190 (lane A, single run, eval only): MOVE's final stack over the whole Lunatic game on one credit v M178's committed SAFE-215 games.

Brief claude/taisei-rsi-worker-brief-20261223.md, lane A 2 (supervisor Cycle 153).
H190: the final stack with MOVE (M186's MOVE stack path, all six layers) loses fewer lives over the whole Lunatic game on one credit than the same stack with
SAFE-215 (M178's SAFE arm).

THIN DRIVER over M178's pinned whole-game driver (m178_safe_base_fresh.py -> M176 -> M167 -> M161: one credit, QA-19 account, stage-change balance, FULL + LASER,
instant dialogue, one native process per game, the open-loop replay and the game's own --verify-replay). No pinned file is edited; this file puts its names over
M176's module the way M178 does, and replaces M176's stage function by one that keeps M176's SAFE stage unchanged and adds the MOVE stage:
  SAFE = M176's SAFE stage exactly (step 0 (a) only: a committed M178 SAFE Lunatic game reproduced through this file's names).
  MOVE = M186's MOVE stack child, call for call (m186_move_stack.cmd_episode's MOVE branch): M175's 18 appended moving-laser hit times (m175.hook_swept around
         M157's install_swept), M170's sync-check answer, M166's installer FULL + LASER, the swept record, M169's skip loader, M175's 630-input loader, the
         `<prefix>.m186.json` input record (same file and fields as M186) and M173's read-only loaded-policy record. MOVE = M182's MOVE per lineage (M182's gate).
SEEDS: M178's Lunatic seeds 173192-173287 (16 games x 3 lineages = 48; six consecutive seeds per game), played once more by MOVE only. Comparator = M178's committed
  SAFE Lunatic games (evidence/m178_safe_base_fresh_20261219/cp1/safe, manifest-checked), NOT replayed. These seeds never chose MOVE. Pipelines 190694-190699.
TEST (pooled 48 paired games; M176's final_rule and bootstrap are called with MOVE in M176's arm slot and SAFE-215 in its reference slot):
  L = lives lost (the game's own death counter) summed over the 48 games, MOVE / SAFE. D = MOVE - SAFE genuine one-credit clears (SAFE 46 of 48).
  SUPPORTED iff L <= 0.93 AND D >= 0 AND the paired-game bootstrap 95 % upper bound of L < 1.00 (10,000 resamples, random.Random(176), ratio of sums) AND every
  clear genuine (one credit, chain, account, balance; both arms) AND no lineage loses more than 2 clears AND the lowest-seed MOVE clear replays digest-equal and
  passes the game's own --verify-replay. FALSIFIED iff L >= 1.00 OR D <= -3. Else INDETERMINATE.
  Report only: lives lost / Bombs / games lost by stage, clears with <= 1 life in reserve, frames per lost life, by lineage, without 48700.
STEP 0 (<= 400,000; local Intel, `local` then `step0`): (a) M178's committed SAFE Lunatic game 48600 / 173228 (Intel runner, cleared) played through this file's
  SAFE names equals it on every field, stage record and replay-file event; (b) on Stage 1 Lunatic 48600 / 190694 the first 200 decisions of the MOVE-WG child (the
  pipeline game's Stage 1) and of M186's own MOVE stack child (normal library, m190_m186_probe.py) have equal input vectors (630), movement logits and skill
  logits; (c) one MOVE-WG pipeline game 48600 / 190694 (--check: independent swept recomputation) with chain, account and balance clean, every stage's side
  records clean, open-loop replay equal at every stage start / end and the game's own --verify-replay passing; (d) seed scan of 190694-190699 free.
BUDGET soft 6.5M, hard 7.5M in all (step 0 + games + one replay). 48 worst cases (150,090 each) do not fit with step 0 and the replay reserve, so: `main` = the
  first 46 games of the queue, one game per shard, stop = its own worst case (no game refused); `rest` = the last 2 games, one job, launched only after all 46
  shards are committed, stop = min(their worst case, hard stop - used - replay reserve), else INCOMPLETE. A crashed game follows T-20261128-470.
Modes: game / replay (children), local, step0, m190-main / m190-rest (runner entries), rest-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pathlib
import subprocess
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m178_safe_base_fresh.py': 'b1501300d6cde91265b5431ca99b042f4e9c21a09c72a97a9f2869c783fd7d4d',
       'm176_safe_whole_game.py': '750e496f24ecd7bfadb37a918decdef39a04ad7ac808accbc1e92540989cedee',
       'm186_move_stack.py': '9167612cc86b2c9cc14caf03c9c9fe51f66698660bef66a4104e684c2ed3107b',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f',
       'm169_safe_refit.py': '7eb0b7a28936a444fe5f81407996f167065764764bbe4877977cdd5c4733f5f1'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M190: the pinned {_f} differs')
# Import order as M186 (M182's CP1 module first: it imports m175 / m172 before any installer), then M178 (-> M176: M173 first, then M167), as M178 does.
import m182_cp1_eval as m82  # noqa: E402
import m178_safe_base_fresh as m178  # noqa: E402

m176 = m178.m176
m167, m173, g61, m170, m166 = m176.m167, m176.m173, m176.g61, m176.m170, m176.m166
wg, m150, m112, m98, e9, fec = m176.wg, m176.m150, m176.m112, m176.m98, m176.e9, m176.fec
m175 = m82.m175
_M176 = dict(vars(m176))                                                    # M176's module state after M178's import (restored by as_m178)
SAFE, MOVE, BOMB, PARENTS, CAPS = 'safe', 'move', m176.BOMB, list(m176.PARENTS), m176.CAPS
assert (SAFE, 'ref') == (m176.SAFE, m176.REF)
TASK_ID, PREREG_MARK = 'M190', 'M190 preregistration'
OUT_DIR = HERE / 'evidence' / 'm190_move_whole_game_20261223'
M178_OUT = m178.OUT_DIR
RESULTS = m176.RESULTS
PREFIX = {SAFE: 'm190_safe215_of_', MOVE: 'm190_move_of_'}
DIFF, DIFFS = 'l', {'l': 4}
FIRST = {'l': list(range(173192, 173288, 6))}                               # = M178's Lunatic games
P0, PIPE_FIRST = 48600, {'l': 190694}                                       # 190694-190699
ID_GAME = ('l', 48600, 173228)                                              # M178's committed SAFE Lunatic game, Intel runner (cp1-s19), cleared, 102,860 decisions
PROBE_STAGE, PROBE_ROWS = 1, 200
SCAN_BLOCKS, LANE = ((190694, 190699),), (170000, 199999)
USED = [(170000, 173887), (173984, 179999), (190000, 190693), (190700, 199999)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 6_500_000, 7_500_000, 400_000
JOBS = {'main': 'm190-main-20261223', 'rest': 'm190-rest-20261223'}
CP = {'main': 'main/move', 'rest': 'rest/move'}                            # runner side: <out>/<phase>/move (fec.collect_outputs copies <shard>/<phase>/*)
EV = {'main': 'cp1/move', 'rest': 'rest/move'}                              # evidence side: collect copies main -> OUT_DIR/cp1, rest -> OUT_DIR/rest
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]    # as M167 / M176 / M178
GAME_WORST = m176.GAME_WORST
REPLAY_RESERVE = GAME_WORST                                                 # one replay: the lowest-seed MOVE clear
N_MAIN, N_GAMES = 46, 48
lineage_of = e9.lineage_of
_WHO = {'who': MOVE}


# ------------------------------------------------------------------ candidates, models, seeds (tested)
def cand(p, who=None):
    return f'{PREFIX[who or _WHO["who"]]}{p}'


def who_of(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M190 candidate: {c}')


def model_path(c):
    p = lineage_of(c)
    return m173.safe_path(p) if who_of(c) == SAFE else m82.model_path(m82.cand(p, m82.ARM))


def committed_model_sha(c):
    """SAFE: M173's gate for SAFE-215 (as M176 / M178). MOVE: M182's gate (file == fit record == manifest == the sha G1 was read with, G1 PASS), as M186."""
    p = lineage_of(c)
    if who_of(c) == SAFE:
        return m173.committed_model_sha(m173.cand(p, m173.SAFE))
    return m82.committed_model_sha(m82.cand(p, m82.ARM))


def seed_allowed(a, events=None):
    """(a) SAFE with --identity: the stages of M178's game ID_GAME only; (c) MOVE with --check: the pipeline game 48600 / 190694 only; after the preregistration:
    a MOVE stage of a counted game. Lunatic only; never a sealed or dev seed."""
    if a.arm != BOMB or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    try:
        w = who_of(a.cand)
    except ValueError:
        return False
    p, k, d, x = lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if k not in CAPS or d != DIFFS[DIFF]:
        return False
    first = x - k + 1
    if a.identity:
        return not a.check and w == SAFE and (DIFF, p, first) == ID_GAME
    if w != MOVE:
        return False
    if a.check:
        return p == P0 and first == PIPE_FIRST[DIFF]
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and first in FIRST[DIFF]


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'counted_seeds_are_m178s': [173192, 173287]}


# ------------------------------------------------------------------ the MOVE stage (M186's MOVE child, call for call) and the step-0 probe recorder
def install_move_record(prefix):
    """Read-only (= m186_move_stack.install_move_record): the loaded MOVE policy has the 18 appended inputs (630) and its add_in layer."""
    from native_rl import torch_ppo
    inner = torch_ppo.load_policy

    def load_policy(path, device='cpu'):
        model, meta = inner(path, device)
        pathlib.Path(f'{prefix}.m186.json').write_text(json.dumps({'input_dim': meta.get('input_dim'), 'add_in': hasattr(model, 'add_in'),
                                                                   'class': type(model).__name__, 'model_sha256': fec.sha256(path)}, sort_keys=True) + '\n')
        return model, meta
    torch_ppo.load_policy = load_policy


def install_probe(path, rows=PROBE_ROWS, exit_after=False):
    """Read-only (step 0 (b)): input vector, movement logits and skill logits of the first `rows` forward passes of batch 1 of the policy network; saved to
    `path` (.npz) at `rows`, then the hook is removed (or, in the M186 probe child, the process ends)."""
    import os
    import numpy as np
    import torch
    from native_rl import torch_ppo
    xs, ms, ss, h = [], [], [], {}

    def hook(mod, inp, out):
        if len(xs) >= rows or not isinstance(mod, torch_ppo.SkillActorCritic) or inp[0].shape[0] != 1:
            return
        xs.append(inp[0].detach()[0].numpy().copy())
        ms.append(out[0].detach()[0].numpy().copy())
        ss.append(out[1].detach()[0].numpy().copy())
        if len(xs) == rows:
            np.savez(path, x=np.stack(xs), lg=np.stack(ms), sk=np.stack(ss))
            h['h'].remove()
            if exit_after:
                sys.stdout.flush()
                os._exit(0)
    h['h'] = torch.nn.modules.module.register_module_forward_hook(hook)


def play_stage(argv, row, switches):
    """M161's stage. SAFE: M176's stage function unchanged. MOVE: M186's MOVE child in the same order (see the header)."""
    a = m112._ns(argv[1:])
    if who_of(a.cand) == SAFE:
        return _M176['play_stage'](argv, row, switches)
    e9.bind()
    m112.apply(row, 'cp1')
    if not m112.seed_allowed(a):
        raise RuntimeError('M190: seed / model / gate refused')
    if a.force_step is not None:
        raise RuntimeError('M190: no forced Bomb steps')
    import m157_swept_inputs as m157
    m175.hook_swept(m157)                                                   # the 18 values are appended right after the swept block
    rec = m157.install_swept(independent=bool(a.check))
    import tti_fork2 as f2
    f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    g61.full.install(a.stage, a.out_prefix, **switches)                     # = m166.install(stage, prefix, FULL + LASER) (M176 / M186)
    m170.install_swept_record(a.out_prefix, rec)
    import m169_safe_refit as rf
    rf.install_skip_loader()
    m175.install_model()
    install_move_record(a.out_prefix)
    m173.install_skip(a.out_prefix, False)                                  # record only: the loaders above
    if a.check and int(a.stage) == PROBE_STAGE:
        install_probe(f'{a.out_prefix}.probe.npz')
    return m98.cmd_episode(argv)


NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED,
             BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX, ME=ME, _WHO=_WHO, seed_allowed=seed_allowed,
             seed_scan=seed_scan, cand=cand, who_of=who_of, model_path=model_path, committed_model_sha=committed_model_sha, play_stage=play_stage)


def rebind(who=MOVE):
    """This file's names over M176's module, then M176's own rebind (which puts them over M167's / M161's)."""
    vars(m176).update(NAMES)
    return m176.rebind(who)


rebind()


@contextlib.contextmanager
def as_m178():
    """M178's own names over M176 (its committed SAFE games are loaded with them); this file's names afterwards."""
    vars(m176).update(_M176)
    try:
        yield
    finally:
        rebind()


@contextlib.contextmanager
def move_shas():
    """m150._load compares every episode's model with m145.SHORT_SHA: here MOVE's committed shas (as m173.model_shas does for SAFE)."""
    keep = m173.m145.SHORT_SHA
    m173.m145.SHORT_SHA = {p: committed_model_sha(cand(p, MOVE)) for p in PARENTS}
    try:
        yield
    finally:
        m173.m145.SHORT_SHA = keep


def check_side_records(x):
    """Pure (tested; = M186's check for its MOVE arm): swept record answering every decision, skip layer present for this episode's model, input width 630 with
    add_in."""
    bad, sw, sk, mv = [], x.get('swept'), x.get('skip'), x.get('m186')
    if sw is None or sw['calls'] != x['ep']['decisions'] + 1 or sw['independent_mismatches']:
        bad.append('swept inputs did not answer every decision')
    if sk is None or sk['skip'] is not True or sk['model_sha256'] != x['ep']['model_sha256']:
        bad.append('skip record')
    if mv is None or mv['input_dim'] != m175.N_WIDE or mv['add_in'] is not True or mv['model_sha256'] != x['ep']['model_sha256']:
        bad.append('MOVE input record')
    return bad


def _side(x):
    for k in ('swept', 'skip', 'm186'):
        f = pathlib.Path(f"{x['prefix']}.{k}.json")
        x[k] = json.loads(f.read_text()) if f.exists() else None
    return x


def load_move_game(out_dir, cp, p, first):
    """One MOVE game through M161's loader (every pinned integrity check) with MOVE's committed shas, then the side-record check on every stage."""
    rebind(MOVE)
    with move_shas():
        g = g61.load_game(out_dir, cp, p, first, DIFF)
    for x in g['eps']:
        bad = check_side_records(_side(x))
        if bad:
            raise RuntimeError(f"record integrity failure in {x['prefix']}: {bad}")
    return g


# ------------------------------------------------------------------ children
def cmd_game(a):
    """Child: one whole game (M161's, unchanged): MOVE, or SAFE for the reproduced M178 game (--identity)."""
    rebind(a.who)
    if a.identity:
        argv = g61.stage_argv
        g61.stage_argv = lambda *x: argv(*x[:-1], '--identity')
    elif a.who != MOVE:
        sys.exit('M190: SAFE-215 plays the reproduced game only')
    return g61.cmd_game(a)


# ------------------------------------------------------------------ queue, shards, stops (tested)
def queue():
    """[(lineage, first seed)]: seed-group-major, the lineage order rotating every four groups (M161's / M178's)."""
    return [(PARENTS[(i // 4 + k) % 3], FIRST[DIFF][i]) for i in range(16) for k in range(3)]


def shard_games(phase, i, delivered=None):
    if phase == 'main':
        if not 0 <= int(i) < N_MAIN:
            raise ValueError('shard out of range')
        return [queue()[int(i)]]
    if int(i) != 0:
        raise ValueError('one rest shard')
    have = set(delivered or ())
    return [g for g in queue() if g not in have]


def rest_stop(used, missing):
    """Pure. min(worst case of the missing games, hard stop - used - replay reserve); ok iff that covers every missing game's worst case."""
    room = TOTAL_HARD_STOP - int(used) - REPLAY_RESERVE
    worst = len(missing) * GAME_WORST
    return {'ok': room >= worst > 0, 'stop': min(worst, room), 'room': room, 'missing': [list(m) for m in missing], 'worst': worst, 'used': int(used),
            'total_if_all_stop': int(used) + REPLAY_RESERVE + min(worst, room)}


def main_fits(used):
    """Pure. step 0 + 46 own-worst stops + the replay reserve inside the hard stop."""
    total = int(used) + N_MAIN * GAME_WORST + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'stop_each': GAME_WORST}


def delivered(phase, results=None):
    """(lineage, first) of every committed game of a phase's job."""
    root, out = pathlib.Path(results or RESULTS) / JOBS[phase], set()
    if root.exists():
        for d in sorted(x for x in root.iterdir() if x.is_dir() and (x / 'SHA256SUMS').exists()):
            for f in d.glob(f"{CP[phase]}/games/*_*.json"):
                p, x = f.stem.split('_')
                out.add((int(p), int(x)))
    return out


def charged(phase, results=None):
    root, n = pathlib.Path(results or RESULTS) / JOBS[phase], 0
    if root.exists():
        for f in root.glob(f'*/{phase}/budget_*.json'):
            n += sum(json.loads(f.read_text())['charged'].values())
    return n


# ------------------------------------------------------------------ step 0
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


def run_checked(bud, m93, key, cmd, prefix, worst, timeout):
    """fec.Checks.run with a timeout long enough for a whole MOVE game (M161's GAME_TIMEOUT_S); charged = the child's own count, else its worst case."""
    if not bud.reserve(key, worst):
        raise RuntimeError(f'checks budget at {key}')
    pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    rc, wall = m93._run(cmd, f'{prefix}.log', timeout=timeout)
    used = worst
    if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
        j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
        used = int(j.get('decisions', j.get('steps', worst)))
    bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
    if rc != 0:
        raise RuntimeError(f'{key} rc {rc}')
    pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)


def cmd_local(a):
    """(c) the MOVE pipeline game + its open-loop replay, (a) the reproduced M178 SAFE game, (b) M186's own child on the pipeline's Stage 1 (probe: it ends after
    200 forward passes and is charged its worst case)."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget_local.json', CHECKS_LIMIT)
    d, p, first = ID_GAME
    gid, gpi = out / 'identity' / 'games' / f'{p}_{first}', out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    probe = out / 'probe' / 'm186_child'
    lib = ['--library', a.game_library, '--resource-path', a.game_resource_path]
    T = g61.GAME_TIMEOUT_S

    def pipeline():
        if not pathlib.Path(f'{gpi}.json').exists():
            run_checked(bud, m93, 'pipeline_move', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0), '--diff', DIFF,
                                                         '--first', str(PIPE_FIRST[DIFF]), '--who', MOVE, '--check'], gpi, GAME_WORST, T)
        if not (out / 'replay.json').exists():
            n = json.loads(pathlib.Path(f'{gpi}.json').read_text())['decisions']
            run_checked(bud, m93, 'replay_move', ME + ['replay', *lib, '--game', str(gpi), '--out-prefix', str(out / 'replay')], out / 'replay', n, T)

    def identity():
        if not pathlib.Path(f'{gid}.json').exists():
            run_checked(bud, m93, 'identity_game', ME + ['game', *lib, '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d,
                                                         '--first', str(first), '--who', SAFE, '--identity'], gid, GAME_WORST, T)
        if not pathlib.Path(f'{probe}.probe.npz').exists():
            run_checked(bud, m93, 'probe_m186_child', [sys.executable, str(HERE / 'm190_m186_probe.py'), 'episode', '--library', a.library, '--resource-path',
                                                       a.resource_path, '--cand', m186_cand(P0), '--model', str(model_path(cand(P0, MOVE))),
                                                       '--stage', str(PROBE_STAGE), '--difficulty', str(DIFFS[DIFF]), '--seed', str(PIPE_FIRST[DIFF]),
                                                       '--arm', BOMB, '--out-prefix', str(probe), '--check'], probe, CAPS[PROBE_STAGE] + 15, 3600)
    errs = m93.pool_run([pipeline, identity], a.nproc)
    if errs:
        sys.exit(f'M190 local checks failed: {errs}')
    return 0


def m186_cand(p):
    return f'm186_move_move_of_{p}'                                         # M186's MOVE candidate name (m186_move_stack.PREFIX[MOVE])


def probe_equal(a, b):
    """Pure (tested). Two probe files: equal shapes, 630 inputs, and equal inputs, movement logits and skill logits on every row."""
    import numpy as np
    x, y = np.load(a), np.load(b)
    r = {k: bool(x[k].shape == y[k].shape and np.array_equal(x[k], y[k])) for k in ('x', 'lg', 'sk')}
    r['rows'] = [int(x['x'].shape[0]), int(y['x'].shape[0])]
    r['input_dim'] = [int(x['x'].shape[1]), int(y['x'].shape[1])]
    r['pass'] = all(r[k] for k in ('x', 'lg', 'sk')) and r['rows'] == [PROBE_ROWS] * 2 and r['input_dim'] == [m175.N_WIDE] * 2
    return r


def cmd_step0(a):
    """(a), (b), (c) from `local`, (d) the seed scan -> checks/checks.json."""
    od, res = pathlib.Path(a.out_dir), {'task': TASK_ID}
    out = od / 'checks'
    res['pins'] = {**PIN, **m178.PIN, **m176.PIN, **m167.PIN, **m173.PIN}
    res['driver'] = {'m190_move_whole_game.py': fec.sha256(__file__), 'm190_m186_probe.py': fec.sha256(HERE / 'm190_m186_probe.py')}
    res['library_sha256'], res['game_library_sha256'], res['seed_scan'] = fec.sha256(a.library), fec.sha256(a.game_library), seed_scan()
    res['models'] = {cand(p, w): {'sha256': fec.sha256(model_path(cand(p, w))), 'committed': committed_model_sha(cand(p, w))} for w in (SAFE, MOVE) for p in PARENTS}
    # (a)
    d, p, first = ID_GAME
    rebind(SAFE)
    g = m176.load_safe_game(out, 'identity', p, first, d)
    ref = M178_OUT / 'cp1' / 'safe'
    r0 = json.loads((ref / 'games' / f'{p}_{first}.json').read_text())
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, r0),
                   'replay_file': m167.same_tsr(out / 'identity' / 'games' / f'{p}_{first}.tsr', ref / 'games' / f'{p}_{first}.tsr')}}
    for r in g['stages']:
        pre, rp = g61.stage_prefix(out, 'identity', r['row'], p, r['seed']), ref / r['row'] / f'm178_safe215_of_{p}' / BOMB / str(r['seed'])
        eq[r['row']] = {**m167.same_records(pre, rp),
                        **{f'{s}_side_record': json.loads(pathlib.Path(f'{pre}.{s}.json').read_text()) == json.loads(pathlib.Path(f'{rp}.{s}.json').read_text())
                           for s in ('skip', 'swept') if pathlib.Path(f'{rp}.{s}.json').exists()}}
    res['identity_game'] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'stages': len(g['stages']),
                            'decisions': g['decisions'], 'pass': len(g['stages']) == len(r0['stages']) and all(all(v.values()) for v in eq.values())}
    # (c)
    rebind(MOVE)
    g = load_move_game(out, 'pipeline', P0, PIPE_FIRST[DIFF])
    rp = json.loads((out / 'replay.json').read_text())
    f = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST[DIFF]}"
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok(g),
                       'balance': g61.balance(g['stages']), 'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                       'genuine_game': g61.genuine_game(g) if g['one_credit_clear'] else None, 'switches': [r['switches'] for r in g['stages']],
                       'side_records': [check_side_records(x) for x in g['eps']], 'm186_records': [x['m186'] for x in g['eps']],
                       'layers': m167.layer_restarts(g, lambda r: g61.stage_prefix(out, 'pipeline', r['row'], P0, r['seed'])),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    # (b)
    s1 = g61.stage_prefix(out, 'pipeline', g['stages'][0]['row'], P0, g['stages'][0]['seed'])
    res['probe'] = {'whole_game_child': str(pathlib.Path(f'{s1}.probe.npz').relative_to(od)), 'm186_child': 'checks/probe/m186_child.probe.npz',
                    **probe_equal(f'{s1}.probe.npz', out / 'probe' / 'm186_child.probe.npz')}
    res['decisions'] = dict(json.loads((out / 'budget_local.json').read_text())['charged'])
    res['total_decisions'] = sum(res['decisions'].values())
    stack = m167.SWITCHES[m167.LASER]
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q[0] for q in pl['genuine_clears']) and pl['replay']['pass']
               and pl['verify_replay_by_the_game']['pass'] and not any(pl['unexplained_invulnerability']) and len(pl['stages']) >= 2
               and all(s == stack for s in pl['switches']) and not any(pl['side_records']) and all(q['aim_observations'] == q['decisions'] + 1 for q in pl['layers']))
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity_game': res['identity_game']['pass'], 'probe': res['probe']['pass'], 'pipeline': bool(ok_pipe),
                         'budget': res['total_decisions'] <= CHECKS_LIMIT, 'main_fits': main_fits(res['total_decisions'])['ok']}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'balance', 'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the counted games (runner)
def cmd_runner(a, phase):
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M190 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(cand(p, MOVE)) != fec.sha256(model_path(cand(p, MOVE))) for p in PARENTS):
        sys.exit('M190: a MOVE model is not the committed one')
    if phase == 'main':
        games = shard_games('main', a.shard)
        if int(a.hard_stop) != GAME_WORST * len(games):
            sys.exit("M190: a main shard's stop is its own worst case")
    else:
        if len(delivered('main')) != N_MAIN:
            sys.exit('M190: rest only after all main shards are committed')
        games = shard_games('rest', a.shard, delivered('main'))
        r = rest_stop(used_before() + charged('main'), games)
        if not r['ok'] or int(a.hard_stop) != r['stop']:
            sys.exit(f'M190: rest stop must be {r}')
    rebind(MOVE)
    lib, res = g61.game_library(a)
    out, cut = pathlib.Path(a.out_dir) / phase, []
    bud = m93.Budget(out / f'budget_{phase}_{a.shard}.json', int(a.hard_stop))

    def job(p, first):
        key, f = f'{MOVE}_{DIFF}_{p}_{first}', pathlib.Path(a.out_dir) / CP[phase] / 'games' / f'{p}_{first}'
        f.parent.mkdir(parents=True, exist_ok=True)
        if pathlib.Path(f'{f}.json').exists():
            return
        if not bud.reserve(key, GAME_WORST):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        rc, wall = m93._run(ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(a.out_dir), '--cp', CP[phase], '--lineage', str(p),
                                  '--diff', DIFF, '--first', str(first), '--who', MOVE], f'{f}.log', timeout=g61.GAME_TIMEOUT_S)
        bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'] if rc == 0 else GAME_WORST, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{f}.log').unlink(missing_ok=True)
    t0 = time.time()
    errs = m93.pool_run([lambda s=s: job(*s) for s in games], a.nproc)
    (pathlib.Path(a.out_dir) / f'{phase}_summary.json').write_text(json.dumps(
        {'shard': a.shard, 'games': games, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop), 'library_sha256': fec.sha256(lib),
         'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    return 1 if errs else 0


def cmd_rest_stops(a):
    have = delivered('main', a.results_dir)
    r = rest_stop(used_before(a.out_dir) + charged('main', a.results_dir), shard_games('rest', 0, have))
    r['main_delivered'] = len(have)
    print(json.dumps(r, indent=1))
    return 0 if r['ok'] and len(have) == N_MAIN else 1


# ------------------------------------------------------------------ the rule and the report
def m178_reference():
    """M178's committed SAFE Lunatic games through M178's own loader (every pinned check), with the files it reads sha-checked against M178's manifest."""
    man = {rel.removeprefix('./'): h for h, _, rel in (line.partition('  ') for line in (M178_OUT / 'SHA256SUMS').read_text().splitlines())}
    for p in PARENTS:
        for x in FIRST[DIFF]:
            rel = f'cp1/safe/games/{p}_{x}.json'
            if man.get(rel) != fec.sha256(M178_OUT / rel):
                raise RuntimeError(f'M178 manifest mismatch {rel}')
    if man.get('result.json') != fec.sha256(M178_OUT / 'result.json'):
        raise RuntimeError('M178 manifest mismatch result.json')
    with as_m178():
        games = m178.load_arm(M178_OUT, SAFE, DIFF)
    r = json.loads((M178_OUT / 'result.json').read_text())['per_difficulty'][DIFF]
    if (sum(m176.deaths(g) for g in games), sum(g['one_credit_clear'] for g in games)) != (r['lives_lost'][SAFE], r['clears'][SAFE]):
        raise RuntimeError('M178 reference does not reproduce its result.json')
    return games


def where(out_dir, p, first):
    f = [ph for ph in ('main', 'rest') if (pathlib.Path(out_dir) / EV[ph] / 'games' / f'{p}_{first}.json').exists()]
    return f[0] if len(f) == 1 else None if not f else 'twice'


def stage_report(games):
    """Report only: per stage lives lost, Bombs used, games lost (ended there), and the learned / rule split of the Bombs from the stage records."""
    out = {}
    for g in games:
        for i, r in enumerate(g['stages']):
            k = str(r['stage'])
            o = out.setdefault(k, {'games_entered': 0, 'games_lost': 0, 'lives_lost': 0, 'bombs_used': 0})
            o['games_entered'] += 1
            o['lives_lost'] += int(r['end']['deaths']) - int(r['start']['deaths'])
            o['bombs_used'] += int(r['end']['bombs_used']) - int(r['start']['bombs_used'])
            o['games_lost'] += int(not r['cleared'])
    return out


def bombs_by_source(games):
    """Report only: executed Bombs per stage by source (M112's bomb_sources: the M98 rule's requests v the learned head's Bomb decisions); a stage whose Bomb
    steps cannot all be attributed is counted under 'unattributed_stages' (report only, never a criterion)."""
    out = {}
    for g in games:
        for x in g['eps']:
            k = str(x['stage_record']['stage'])
            b = out.setdefault(k, {'rule': 0, 'learned': 0, 'both': 0, 'unattributed_stages': 0})
            try:
                src = m112.bomb_sources(x['bomb'], x.get('learned'))
            except RuntimeError:
                b['unattributed_stages'] += 1
                continue
            for s, v in src.items():
                b[s] += int(v['confirmed'])
    return out


def compute(out_dir):
    od = pathlib.Path(out_dir)
    loc = {(p, x): where(od, p, x) for p, x in queue()}
    if any(v in (None, 'twice') for v in loc.values()):
        return {'verdict': 'INCOMPLETE', 'missing': [f'{p}_{x}' for (p, x), v in loc.items() if v is None], 'twice': [f'{p}_{x}' for (p, x), v in loc.items() if v == 'twice']}
    move = [load_move_game(od, EV[loc[(p, x)]], p, x) for x in FIRST[DIFF] for p in PARENTS]
    safe = m178_reference()
    rebind(MOVE)
    pairs, gen, bad = [], {}, {}
    per = {str(p): {'move': 0, 'safe': 0} for p in PARENTS}
    clears = {'move': 0, 'safe': 0}
    for mv, sf in zip(move, safe):
        if (mv['lineage'], mv['first_seed']) != (sf['lineage'], sf['first_seed']):
            raise RuntimeError('unpaired games')
        pairs.append((m176.deaths(mv), m176.deaths(sf)))
    for w, games in (('move', move), ('safe', safe)):
        for g in games:
            key = f"{w}/{g['lineage']}/{g['first_seed']}"
            if x := g61.chain_ok(g) + g61.balance(g['stages'])['failures']:
                bad[key] = x
            if g['one_credit_clear']:
                ok = g61.genuine_game(g)
                gen[key] = ok
                if ok[0]:
                    clears[w] += 1
                    per[str(g['lineage'])][w] += 1
    stages_ok = all(x['genuine'][0] for games in (move, safe) for g in games for x in g['eps'] if x['stage_record']['cleared'])
    all_gen = not bad and stages_ok and all(v[0] for v in gen.values())
    won = [g for g in move if g['one_credit_clear']]
    low = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    f = od / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    v = j.get('verify_replay_by_the_game') if j else None
    rp = {'lowest_cleared_game': low, 'replay': j,
          'ok': low is None or bool(j and j['pass'] and j['game'] == f'{low[1]}_{low[0]}' and j['stages'] == 6 and v and v.get('pass'))}
    # M176's rule: its 'safe' slot = the arm (MOVE), its 'ref' slot = the comparator (SAFE-215)
    rule = m176.final_rule(pairs, {m176.SAFE: clears['move'], m176.REF: clears['safe']}, all_gen, rp['ok'],
                           {p: {m176.SAFE: c['move'], m176.REF: c['safe']} for p, c in per.items()})
    rule['slot_note'] = "M176's final_rule called with MOVE in its 'safe' slot and SAFE-215 in its 'ref' slot; 'all_safe_clears_genuine' = every clear of BOTH arms genuine and no chain / account failure in either"
    by_lin = {str(p): [pr for pr, g in zip(pairs, move) if g['lineage'] == p] for p in PARENTS}
    no87 = [pr for pr, g in zip(pairs, move) if g['lineage'] != 48700]
    out = {'task': TASK_ID, 'verdict': rule['verdict'], 'rule': rule, 'pairs': pairs, 'chain_or_account_failures': bad, 'genuine': gen, 'replay': rp,
           'per_lineage_clears': per, 'where': {f'{p}_{x}': v for (p, x), v in loc.items()},
           'report': {'move': m176.game_report(move), 'safe': m176.game_report(safe)},
           'by_stage': {'move': stage_report(move), 'safe': stage_report(safe)}, 'bombs_by_source': {'move': bombs_by_source(move), 'safe': bombs_by_source(safe)},
           'decisions': {'move': sum(g['decisions'] for g in move), 'safe_m178': sum(g['decisions'] for g in safe)}}
    out['report_only'] = {'per_lineage_ratio': m178.per_lineage_ratios(by_lin),
                          'without_48700': {'pairs': len(no87), 'ratio': float(Fraction(sum(x[0] for x in no87), sum(x[1] for x in no87))) if no87 else None,
                                            'clears': {w: sum(per[str(p)][w] for p in PARENTS if p != 48700) for w in ('move', 'safe')}}}
    return out


SHOW = ('verdict', 'rule', 'per_lineage_clears', 'chain_or_account_failures', 'decisions', 'report_only', 'by_stage')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1, OUT_DIR/rest; replay the lowest-seed MOVE clear; verify it with the game."""
    m93, od = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    runners = {}
    for ph, sub in (('main', 'cp1'), ('rest', 'rest')):
        root = pathlib.Path(a.results_dir) / JOBS[ph]
        if root.exists():
            _, runners[ph] = fec.collect_outputs(root, ph, od / sub)
            (od / sub / 'budget.json').replace(od / f'budget_{ph}.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1))
        sys.exit('M190 games incomplete')
    games_charged = sum(sum(json.loads(f.read_text())['charged'].values()) for f in od.glob('budget_*.json'))
    x = r['replay']
    if x['lowest_cleared_game'] is not None and not (od / 'replay.json').exists():
        if used_before(a.out_dir) + games_charged + GAME_WORST > TOTAL_HARD_STOP:
            sys.exit('M190: the replay could pass the hard stop')
        first, p = x['lowest_cleared_game']
        rebind(MOVE)
        game = od / EV[r['where'][f'{p}_{first}']] / 'games' / f'{p}_{first}'
        rc, _ = m93._run(ME + ['replay', '--library', a.game_library, '--resource-path', a.game_resource_path, '--game', str(game),
                               '--out-prefix', str(od / 'replay')], str(od / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (od / 'replay.log').unlink(missing_ok=True)
        f = od / 'replay.json'
        j = json.loads(f.read_text())
        j['verify_replay_by_the_game'] = g61.verify_tsr(a.taisei_exe, f'{game}.tsr', a.game_resource_path, od / 'storage.tmp')
        f.write_text(json.dumps(j, sort_keys=True, default=str) + '\n')
    r = compute(od)
    r['runners'] = runners
    r['replay_decisions'] = json.loads((od / 'replay.json').read_text())['steps'] if (od / 'replay.json').exists() else 0
    r['total_decisions'] = used_before(a.out_dir) + games_charged + r['replay_decisions']
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in (*SHOW, 'total_decisions')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'chain_or_account_failures', 'report_only', 'by_stage')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m190-main', 'm190-rest'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'replay', 'local', 'step0', 'collect', 'recompute', 'rest-stops', 'seed-scan')}
    for n in ('game', 'replay', 'local', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local', 'step0', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
    for n in ('step0', 'collect'):
        s[n].add_argument('--taisei-exe', required=True)
    s['local'].add_argument('--nproc', type=int, default=2)
    for n in ('game', 'local', 'step0', 'collect', 'recompute', 'rest-stops'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    for n in ('collect', 'rest-stops'):
        s[n].add_argument('--results-dir', default=str(RESULTS))
    s['game'].add_argument('--cp', default=CP['main'])
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=MOVE, choices=(SAFE, MOVE))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'replay':
        rebind(MOVE)
        return g61.cmd_replay(a)
    return {'game': cmd_game, 'local': cmd_local, 'step0': cmd_step0, 'm190-main': lambda x: cmd_runner(x, 'main'), 'm190-rest': lambda x: cmd_runner(x, 'rest'),
            'collect': cmd_collect, 'recompute': cmd_recompute, 'rest-stops': cmd_rest_stops}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
