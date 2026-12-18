#!/usr/bin/env python3
"""M176 (lane A, single run, eval only): SAFE-215 as the base of the final stack, whole game on one credit, Hard and Lunatic.

Brief claude/taisei-rsi-worker-brief-20261219.md, lane A 1 (supervisor Cycle 132).
H176: with SAFE-215 (M173's base) in place of SHORT-143, the final stack (FULL + LASER, all six layers, M167's rules unchanged) loses fewer lives per whole game
on Hard and Lunatic, without fewer clears.

THIN WRAPPER, no new rule for the games and no copy of a layer. The games are M167's (m167_hard_one_credit.py, pinned, which puts its names over M161's pinned
whole-game module: one process and one native player per game, the QA-19 account, the genuineness test, the open-loop replay). SAFE-215 is installed in each stage
exactly as M173 does it in its episode child (m173_stack_base.py, pinned): M157's swept inputs with M170's sync-check answer, M166's installer (FULL + LASER), the
swept-input record, M169's pinned skip loader and M173's read-only record of the loaded policy. Each stage starts afresh (whole_game.RepoState), as in M167.
  SAFE = this file's games (prefix m176_game_safe215_of_).   REF = M167's committed games on the same seeds, NOT replayed (step 0 (a) shows the driver reproduces
  one of them exactly with SHORT-143). Same seeds on purpose: M167's Hard 175500-175595 and Lunatic 175600-175695 played no part in choosing SAFE-215 or the base.
TEST: 16 games x three lineages per difficulty (96 paired games). Caps 20k x 4 / 30k / 40k (M167's).
  L = total lives lost (the game's own death counter, summed over the 96 games), SAFE / REF. D = SAFE - REF genuine one-credit clears (of 96).
  SUPPORTED iff L ratio <= 0.93 AND D >= 0 AND the paired-game bootstrap 95 % upper bound of the ratio < 1.00 AND every SAFE clear is genuine (one credit, account
  clean) AND the lowest-seed SAFE clear of each difficulty replays digest-equal. FALSIFIED iff ratio >= 1.00 OR D <= -3. Else INDETERMINATE.
  Guard (a breach turns SUPPORTED into INDETERMINATE): no lineage loses more than 2 clears (pooled over both difficulties, 32 paired games per lineage).
  Bootstrap: 10,000 resamples of the 96 paired games (random.Random(176)), ratio of sums, upper bound = the 97.5th percentile.
STEP 0 (<= 700,000; `local` + runner `m176-step0` + `step0`): (a) M167's committed Hard game 48500 / 175590 (Intel runner) replayed in this driver with base =
  SHORT-143 equals it on every field, record and replay-file event; (b) one SAFE Hard game on pipeline 175462-175467 (48600; runner) with a clean account, the skip
  and swept records checked on load, its replay and the game's own --verify-replay; (c) SAFE in the whole-game process (fresh reset, whole-game library) = M173's
  committed SAFE pipeline episode s6h / 48600 / 187560 on every field and record, and = M173's own child re-run here on every input vector and movement logit.
BUDGET <= 12M, hard 13.5M. Every shard stop is the shard's own worst case (no game is ever refused, M167's rule). Since 96 worst cases (14.41M) do not fit under
  13.5M, the games run in two waves: wave 1 = the first 12 seed groups of each difficulty (72 games, 24 shards of 3, all stops 10.81M), wave 2 = the last 4 (24
  games, 8 shards of 3), launched only when wave2_gate() shows that step 0 + the charged decisions of finished wave-1 shards + the stops of unfinished ones + all
  wave-2 stops + the replay reserve stay inside 13.5M. A crashed game follows T-20261128-470.
Modes: game / episodes (children), local, m176-step0 / m176-w1 / m176-w2 (runner entries), step0, wave2-gate, collect, recompute, seed-scan."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import random
import sys
import time
from fractions import Fraction
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m167_hard_one_credit.py': '77df65104964fcbaecbb86eabe8cf9f32a79f3d9489cb38c3e693e5f5b315ca4',
       'm173_stack_base.py': 'ef21601369b355148e711a2f87b48d7bb0743de19084cc9856303bbcbed6dfcd'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M176: the pinned {_f} differs')
# Import order: M173 first (binds the pinned evaluation modules to M173), then M167, whose import puts M161's and M167's names back over them. The module state
# after both imports equals the state after importing M167 alone (checked once on every repository module; step 0 (a) proves it on a whole game).
import m173_stack_base as m173  # noqa: E402  (pinned: M170, M169's loader and evaluation child)
import m167_hard_one_credit as m167  # noqa: E402  (pinned: M161, whole_game, M166)

g61, m166, m170 = m167.g61, m167.m166, m173.m170
wg, m150, m112, m98, e9, fec = g61.wg, g61.m150, g61.m112, g61.m98, g61.e9, g61.fec
TASK_ID, PREREG_MARK = 'M176', 'M176 preregistration'
OUT_DIR = HERE / 'evidence' / 'm176_safe_whole_game_20261219'
RESULTS, PARENTS, BOMB, P0, CAPS = m150.RESULTS, list(m150.PARENTS), m150.BOMB, 48600, g61.CAPS
SAFE, REF = 'safe', 'ref'
PREFIX = {SAFE: 'm176_game_safe215_of_', REF: 'm176_ref_short143_of_'}
STACK = m167.SWITCHES[m167.LASER]                                             # FULL + LASER = M167's counted stack (M166 SUPPORTED, T-20261128-555)
DIFFS, FIRST = dict(m167.DIFFS), {d: list(v) for d, v in m167.FIRST.items()}   # M167's seeds on purpose
PIPE_FIRST = {'h': 175462}                                                    # 175462-175467 (175460 is named in M174's unplayed pipeline range, T-20261128-580)
SCAN_BLOCKS = ((175461, 175469),)
USED = [(104000, 109999), (120000, 175435), (175440, 175451), (175500, 175695), (175700, 175891), (175900, 181999), (182000, 182631), (183000, 189355),
        (42152, 42167), (43000, 43099)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 12_000_000, 13_500_000, 700_000
JOBS = {'step0': 'm176-step0-20261219', 'w1': 'm176-w1-20261219', 'w2': 'm176-w2-20261219'}
WAVE1_GROUPS = 12                                                             # seed groups 0-11 of each difficulty in wave 1, 12-15 in wave 2
PER_SHARD = 3
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]    # as M167
GAME_WORST = m167.GAME_WORST
REPLAY_RESERVE = len(DIFFS) * GAME_WORST
MAX_RATIO, MAX_UPPER, MIN_D, FALS_RATIO, FALS_D, GUARD_LOSS = Fraction(93, 100), Fraction(1), 0, Fraction(1), -3, 2
BOOT_N, BOOT_SEED = 10_000, 176
# step 0 (a): M167's committed Hard game made on an Intel runner (lost on Stage 6; 99,091 decisions)
ID_GAME = ('h', 48500, 175590, 'fanout/results/m167-cp1-20261218/cp1-s9/cp1')
# step 0 (c): M173's committed SAFE pipeline episode (made with --check: independent swept recomputation and inputs recorded)
ID_EP = ('s6h', 6, 3, 48600, 187560, 'evidence/m173_stack_base_20261218/checks/pipeline/s6h/m173_safe_safe215_of_48600/bomb/187560')
lineage_of = e9.lineage_of
_WHO = {'who': SAFE}


# ------------------------------------------------------------------ candidates, models, seeds (tested)
def cand(p, who=None):
    return f'{PREFIX[who or _WHO["who"]]}{p}'


def who_of(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre) and lineage_of(c) in PARENTS:
            return w
    raise ValueError(f'not an M176 candidate: {c}')


def model_path(c):
    p = lineage_of(c)
    return m173.safe_path(p) if who_of(c) == SAFE else m150.model_path(m150.cand(p, m150.ARM))


def committed_model_sha(c):
    """SAFE: M173's gate (M169's phase-215 state == runner manifest AND M169's passing training report). REF: M150's SHORT-143 gate (as M161 / M167)."""
    p = lineage_of(c)
    return m173.committed_model_sha(m173.cand(p, m173.SAFE)) if who_of(c) == SAFE else m150.committed_model_sha(m150.cand(p, m150.ARM))


def seed_allowed(a, events=None):
    """(a) the reproduced M167 game with --identity (REF only); (b) the SAFE pipeline with --check; (c) M173's episode with --identity (SAFE, s6h only);
    after the preregistration: a SAFE stage of a counted game."""
    if a.arm != BOMB or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    try:
        w = who_of(a.cand)
    except ValueError:
        return False
    p, k, d, x = lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if a.identity:
        return not a.check and w == REF and (d, p, x - k + 1) == (DIFFS[ID_GAME[0]], ID_GAME[1], ID_GAME[2]) and k in CAPS
    if w != SAFE or k not in CAPS:
        return False
    if a.check and (k, d, p, x) == ID_EP[1:5]:
        return True
        return False
    name = {v: n for n, v in DIFFS.items()}.get(d)
    if name is None:
        return False
    if a.check:
        return name in PIPE_FIRST and x - k + 1 == PIPE_FIRST[name] and p == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and x - k + 1 in FIRST[name]


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), g61.LANE_A, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ M167's module under M176's names
def stage_argv(a, p, stage, diff, seed, prefix, flag):
    """M161's stage command with this task's candidate and its model (M161's own reads SHORT-143's path directly)."""
    c = cand(p)
    return ['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', c, '--model', str(model_path(c)), '--stage', str(stage),
            '--difficulty', str(diff), '--seed', str(seed), '--arm', BOMB, '--out-prefix', str(prefix), *([flag] if flag else [])]


def play_stage(argv, row, switches):
    """M161's stage (M167's stack). SAFE: M173's episode child, step for step: swept inputs (independent recomputation in step-0 checks only, as M173's --check),
    M170's sync-check answer, M166's installer, the swept record, M169's skip loader + M173's policy record; inputs recorded for step 0 (c) only."""
    a = m112._ns(argv[1:])
    e9.bind()
    m112.apply(row, 'cp1')
    if not m112.seed_allowed(a):
        raise RuntimeError('M176: seed / model / gate refused')
    if who_of(a.cand) == REF:
        g61.full.install(a.stage, a.out_prefix, **switches)
        return m98.cmd_episode(argv)
    import m157_swept_inputs as m157
    rec = m157.install_swept(independent=bool(a.check))
    import tti_fork2 as f2
    f2.first_hit = m170.swept_sync_check(f2.first_hit, m157.brute_first)
    g61.full.install(a.stage, a.out_prefix, **switches)                      # = m166.install(stage, prefix, STACK); its first act needs the unpatched env class
    m170.install_swept_record(a.out_prefix, rec)
    m173.install_skip(a.out_prefix, True)
    if a.check and (int(a.stage), int(a.difficulty), lineage_of(a.cand), int(a.seed)) == ID_EP[1:5]:
        m170.install_inputs(f'{a.out_prefix}.inputs.npz')
    return m98.cmd_episode(argv)


def rebind(who=SAFE):
    """Every name M161's functions read at run time, over M167's (whose rebind runs first with its counted stack)."""
    m167.rebind(m167.LASER)
    _WHO['who'] = who
    stages = {f's{k}{x}': (k, v, CAPS[k], [f + k - 1 for f in FIRST[x]]) for x, v in DIFFS.items() for k in CAPS}
    new = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DIFFS=DIFFS, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST, ROWS=tuple(stages), GROUPS=tuple(stages),
               STAGES=stages, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, PREFIX=PREFIX[who], SCAN_BLOCKS=SCAN_BLOCKS, SCAN_BLOCK=SCAN_BLOCKS[0],
               USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, ME=ME, seed_allowed=seed_allowed, seed_scan=seed_scan, switches=lambda stage: dict(STACK),
               stage_argv=stage_argv, play_stage=play_stage, full=SimpleNamespace(install=m167.install, attach=m167.attach, std=g61.full.std))
    vars(g61).update(new)
    g61.ALL_CANDS = [cand(p) for p in PARENTS]
    g61.REBIND = {**g61.REBIND, **{k: new[k] for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'STAGES', 'GROUPS', 'SCAN_BLOCK', 'USED', 'CHECKS_LIMIT', 'JOBS', 'ME',
                                                       'seed_allowed', 'seed_scan')},
                  'ALL_CANDS': g61.ALL_CANDS, 'cand': cand, 'model_path': model_path, 'committed_model_sha': committed_model_sha}
    return g61.bind()


rebind()


@contextlib.contextmanager
def as_m167():
    """M167's own names (its committed games are loaded with them)."""
    m167.rebind()
    try:
        yield
    finally:
        rebind()


# ------------------------------------------------------------------ children
def cmd_game(a):
    """Child: one whole game (M161's, unchanged) with SAFE-215, or with SHORT-143 for the reproduced M167 game."""
    rebind(a.who)
    if a.identity:
        argv = g61.stage_argv
        g61.stage_argv = lambda *x: argv(*x[:-1], '--identity')
    elif a.who != SAFE:
        sys.exit('M176: SHORT-143 plays the reproduced game only')
    return g61.cmd_game(a)


def cmd_episodes(a):
    """Child: M173's committed SAFE episode (ID_EP) in this one process, with the whole-game library and a fresh reset (as M167's step 0 (b)); --check as M173's
    own pipeline episode was made (independent swept recomputation, inputs recorded)."""
    rebind(SAFE)
    g, k, d, p, x, _ = ID_EP
    g61.bind({g: (k, d, g61.CAP40, [x])})
    pre = pathlib.Path(a.out_dir) / 'checks' / 'episodes' / g / cand(p) / BOMB / str(x)
    game = wg.GameNative(a.library, a.resource_path, 'fresh')
    with wg.shared_native(game):
        wg.run_child(lambda argv: play_stage(argv, g, STACK), stage_argv(a, p, k, d, x, pre, '--check'))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ step 0
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def cmd_local(a):
    """(a) the reproduced M167 game; (c) M173's episode in the whole-game process and M173's own child on the same seed (normal library, --check)."""
    m93, out = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    ck = fec.Checks(m93, out / 'budget_local.json', 260_000)
    d, p, first, _ = ID_GAME
    game = out / 'identity' / 'games' / f'{p}_{first}'
    g, k, dd, pp, x, _ = ID_EP
    ep = out / 'episodes' / g / cand(pp, SAFE) / BOMB / str(x)
    own = pathlib.Path(a.work_dir) / 'm173_child' / str(x)
    jobs = []
    if not pathlib.Path(f'{game}.json').exists():
        jobs.append(lambda: ck.run('identity_game', ME + ['game', '--library', a.game_library, '--resource-path', a.game_resource_path, '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d, '--first', str(first),
                                                          '--who', REF, '--identity'], game, GAME_WORST))
    if not pathlib.Path(f'{ep}.json').exists():
        jobs.append(lambda: ck.run('episode_whole_game_process', ME + ['episodes', '--library', a.game_library, '--resource-path', a.game_resource_path,
                                                                       '--out-dir', str(a.out_dir)], ep, g61.CAP40 + 15))
    if not pathlib.Path(f'{own}.json').exists():
        jobs.append(lambda: ck.run('episode_m173_child', [sys.executable, str(HERE / 'm173_stack_base.py'), 'episode', '--library', a.library, '--resource-path',
                                                          a.resource_path, '--cand', m173.cand(pp, m173.SAFE), '--model', str(m173.safe_path(pp)), '--stage', str(k),
                                                          '--difficulty', str(dd), '--seed', str(x), '--arm', BOMB, '--out-prefix', str(own), '--check'], own,
                                   g61.CAP40 + 15))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'M176 local checks failed: {errs}')
    return 0


def cmd_step0_runner(a):
    """Runner entry: one SAFE Hard pipeline game and its replay."""
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    lib, res = g61.game_library(a)
    out = pathlib.Path(a.out_dir) / 'step0'
    ck, f = fec.Checks(m93, out / 'budget_0.json', min(int(a.hard_stop), 2 * GAME_WORST)), out / 'games' / f"{P0}_{PIPE_FIRST['h']}"
    args = ['--library', lib, '--resource-path', res]
    ck.run('pipeline_safe', ME + ['game', *args, '--out-dir', str(out.parent), '--cp', 'step0', '--lineage', str(P0), '--diff', 'h', '--first', str(PIPE_FIRST['h']),
                                  '--who', SAFE, '--check'], f, GAME_WORST)
    ck.run('replay_safe', ME + ['replay', *args, '--game', str(f), '--out-prefix', str(out / 'replay')], out / 'replay', GAME_WORST)
    return 0


def side_records(x, who=SAFE):
    """M173's record check on one stage of a game (swept record answered every decision; skip record says SAFE, for this model)."""
    f, k = pathlib.Path(f"{x['prefix']}.swept.json"), pathlib.Path(f"{x['prefix']}.skip.json")
    x['swept'] = json.loads(f.read_text()) if f.exists() else None
    x['skip'] = json.loads(k.read_text()) if k.exists() else None
    return m173.check_side_records(x, m173.SAFE if who == SAFE else m173.REF)


def load_safe_game(out_dir, cp, p, first, diff):
    """One SAFE game through M161's loader (every pinned integrity check) with SAFE-215's committed shas, then M173's side-record check on every stage."""
    rebind(SAFE)
    with m173.model_shas(m173.SAFE):
        g = g61.load_game(out_dir, cp, p, first, diff)
    for x in g['eps']:
        bad = side_records(x)
        if bad:
            raise RuntimeError(f"record integrity failure in {x['prefix']}: {bad}")
    return g


def same_skip(a, b):
    return json.loads(pathlib.Path(f'{a}.skip.json').read_text()) == json.loads(pathlib.Path(f'{b}.skip.json').read_text())


def cmd_step0(a):
    """(a) + (c) from `local`, (b) from the committed runner outputs -> checks/checks.json."""
    import numpy as np
    od, res = pathlib.Path(a.out_dir), {'task': TASK_ID}
    out = od / 'checks'
    src = pathlib.Path(a.results_dir) / JOBS['step0'] / 'step0-safe'
    for line in (src / 'SHA256SUMS').read_text().splitlines():               # committed runner outputs, manifest checked
        h, _, rel = line.partition('  ')
        if fec.sha256(src / rel) != h:
            sys.exit(f'manifest mismatch {src}/{rel}')
    for f in (src / 'step0').rglob('*'):
        if f.is_file() and not f.name.endswith('.log'):
            dst = out / 'pipeline' / f.relative_to(src / 'step0')
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(f.read_bytes())
    res['pins'] = {**PIN, **m167.PIN, **m173.PIN}
    res['driver'] = {'m176_safe_whole_game.py': fec.sha256(__file__)}
    res['library_sha256'], res['game_library_sha256'], res['seed_scan'] = fec.sha256(a.library), fec.sha256(a.game_library), seed_scan()
    res['cpu'], res['math_env'] = m112.apply(g61.ROWS[0], 'cp1').m85_cpu(), {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA', 'LANG')}
    res['models'] = {cand(p, w): {'sha256': fec.sha256(model_path(cand(p, w))), 'committed': committed_model_sha(cand(p, w))} for w in (SAFE, REF) for p in PARENTS}
    # (a)
    d, p, first, ref = ID_GAME
    rebind(REF)
    g = g61.load_game(out, 'identity', p, first, d)
    r0 = json.loads((HERE / ref / 'games' / f'{p}_{first}.json').read_text())
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, r0),
                   'replay_file': m167.same_tsr(out / 'identity' / 'games' / f'{p}_{first}.tsr', HERE / ref / 'games' / f'{p}_{first}.tsr')}}
    for r in g['stages']:
        eq[r['row']] = m167.same_records(g61.stage_prefix(out, 'identity', r['row'], p, r['seed']), HERE / ref / r['row'] / f'm167_game_short143_of_{p}' / BOMB / str(r['seed']))
    res['identity_game'] = {'ref': ref, 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'stages': len(g['stages']), 'decisions': g['decisions'],
                            'pass': len(g['stages']) == len(r0['stages']) and all(all(v.values()) for v in eq.values())}
    # (c)
    rebind(SAFE)
    gg, k, dd, pp, x, ref = ID_EP
    pre, own = out / 'episodes' / gg / cand(pp, SAFE) / BOMB / str(x), pathlib.Path(a.work_dir) / 'm173_child' / str(x)
    q = m173.identity_equal(pre, HERE / ref, m173.SAFE)
    q['skip_record'] = same_skip(pre, HERE / ref)
    o = m173.identity_equal(own, HERE / ref, m173.SAFE)
    o['skip_record'] = same_skip(own, HERE / ref)
    za, zb = np.load(f'{pre}.inputs.npz'), np.load(f'{own}.inputs.npz')
    inp = {'decisions_whole_game_process': int(len(za['x'])), 'decisions_m173_child': int(len(zb['x'])),
           'inputs_equal': bool(za['x'].shape == zb['x'].shape and np.array_equal(za['x'], zb['x'])),
           'logits_equal': bool(za['lg'].shape == zb['lg'].shape and np.array_equal(za['lg'], zb['lg']))}
    for f in (f'{pre}.inputs.npz',):                                          # tens of MB: compared here, not committed
        pathlib.Path(f).replace(pathlib.Path(a.work_dir) / 'whole_game_process.inputs.npz')
    res['episode'] = {'ref': ref, 'whole_game_process_v_committed': q, 'm173_child_v_committed': o, 'inputs': inp,
                      'decisions': json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'],
                      'pass': all(q.values()) and all(o.values()) and inp['inputs_equal'] and inp['logits_equal'] and inp['decisions_whole_game_process'] > 1000}
    # (b)
    rebind(SAFE)
    g = load_safe_game(out, 'pipeline', P0, PIPE_FIRST['h'], 'h')
    rp = json.loads((out / 'pipeline' / 'replay.json').read_text())
    f = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST['h']}"
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok(g),
                       'balance': g61.balance(g['stages']), 'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                       'skip': [x['skip'] for x in g['eps']], 'swept': [x['swept'] for x in g['eps']],
                       'genuine_game': g61.genuine_game(g) if g['one_credit_clear'] else None,
                       'layers': m167.layer_restarts(g, lambda r: g61.stage_prefix(out, 'pipeline', r['row'], P0, r['seed'])),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    res['decisions'] = {k: sum(json.loads(f.read_text())['charged'].values()) for k, f in {'local': out / 'budget_local.json', 'runner': out / 'pipeline' / 'budget_0.json'}.items()}
    res['total_decisions'] = sum(res['decisions'].values())
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q_[0] for q_ in pl['genuine_clears']) and pl['replay']['pass']
               and pl['verify_replay_by_the_game']['pass'] and pl['verify_replay_by_the_game']['stages_entered'] == [r['stage'] for r in pl['stages']]
               and not any(pl['unexplained_invulnerability']) and len(pl['stages']) >= 2 and all(x['skip']['skip'] and x['swept']['independent'] for x in g['eps'])
               and all(q_['aim_observations'] == q_['decisions'] + 1 for q_ in pl['layers']))
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity_game': res['identity_game']['pass'], 'episode': res['episode']['pass'], 'pipeline': bool(ok_pipe),
                         'budget': res['total_decisions'] <= CHECKS_LIMIT}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions', 'identity_game', 'episode')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'balance', 'verify_replay_by_the_game', 'skip')}, default=str))
    return 0 if res['pass'] else 1


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


# ------------------------------------------------------------------ queue, waves, stops (tested)
def run_specs(diff):
    """M161's order: seed-major, the lineage order rotating every four seeds; [(diff, lineage, first seed, group index)]."""
    return [(diff, PARENTS[(i // 4 + k) % 3], FIRST[diff][i], i) for i in range(16) for k in range(3)]


def wave_specs(wave):
    s = [x for d in DIFFS for x in run_specs(d) if (x[3] < WAVE1_GROUPS) == (wave == 'w1')]
    return [s[i:i + PER_SHARD] for i in range(0, len(s), PER_SHARD)]               # one seed group (all three lineages) per shard


def shard_specs(wave, i):
    w = wave_specs(wave)
    if not 0 <= int(i) < len(w):
        raise ValueError('shard out of range')
    return [x[:3] for x in w[int(i)]]


def shard_worst(wave, i):
    return len(shard_specs(wave, i)) * GAME_WORST


def wave_stops(wave):
    return {i: shard_worst(wave, i) for i in range(len(wave_specs(wave)))}


def wave1_fits(used):
    """Pure. Wave 1 at all its stops (plus step 0 and the replay reserve) inside the hard stop."""
    total = int(used) + sum(wave_stops('w1').values()) + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'used': int(used), 'stops': wave_stops('w1'), 'total_if_all_stop': total}


def wave2_gate(used, finished_charged, unfinished):
    """Pure. finished_charged = {wave-1 shard: decisions charged} of committed shards; unfinished = wave-1 shards not yet committed (their stops count in full)."""
    w1 = wave_stops('w1')
    if set(finished_charged) | set(unfinished) != set(w1) or set(finished_charged) & set(unfinished):
        raise ValueError('every wave-1 shard must be finished or unfinished')
    total = int(used) + sum(int(v) for v in finished_charged.values()) + sum(w1[i] for i in unfinished) + sum(wave_stops('w2').values()) + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'hard_stop': TOTAL_HARD_STOP, 'finished': len(finished_charged), 'unfinished': sorted(unfinished)}


def cmd_runner(a, wave):
    """M161's runner over this wave's shard (games side by side, each reserving its worst case; the stop is the shard's own worst case)."""
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M176 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(cand(p, SAFE)) != fec.sha256(model_path(cand(p, SAFE))) for p in PARENTS):
        sys.exit('M176: SAFE-215 not committed')
    if int(a.hard_stop) != shard_worst(wave, a.shard):
        sys.exit("M176: a shard's stop is its own worst case")
    lib, res = g61.game_library(a)
    out, specs, cut = pathlib.Path(a.out_dir) / 'cp1', shard_specs(wave, a.shard), []
    (out / 'games').mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{wave}_{a.shard}.json', int(a.hard_stop))

    def job(d, p, first):
        key, f = f'{d}_{p}_{first}', out / 'games' / f'{p}_{first}'
        if pathlib.Path(f'{f}.json').exists():
            return
        if not bud.reserve(key, GAME_WORST):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        rc, wall = m93._run(ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(a.out_dir), '--cp', 'cp1', '--lineage', str(p), '--diff', d,
                                  '--first', str(first), '--who', SAFE], f'{f}.log', timeout=g61.GAME_TIMEOUT_S)
        bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'] if rc == 0 else GAME_WORST, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{f}.log').unlink(missing_ok=True)
    t0 = time.time()
    errs = m93.pool_run([lambda s=s: job(*s) for s in specs], a.nproc)
    (pathlib.Path(a.out_dir) / 'cp1_summary.json').write_text(json.dumps(
        {'wave': wave, 'shard': a.shard, 'games': len(specs), 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop), 'library_sha256': fec.sha256(lib),
         'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    return 1 if errs else 0


def wave_progress(results=RESULTS):
    """Committed wave-1 shards and what they charged (read by wave2-gate)."""
    root, fin = pathlib.Path(results) / JOBS['w1'], {}
    for i in wave_stops('w1'):
        b = root / f'cp1-w1-s{i}' / 'cp1' / f'budget_w1_{i}.json'
        if b.exists() and (root / f'cp1-w1-s{i}' / 'SHA256SUMS').exists():
            fin[i] = sum(json.loads(b.read_text())['charged'].values())
    return fin, [i for i in wave_stops('w1') if i not in fin]


# ------------------------------------------------------------------ the rule and the report (tested)
def deaths(g):
    return int(g['stages'][-1]['end']['deaths']) - int(g['stages'][0]['start']['deaths'])


def bootstrap_upper(pairs, n=BOOT_N, seed=BOOT_SEED):
    """Pure. pairs = [(SAFE lives lost, REF lives lost)] of the paired games -> the 97.5th percentile of the ratio of sums over n resamples."""
    rng, k, rs = random.Random(seed), len(pairs), []
    for _ in range(n):
        s = [pairs[rng.randrange(k)] for _ in range(k)]
        b = sum(x[1] for x in s)
        rs.append(Fraction(sum(x[0] for x in s), b) if b else Fraction(10 ** 9))
    rs.sort()
    return rs[min(n - 1, int(0.975 * n))], rs[int(0.025 * n)]


def final_rule(pairs, clears, all_genuine, replays_ok, per_lineage):
    """pairs = [(SAFE lives lost, REF lives lost)]; clears = {SAFE: n, REF: n} genuine one-credit clears; per_lineage = {lineage: {SAFE: n, REF: n}}."""
    ls, lr = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
    ratio = Fraction(ls, lr)
    up, lo = bootstrap_upper(pairs)
    d = int(clears[SAFE]) - int(clears[REF])
    guard = {str(p): int(v[SAFE]) - int(v[REF]) for p, v in per_lineage.items()}
    cond = {'ratio': ratio <= MAX_RATIO, 'D': d >= MIN_D, 'bootstrap_upper': up < MAX_UPPER, 'all_safe_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    guard_ok = all(v >= -GUARD_LOSS for v in guard.values())
    v = 'FALSIFIED' if ratio >= FALS_RATIO or d <= FALS_D else 'SUPPORTED' if all(cond.values()) and guard_ok else 'INDETERMINATE'
    return {'lives_lost': {SAFE: ls, REF: lr}, 'ratio': ratio, 'ratio_float': float(ratio), 'bootstrap95': [float(lo), float(up)], 'D': d, 'clears': dict(clears),
            'guard_lineage_D': guard, 'guard_ok': guard_ok, 'conditions': cond, 'verdict': v,
            'thresholds': {'ratio': str(MAX_RATIO), 'D': MIN_D, 'bootstrap_upper': '< 1', 'falsified': 'ratio >= 1 or D <= -3', 'guard': 'no lineage loses > 2 clears'}}


def game_report(games):
    """Report only, per arm and difficulty."""
    won = [g for g in games if g['one_credit_clear']]
    fr = sum(int(x['ep']['report']['frames']) for g in games for x in g['eps'])
    lost = sum(deaths(g) for g in games)
    reserve = [int(g['stages'][-1]['end']['lives']) for g in won]
    mp = g61.game_map(games)
    return {'games': len(games), 'one_credit_clears': len(won), 'per_lineage': {str(p): sum(g['lineage'] == p for g in won) for p in PARENTS},
            'lives_lost': lost, 'lives_lost_by_stage': {k: v['lives_lost'] for k, v in m167.lives_report(games)['per_stage'].items()},
            'lives_report': m167.lives_report(games), 'lives_in_reserve_at_clears': {str(k): reserve.count(k) for k in sorted(set(reserve))},
            'clears_with_at_most_one_life_in_reserve': sum(r <= 1 for r in reserve),
            'bombs_used': sum(int(g['stages'][-1]['end']['bombs_used']) - int(g['stages'][0]['start']['bombs_used']) for g in games),
            'stage6_hits_by_killer': mp['stages']['6']['hits_by_killer'], 'stage6_real_losses_by_killer': mp['stages']['6']['real_losses_by_killer'],
            'frames': fr, 'frames_per_lost_life': round(fr / lost, 1) if lost else None, 'map': mp}


def load_ref(d):
    with as_m167():
        return [g61.load_game(m167.OUT_DIR, 'cp1', p, x, d) for x in FIRST[d] for p in PARENTS]


def compute(out_dir):
    od = pathlib.Path(out_dir)
    missing = [f'{p}_{x}' for d in DIFFS for x in FIRST[d] for p in PARENTS if not (od / 'cp1' / 'games' / f'{p}_{x}.json').exists()]
    if missing:
        return {'verdict': 'INCOMPLETE', 'missing': missing}
    arms = {SAFE: {d: [load_safe_game(od, 'cp1', p, x, d) for x in FIRST[d] for p in PARENTS] for d in DIFFS}, REF: {d: load_ref(d) for d in DIFFS}}
    rebind(SAFE)
    pairs, gen, bad, low, per = [], {}, {}, {}, {str(p): {SAFE: 0, REF: 0} for p in PARENTS}
    clears = {SAFE: 0, REF: 0}
    for d in DIFFS:
        for s, r in zip(arms[SAFE][d], arms[REF][d]):
            if (s['lineage'], s['first_seed']) != (r['lineage'], r['first_seed']):
                raise RuntimeError('unpaired games')
            pairs.append((deaths(s), deaths(r)))
        for w in (SAFE, REF):
            for g in arms[w][d]:
                key = f"{w}/{d}/{g['lineage']}/{g['first_seed']}"
                if w == SAFE and (x := g61.chain_ok(g) + g61.balance(g['stages'])['failures']):
                    bad[key] = x
                if g['one_credit_clear']:
                    ok = g61.genuine_game(g)
                    gen[key] = ok
                    if ok[0]:
                        clears[w] += 1
                        per[str(g['lineage'])][w] += 1
        won = [g for g in arms[SAFE][d] if g['one_credit_clear']]
        low[d] = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    stages_ok = all(x['genuine'][0] for d in DIFFS for g in arms[SAFE][d] for x in g['eps'] if x['stage_record']['cleared'])
    all_gen = not bad and stages_ok and all(v[0] for k, v in gen.items() if k.startswith(SAFE))
    rp = {}
    for d in DIFFS:
        f = od / f'replay_{d}.json'
        j = json.loads(f.read_text()) if f.exists() else None
        rp[d] = {'lowest_cleared_game': low[d], 'replay': j, 'ok': low[d] is None or bool(j and j['pass'] and j['game'] == f'{low[d][1]}_{low[d][0]}' and j['stages'] == 6)}
    rule = final_rule(pairs, clears, all_gen, all(x['ok'] for x in rp.values()), per)
    out = {'task': TASK_ID, 'verdict': rule['verdict'], 'rule': rule, 'pairs': pairs, 'chain_or_account_failures': bad, 'genuine': gen, 'replays': rp,
           'per_lineage_clears': per, 'report': {w: {d: game_report(arms[w][d]) for d in DIFFS} for w in (SAFE, REF)},
           'decisions': {d: sum(g['decisions'] for g in arms[SAFE][d]) for d in DIFFS}}
    out['per_difficulty'] = {d: {'lives_lost': {w: sum(deaths(g) for g in arms[w][d]) for w in (SAFE, REF)},
                                 'clears': {w: sum(g['one_credit_clear'] for g in arms[w][d]) for w in (SAFE, REF)}} for d in DIFFS}
    return out


SHOW = ('verdict', 'rule', 'per_difficulty', 'per_lineage_clears', 'chain_or_account_failures', 'decisions')


def cmd_collect(a):
    """Committed runner outputs of both waves (manifests checked) -> OUT_DIR/cp1; replay the lowest-seed SAFE clear of each difficulty; verify it with the game."""
    m93, od = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    runners = {}
    for w in ('w1', 'w2'):
        root = pathlib.Path(a.results_dir) / JOBS[w]
        if root.exists():
            _, runners[w] = fec.collect_outputs(root, 'cp1', od / 'cp1')
            (od / 'cp1' / 'budget.json').replace(od / f'budget_{w}.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1))
        sys.exit('M176 games incomplete')
    charged = sum(sum(json.loads((od / f'budget_{w}.json').read_text())['charged'].values()) for w in ('w1', 'w2'))
    for d, x in r['replays'].items():
        if x['lowest_cleared_game'] is not None and not (od / f'replay_{d}.json').exists():
            if used_before(a.out_dir) + charged + GAME_WORST > TOTAL_HARD_STOP:
                sys.exit('M176: a replay could pass the hard stop')
            first, p = x['lowest_cleared_game']
            rc, _ = m93._run(ME + ['replay', '--library', a.game_library, '--resource-path', a.game_resource_path, '--game', str(od / 'cp1' / 'games' / f'{p}_{first}'),
                                   '--out-prefix', str(od / f'replay_{d}')], str(od / f'replay_{d}.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (od / f'replay_{d}.log').unlink(missing_ok=True)
            charged += json.loads((od / f'replay_{d}.json').read_text())['steps']
    r = compute(od)
    for d, x in r['replays'].items():
        if x['lowest_cleared_game'] is not None:
            first, p = x['lowest_cleared_game']
            x['verify_replay_by_the_game'] = g61.verify_tsr(a.taisei_exe, od / 'cp1' / 'games' / f'{p}_{first}.tsr', a.game_resource_path, od / 'storage.tmp')
    r['runners'] = runners
    r['replay_decisions'] = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*.json'))
    r['total_decisions'] = used_before(a.out_dir) + sum(sum(json.loads((od / f'budget_{w}.json').read_text())['charged'].values()) for w in ('w1', 'w2')) + r['replay_decisions']
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in (*SHOW, 'total_decisions')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'per_difficulty', 'chain_or_account_failures')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m176-step0', 'm176-w1', 'm176-w2'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'episodes', 'replay', 'local', 'step0', 'collect', 'recompute', 'wave2-gate', 'seed-scan')}
    for n in ('game', 'episodes', 'replay', 'local', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local', 'step0', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
    for n in ('game', 'episodes', 'local', 'step0', 'collect', 'recompute', 'wave2-gate'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    s['game'].add_argument('--cp', default='cp1')
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=SAFE, choices=(SAFE, REF))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    for n in ('local', 'step0'):
        s[n].add_argument('--work-dir', required=True)
    s['local'].add_argument('--nproc', type=int, default=2)
    for n in ('step0', 'collect'):
        s[n].add_argument('--taisei-exe', required=True)
        s[n].add_argument('--results-dir', default=str(RESULTS))
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'wave2-gate':
        fin, unf = wave_progress()
        r = {'wave1_fits': wave1_fits(used_before(a.out_dir)), 'wave2': wave2_gate(used_before(a.out_dir), fin, unf), 'stops_w2': wave_stops('w2')}
        print(json.dumps(r, indent=1))
        return 0 if r['wave2']['ok'] else 1
    if a.mode == 'replay':
        rebind(SAFE)
        return g61.cmd_replay(a)
    return {'game': cmd_game, 'episodes': cmd_episodes, 'local': cmd_local, 'step0': cmd_step0, 'm176-step0': cmd_step0_runner,
            'm176-w1': lambda x: cmd_runner(x, 'w1'), 'm176-w2': lambda x: cmd_runner(x, 'w2'), 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
