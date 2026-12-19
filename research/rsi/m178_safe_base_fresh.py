#!/usr/bin/env python3
"""M178 (lane A, single task, eval only): SAFE-215 v SHORT-143 as the base of the final stack, whole game on one credit, Hard and Lunatic, FRESH seeds, BOTH arms
played.

Brief claude/taisei-rsi-worker-brief-20261219-b.md, lane A 1 (supervisor Cycle 136).
H178 (= H176 on fresh seeds): with SAFE-215 in place of SHORT-143, the final stack (FULL + LASER, M167's rules unchanged) loses fewer lives per whole game on Hard
and Lunatic, without fewer clears, and no lineage pays for it.

THIN WRAPPER OVER M176 (m176_safe_whole_game.py, pinned by sha, not edited), no new rule for the games and no copy of a layer. M176's functions read their names at
run time; this file only puts new names over M176's module (task, seeds, folders, gate) the way M176 put its names over M167's / M161's.
  SAFE = M176's SAFE path exactly (M173's episode install inside M161's stage: swept inputs + M170's sync-check answer, M166's installer FULL + LASER, the swept
         record, M169's pinned skip loader and M173's policy record).
  REF  = M176's REF path exactly: M161's stage with M167's stack (g61.full.install = m167.install) and SHORT-143 (M150's gate). M176 step 0 (a) proved this path
         equals M167's games on 170 of 170 comparisons; step 0 here repeats that proof through this file's names (same committed game).
  Both arms are played on the same seeds: 16 games x three lineages per difficulty and arm (96 paired games). One credit, QA-19 account, instant dialogue as M167.
  Each arm writes its games under its own folder (cp1/safe, cp1/ref): M161's game file is named by lineage and first seed only.
SEEDS: Hard 173096-173191, Lunatic 173192-173287 (six consecutive seeds per game, one per stage); pipeline 175480-175485 (REF, 48600, Hard); 175486-175489 stay
  unplayed (kept for a Lunatic pipeline if a crash asks for one).
TEST, criteria copied from M176 unchanged (M176's final_rule and bootstrap are called, not copied):
  L = total lives lost (the game's own death counter) summed over the 96 games, SAFE / REF. D = SAFE - REF genuine one-credit clears (of 96).
  SUPPORTED iff L ratio <= 0.93 AND D >= 0 AND the paired-game bootstrap 95 % upper bound < 1.00 AND all clears genuine (both arms; no chain / account failure in
  either arm) AND the lowest-seed SAFE clear of each difficulty replays digest-equal and passes the game's own --verify-replay. FALSIFIED iff ratio >= 1.00 OR
  D <= -3. Else INDETERMINATE. Guard (a breach turns SUPPORTED into INDETERMINATE): no lineage loses more than 2 clears (32 paired games per lineage).
  Bootstrap: M176's (10,000 resamples of the paired games, random.Random(176), ratio of sums, 97.5th percentile).
  Report only: per-lineage ratios, 48700 alone, pooled with M176 (192 paired games; REF of M176 = M167's games), mechanism (lives lost by stage, frames per lost
  life, clears with <= 1 life in reserve, Bombs, killer of every Stage 6 life).
STEP 0 (<= 400,000 decisions; runner job m178-step0): (a1) one REF Hard pipeline game (48600, 175480-175485, --check) with a clean account and its open-loop
  replay equal on every stage (the game's own --verify-replay reported too); (a2) M167's committed Hard game 48500 / 175590 replayed through this file's REF path
  equals it on every field, record and replay-file event (REF child = SHORT-143 in M167's stack from its first Stage 1 decision on); (b) the seed scan finds no
  prior use of 173096-173287 or 175480-175489.
BUDGET <= 22M, hard 24M. Shards of two paired seeds (four games: SAFE and REF of one seed, twice), so the arms are interleaved in every shard; every shard stop is
  its own worst case (no game is ever refused, M167's rule): 4 x 150,090 = 600,360. 48 shards = 28.82M worst case > 24M, so shards are launched IN ORDER behind
  the launch gate: shards 0..N-1 may run iff step 0 + the charged decisions of committed shards + the stops of launched, unfinished ones (and of the new ones) +
  the replay reserve (2 x 150,090) <= 24M. Each launch commits its gate record (gates/upto_<N>.json); a runner refuses a shard no committed gate record covers.
  A crashed game follows T-20261128-470.
Modes: game (child), replay (child), m178-step0 / m178-cp1 (runner entries), seed-scan, step0, launch-gate, collect, recompute."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'m176_safe_whole_game.py': '750e496f24ecd7bfadb37a918decdef39a04ad7ac808accbc1e92540989cedee'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M178: the pinned {_f} differs')
import m176_safe_whole_game as m176  # noqa: E402  (pinned: M167, M173 and through them M161, whole_game, M166, M169's loader)

m167, m173, g61 = m176.m167, m176.m173, m176.g61
wg, m150, m112, e9, fec = m176.wg, m176.m150, m176.m112, m176.e9, m176.fec
SAFE, REF, BOMB, PARENTS, CAPS, DIFFS = m176.SAFE, m176.REF, m176.BOMB, m176.PARENTS, m176.CAPS, m176.DIFFS
TASK_ID, PREREG_MARK = 'M178', 'M178 preregistration'
OUT_DIR = HERE / 'evidence' / 'm178_safe_base_fresh_20261219'
PREFIX = {SAFE: 'm178_safe215_of_', REF: 'm178_ref_short143_of_'}
FIRST = {'h': list(range(173096, 173192, 6)), 'l': list(range(173192, 173288, 6))}
P0 = 48600
PIPE_FIRST = {'h': 175480}                                                    # 175480-175485; 175486-175489 unplayed
SCAN_BLOCKS = ((173096, 173287), (175480, 175489))
# M176's list with its coarse (120000, 175435) split around this task's block (the supervisor's brief 20261219-b names 173096-173287 free; the scan checks it),
# plus M176's / M177's pipeline range.
USED = [(104000, 109999), (120000, 173095), (173288, 175435), (175440, 175451), (175460, 175479), (175500, 175695), (175700, 175891), (175900, 181999),
        (182000, 182631), (183000, 189355), (42152, 42167), (43000, 43099)]
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT = 22_000_000, 24_000_000, 400_000
JOBS = {'step0': 'm178-step0-20261219', 'cp1': 'm178-cp1-20261219'}
CP = {SAFE: 'cp1/safe', REF: 'cp1/ref'}
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]    # as M167 / M176
GAME_WORST = m176.GAME_WORST
REPLAY_RESERVE = len(DIFFS) * GAME_WORST
PAIRS_PER_SHARD = 2
N_SHARDS = 48
ID_GAME = m176.ID_GAME                                                        # ('h', 48500, 175590, M167's committed shard dir)
lineage_of = e9.lineage_of


# ------------------------------------------------------------------ names (tested)
def cand(p, who=None):
    return f'{PREFIX[who or m176._WHO["who"]]}{p}'


def seed_allowed(a, events=None):
    """(a2) the reproduced M167 game (--identity, REF only); (a1) the REF Hard pipeline (--check, 48600); after the preregistration: a stage of a counted game,
    either arm."""
    if a.arm != BOMB or a.dev or int(a.seed) in g61.m144.SEALED:
        return False
    try:
        w = m176.who_of(a.cand)
    except ValueError:
        return False
    p, k, d, x = lineage_of(a.cand), int(a.stage), int(a.difficulty), int(a.seed)
    if k not in CAPS:
        return False
    if a.identity:
        return not a.check and w == REF and (d, p, x - k + 1) == (DIFFS[ID_GAME[0]], ID_GAME[1], ID_GAME[2])
    name = {v: n for n, v in DIFFS.items()}.get(d)
    if name is None:
        return False
    if a.check:
        return w == REF and name in PIPE_FIRST and x - k + 1 == PIPE_FIRST[name] and p == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and x - k + 1 in FIRST[name]


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), g61.LANE_A, USED, TASK_ID, m112._events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, FIRST=FIRST, PIPE_FIRST=PIPE_FIRST, SCAN_BLOCKS=SCAN_BLOCKS, USED=USED, BUDGET=BUDGET,
             TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, PREFIX=PREFIX, ME=ME, seed_allowed=seed_allowed, seed_scan=seed_scan, cand=cand)


def rebind(who=SAFE):
    """This file's names over M176's module, then M176's own rebind (which puts them over M167's / M161's)."""
    vars(m176).update(NAMES)
    return m176.rebind(who)


rebind()


# ------------------------------------------------------------------ children
def cmd_game(a):
    """Child: one whole game (M161's, unchanged) with SAFE-215 or SHORT-143 as the base of M167's stack."""
    rebind(a.who)
    if a.identity:
        argv = g61.stage_argv
        g61.stage_argv = lambda *x: argv(*x[:-1], '--identity')
    return g61.cmd_game(a)


# ------------------------------------------------------------------ queue, shards, launch gate (tested)
def pair_specs():
    """[(diff, lineage, first seed, group index)]: seed-group-major, Hard then Lunatic within a group, the lineage order rotating every four groups (M161's)."""
    return [(d, PARENTS[(i // 4 + k) % 3], FIRST[d][i], i) for i in range(16) for d in DIFFS for k in range(3)]


def shard_games(i):
    """[(who, diff, lineage, first seed)] of shard i: two paired seeds, SAFE then REF on each."""
    if not 0 <= int(i) < N_SHARDS:
        raise ValueError('shard out of range')
    ps = pair_specs()[int(i) * PAIRS_PER_SHARD:(int(i) + 1) * PAIRS_PER_SHARD]
    return [(w, d, p, x) for d, p, x, _ in ps for w in (SAFE, REF)]


def shard_worst(i):
    return len(shard_games(i)) * GAME_WORST


def launch_gate(used, finished_charged, upto):
    """Pure. Shards 0..upto-1 launched (in order). finished_charged = {shard: charged} of committed shards (all < upto). The stops of every launched, unfinished
    shard count in full."""
    upto = int(upto)
    if not 0 < upto <= N_SHARDS or any(not 0 <= int(i) < upto for i in finished_charged):
        raise ValueError('finished shards must be launched shards')
    unf = [i for i in range(upto) if i not in finished_charged]
    total = int(used) + sum(int(v) for v in finished_charged.values()) + sum(shard_worst(i) for i in unf) + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'upto': upto, 'total_if_all_stop': total, 'hard_stop': TOTAL_HARD_STOP, 'used_step0': int(used),
            'finished': {str(k): int(v) for k, v in sorted(finished_charged.items())}, 'unfinished': unf}


def max_upto(used, finished_charged):
    """Pure. The largest N the gate allows (0 if none)."""
    n = 0
    for u in range(max([int(i) + 1 for i in finished_charged] + [1]), N_SHARDS + 1):
        if launch_gate(used, finished_charged, u)['ok']:
            n = u
    return n


def shard_progress(results=None):
    """Committed shards and what they charged."""
    root, fin = pathlib.Path(results or m176.RESULTS) / JOBS['cp1'], {}
    for i in range(N_SHARDS):
        b = root / f'cp1-s{i}' / 'cp1' / f'budget_cp1_{i}.json'
        if b.exists() and (root / f'cp1-s{i}' / 'SHA256SUMS').exists():
            fin[i] = sum(json.loads(b.read_text())['charged'].values())
    return fin


def gate_covers(i, out_dir=None):
    """A committed gate record that allowed shard i."""
    for f in sorted((pathlib.Path(out_dir or OUT_DIR) / 'gates').glob('upto_*.json')):
        j = json.loads(f.read_text())
        if j.get('ok') is True and int(i) < int(j['upto']) and j.get('task') == TASK_ID:
            return True
    return False


# ------------------------------------------------------------------ step 0
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


def cmd_step0_runner(a):
    """Runner entry. Shard 0: the REF Hard pipeline game and its replay. Shard 1: M167's committed game reproduced through this file's REF path."""
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    lib, res = g61.game_library(a)
    out, args = pathlib.Path(a.out_dir) / 'step0', ['--library', lib, '--resource-path', res]
    if int(a.shard) == 0:
        ck, f = fec.Checks(m93, out / 'budget_0.json', min(int(a.hard_stop), 2 * GAME_WORST)), out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST['h']}"
        ck.run('pipeline_ref', ME + ['game', *args, '--out-dir', str(out), '--cp', 'pipeline', '--lineage', str(P0), '--diff', 'h', '--first', str(PIPE_FIRST['h']),
                                     '--who', REF, '--check'], f, GAME_WORST)
        ck.run('replay_ref', ME + ['replay', *args, '--game', str(f), '--out-prefix', str(out / 'replay')], out / 'replay', GAME_WORST)
    elif int(a.shard) == 1:
        d, p, first, _ = ID_GAME
        ck, f = fec.Checks(m93, out / 'budget_1.json', min(int(a.hard_stop), GAME_WORST)), out / 'identity' / 'games' / f'{p}_{first}'
        ck.run('identity_game', ME + ['game', *args, '--out-dir', str(out), '--cp', 'identity', '--lineage', str(p), '--diff', d, '--first', str(first), '--who', REF,
                                      '--identity'], f, GAME_WORST)
    else:
        sys.exit('M178 step 0 has shards 0 and 1')
    return 0


def _copy_runner(src, dst):
    for line in (src / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        if fec.sha256(src / rel) != h:
            sys.exit(f'manifest mismatch {src}/{rel}')
    for f in (src / 'step0').rglob('*'):
        if f.is_file() and not f.name.endswith('.log'):
            t = dst / f.relative_to(src / 'step0')
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(f.read_bytes())


def cmd_step0(a):
    """(a1), (a2) from the committed runner outputs, (b) the seed scan -> checks/checks.json."""
    od, res = pathlib.Path(a.out_dir), {'task': TASK_ID}
    out = od / 'checks'
    for n in ('step0-ref', 'step0-id'):
        _copy_runner(pathlib.Path(a.results_dir) / JOBS['step0'] / n, out)
    res['pins'] = {**PIN, **m176.PIN, **m167.PIN, **m173.PIN}
    res['driver'] = {'m178_safe_base_fresh.py': fec.sha256(__file__)}
    res['library_sha256'], res['game_library_sha256'], res['seed_scan'] = fec.sha256(a.library), fec.sha256(a.game_library), seed_scan()
    res['models'] = {cand(p, w): {'sha256': fec.sha256(m176.model_path(cand(p, w))), 'committed': m176.committed_model_sha(cand(p, w))} for w in (SAFE, REF)
                     for p in PARENTS}
    # (a2)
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
    # (a1)
    rebind(REF)
    g = g61.load_game(out, 'pipeline', P0, PIPE_FIRST['h'], 'h')
    rp = json.loads((out / 'replay.json').read_text())
    f = out / 'pipeline' / 'games' / f"{P0}_{PIPE_FIRST['h']}"
    res['pipeline'] = {**{k: g[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok(g),
                       'balance': g61.balance(g['stages']), 'genuine_clears': [x['genuine'] for x in g['eps'] if x['stage_record']['cleared']],
                       'unexplained_invulnerability': [x['obs']['invulnerable_unexplained_alive_frames'] for x in g['eps']], 'replay': rp,
                       'genuine_game': g61.genuine_game(g) if g['one_credit_clear'] else None,
                       'switches': [r['switches'] for r in g['stages']],
                       'layers': m167.layer_restarts(g, lambda r: g61.stage_prefix(out, 'pipeline', r['row'], P0, r['seed'])),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    res['decisions'] = {k: sum(json.loads(f.read_text())['charged'].values()) for k, f in {'pipeline': out / 'budget_0.json', 'identity': out / 'budget_1.json'}.items()}
    res['total_decisions'] = sum(res['decisions'].values())
    stack = m167.SWITCHES[m167.LASER]
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and all(q[0] for q in pl['genuine_clears']) and pl['replay']['pass']
               and not any(pl['unexplained_invulnerability']) and len(pl['stages']) >= 2 and all(s == stack for s in pl['switches'])
               and all(q['aim_observations'] == q['decisions'] + 1 for q in pl['layers']))
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity_game': res['identity_game']['pass'], 'pipeline': bool(ok_pipe), 'budget': res['total_decisions'] <= CHECKS_LIMIT}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'balance', 'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ the counted games (runner)
def cmd_runner(a):
    """One shard: its four games side by side (each reserving its worst case; the stop is the shard's own worst case)."""
    m93 = m112.apply(g61.ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M178 needs its preregistration and passing step-0 checks')
    if not gate_covers(a.shard):
        sys.exit('M178: no committed launch-gate record covers this shard')
    for w in (SAFE, REF):
        if any(m176.committed_model_sha(cand(p, w)) != fec.sha256(m176.model_path(cand(p, w))) for p in PARENTS):
            sys.exit(f'M178: a {w} model is not the committed one')
    if int(a.hard_stop) != shard_worst(a.shard):
        sys.exit("M178: a shard's stop is its own worst case")
    lib, res = g61.game_library(a)
    out, games, cut = pathlib.Path(a.out_dir) / 'cp1', shard_games(a.shard), []
    bud = m93.Budget(out / f'budget_cp1_{a.shard}.json', int(a.hard_stop))

    def job(w, d, p, first):
        key, f = f'{w}_{d}_{p}_{first}', pathlib.Path(a.out_dir) / CP[w] / 'games' / f'{p}_{first}'
        f.parent.mkdir(parents=True, exist_ok=True)
        if pathlib.Path(f'{f}.json').exists():
            return
        if not bud.reserve(key, GAME_WORST):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        rc, wall = m93._run(ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(a.out_dir), '--cp', CP[w], '--lineage', str(p), '--diff', d,
                                  '--first', str(first), '--who', w], f'{f}.log', timeout=g61.GAME_TIMEOUT_S)
        bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'] if rc == 0 else GAME_WORST, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{f}.log').unlink(missing_ok=True)
    t0 = time.time()
    errs = m93.pool_run([lambda s=s: job(*s) for s in games], a.nproc)
    (pathlib.Path(a.out_dir) / 'cp1_summary.json').write_text(json.dumps(
        {'shard': a.shard, 'games': len(games), 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop), 'library_sha256': fec.sha256(lib),
         'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    return 1 if errs else 0


def cmd_launch_gate(a):
    """Writes gates/upto_<N>.json (exit 0 iff the gate allows shards 0..N-1)."""
    fin = shard_progress(a.results_dir)
    used = used_before(a.out_dir)
    n = int(a.upto) if a.upto else max_upto(used, fin)
    if n == 0:
        print(json.dumps({'ok': False, 'max_upto': 0}))
        return 1
    r = {'task': TASK_ID, **launch_gate(used, {k: v for k, v in fin.items() if k < n}, n), 'max_upto': max_upto(used, fin),
         'stops': {str(i): shard_worst(i) for i in range(n)}, 'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    if any(k >= n for k in fin):
        r['ok'] = False
    print(json.dumps(r, indent=1))
    if r['ok'] and a.write:
        f = pathlib.Path(a.out_dir) / 'gates' / f'upto_{n}.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    return 0 if r['ok'] else 1


# ------------------------------------------------------------------ the rule and the report
def per_lineage_ratios(pairs_by_lineage):
    """Pure (report). {lineage: [(SAFE, REF)]} -> {lineage: ratio of sums}."""
    return {str(p): (float(Fraction(sum(x[0] for x in v), sum(x[1] for x in v))) if sum(x[1] for x in v) else None) for p, v in pairs_by_lineage.items()}


def pooled_with_m176(pairs, m176_result=None):
    """Report only (never a criterion): this task's pairs + M176's 96 pairs (REF there = M167's games)."""
    f = m176_result or HERE / 'evidence' / 'm176_safe_whole_game_20261219' / 'result.json'
    old = [tuple(x) for x in json.loads(pathlib.Path(f).read_text())['pairs']]
    allp = list(pairs) + old
    up, lo = m176.bootstrap_upper(allp)
    s, r = sum(x[0] for x in allp), sum(x[1] for x in allp)
    return {'pairs': len(allp), 'lives_lost': {SAFE: s, REF: r}, 'ratio': float(Fraction(s, r)) if r else None, 'bootstrap95': [float(lo), float(up)]}


def load_arm(od, w, d):
    rebind(w)
    if w == SAFE:
        return [m176.load_safe_game(od, CP[SAFE], p, x, d) for x in FIRST[d] for p in PARENTS]
    return [g61.load_game(od, CP[REF], p, x, d) for x in FIRST[d] for p in PARENTS]


def compute(out_dir):
    od = pathlib.Path(out_dir)
    missing = [f'{w}/{p}_{x}' for w in (SAFE, REF) for d in DIFFS for x in FIRST[d] for p in PARENTS if not (od / CP[w] / 'games' / f'{p}_{x}.json').exists()]
    if missing:
        return {'verdict': 'INCOMPLETE', 'missing': missing}
    arms = {w: {d: load_arm(od, w, d) for d in DIFFS} for w in (SAFE, REF)}
    rebind(SAFE)
    pairs, gen, bad, low = [], {}, {}, {}
    per = {str(p): {SAFE: 0, REF: 0} for p in PARENTS}
    by_lin = {str(p): [] for p in PARENTS}
    clears = {SAFE: 0, REF: 0}
    for d in DIFFS:
        for s, r in zip(arms[SAFE][d], arms[REF][d]):
            if (s['lineage'], s['first_seed']) != (r['lineage'], r['first_seed']):
                raise RuntimeError('unpaired games')
            pairs.append((m176.deaths(s), m176.deaths(r)))
            by_lin[str(s['lineage'])].append(pairs[-1])
        for w in (SAFE, REF):
            for g in arms[w][d]:
                key = f"{w}/{d}/{g['lineage']}/{g['first_seed']}"
                if x := g61.chain_ok(g) + g61.balance(g['stages'])['failures']:
                    bad[key] = x
                if g['one_credit_clear']:
                    ok = g61.genuine_game(g)
                    gen[key] = ok
                    if ok[0]:
                        clears[w] += 1
                        per[str(g['lineage'])][w] += 1
        won = [g for g in arms[SAFE][d] if g['one_credit_clear']]
        low[d] = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    stages_ok = all(x['genuine'][0] for w in (SAFE, REF) for d in DIFFS for g in arms[w][d] for x in g['eps'] if x['stage_record']['cleared'])
    all_gen = not bad and stages_ok and all(v[0] for v in gen.values())
    rp = {}
    for d in DIFFS:
        f = od / f'replay_{d}.json'
        j = json.loads(f.read_text()) if f.exists() else None
        v = j.get('verify_replay_by_the_game') if j else None
        rp[d] = {'lowest_cleared_game': low[d], 'replay': j,
                 'ok': low[d] is None or bool(j and j['pass'] and j['game'] == f'{low[d][1]}_{low[d][0]}' and j['stages'] == 6 and v and v.get('pass'))}
    rule = m176.final_rule(pairs, clears, all_gen, all(x['ok'] for x in rp.values()), per)
    rule['condition_note'] = "'all_safe_clears_genuine' is M176's key; here it holds iff every clear of BOTH arms is genuine and neither arm has a chain / account failure"
    out = {'task': TASK_ID, 'verdict': rule['verdict'], 'rule': rule, 'pairs': pairs, 'chain_or_account_failures': bad, 'genuine': gen, 'replays': rp,
           'per_lineage_clears': per, 'report': {w: {d: m176.game_report(arms[w][d]) for d in DIFFS} for w in (SAFE, REF)},
           'decisions': {w: {d: sum(g['decisions'] for g in arms[w][d]) for d in DIFFS} for w in (SAFE, REF)}}
    out['per_difficulty'] = {d: {'lives_lost': {w: sum(m176.deaths(g) for g in arms[w][d]) for w in (SAFE, REF)},
                                 'clears': {w: sum(g['one_credit_clear'] for g in arms[w][d]) for w in (SAFE, REF)}} for d in DIFFS}
    out['report_only'] = {'per_lineage_ratio': per_lineage_ratios(by_lin), 'lineage_48700': {'pairs': by_lin['48700'], 'clears': per['48700'],
                                                                                            'ratio': per_lineage_ratios(by_lin)['48700']},
                          'pooled_with_m176': pooled_with_m176(pairs)}
    return out


SHOW = ('verdict', 'rule', 'per_difficulty', 'per_lineage_clears', 'chain_or_account_failures', 'decisions', 'report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay the lowest-seed SAFE clear of each difficulty; verify it with the game."""
    m93, od = m112.apply(g61.ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    root = pathlib.Path(a.results_dir) / JOBS['cp1']
    _, runners = fec.collect_outputs(root, 'cp1', od / 'cp1')
    (od / 'cp1' / 'budget.json').replace(od / 'budget_cp1.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1))
        sys.exit('M178 games incomplete')
    charged = sum(json.loads((od / 'budget_cp1.json').read_text())['charged'].values())
    for d, x in r['replays'].items():
        if x['lowest_cleared_game'] is not None and not (od / f'replay_{d}.json').exists():
            if used_before(a.out_dir) + charged + GAME_WORST > TOTAL_HARD_STOP:
                sys.exit('M178: a replay could pass the hard stop')
            first, p = x['lowest_cleared_game']
            rebind(SAFE)
            rc, _ = m93._run(ME + ['replay', '--library', a.game_library, '--resource-path', a.game_resource_path,
                                   '--game', str(od / CP[SAFE] / 'games' / f'{p}_{first}'), '--out-prefix', str(od / f'replay_{d}')], str(od / f'replay_{d}.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (od / f'replay_{d}.log').unlink(missing_ok=True)
            f = od / f'replay_{d}.json'
            j = json.loads(f.read_text())
            j['verify_replay_by_the_game'] = g61.verify_tsr(a.taisei_exe, od / CP[SAFE] / 'games' / f'{p}_{first}.tsr', a.game_resource_path, od / 'storage.tmp')
            f.write_text(json.dumps(j, sort_keys=True, default=str) + '\n')
            charged += j['steps']
    r = compute(od)
    r['runners'] = runners
    r['replay_decisions'] = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*.json'))
    r['total_decisions'] = used_before(a.out_dir) + sum(json.loads((od / 'budget_cp1.json').read_text())['charged'].values()) + r['replay_decisions']
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in (*SHOW, 'total_decisions')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'rule', 'pairs', 'per_lineage_clears', 'per_difficulty', 'chain_or_account_failures', 'report_only')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m178-step0', 'm178-cp1'):
        m150.add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'replay', 'step0', 'collect', 'recompute', 'launch-gate', 'seed-scan')}
    for n in ('game', 'replay', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('step0', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
        s[n].add_argument('--taisei-exe', required=True)
    for n in ('game', 'step0', 'collect', 'recompute', 'launch-gate'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    for n in ('step0', 'collect', 'launch-gate'):
        s[n].add_argument('--results-dir', default=str(m176.RESULTS))
    s['game'].add_argument('--cp', default='cp1')
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--diff', required=True, choices=sorted(DIFFS))
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--who', default=SAFE, choices=(SAFE, REF))
    for f in ('check', 'identity'):
        s['game'].add_argument(f'--{f}', action='store_true')
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    s['launch-gate'].add_argument('--upto', type=int)
    s['launch-gate'].add_argument('--write', action='store_true')
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    if a.mode == 'replay':
        rebind(SAFE)
        return g61.cmd_replay(a)
    return {'game': cmd_game, 'step0': cmd_step0, 'm178-step0': cmd_step0_runner, 'm178-cp1': cmd_runner, 'collect': cmd_collect, 'recompute': cmd_recompute,
            'launch-gate': cmd_launch_gate}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
