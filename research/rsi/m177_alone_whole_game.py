#!/usr/bin/env python3
"""M177 (lane A, single run, report-only map): SAFE-215 ALONE on the whole game, Easy, one credit.

Brief claude/taisei-rsi-worker-brief-20261219.md, lane A 2 (supervisor Cycle 132). First capability, never tried: can SAFE-215 alone (no shield, no rule, its
learned Bomb head only) clear the whole game on Easy on one credit?
THIN WRAPPER, no new rule and no copy of a layer. Each stage is M169's pinned evaluation child, unchanged (m169_safe_eval.py: M163's child through M165's driver:
policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept inputs, read-only killer record, M169's skip loader),
run inside M161's whole-game process (whole_game.py, pinned by M161: one native player per game, the next stage entered by taisei_sim_next_stage with the player as
the game hands it over, every repository module restored between stages, the QA-19 account on every step). Rows s1e..s6e = Stage k Easy; caps M161's
(20k x 4, 30k, 40k). The policy is M169's SAFE-215 of each lineage (M169's own gate: phase-215 state == runner manifest AND M169's passing training report).
TEST: 16 games x three lineages, seeds 173000-173095 (six consecutive seeds per game, one per stage; the 16 seed groups shared by the lineages). 48 games.
  SUPPORTED (first capability) iff >= 5 of 48 games are cleared on one credit, every one genuine (M161's test: consecutive stages entered only after a win, the
  counters carried over, no continue, no practice, the QA-19 account and stage-change balance clean, every stage's own genuine-clear check, no unexplained
  invulnerability, six cleared stages) AND the lowest-seed cleared game replays digest-equal from its single replay file. Else NOT_SHOWN.
  Report: stage reached per game, lives lost by stage, lives gained by score, the killer of each game over, Bombs. Normal is not played.
STEP 0 (<= 400,000): (a) one pipeline game (48600, 175470-175475) with a clean account, its open-loop replay and the game's own --verify-replay; (b) the child in the
  whole-game process (fresh reset, whole-game library) = M169's own child (separate process, normal library) on every input vector and movement logit of the first
  2,000 decisions (all compared and reported) of M169's committed CP3 S5E episode 48500 / 182482 (Intel runner), and = that committed episode on every tti row.
BUDGET <= 5.5M, hard 6M: 12 shards of 4 games, each stop its own worst case (4 x 150,090; all 12 = 7.2M would pass 6M). Shards 0-8 start first (step 0 + 9 stops
  + the replay reserve <= 6M); each of shards 9-11 starts only when launch_gate() holds: step 0 + what finished shards charged + the full stops of every shard
  started and not finished + the new shards' stops + the replay reserve <= 6M. A crashed game follows T-20261128-470.
Modes: game / episode-alone / m169-child / replay (children), local, m177-step0 / m177-w1 / m177-w2 (runner entries), step0, launch-gate, collect, recompute."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m169_safe_eval.py': '8ebf80a9d4f51950d14fd6506653c6d279ea3c6a5f2c7a9dd0695fa5bf68f3e0',
       'whole_game.py': '7f9f08579156653211e68cbdb776146eb4d0590b2e104d41974847e15689d785',
       'm161_one_credit.py': '0df24aa7e321267566bc07dcf3644b1cd1d487706cd59c692d2227cf6918ca40'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M177: the pinned {_f} differs')
import m169_safe_eval as e169  # noqa: E402  (pinned; binds M163's / M153's evaluation modules to M169)
import whole_game as wg  # noqa: E402  (pinned by M161)

ev63, ev, fec = e169.ev63, e169.ev, e169.fec
TASK_ID, PREREG_MARK = 'M177', 'M177 preregistration'
OUT_DIR = HERE / 'evidence' / 'm177_alone_whole_game_20261219'
RESULTS, PARENTS, P0, SAFE, ARM_DIR = e169.RESULTS, list(e169.PARENTS), 48600, e169.SAFE, 'learned'
CAPS_K = {1: 20_000, 2: 20_000, 3: 20_000, 4: 20_000, 5: 30_000, 6: 40_000}   # M161's
ROWS = tuple(f's{k}e' for k in CAPS_K)
SD = {**{f's{k}e': (k, 1) for k in CAPS_K}}
CAPS = {f's{k}e': c for k, c in CAPS_K.items()}
FIRST = list(range(173000, 173096, 6))
PIPE_FIRST = 175470                                                           # 175470-175475; 175476-175479 stay unplayed
SCAN_BLOCKS = ((173000, 173095), (175470, 175479))
LANE_A = (170000, 179999)
USED = [(104000, 109999), (120000, 172899), (175000, 175469), (175500, 175695), (175700, 175891), (175900, 181999), (182000, 182631), (183000, 189355),
        (42152, 42167), (43000, 43099)]
GAME_WORST = sum(c + 15 for c in CAPS_K.values())                             # 150,090
BUDGET, TOTAL_HARD_STOP, CHECKS_LIMIT, MIN_GAMES = 5_500_000, 6_000_000, 400_000, 5
PER_SHARD, WAVE1_SHARDS = 4, 9
JOBS = {'step0': 'm177-step0-20261219', 'w1': 'm177-w1-20261219', 'w2': 'm177-w2-20261219'}
ID_EP = ('s5e', 48500, 182482, 'fanout/results/m169-cp3-20261218/cp3-s1/cp3/s5e/m169_safe215_of_48500/learned/182482')
ID_COMPARE = 2_000
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
REPLAY_RESERVE = GAME_WORST


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p):
    return e169.cand(p, SAFE)


ALL_CANDS = [cand(p) for p in PARENTS]


def seed_allowed(c, g, seed, mode, events=None):
    """identity: the committed M169 CP3 episode only; pipeline: a stage of the pipeline game of 48600; run: a stage of a counted game after the preregistration."""
    try:
        w, p = e169.parse(c)
    except ValueError:
        return False
    s = int(seed)
    if s in ev.SEALED or g not in SD or w != SAFE:
        return False
    k = SD[g][0]
    if mode == 'identity':
        return (g, p, s) == ID_EP[:3]
    if mode == 'pipeline':
        return p == P0 and s - k + 1 == PIPE_FIRST
    if mode != 'run':
        return False
    evs = ev._events() if events is None else events
    return ev.prereg_id(evs) is not None and s - k + 1 in FIRST


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


_ORIG63 = {k: getattr(ev63, k) for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'SD', 'CAPS', 'ME', 'seed_allowed')}


def bind():
    """M177's names on M163's module (over M169's), then M163's bind onto M153's, then M169's recorder hook again (as M169's own bind leaves it)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, SD=SD, CAPS=CAPS, ME=ME, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()
    ev.install_window_recorder = e169.install_recorders
    return ev


bind()


# ------------------------------------------------------------------ one stage = M169's child (tested on the identity episode)
def stage_prefix(out_dir, cp, row, p, seed):
    return pathlib.Path(out_dir) / cp / row / cand(p) / ARM_DIR / str(seed)


def stage_argv(lib, res, p, row, seed, prefix, mode):
    c = cand(p)
    return ['episode', '--library', lib, '--resource-path', res, '--cand', c, '--row', row, '--seed', str(seed), '--model-sha256', str(e169.committed_model_sha(c)),
            '--out-prefix', str(prefix), '--set', mode]


def play_stage(argv, logits=False):
    """M169's cmd_episode: M163's child after M169's pipeline switch (here: on only for the identity episode, which records every input and logit)."""
    bind()
    e169._PIPE['on'] = bool(logits)
    rc = ev63.cmd_episode(argv)
    os._exit(int(rc or 0))                                                    # the pinned child may return instead of exiting; the stage ends here either way


def read_gz(f):
    with gzip.open(f, 'rt') as z:
        return [json.loads(x) for x in z]


def cmd_game(a):
    """Child: one whole game. Every stage = M169's child in this one process; <out>/<cp>/games/<lineage>_<first>.{json,tsr,replay.json.gz}."""
    bind()
    t0, mode = time.time(), 'pipeline' if a.check else 'run'
    out = pathlib.Path(a.out_dir)
    f = out / a.cp / 'games' / f'{a.lineage}_{a.first}'
    f.parent.mkdir(parents=True, exist_ok=True)
    c, rows = cand(a.lineage), []
    sha = e169.committed_model_sha(c)
    game = wg.GameNative(a.library, a.resource_path)
    with wg.shared_native(game):
        state = wg.RepoState()
        for k, cap in CAPS_K.items():
            row, seed = f's{k}e', a.first + k - 1
            pre = stage_prefix(out, a.cp, row, a.lineage, seed)
            pre.parent.mkdir(parents=True, exist_ok=True)
            wg.run_child(play_stage, stage_argv(a.library, a.resource_path, a.lineage, row, seed, pre, mode))
            state.restore()
            bind()
            e = ev.assemble(pre, c, row, seed, sha)
            rows.append({'row': row, 'stage': k, 'seed': seed, 'cap': cap, 'decisions': e['decisions'], 'cleared': bool(e['cleared']), 'start': game.starts[-1],
                         'account': game.accounts[-1].rec, 'end': game.ends[-1] if len(game.ends) == len(game.starts) else wg.state_row(game.get_state()[0])})
            if not e['cleared']:
                break
    try:
        game.save_replay(f'{f}.tsr')
        tsr = fec.sha256(f'{f}.tsr')
    except RuntimeError as err:
        tsr = f'not written: {err}'
    res = {'task': TASK_ID, 'cand': c, 'lineage': a.lineage, 'diff': 'e', 'first_seed': a.first, 'stages': rows, 'stages_cleared': sum(r['cleared'] for r in rows),
           'one_credit_clear': len(rows) == 6 and rows[-1]['cleared'] and rows[-1]['end']['continues_used'] == 0, 'decisions': sum(r['decisions'] for r in rows),
           'tsr_sha256': tsr, 'library_sha256': fec.sha256(a.library), 'model_sha256': sha, 'wall_s': round(time.time() - t0, 1)}
    js = []
    for r in rows:
        t = read_gz(f"{stage_prefix(out, a.cp, r['row'], a.lineage, r['seed'])}.tti.jsonl.gz")
        js.append({'stage': r['stage'], 'seed': r['seed'], 'cap': r['cap'], 'actions': [[int(x[1]), int(x[2])] for x in t], 'start': r['start'], 'end': r['end']})
    with gzip.GzipFile(f'{f}.replay.json.gz', 'wb', mtime=0) as z:
        z.write(json.dumps(js, sort_keys=True).encode())
    pathlib.Path(f'{f}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('lineage', 'first_seed', 'stages_cleared', 'one_credit_clear', 'decisions', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


def cmd_episode_alone(a):
    """Child: the identity episode in the whole-game process (fresh reset, whole-game library), every input and logit recorded."""
    bind()
    g, p, x, _ = ID_EP
    pre = pathlib.Path(a.out_prefix)
    pre.parent.mkdir(parents=True, exist_ok=True)
    game = wg.GameNative(a.library, a.resource_path, 'fresh')
    with wg.shared_native(game):
        wg.run_child(lambda argv: play_stage(argv, logits=True), stage_argv(a.library, a.resource_path, p, g, x, pre, 'identity'))
    bind()
    ev.assemble(pre, cand(p), g, x, e169.committed_model_sha(cand(p)))
    sys.stdout.flush()
    os._exit(0)


def cmd_m169_child(argv):
    """Child: M169's own pinned child in its own process with M169's names (run mode, the committed CP3 seed), its own input / logit recorder switched on."""
    for k, v in _ORIG63.items():
        setattr(ev63, k, v)
    e169.bind()
    e169._PIPE['on'] = True
    return ev63.cmd_episode(argv)


def cmd_replay(a):
    """Child: the whole game open loop from its single replay file on a fresh native process: equal state at every stage's start and end (M161's replay with
    the executed (movement, skill) of the tti rows)."""
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    import m161_one_credit as g61
    f = pathlib.Path(a.game)
    g = json.loads(pathlib.Path(f'{f}.json').read_text())
    with gzip.open(f'{f}.replay.json.gz', 'rt') as z:
        js = json.loads(z.read())
    game, eq, n, tail = wg.GameNative(a.library, a.resource_path), [], 0, []
    with wg.shared_native(game):
        for r, s in zip(js, g['stages']):
            cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=r['stage'], difficulty=1, practice=False, max_frames=s['cap'],
                            **REWARD_PRESETS['v2.1'])
            i = -1
            with TaiseiEnv(cfg) as env:
                env.reset(seed=r['seed'])
                for i, act in enumerate(r['actions']):
                    _, _, term, trunc, _ = env.step((int(act[0]), int(act[1])))
                    n += 1
                    if term or trunc:
                        break
            end = game.ends[-1] if len(game.ends) == len(game.starts) else wg.state_row(game.get_state()[0])
            eq.append([game.starts[-1] == r['start'] == s['start'], end == r['end'] == s['end'], i + 1 == len(r['actions'])])
            tail.append({**s, 'start': game.starts[-1], 'end': end, 'account': game.accounts[-1].rec})
    bal = g61.balance(tail)
    res = {'game': f.name, 'stages': len(eq), 'equal': eq, 'decisions': n, 'steps': n, 'balance': bal, 'accounts': [x['account'] for x in tail],
           'pass': len(eq) == len(g['stages']) and all(all(x) for x in eq) and not bal['failures'], 'library_sha256': fec.sha256(a.library)}
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('game', 'stages', 'equal', 'decisions', 'pass')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ load and the genuineness of a game (M161's tests on these records)
def load_game(out_dir, cp, p, first):
    j = json.loads((pathlib.Path(out_dir) / cp / 'games' / f'{p}_{first}.json').read_text())
    eps = []
    for r in j['stages']:
        pre = stage_prefix(out_dir, cp, r['row'], p, r['seed'])
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
        if (e['row'], e['seed'], e['cand'], e['task'], e['cap']) != (r['row'], r['seed'], cand(p), TASK_ID, r['cap']) or e['decisions'] != r['decisions'] \
                or bool(e['cleared']) != r['cleared'] or e['model_sha256'] != j['model_sha256']:
            raise RuntimeError(f'stage record does not match the game record: {pre}')
        s = e.get('swept_inputs') or {}
        if s.get('calls') != e['decisions'] + 1 or s.get('independent_mismatches'):
            raise RuntimeError(f'swept inputs did not answer every decision: {pre}')
        eps.append({'prefix': str(pre), 'ep': e, 'obs': obs, 'stage_record': r, 'genuine': (bool(e['genuine']), e['genuine_failed_checks'])})
    return {**j, 'eps': eps}


def genuine_game(g, g61):
    """M161's genuine_game on this task's records (its chain and balance tests unchanged; the stage's own check is M169's)."""
    bad = g61.chain_ok({**g, 'diff': 'e'}) + g61.balance(g['stages'])['failures'] + [f"stage {x['stage_record']['stage']}: {x['genuine'][1]}" for x in g['eps']
                                                                                    if x['stage_record']['cleared'] and not x['genuine'][0]]
    bad += [f"stage {x['stage_record']['stage']}: unexplained invulnerability" for x in g['eps'] if x['obs'].get('invulnerable_unexplained_alive_frames')]
    last = g['stages'][-1]
    if len(g['stages']) != 6 or not last['cleared'] or last['end']['episode_status'] != wg.STATUS_WON or last['end']['game_over']:
        bad.append('not six cleared stages')
    return not bad, bad


# ------------------------------------------------------------------ rule, map (tested)
def rule(cleared, genuine_ok, replay_ok):
    cond = {'games': cleared >= MIN_GAMES, 'all_genuine': bool(genuine_ok), 'lowest_game_replays': bool(replay_ok)}
    return {'one_credit_clears': int(cleared), 'conditions': cond, 'verdict': 'SUPPORTED' if all(cond.values()) else 'NOT_SHOWN', 'threshold': MIN_GAMES}


def game_map(games):
    """Report only: stage reached, lives lost by stage (the game's own counter), lives gained by score, the killer of the hit that ended each lost game, Bombs."""
    out = {'games': len(games), 'stages_cleared_histogram': {str(k): sum(g['stages_cleared'] == k for g in games) for k in range(7)}, 'per_stage': {},
           'game_over_killers': {}, 'ended_by_cap': 0}
    for k in CAPS_K:
        rs = [(g['stages'][i], g['eps'][i]) for g in games for i, r in enumerate(g['stages']) if r['stage'] == k]
        out['per_stage'][str(k)] = {'entered': len(rs), 'cleared': sum(r['cleared'] for r, _ in rs), 'lives_lost': sum(r['end']['deaths'] - r['start']['deaths'] for r, _ in rs),
                                    'lives_gained_by_score': sum(r['account']['score_lives'] for r, _ in rs),
                                    'bombs_used': sum(r['end']['bombs_used'] - r['start']['bombs_used'] for r, _ in rs),
                                    'hits_by_killer': _count(k for _, e in rs for _, k in e['ep'].get('killers', []))}
    for g in games:
        if g['one_credit_clear']:
            continue
        r, e = g['stages'][-1], g['eps'][-1]
        if not r['end']['game_over']:
            out['ended_by_cap'] += 1
            continue
        k = (e['ep'].get('killers') or [[None, 'not logged']])[-1][1]
        out['game_over_killers'][f"stage {r['stage']}: {k}"] = out['game_over_killers'].get(f"stage {r['stage']}: {k}", 0) + 1
    return out


def _count(xs):
    d = {}
    for x in xs:
        d[str(x)] = d.get(str(x), 0) + 1
    return dict(sorted(d.items()))


# ------------------------------------------------------------------ queue, waves, stops (tested)
def run_specs():
    """M161's order: seed-major, the lineage order rotating every four seeds; [(lineage, first seed)]."""
    return [(PARENTS[(i // 4 + k) % 3], FIRST[i]) for i in range(16) for k in range(3)]


def shards():
    s = run_specs()
    return [s[i:i + PER_SHARD] for i in range(0, len(s), PER_SHARD)]


def wave_shards(wave):
    return list(range(WAVE1_SHARDS)) if wave == 'w1' else list(range(WAVE1_SHARDS, len(shards())))


def shard_worst(i):
    return len(shards()[int(i)]) * GAME_WORST


def wave1_fits(used):
    total = int(used) + sum(shard_worst(i) for i in wave_shards('w1')) + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total}


def launch_gate(used, finished_charged, running, new):
    """Pure. finished_charged = {shard: charged} of committed shards; running = shards started and not committed (full stops); new = shards to start now."""
    if set(finished_charged) & set(running) or set(new) & (set(finished_charged) | set(running)) or not set(wave_shards('w1')) <= set(finished_charged) | set(running):
        raise ValueError('shards must be finished, running or new, and wave 1 started')
    total = int(used) + sum(int(v) for v in finished_charged.values()) + sum(shard_worst(i) for i in running) + sum(shard_worst(i) for i in new) + REPLAY_RESERVE
    return {'ok': total <= TOTAL_HARD_STOP, 'total_if_all_stop': total, 'hard_stop': TOTAL_HARD_STOP, 'finished': sorted(finished_charged), 'running': sorted(running),
            'new': sorted(new)}


def wave_progress(results=RESULTS):
    """Committed shards (any job of this task) and what they charged."""
    fin = {}
    for w in ('w1', 'w2'):
        root = pathlib.Path(results) / JOBS[w]
        for i in range(len(shards())):
            b = root / f'cp1-s{i}' / 'cp1' / f'budget_{i}.json'
            if b.exists() and (root / f'cp1-s{i}' / 'SHA256SUMS').exists():
                fin[i] = sum(json.loads(b.read_text())['charged'].values())
    return fin


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['total_decisions'])


def _shim():
    return ev.shim()


def game_library(a):
    import m161_one_credit as g61
    return g61.game_library(a)


def cmd_runner(a, wave):
    m = _shim()
    if ev.prereg_id(ev._events()) is None or not checks_passed():
        sys.exit('M177 needs its preregistration and passing step-0 checks')
    if any(e169.committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('M177: SAFE-215 not committed')
    if int(a.shard) not in wave_shards(wave) or int(a.hard_stop) != shard_worst(a.shard):
        sys.exit("M177: shard not in this wave, or its stop is not its own worst case")
    lib, res = game_library(a)
    out, specs, cut = pathlib.Path(a.out_dir) / 'cp1', shards()[int(a.shard)], []
    (out / 'games').mkdir(parents=True, exist_ok=True)
    bud = m.Budget(out / f'budget_{a.shard}.json', int(a.hard_stop))

    def job(p, first):
        key, f = f'e_{p}_{first}', out / 'games' / f'{p}_{first}'
        if pathlib.Path(f'{f}.json').exists():
            return
        if not bud.reserve(key, GAME_WORST):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        rc, wall = m._run(ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(a.out_dir), '--cp', 'cp1', '--lineage', str(p), '--first', str(first)],
                          f'{f}.log')
        bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'] if rc == 0 else GAME_WORST, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{f}.log').unlink(missing_ok=True)
    t0 = time.time()
    errs = m.pool_run([lambda s=s: job(*s) for s in specs], a.nproc)
    (pathlib.Path(a.out_dir) / 'cp1_summary.json').write_text(json.dumps({'wave': wave, 'shard': a.shard, 'games': len(specs), 'errors': errs, 'cut': cut, 'cpu': m.m85_cpu(),
                                                                          'hard_stop': int(a.hard_stop), 'library_sha256': fec.sha256(lib),
                                                                          'wall_s': round(time.time() - t0, 1)}, default=str) + '\n')
    return 1 if errs else 0


def cmd_step0_runner(a):
    """Runner entry: the pipeline game and its replay."""
    m = _shim()
    lib, res = game_library(a)
    out = pathlib.Path(a.out_dir) / 'step0'
    ck, f = fec.Checks(m, out / 'budget_0.json', min(int(a.hard_stop), 2 * GAME_WORST)), out / 'games' / f'{P0}_{PIPE_FIRST}'
    ck.run('pipeline', ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(out.parent), '--cp', 'step0', '--lineage', str(P0), '--first',
                             str(PIPE_FIRST), '--check'], f, GAME_WORST)
    ck.run('replay', ME + ['replay', '--library', lib, '--resource-path', res, '--game', str(f), '--out-prefix', str(out / 'replay')], out / 'replay', GAME_WORST)
    return 0


def cmd_local(a):
    """Step 0 (b): the identity episode in the whole-game process and in M169's own child."""
    m = _shim()
    out, w = pathlib.Path(a.out_dir) / 'checks', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    ck = fec.Checks(m, out / 'budget_local.json', 2 * (CAPS['s5e'] + 15))
    g, p, x, _ = ID_EP
    pre, own = out / 'identity' / g / cand(p) / ARM_DIR / str(x), w / 'm169_child' / str(x)
    jobs = []
    if not pathlib.Path(f'{pre}.json').exists():
        jobs.append(lambda: ck.run('identity_whole_game_process', ME + ['episode-alone', '--library', a.game_library, '--resource-path', a.game_resource_path,
                                                                        '--out-prefix', str(pre)], pre, CAPS['s5e'] + 15))
    if not pathlib.Path(f'{own}.json').exists():
        own.parent.mkdir(parents=True, exist_ok=True)

        def child():
            ck.run('identity_m169_child', ME + ['m169-child', '--library', a.library, '--resource-path', a.resource_path, '--cand', cand(p), '--row', g, '--seed', str(x),
                                               '--model-sha256', str(e169.committed_model_sha(cand(p))), '--out-prefix', str(own), '--set', 'run'], own, CAPS['s5e'] + 15)
        jobs.append(child)
    errs = m.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'M177 local checks failed: {errs}')
    return 0


# ------------------------------------------------------------------ step 0, collect
def cmd_step0(a):
    """(a) from the committed runner outputs, (b) from `local` -> checks/checks.json."""
    import numpy as np
    import m161_one_credit as g61
    od = pathlib.Path(a.out_dir)
    out = od / 'checks'
    src = pathlib.Path(a.results_dir) / JOBS['step0'] / 'step0-alone'
    for line in (src / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        if fec.sha256(src / rel) != h:
            sys.exit(f'manifest mismatch {src}/{rel}')
    for f in (src / 'step0').rglob('*'):
        if f.is_file() and not f.name.endswith('.log'):
            dst = out / 'pipeline' / f.relative_to(src / 'step0')
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(f.read_bytes())
    res = {'task': TASK_ID, 'pins': PIN, 'driver': {'m177_alone_whole_game.py': fec.sha256(__file__)}, 'library_sha256': fec.sha256(a.library),
           'game_library_sha256': fec.sha256(a.game_library), 'seed_scan': seed_scan(), 'cpu': _shim().m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA', 'LANG')},
           'models': {c: {'sha256': fec.sha256(e169.model_path(c)), 'committed': e169.committed_model_sha(c)} for c in ALL_CANDS}}
    # (b)
    g, p, x, ref = ID_EP
    pre, own = out / 'identity' / g / cand(p) / ARM_DIR / str(x), pathlib.Path(a.work_dir) / 'm169_child' / str(x)
    if not pathlib.Path(f'{own}.json').exists():
        e169.bind()
        ev.CAP = None
        ev.assemble(own, cand(p), g, x, e169.committed_model_sha(cand(p)))
        bind()
    ja, jb, jr = (json.loads(pathlib.Path(f'{q}.json').read_text()) for q in (pre, own, HERE / ref))
    ta, tb, tr = (read_gz(f'{q}.tti.jsonl.gz') for q in (pre, own, HERE / ref))
    za, zb = np.load(f'{pre}.logits.npz'), np.load(f'{own}.logits.npz')
    n = min(len(za['x']), len(zb['x']))
    first_x = next((i for i in range(n) if not np.array_equal(za['x'][i], zb['x'][i])), None)
    first_l = next((i for i in range(n) if not np.array_equal(za['lg'][i], zb['lg'][i])), None)
    skip = ('task', 'library_sha256', 'wall_s')
    res['identity'] = {'ref': ref, 'decisions': {'whole_game_process': ja['decisions'], 'm169_child': jb['decisions'], 'committed': jr['decisions']},
                       'forward_passes': [int(len(za['x'])), int(len(zb['x']))], 'first_input_difference': first_x, 'first_logit_difference': first_l,
                       'inputs_logits_equal_first_2000': bool(n >= ID_COMPARE and (first_x is None or first_x >= ID_COMPARE) and (first_l is None or first_l >= ID_COMPARE)),
                       'inputs_logits_equal_all': bool(len(za['x']) == len(zb['x']) and first_x is None and first_l is None),
                       'tti_equal_committed': {'whole_game_process': ta == tr, 'm169_child': tb == tr},
                       'record_equal_committed': {'whole_game_process': {k: v for k, v in ja.items() if k not in skip} == {k: v for k, v in jr.items() if k not in skip},
                                                  'm169_child': {k: v for k, v in jb.items() if k not in skip} == {k: v for k, v in jr.items() if k not in skip}}}
    for q in (f'{pre}.logits.npz',):
        pathlib.Path(q).replace(pathlib.Path(a.work_dir) / 'whole_game_process.logits.npz')
    idn = res['identity']
    idn['pass'] = idn['inputs_logits_equal_first_2000'] and all(idn['tti_equal_committed'].values()) and all(idn['record_equal_committed'].values())
    # (a)
    gm = load_game(out, 'pipeline', P0, PIPE_FIRST)
    rp = json.loads((out / 'pipeline' / 'replay.json').read_text())
    f = out / 'pipeline' / 'games' / f'{P0}_{PIPE_FIRST}'
    res['pipeline'] = {**{k: gm[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'stages', 'tsr_sha256', 'wall_s')}, 'chain': g61.chain_ok({**gm, 'diff': 'e'}),
                       'balance': g61.balance(gm['stages']), 'genuine_stages': [x['genuine'] for x in gm['eps']],
                       'genuine_game': genuine_game(gm, g61) if gm['one_credit_clear'] else None, 'replay': rp,
                       'swept': [x['ep']['swept_inputs'] for x in gm['eps']], 'map': game_map([gm]),
                       'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')}
    pl = res['pipeline']
    cleared_ok = all(x['genuine'][0] for x in gm['eps'] if x['stage_record']['cleared'])
    ok_pipe = (not pl['chain'] and not pl['balance']['failures'] and cleared_ok and rp['pass'] and pl['verify_replay_by_the_game']['pass']
               and pl['verify_replay_by_the_game']['stages_entered'] == [r['stage'] for r in pl['stages']] and all(s['independent'] for s in pl['swept'])
               and not any(x['obs'].get('invulnerable_unexplained_alive_frames') for x in gm['eps']))
    res['decisions'] = {k: sum(json.loads(q.read_text())['charged'].values()) for k, q in {'local': out / 'budget_local.json', 'runner': out / 'pipeline' / 'budget_0.json'}.items()}
    res['total_decisions'] = sum(res['decisions'].values())
    res['conditions'] = {'seed_scan': res['seed_scan']['free'], 'models': all(v['committed'] == v['sha256'] for v in res['models'].values()),
                         'identity': idn['pass'], 'pipeline': bool(ok_pipe), 'budget': res['total_decisions'] <= CHECKS_LIMIT}
    res['pass'] = all(res['conditions'].values())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'decisions', 'identity')}, default=str, indent=1))
    print(json.dumps({k: pl[k] for k in ('stages_cleared', 'one_credit_clear', 'decisions', 'chain', 'balance', 'genuine_stages', 'verify_replay_by_the_game')}, default=str))
    return 0 if res['pass'] else 1


def compute(out_dir):
    import m161_one_credit as g61
    od = pathlib.Path(out_dir)
    missing = [f'{p}_{x}' for p, x in run_specs() if not (od / 'cp1' / 'games' / f'{p}_{x}.json').exists()]
    if missing:
        return {'verdict': 'INCOMPLETE', 'missing': missing}
    games = [load_game(od, 'cp1', p, x) for x in FIRST for p in PARENTS]
    bad = {f"{g['lineage']}/{g['first_seed']}": q for g in games if (q := g61.chain_ok({**g, 'diff': 'e'}) + g61.balance(g['stages'])['failures'])}
    won = [g for g in games if g['one_credit_clear']]
    gen = {f"{g['lineage']}/{g['first_seed']}": genuine_game(g, g61) for g in won}
    low = min(((g['first_seed'], g['lineage']) for g in won), default=None)
    f = od / 'replay.json'
    rp = json.loads(f.read_text()) if f.exists() else None
    rp_ok = low is not None and bool(rp and rp['pass'] and rp['game'] == f'{low[1]}_{low[0]}' and rp['stages'] == 6)
    stages_ok = all(x['genuine'][0] for g in games for x in g['eps'] if x['stage_record']['cleared'])
    n = sum(v[0] for v in gen.values())
    out = {'task': TASK_ID, **rule(n, not bad and stages_ok and all(v[0] for v in gen.values()), rp_ok), 'reported_one_credit_clears': len(won),
           'chain_or_account_failures': bad, 'genuine': gen, 'lowest_cleared_game': low, 'replay': rp,
           'per_lineage': {str(p): sum(g['lineage'] == p for g in won) for p in PARENTS}, 'map': game_map(games),
           'stage_reached': {f"{g['lineage']}/{g['first_seed']}": g['stages'][-1]['stage'] if not g['one_credit_clear'] else 'cleared' for g in games},
           'decisions': sum(g['decisions'] for g in games)}
    return out


def cmd_collect(a):
    import m161_one_credit as g61
    m, od = _shim(), pathlib.Path(a.out_dir)
    runners = {}
    for w in ('w1', 'w2'):
        root = pathlib.Path(a.results_dir) / JOBS[w]
        if root.exists():
            _, runners[w] = fec.collect_outputs(root, 'cp1', od / 'cp1')
            (od / 'cp1' / 'budget.json').replace(od / f'budget_{w}.json')
    r = compute(od)
    if r['verdict'] == 'INCOMPLETE':
        print(json.dumps(r, indent=1))
        sys.exit('M177 games incomplete')
    charged = sum(sum(json.loads((od / f'budget_{w}.json').read_text())['charged'].values()) for w in ('w1', 'w2') if (od / f'budget_{w}.json').exists())
    if r['lowest_cleared_game'] is not None and not (od / 'replay.json').exists():
        if used_before(a.out_dir) + charged + GAME_WORST > TOTAL_HARD_STOP:
            sys.exit('M177: the replay could pass the hard stop')
        first, p = r['lowest_cleared_game']
        rc, _ = m._run(ME + ['replay', '--library', a.game_library, '--resource-path', a.game_resource_path, '--game', str(od / 'cp1' / 'games' / f'{p}_{first}'),
                             '--out-prefix', str(od / 'replay')], str(od / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (od / 'replay.log').unlink(missing_ok=True)
    r = compute(od)
    if r['lowest_cleared_game'] is not None:
        first, p = r['lowest_cleared_game']
        r['verify_replay_by_the_game'] = g61.verify_tsr(a.taisei_exe, od / 'cp1' / 'games' / f'{p}_{first}.tsr', a.game_resource_path, od / 'storage.tmp')
    r['runners'] = runners
    r['replay_decisions'] = json.loads((od / 'replay.json').read_text())['steps'] if (od / 'replay.json').exists() else 0
    r['total_decisions'] = used_before(a.out_dir) + charged + r['replay_decisions']
    (od / 'result.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'one_credit_clears', 'conditions', 'per_lineage', 'map', 'total_decisions')}, default=str, indent=1))
    return 0


def cmd_recompute(a):
    r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'result.json').read_text())
    keys = ('verdict', 'one_credit_clears', 'conditions', 'per_lineage', 'map', 'chain_or_account_failures', 'decisions')
    same = all(json.dumps(r.get(k), sort_keys=True, default=str) == json.dumps(prev.get(k), sort_keys=True, default=str) for k in keys)
    print(json.dumps({'verdict': r['verdict'], 'result_reproduced': same}))
    return 0 if same else 1


def add_runner_args(s):
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, required=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'm169-child':
        return cmd_m169_child(['episode', *argv[1:]])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('m177-step0', 'm177-w1', 'm177-w2'):
        add_runner_args(sub.add_parser(n))
    s = {n: sub.add_parser(n) for n in ('game', 'episode-alone', 'replay', 'local', 'step0', 'collect', 'recompute', 'launch-gate', 'seed-scan')}
    for n in ('game', 'episode-alone', 'replay', 'local', 'step0', 'collect'):
        s[n].add_argument('--library', required=True)
        s[n].add_argument('--resource-path', required=True)
    for n in ('local', 'step0', 'collect'):
        s[n].add_argument('--game-library', required=True)
        s[n].add_argument('--game-resource-path', required=True)
    for n in ('game', 'local', 'step0', 'collect', 'recompute', 'launch-gate'):
        s[n].add_argument('--out-dir', default=str(OUT_DIR))
    s['game'].add_argument('--cp', default='cp1')
    s['game'].add_argument('--lineage', type=int, required=True, choices=PARENTS)
    s['game'].add_argument('--first', type=int, required=True)
    s['game'].add_argument('--check', action='store_true')
    s['episode-alone'].add_argument('--out-prefix', required=True)
    s['launch-gate'].add_argument('--new', required=True)
    s['launch-gate'].add_argument('--running', default=None)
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
    if a.mode == 'launch-gate':
        fin = wave_progress()
        run = [int(x) for x in a.running.split(',') if x] if a.running else [i for i in wave_shards('w1') if i not in fin]
        r = {'wave1_fits': wave1_fits(used_before(a.out_dir)), 'gate': launch_gate(used_before(a.out_dir), fin, run, [int(x) for x in a.new.split(',')])}
        print(json.dumps(r, indent=1))
        return 0 if r['gate']['ok'] else 1
    if a.mode == 'game' and not (a.check and a.lineage == P0 and a.first == PIPE_FIRST) and (a.first not in FIRST or ev.prereg_id(ev._events()) is None):
        sys.exit('M177: a counted game needs the preregistration')
    return {'game': cmd_game, 'episode-alone': cmd_episode_alone, 'replay': cmd_replay, 'local': cmd_local, 'step0': cmd_step0, 'm177-step0': cmd_step0_runner,
            'm177-w1': lambda x: cmd_runner(x, 'w1'), 'm177-w2': lambda x: cmd_runner(x, 'w2'), 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
