#!/usr/bin/env python3
"""M179 CP2 (capability test, opens only after an unambiguous M179 CP1 = SUPPORTED): LATE-251 ALONE on the whole game, Easy, one credit.

Brief claude/taisei-rsi-worker-brief-20261221.md, lane B 4 (supervisor Cycle 139). Reference: M177 (SAFE-215 alone: 0 of 48).
THIN WRAPPER over lane A's pinned M177 driver (m177_alone_whole_game.py, never edited): each stage is M169's evaluation child inside M161's whole-game process, no
shield, no rule. Rebound: names, seeds, budget, gates, and the policy (LATE-251 of each lineage; the child loads a model through the module names bound here).
TEST: 16 games x three lineages, seeds 182680-182775 (six consecutive seeds per game, one per stage). 48 games. capability SHOWN iff >= 5 of 48 games are cleared on
  one credit, every one genuine (M177's / M161's tests unchanged), and the lowest-seed cleared game replays digest-equal from its single replay file. Else NOT_SHOWN.
  Report: lives lost by stage against M177's, stage reached, killers.
STEP 0 (runner job, <= 450,270 decisions): (a) M177's committed pipeline game (SAFE-215-48600, seeds 175470-175475) played again through THIS wrapper: every stage
  record, every per-decision row and every executed input equal; (b) one pipeline game of LATE-251-48600 (187590-187595) with the independent recomputation of the
  swept inputs + its open-loop replay; the game's own --verify-replay (local). Not counted.
BUDGET: M179 hard 18M in all; every shard's stop is its own worst case (4 games x 150,090); M177's two waves and launch gate, with M179's total so far as `used`.
Modes: game / replay (children), m179-g0 / m179-g1 / m179-g2 (runner entries), step0, launch-gate, seed-scan, collect, recompute.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m177_alone_whole_game.py': '59f121df0da7b20e017030610924cfcd106a90f6294c12af30d92192e445c829'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M179 CP2: the pinned {_f} differs')
import m177_alone_whole_game as g77  # noqa: E402  (pinned; binds M177's names at import, rebound below)

e169, ev63, ev, fec, m149 = g77.e169, g77.ev63, g77.ev, g77.fec, g77.e169.m149
TASK_ID, PREREG_MARK, CP1_MARK = 'M179', 'M179 preregistration', 'M179 CP1'
TRAIN_OUT = HERE / 'evidence' / 'm179_late_caps_20261221'
OUT_DIR, M177_OUT = TRAIN_OUT / 'cp2', g77.OUT_DIR
RESULTS, PARENTS, P0 = g77.RESULTS, g77.PARENTS, g77.P0
LATE, SAFE = 'late251', 'safe215'
TRAIN_JOB = 'm179-train-20261221'
FIRST = list(range(182680, 182776, 6))
PIPE_LATE, PIPE_SAFE = 187590, g77.PIPE_FIRST                                    # 187590-187595; M177's committed pipeline game 175470-175475
SCAN_BLOCKS, LANE_B = ((182680, 182775), (187590, 187599)), (180000, 189999)
USED = [(182000, 182679), (187500, 187589), (188456, 189955)]
TOTAL_HARD_STOP, CHECKS_LIMIT = 18_000_000, 3 * g77.GAME_WORST                   # 450,270
JOBS = {'step0': 'm179-g0-20261221', 'w1': 'm179-g1-20261221', 'w2': 'm179-g2-20261221'}
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
_WHO = {'who': LATE}
_M169 = {k: getattr(e169, k) for k in ('parse', 'model_path', 'committed_model_sha')}


# ------------------------------------------------------------------ candidates and gates (tested)
def late(p):
    return f'm179_{LATE}_of_{p}'


ALL = [late(p) for p in PARENTS]


def cand(p):
    return late(p) if _WHO['who'] == LATE else e169.cand(p, e169.SAFE)


def parse(c):
    return (LATE, int(c.split('_')[-1])) if c in ALL else _M169['parse'](c)


def model_path(c):
    if c not in ALL:
        return _M169['model_path'](c)
    p = parse(c)[1]
    return RESULTS / TRAIN_JOB / f'train-safe-{p}' / f'm179_safe_of_{p}' / 'cp1_model_phase251.pt'


def training_passed():
    f = TRAIN_OUT / 'train' / 'train.json'
    return f.exists() and (json.loads(f.read_text()).get('checkpoint0') or {}).get('pass') is True


def committed_model_sha(c):
    """LATE-251: file == state == runner manifest + the passing checkpoint 0. SAFE-215: M169's own gate (its training report is read from M169's evidence)."""
    if c not in ALL:
        keep = e169.OUT_DIR
        h = _M169['committed_model_sha'](c)
        assert e169.OUT_DIR == keep
        return h
    f = model_path(c)
    if not f.exists():
        return None
    h = m149._gated_sha(f, 251)
    return h if h is not None and fec.sha256(f) == h and training_passed() else None


def cp1_passed(events):
    """The first M179 CP1 event is an unambiguous SUPPORTED."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('checkpoint') == 'CP1':
            return e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True and m.get('verdict') == 'SUPPORTED'
    return False


def seed_allowed(c, g, seed, mode, events=None):
    """pipeline: a stage of the LATE pipeline game or of M177's committed SAFE-215 one; run: a stage of a counted LATE game after the prereg and CP1."""
    try:
        w, p = parse(c)
    except ValueError:
        return False
    s = int(seed)
    if s in ev.SEALED or g not in g77.SD or w not in (LATE, SAFE):
        return False
    first = s - g77.SD[g][0] + 1
    if mode == 'pipeline':
        return p == P0 and first == (PIPE_LATE if w == LATE else PIPE_SAFE)
    if mode != 'run' or w != LATE:
        return False
    evs = ev._events() if events is None else events
    return ev.prereg_id(evs) is not None and cp1_passed(evs) and first in FIRST


def bind():
    """M179's names on M163's module (over M169's), then M163's bind onto M153's, then M169's recorder hook (as M177's own bind leaves it)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, SD=g77.SD, CAPS=g77.CAPS, ME=ME, seed_allowed=seed_allowed, SWEPT=(LATE, SAFE), parse=parse,
                     model_path=model_path, committed_model_sha=committed_model_sha).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()
    ev.install_window_recorder = e169.install_recorders
    return ev


def used_before(out_dir=None):
    return int(json.loads((pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json').read_text())['used_by_m179_before_cp2'])


def rebind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, FIRST=FIRST, PIPE_FIRST=PIPE_LATE if _WHO['who'] == LATE else PIPE_SAFE, SCAN_BLOCKS=SCAN_BLOCKS,
                     LANE_A=LANE_B, USED=USED, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CHECKS_LIMIT=CHECKS_LIMIT, JOBS=JOBS, ME=ME, cand=cand, ALL_CANDS=ALL, seed_allowed=seed_allowed,
                     bind=bind, used_before=used_before, cmd_step0_runner=cmd_step0_runner, cmd_step0=cmd_step0).items():
        if not hasattr(g77, k):
            raise SystemExit(f'm177 has no {k}')
        setattr(g77, k, v)
    e169.parse, e169.model_path, e169.committed_model_sha = parse, model_path, committed_model_sha
    bind()
    if (ev.TASK_ID, ev.seed_allowed, ev.committed_model_sha) != (TASK_ID, seed_allowed, committed_model_sha):
        raise SystemExit('M179 CP2: unexpected wiring')


# ------------------------------------------------------------------ step 0
def cmd_step0_runner(a):
    m = g77._shim()
    lib, res = g77.game_library(a)
    out = pathlib.Path(a.out_dir)
    ck, w = fec.Checks(m, out / 'step0_budget.json', min(int(a.hard_stop), CHECKS_LIMIT)), g77.GAME_WORST

    def game(who, cp, first):
        f = out / cp / 'games' / f'{P0}_{first}'
        ck.run(cp, ME + ['game', '--library', lib, '--resource-path', res, '--out-dir', str(out), '--cp', cp, '--lineage', str(P0), '--first', str(first), '--check']
               + (['--safe215'] if who == SAFE else []), f, w)
        return f
    errs = m.pool_run([lambda: game(SAFE, 'repro', PIPE_SAFE), lambda: game(LATE, 'pipeline', PIPE_LATE)], a.nproc)
    if not errs:
        ck.run('replay', ME + ['replay', '--library', lib, '--resource-path', res, '--game', str(out / 'pipeline' / 'games' / f'{P0}_{PIPE_LATE}'), '--out-prefix',
                               str(out / 'pipeline' / 'replay')], out / 'pipeline' / 'replay', w)
    return 1 if errs else 0


def same_game(mine, theirs, cand_name):
    """Pure but for the files. Two whole-game folders (<...>/games, <...>/s1e ..) of the pipeline game: {comparison: equal}."""
    mine, theirs, r = pathlib.Path(mine), pathlib.Path(theirs), {}
    f = f'games/{P0}_{PIPE_SAFE}'
    a, b = (json.loads((x / f'{f}.json').read_text()) for x in (mine, theirs))
    for k in sorted(set(a) | set(b)):
        if k not in ('task', 'library_sha256', 'wall_s', 'tsr_sha256'):
            r[f'game.{k}'] = a.get(k) == b.get(k)
    r['inputs'] = g77_json_gz(mine / f'{f}.replay.json.gz') == g77_json_gz(theirs / f'{f}.replay.json.gz')
    for s in b['stages']:
        pre = f"{s['row']}/{cand_name}/learned/{s['seed']}"
        x, y = (json.loads((q / f'{pre}.json').read_text()) for q in (mine, theirs))
        for k in sorted(set(x) | set(y)):
            if k not in ('task', 'library_sha256', 'wall_s'):
                r[f"{s['row']}.{k}"] = x.get(k) == y.get(k)
        r[f"{s['row']}.rows"] = g77.read_gz(mine / f'{pre}.tti.jsonl.gz') == g77.read_gz(theirs / f'{pre}.tti.jsonl.gz')
    return r


def g77_json_gz(f):
    import gzip
    with gzip.open(f, 'rt') as z:
        return json.loads(z.read())


def cmd_step0(a):
    """From the committed runner outputs -> cp2/checks/checks.json. --used-before = M179's decisions before this step (from the committed budgets)."""
    import m161_one_credit as g61
    od, src = pathlib.Path(a.out_dir), pathlib.Path(a.results_dir) / JOBS['step0'] / 'step0'
    out = od / 'checks'
    for line in (src / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        if fec.sha256(src / rel) != h:
            sys.exit(f'manifest mismatch {src}/{rel}')
    for d in ('repro', 'pipeline'):
        for f in (src / d).rglob('*'):
            if f.is_file() and not f.name.endswith('.log'):
                dst = out / d / f.relative_to(src / d)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(f.read_bytes())
    eq = same_game(out / 'repro', M177_OUT / 'checks' / 'pipeline', e169.cand(P0, e169.SAFE))
    gm = g77.load_game(out, 'pipeline', P0, PIPE_LATE)
    rp, f = json.loads((out / 'pipeline' / 'replay.json').read_text()), out / 'pipeline' / 'games' / f'{P0}_{PIPE_LATE}'
    ver = g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.game_resource_path, od / 'storage.tmp')
    bal, chain = g61.balance(gm['stages']), g61.chain_ok({**gm, 'diff': 'e'})
    used = sum(json.loads((src / 'step0_budget.json').read_text())['charged'].values())
    cond = {'reproduces_m177_game': bool(eq) and all(eq.values()), 'models': all(committed_model_sha(c) is not None for c in ALL), 'seed_scan': g77.seed_scan()['free'],
            'pipeline': bool(not chain and not bal['failures'] and rp['pass'] and ver['pass'] and ver['stages_entered'] == [r['stage'] for r in gm['stages']]
                             and all(x['genuine'][0] for x in gm['eps'] if x['stage_record']['cleared']) and all(x['ep']['swept_inputs']['independent'] for x in gm['eps'])
                             and not any(x['obs'].get('invulnerable_unexplained_alive_frames') for x in gm['eps'])), 'budget': used <= CHECKS_LIMIT}
    res = {'task': TASK_ID, 'pins': dict(PIN, **g77.PIN), 'driver_sha256': fec.sha256(__file__), 'comparisons': len(eq), 'different': sorted(k for k, v in eq.items() if not v),
           'models': {c: committed_model_sha(c) for c in ALL}, 'replay': rp, 'verify_replay_by_the_game': ver, 'chain': chain, 'balance': bal, 'pipeline_map': g77.game_map([gm]),
           'decisions': used, 'used_by_m179_before_cp2': int(os.environ['M179_USED']) + used, 'conditions': cond, 'pass': all(cond.values())}
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'conditions', 'comparisons', 'different', 'decisions', 'used_by_m179_before_cp2')}, indent=1))
    return 0 if res['pass'] else 1


rebind()
_NAMES = {'m179-g0': 'm177-step0', 'm179-g1': 'm177-w1', 'm179-g2': 'm177-w2'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--safe215' in argv:                                                       # step 0 (a) only: M177's committed pipeline game
        argv.remove('--safe215')
        if argv[0] != 'game' or '--check' not in argv:
            sys.exit('--safe215: step 0 only')
        _WHO['who'] = SAFE
        rebind()
    if argv and argv[0] in ('m179-g1', 'm179-g2') and not cp1_passed(ev._events()):
        sys.exit('M179 CP2 needs an unambiguous M179 CP1 (SUPPORTED)')
    if argv and argv[0] in ('episode-alone', 'local', 'm169-child'):
        sys.exit('not a mode of M179 CP2')
    if argv and argv[0] == 'step0':
        i = argv.index('--used-before')
        os.environ['M179_USED'] = str(int(argv[i + 1]))
        argv = argv[:i] + argv[i + 2:]
    rc = g77.main([_NAMES.get(argv[0], argv[0])] + argv[1:])
    if argv[0] == 'collect':
        f = OUT_DIR / 'result.json'
        print(json.dumps({'verdict_cp2': {'SUPPORTED': 'SHOWN'}.get(json.loads(f.read_text())['verdict'], 'NOT_SHOWN')}))
    return rc


if __name__ == '__main__':
    sys.exit(main())
