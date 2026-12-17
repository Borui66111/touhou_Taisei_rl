#!/usr/bin/env python3
"""VID-9 (brief claude/taisei-rsi-worker-brief-20261218-c.md lane A 3; governance G4): one whole game of Taisei on LUNATIC on film, six stages on one credit.

Fixed by the supervisor (Cycle 124): M167's agent exactly as played (SHORT-143 + DB + HOLD1 + LIFE5 + SWEPT+BODY + LASER + AIM = M167's counted stack), lineage 48600,
Lunatic, dev seeds 42152-42157. If that game is lost: 42158-42163 once; if that is lost too: 42152-42157 with lineage 48700. Every game tried is reported, the lost
ones too. If none is cleared, the one that got furthest is filmed and said to be lost. Nothing else is chosen from these games.

THIN WRAPPER over VID-8's driver (vid8_whole_game_video.py a4676750..., not edited): its game child (M161's whole-game child under a read-only per-frame observer),
its renderer (genuine gl33 back buffers, Mesa llvmpipe, Xvfb, X11 SDL3, m5_frame_probe.c; one runner per stage), its frame checks and its join are used unchanged;
this file gives M161's module M167's stack and VID-9's names, and has its own play / select (three possible games, two lineages).
  play         identity (M167's committed Lunatic game 48600 / 175624, made on an Intel runner) and the first dev game side by side; then the dev game's open-loop
               replay; the next dev game only if the one before is lost.
  select       identity on every field, replay, genuineness, the game's own --verify-replay -> selected.json
  vid9-render  (runner, --shard k = stage k + 1), join, recompute: VID-8's.
Budget <= 600,000 decisions (a Lunatic game is about 108,000). Names no sealed seed."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PIN = {'vid8_whole_game_video.py': 'a4676750', 'm167_hard_one_credit.py': '77df6510'}
for _f, _h in PIN.items():
    if not hashlib.sha256((HERE / _f).read_bytes()).hexdigest().startswith(_h):
        raise SystemExit(f'VID-9: the pinned {_f} differs')
import vid8_whole_game_video as v8  # noqa: E402  (pinned; its import-time rebind is replaced below)

m167, g61, fec, m112, m150 = v8.m167, v8.g61, v8.fec, v8.m112, v8.m150
TASK_ID, DIFF, IDENT = 'VID-9', 'l', (48600, 175624, 'fanout/results/m167-cp1-20261218/cp1-s12/cp1')
GAMES = ((48600, 42152), (48600, 42158), (48700, 42152))                         # the brief's order
OUT_DIR = HERE / 'evidence' / 'vid9_whole_game_video_20261218'
VIDEO_DIR = HERE / 'evidence' / 'videos' / 'G2-9_whole_game_{}_lunatic'
JOBS = {'render': 'vid9-render-20261218'}
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
SWITCHES = dict(m167.SWITCHES[m167.LASER])                                       # M167's counted stack (contact 'ltc', AIM on)
PREFIX = 'vid9_game_short143_of_'
STACK = 'M167: SHORT-143 + M121 ARM stack + DB + HOLD1 + LIFE5 + SWEPT+BODY + LASER (ltc) + AIM'


def firsts(p):
    return sorted({f for q, f in GAMES if q == p} | ({IDENT[1]} if p == IDENT[0] else set()))


def seed_allowed(a, events=None):
    """Only these games: M167's committed game (identity) and the brief's three dev games, Lunatic."""
    if a.cand not in g61.ALL_CANDS or (int(a.difficulty), a.arm) != (4, 'bomb') or int(a.stage) not in g61.CAPS or int(a.seed) in g61.m144.SEALED:
        return False
    return int(a.seed) - int(a.stage) + 1 in firsts(g61.lineage_of(a.cand))


def rebind():
    first = sorted({f for _, f in GAMES} | {IDENT[1]})
    stages = {f's{k}l': (k, 4, g61.CAPS[k], [f + k - 1 for f in first]) for k in g61.CAPS}
    new = dict(TASK_ID=TASK_ID, PREREG_MARK='VID-9 has no preregistration', OUT_DIR=OUT_DIR, DIFFS={'l': 4}, FIRST={'l': first}, ROWS=tuple(stages), GROUPS=tuple(stages),
               STAGES=stages, PREFIX=PREFIX, ME=ME, seed_allowed=seed_allowed, switches=lambda stage: dict(SWITCHES),
               full=argparse.Namespace(install=m167.install, attach=m167.attach, std=g61.full.std))
    vars(g61).update(new)
    g61.ALL_CANDS = [g61.cand(p) for p in (48600, 48700)]
    g61.REBIND = {**g61.REBIND, **{k: new[k] for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'STAGES', 'GROUPS', 'ME', 'seed_allowed')}, 'ALL_CANDS': g61.ALL_CANDS}
    return g61.bind()


def at(p):
    """VID-8's module names for the game of lineage p (its functions read them at call time)."""
    vars(v8).update(TASK_ID=TASK_ID, LINEAGE=p, DIFF=DIFF, OUT_DIR=OUT_DIR, VIDEO_DIR=pathlib.Path(str(VIDEO_DIR).format(p)), JOBS=JOBS, ME=ME, SWITCHES=SWITCHES,
                    CAND=g61.cand(p), STACK=STACK, NAME=f'short143_{p}_whole_game_lunatic', seed_allowed=seed_allowed)
    return v8


rebind()
at(GAMES[0][0])


def game_file(cp, p, first):
    return OUT_DIR / cp / 'games' / f'{p}_{first}'


def cleared(cp, p, first):
    f = game_file(cp, p, first)
    return pathlib.Path(f'{f}.json').exists() and json.loads(pathlib.Path(f'{f}.json').read_text())['one_credit_clear']


def cmd_play(a):
    """Identity and the first dev game side by side; replays of the dev games; the next dev game only if the one before is lost (the brief's order)."""
    m93 = m112.apply('s1l', 'cp1')
    (OUT_DIR / 'play').mkdir(parents=True, exist_ok=True)
    args, ck = ['--library', a.library, '--resource-path', a.resource_path], fec.Checks(m93, OUT_DIR / 'play' / 'budget.json', v8.LIMIT)

    def play(key, p, first):
        if not pathlib.Path(f'{game_file("play", p, first)}.json').exists():
            ck.run(key, ME + ['game', *args, '--out-dir', str(OUT_DIR), '--cp', 'play', '--lineage', str(p), '--diff', DIFF, '--first', str(first)], game_file('play', p, first), 125_000)

    def replay(p, first):
        f = OUT_DIR / 'play' / f'replay_{p}_{first}'
        if not pathlib.Path(f'{f}.json').exists():
            ck.run(f'replay_{p}_{first}', ME + ['replay', *args, '--game', str(game_file('play', p, first)), '--out-prefix', str(f)], f, 125_000)
    errs = m93.pool_run([lambda: play('identity', *IDENT[:2]), lambda: play('dev_1', *GAMES[0])], 2)
    for i, (p, f) in enumerate(GAMES):
        if errs:
            break
        if i:
            play(f'dev_{i + 1}', p, f)
        replay(p, f)
        if cleared('play', p, f):
            break
    return 1 if errs else 0


def pick(games):
    """Pure (tested). games = [((lineage, first), cleared on one credit, stages cleared)] in playing order -> the game to film (lineage, first), or None while
    the brief's order is not finished."""
    if not games or [g[0] for g in games] != list(GAMES[:len(games)]):
        raise ValueError('dev games are played in the brief\'s order')
    for g, ok, _ in games:
        if ok:
            return g
    return max(games, key=lambda x: (x[2], -GAMES.index(x[0])))[0] if len(games) == len(GAMES) else None


def cmd_select(a):
    p0, f0, root = IDENT
    ref = HERE / root
    at(p0)
    g = g61.load_game(OUT_DIR, 'play', p0, f0, DIFF)
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, json.loads((ref / 'games' / f'{p0}_{f0}.json').read_text())),
                   'replay_file': m167.same_tsr(f'{game_file("play", p0, f0)}.tsr', ref / 'games' / f'{p0}_{f0}.tsr')}}
    for r in g['stages']:
        eq[r['row']] = m167.same_records(g61.stage_prefix(OUT_DIR, 'play', r['row'], p0, r['seed']), ref / r['row'] / f'm167_game_short143_of_{p0}' / 'bomb' / str(r['seed']))
    games = [(q, cleared('play', *q), json.loads(pathlib.Path(f'{game_file("play", *q)}.json').read_text())['stages_cleared'])
             for q in GAMES if pathlib.Path(f'{game_file("play", *q)}.json').exists()]
    chosen = pick(games)
    if chosen is None:
        sys.exit('VID-9: no game to film yet')
    p, first = chosen
    at(p)
    v8.DEV_FIRST = (first,)
    d = g61.load_game(OUT_DIR, 'play', p, first, DIFF)
    f = game_file('play', p, first)
    ok, why = g61.genuine_game(d) if d['one_credit_clear'] else (False, ['not cleared'])
    rp, stages, ev = json.loads((OUT_DIR / 'play' / f'replay_{p}_{first}.json').read_text()), [], {}
    for r, x in zip(d['stages'], d['eps']):
        rows = v8.stage_rows(OUT_DIR, first, r['stage'])
        ev = v8.m46.events(rows)
        lost = [b['logical_frame'] for q, b in zip(rows, rows[1:]) if b['deaths'] > q['deaths']]
        stages.append({'stage': r['stage'], 'seed': r['seed'], 'frames': rows[-1]['logical_frame'], 'decisions': r['decisions'], 'cleared': r['cleared'], 'events': ev,
                       'lives_start': r['start']['lives'], 'lives_end': r['end']['lives'], 'bombs_start': r['start']['bombs'], 'bombs_used': r['end']['bombs_used'] - r['start']['bombs_used'],
                       'power_start': r['start']['stored_power'], 'score_end': r['end']['score'], 'lives_lost_at': lost, 'hits': len(x['bomb']['life_losses'])})
    res = {'games': [{'lineage': q[0], 'first_seed': q[1], 'one_credit_clear': c, 'stages_cleared': s} for q, c, s in games], 'lineage': p, 'first_seed': first,
           'genuine_clear': ok, 'genuine_failed': why,
           'identity': {'ref': f'{root}/games/{p0}_{f0}', 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'pass': all(all(v.values()) for v in eq.values())},
           'replay': {k: rp[k] for k in ('pass', 'equal', 'decisions')}, 'stages': stages, 'tsr_sha256': fec.sha256(f'{f}.tsr'), 'highlight_window': v8.highlight_window(ev),
           'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.resource_path, OUT_DIR / 'storage.tmp'),
           'decisions': sum(json.loads((OUT_DIR / 'play' / 'budget.json').read_text())['charged'].values())}
    v = res['verify_replay_by_the_game']
    res['pass'] = bool(res['identity']['pass'] and rp['pass'] and v['pass'] and v['stages_entered'] == [s['stage'] for s in stages] and (ok or not d['one_credit_clear']))
    (OUT_DIR / 'selected.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: x for k, x in res.items() if k != 'identity'}, default=str, indent=1), res['identity']['fields'], res['identity']['pass'])
    return 0 if res['pass'] else 1


def selected():
    """VID-8's module at the selected game (render, join, recompute read its names)."""
    s = json.loads((OUT_DIR / 'selected.json').read_text())
    at(s['lineage'])
    v8.DEV_FIRST = (s['first_seed'],)
    return s


def cmd_join(a):
    selected()
    rc = v8.cmd_join(a)
    f = OUT_DIR / 'result.json'
    r = json.loads(f.read_text())
    r.update(task=TASK_ID, difficulty='Lunatic', games_tried=json.loads((OUT_DIR / 'selected.json').read_text())['games'])
    f.write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('vid9-render'))
    s = {n: sub.add_parser(n) for n in ('play', 'game', 'replay', 'select', 'render-local', 'join', 'recompute')}
    for n in ('play', 'game', 'replay'):
        s[n].add_argument('--library', required=True)
    for n in ('play', 'game', 'replay', 'select', 'render-local'):
        s[n].add_argument('--resource-path', required=True)
    for k in ('out-dir', 'cp'):
        s['game'].add_argument(f'--{k}', required=True)
    s['game'].add_argument('--lineage', type=int, choices=[48600, 48700], required=True)
    s['game'].add_argument('--diff', choices=[DIFF], required=True)
    s['game'].add_argument('--first', type=int, choices=sorted({f for _, f in GAMES} | {IDENT[1]}), required=True)
    s['game'].set_defaults(check=False)
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    for n in ('select', 'render-local'):
        s[n].add_argument('--taisei-exe', required=True)
    for k in ('sdl-x11-libdir', 'probe', 'out', 'work'):
        s['render-local'].add_argument(f'--{k}', required=True)
    s['render-local'].add_argument('--stage', type=int, required=True)
    s['render-local'].add_argument('--max-frames', type=int)
    s['join'].add_argument('--parts-dir')
    a = ap.parse_args(argv)
    if a.mode == 'game':
        at(a.lineage)
        return v8.cmd_game(a)
    if a.mode in ('vid9-render', 'render-local', 'recompute'):
        selected()
    return {'replay': g61.cmd_replay, 'select': cmd_select, 'play': cmd_play, 'vid9-render': v8.cmd_render, 'render-local': v8.cmd_render_local, 'join': cmd_join,
            'recompute': v8.cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
