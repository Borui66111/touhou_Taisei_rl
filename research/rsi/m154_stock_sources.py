#!/usr/bin/env python3
"""M154 (lane B, diagnosis): where could more Bomb / life stock come from -- items and Power Surge.

Brief claude/taisei-rsi-worker-brief-20261216-f.md, lane B 3 (supervisor Cycle 110). No hypothesis test on agents, no capability claim; it decides
whether the next task is a Surge rule or a pickup task.
EPISODES: open-loop replays (final digest == the committed one, else dropped and listed) of the committed M150 CP2 DB episodes of S3L, S4L, S5N, S6E:
the five lowest CP2 seeds x 3 lineages = 60. One native process per episode, single-threaded (oracle_nothreads shim), so fork() is safe.
(a) ITEMS with pickup_meter.diff (pinned reading): every stock item (VOLTAGE 1/500 Bomb, BOMB_FRAGMENT 1/5 Bomb, LIFE_FRAGMENT 1/5 life, BOMB, LIFE):
    appeared / collected / lost; when, at what height, dropped by what. For a lost one: did it pass within 100 px of the living player at a decision
    where the shield saw no hit within 30 frames (shield row t_chosen None or > 30)?
    ITEM GATE: lost stock >= 0.5 Bombs-or-lives per episode on at least 2 of the 4 rows.
(b) POWER SURGE: source facts in the README; native probes on pipeline seeds (mode `probe`): cost / threshold of a manual surge, second press,
    discharge at a hit, cleared radius against charge.
(c) RESCUE TEST for every empty-stock life loss: hit decision h (alive before, not after step h). Fork the replay, keep the recorded movement (after
    its end: stay) and press Special:
      surge active at the press : D10 / D5 / D1 = press 10 / 5 / 1 frames before the hit, A1 = at the first decision after it;
      no surge at the press, stored power >= 200 : S60 / S30 = start one 60 / 30 frames before, discharge 5 before.
    Rescued = alive after decision h + 30. SURGE GATE: the best single fixed timing rescues >= 25 % of ALL empty-stock losses.
    The timings use knowledge of the hit, so the rates are upper estimates for a real rule.
Modes: episode / probe / fresh (children), run, probes, fidelity, summarize.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import pickup_meter as pm  # noqa: E402

TASK_ID = 'M154'
OUT_DIR = HERE / 'evidence' / 'm154_stock_sources_20261216'
SRC = HERE / 'evidence' / 'm150_death_bomb_20261216' / 'cp2'
PARENTS = (48500, 48600, 48700)
ROWS = {'s3l': (3, 4, 20_000, 180216), 's4l': (4, 4, 20_000, 175200), 's5n': (5, 2, 30_000, 185100), 's6e': (6, 1, 30_000, 185200)}
N_SEEDS = 5
STOCK = {6: ('VOLTAGE', 'bomb', 1 / 500), 7: ('BOMB_FRAGMENT', 'bomb', 1 / 5), 8: ('LIFE_FRAGMENT', 'life', 1 / 5), 9: ('BOMB', 'bomb', 1.0),
         10: ('LIFE', 'life', 1.0)}
NEAR_PX, SAFE_T, AFTER, SURGE_COST = 100.0, 30, 30, 200
TIMINGS = ('D10', 'D5', 'D1', 'A1', 'S60', 'S30')
ITEM_GATE, ITEM_ROWS, SURGE_GATE = 0.5, 2, 0.25
PROBE_SEEDS = {'s3l': 187980, 's4l': 187981, 's5n': 187982, 's6e': 187983}
BUDGET = 1_500_000
SPECIAL = 2


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(x) for x in f if x.strip()]


def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def episodes():
    return [(g, p, s0 + i) for g, (_, _, _, s0) in ROWS.items() for i in range(N_SEEDS) for p in PARENTS]


def prefix_of(g, p, s):
    return SRC / g / f'm150_db_short143_of_{p}' / 'bomb' / str(s)


# ------------------------------------------------------------------ pure rules (tested)
def empty_losses(bomb):
    """Hit decisions with no Bomb in stock (a hit with an empty stock is never saved)."""
    return [int(q['step']) for q in bomb['life_losses'] if int(q['stock_before']) == 0]


def plans(h):
    """timing -> (needs an active surge at the first press, [press decisions])."""
    return {'D10': (True, [h - 10]), 'D5': (True, [h - 5]), 'D1': (True, [h - 1]), 'A1': (True, [h + 1]),
            'S60': (False, [h - 60, h - 5]), 'S30': (False, [h - 30, h - 5])}


def applicable(needs_active, active, power):
    return bool(active) if needs_active else (not active and int(power) >= SURGE_COST)


def rescue_rates(losses):
    """losses = [{timing: None (not applicable) | {'rescued': bool}}] -> per timing {applicable, rescued, share_of_all}."""
    n = len(losses)
    out = {}
    for t in TIMINGS:
        a = [x[t] for x in losses if x.get(t) is not None]
        k = sum(1 for x in a if x['rescued'])
        out[t] = {'applicable': len(a), 'rescued': k, 'share_of_all': k / n if n else None}
    return out


def surge_gate(losses):
    r = rescue_rates(losses)
    best = max(TIMINGS, key=lambda t: (r[t]['rescued'], -TIMINGS.index(t)))
    return {'losses': len(losses), 'best_timing': best, 'share': r[best]['share_of_all'],
            'pass': bool(losses) and r[best]['rescued'] >= SURGE_GATE * len(losses)}


def lost_stock(items):
    return sum(STOCK[x['type']][2] for x in items if x['fate'] == 'lost')


def item_gate(per_episode):
    """per_episode = {row: [lost stock per episode]}."""
    m = {g: sum(v) / len(v) for g, v in per_episode.items()}
    return {'mean_lost_per_episode': m, 'rows_at_or_above': sum(1 for x in m.values() if x >= ITEM_GATE),
            'pass': sum(1 for x in m.values() if x >= ITEM_GATE) >= ITEM_ROWS}


def source_of(pos, prev_enemies, cur_enemies, boss, player):
    """What dropped an item first seen at pos: the nearest of {enemy that just vanished, boss, live enemy, player} within 80 px, else 'other'."""
    cand = [(math.dist(pos, q), 'enemy_killed') for i, q in prev_enemies.items() if i not in cur_enemies]
    cand += [(math.dist(pos, q), 'enemy_alive') for q in cur_enemies.values()]
    if boss is not None:
        cand.append((math.dist(pos, boss), 'boss'))
    cand.append((math.dist(pos, player), 'player'))
    d, k = min(cand)
    return k if d <= 80 else 'other'


# ------------------------------------------------------------------ native helpers
def make_env(a, stage, diff, cap):
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    return TaiseiEnv(EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=diff, practice=False,
                               max_frames=cap, **REWARD_PRESETS['v2.1']))


def threads():
    return len(os.listdir('/proc/self/task'))


def shots(env):
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    _, arr = env.prev
    return {int(z.spawn_id): (float(z.position.x), float(z.position.y)) for z in arr['projectiles'] if z.category == PROJECTILE_ENEMY}


def pstate(env):
    p = env.prev[0].player
    return {'x': float(p.position.x), 'y': float(p.position.y), 'alive': int(p.alive), 'lives': int(p.lives), 'bombs': int(p.bombs),
            'bf': int(p.bomb_fragments), 'lf': int(p.life_fragments), 'power': int(p.stored_power), 'surge': int(p.power_surge_active),
            'pos': float(p.power_surge_positive), 'neg': float(p.power_surge_negative), 'deaths': int(env.prev[0].deaths)}


def in_child(fn):
    """Run fn() in a forked copy of this process -> its JSON result."""
    if threads() != 1:
        raise RuntimeError(f'fail closed: {threads()} threads before fork')
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            os.write(w, json.dumps(fn()).encode())
            os.close(w)
        finally:
            os._exit(0)
    os.close(w)
    buf = b''
    while True:
        b = os.read(r, 65536)
        if not b:
            break
        buf += b
    os.close(r)
    os.waitpid(pid, 0)
    return json.loads(buf) if buf else None


def press_run(env, k0, presses, until, moves, bombs):
    """From the state before decision k0: recorded movement (after its end: stay) and Bombs, Special at `presses`, up to and incl. decision `until`."""
    log, n, last, over = [], 0, None, False
    for k in range(k0, until + 1):
        skill = SPECIAL if k in presses else (1 if k in bombs else 0)
        b = pstate(env)
        sh = shots(env) if k in presses else None
        _, _, term, trunc, _ = env.step((moves[k] if k < len(moves) else 0, skill))
        n += 1
        q = pstate(env)
        if b['alive'] and not q['alive'] and last is None:
            last = k
        if sh is not None:
            e = {'k': k, 'before': b, 'after': q, 'shots_before': len(sh)}
            log.append(e)
            if b['surge'] and not q['surge']:                          # a discharge: what vanished within the next decisions is measured at once
                now = shots(env)
                d = {i: math.dist(p, (b['x'], b['y'])) for i, p in sh.items()}
                gone = [d[i] for i in d if i not in now]
                e.update(shots_gone=len(gone), gone_max_px=max(gone, default=None), kept_min_px=min((d[i] for i in d if i in now), default=None))
        if term or trunc:
            over = True
            break
    q = pstate(env)
    return {'alive': bool(q['alive']), 'first_hit': last, 'steps': n, 'presses': log, 'episode_over': over, 'end': q}


# ------------------------------------------------------------------ child: one episode
def cmd_episode(a):
    g, p, s = a.row, int(a.parent), int(a.seed)
    if (g, p, s) not in episodes():
        sys.exit('M154: not in the design')
    stage, diff, cap, _ = ROWS[g]
    pre = prefix_of(g, p, s)
    ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
    bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    moves = [int(r[0]) for r in read_gz(f'{pre}.trace.jsonl.gz')]
    tch = [r[3] for r in read_gz(f'{pre}.shield.jsonl.gz')]
    if (ep['stage'], ep['difficulty'], ep['cap'], ep['seed']) != (stage, diff, cap, s) or not len(moves) == len(tch) == ep['decisions']:
        sys.exit('M154: episode record mismatch')
    bombs, losses = set(int(x) for x in bomb['bomb_steps']), empty_losses(bomb)
    at = {}
    for h in losses:
        for t, (need, pr) in plans(h).items():
            at.setdefault(pr[0], []).append((h, t, need, pr))
    res = {h: {'decision': h, **{t: None for t in TIMINGS}} for h in losses}
    items, done, stock, fork_steps, surges = {}, [], [], 0, []
    t0, n = time.time(), 0
    with make_env(a, stage, diff, cap) as env:
        env.reset(seed=s)
        prev_items = pm.items_of(env.prev)
        prev_en = {}
        for k, m in enumerate(moves):
            b = pstate(env)
            for h, t, need, pr in at.get(k, ()):
                if applicable(need, b['surge'], b['power']):
                    r = in_child(lambda: press_run(env, k, pr, h + AFTER, moves, bombs))
                    fork_steps += r['steps']
                    res[h][t] = {'rescued': r['alive'], **r}
            if k in res:
                res[k].update(at_hit=b, boss_active=int(env.prev[0].boss.active), phase=int(env.prev[0].boss.phase_index))
            pre_pl = pm.player_of(env.prev)
            _, _, term, trunc, info = env.step((m, 1 if k in bombs else 0))
            n += 1
            q = pstate(env)
            st, arr = env.prev
            cur, post_pl = pm.items_of(env.prev), pm.player_of(env.prev)
            en = {int(z.spawn_id): (float(z.position.x), float(z.position.y)) for z in arr['enemies']}
            bs = (float(st.boss.position.x), float(st.boss.position.y)) if st.boss.active else None
            safe = tch[k] is None or int(tch[k]) > SAFE_T
            for i, z in cur.items():
                if z[0] in STOCK and i not in items:
                    items[i] = {'id': i, 'type': z[0], 'born': k, 'x0': round(z[1], 1), 'y0': round(z[2], 1), 'min_dist': 1e9, 'near_safe': False,
                                'source': source_of((z[1], z[2]), prev_en, en, bs, (q['x'], q['y'])), 'boss': bool(st.boss.active)}
                if i in items and q['alive']:
                    d = math.dist((z[1], z[2]), (q['x'], q['y']))
                    items[i]['min_dist'] = min(items[i]['min_dist'], round(d, 1))
                    items[i]['near_safe'] |= bool(d <= NEAR_PX and safe)
            dd = pm.diff(prev_items, pre_pl, cur, post_pl)
            for fate in ('collected', 'lost'):
                for rec in dd[fate]:
                    if rec[0] in items:
                        x = items.pop(rec[0])
                        done.append(dict(x, fate=fate, gone=k, player_y=round(b['y'], 1), type=rec[1]))
            if (q['lives'], q['bombs'], q['bf'], q['lf']) != (b['lives'], b['bombs'], b['bf'], b['lf']):
                stock.append([k, b['lives'], b['bombs'], b['bf'], b['lf'], q['lives'], q['bombs'], q['bf'], q['lf']])
            if q['surge'] != b['surge']:
                surges.append([k, q['surge'], b['power'], q['power'], round(b['pos'], 4), round(b['neg'], 4), b['alive'], q['alive']])
            prev_items, prev_en = cur, en
            if term or trunc:
                break
        digest, deaths = str(int(info['digest'])), int(env.prev[0].deaths)
    done += [dict(x, fate='still_there', gone=None) for x in items.values()]
    ok = digest == str(ep['report']['digest']) and n == len(moves) and deaths == int(ep['report']['deaths'])
    out = {'row': g, 'lineage': p, 'seed': s, 'digest_equal': ok, 'decisions': n, 'fork_decisions': fork_steps, 'cleared': bool(ep['report']['cleared']),
           'items': done, 'losses': list(res.values()), 'stock_changes': stock, 'surges': surges, 'wall_s': round(time.time() - t0, 1),
           'source_trace_sha256': sha256(f'{pre}.trace.jsonl.gz'), 'score': int(ep['report']['score'])}
    f = pathlib.Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, 'wt') as z:
        z.write(json.dumps(out, sort_keys=True))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: probes on a pipeline seed
def cmd_probe(a):
    """A scripted player (sweeps left and right near the bottom, no skills) on a pipeline seed; at fixed decisions forks test the surge mechanics.
    Mechanics only: the episode starts with --power stored power and 8 lives (the simulator's own episode options), never used in an episode."""
    from native_rl import taisei_ffi as ffi
    g = a.row
    stage, diff, cap, _ = ROWS[g]
    rows, n, forks = [], 0, 0
    real = ffi.constructed

    def constructed(cls, **kw):
        if cls is ffi.EpisodeConfig:
            kw.update(initial_power=int(a.power), initial_lives=8)
        return real(cls, **kw)
    ffi.constructed = constructed
    with make_env(a, stage, diff, cap) as env:
        env.reset(seed=PROBE_SEEDS[g])
        start = pstate(env)
        for k in range(int(a.steps)):
            b = pstate(env)
            if k % 150 == 100 and b['alive']:
                def one():
                    r = {'k': k, 'power': b['power'], 'surge_before': b['surge']}
                    env.step((0, SPECIAL))
                    q = pstate(env)
                    r.update(after_first=q)
                    if b['surge'] or not q['surge']:
                        return r
                    hold = int(a.hold)
                    for _ in range(hold):
                        _, _, term, trunc, _ = env.step((0, 0))
                        if term or trunc:
                            return r
                    c, sh = pstate(env), shots(env)
                    if not (c['alive'] and c['surge']):
                        r['ended_early'] = c
                        return r
                    las = int(env.prev[0].laser_count)
                    env.step((0, SPECIAL))
                    now, e = shots(env), pstate(env)
                    d = {i: math.dist(x, (c['x'], c['y'])) for i, x in sh.items()}
                    r.update(hold=hold, before_second=c, after_second=e, lasers_before=las, lasers_after=int(env.prev[0].laser_count), shots=len(d),
                             shots_gone=sum(1 for i in d if i not in now), gone_max_px=max((d[i] for i in d if i not in now), default=None),
                             kept_min_px=min((d[i] for i in d if i in now), default=None))
                    return r
                x = in_child(one)
                forks += 2 + int(a.hold)
                rows.append(x)
            _, _, term, trunc, _ = env.step(((3 if (k // 60) % 2 else 4) if k % 3 else 0, 0))
            n += 1
            if term or trunc:
                break
    pathlib.Path(a.out).write_text(json.dumps({'row': g, 'seed': PROBE_SEEDS[g], 'power': a.power, 'hold': a.hold, 'start': start, 'decisions': n + forks, 'probes': rows}) + '\n')
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity of one fork: a fresh process WITHOUT the single-thread shim replays the episode from reset with the same presses and must end in the
    fork's state (added after the 60 replays; a check of the forks, not a new measurement)."""
    g, p, s, h = a.row, int(a.parent), int(a.seed), int(a.hit)
    stage, diff, cap, _ = ROWS[g]
    pre = prefix_of(g, p, s)
    moves = [int(r[0]) for r in read_gz(f'{pre}.trace.jsonl.gz')]
    bombs = set(int(x) for x in json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())['bomb_steps'])
    pr = plans(h)[a.timing][1]
    with make_env(a, stage, diff, cap) as env:
        env.reset(seed=s)
        r = press_run(env, 0, pr, h + AFTER, moves, bombs)
    want = next(x for x in read_gz(OUT_DIR / 'episodes' / f'{g}_{p}_{s}.json.gz')[0]['losses'] if x['decision'] == h)[a.timing]
    same = json.loads(json.dumps(r['end'])) == want['end'] and r['alive'] == want['alive']
    pathlib.Path(a.out).write_text(json.dumps({'row': g, 'lineage': p, 'seed': s, 'hit': h, 'timing': a.timing, 'rescued': r['alive'],
                                               'equal': same, 'decisions': r['steps']}) + '\n')
    sys.stdout.flush()
    os._exit(0)


def cmd_fidelity(a):
    """Two rescued and one failed fork per row (the first ones in file order), each re-played from reset in a normal process."""
    out = []
    for g in ROWS:
        pool = [(e['lineage'], e['seed'], h['decision'], t, h[t]['rescued']) for f in sorted((OUT_DIR / 'episodes').glob(f'{g}_*.json.gz'))
                for e in read_gz(f) for h in e['losses'] for t in TIMINGS if h[t]]
        for p, s, h, t, _ in [x for x in pool if x[4]][:2] + [x for x in pool if not x[4]][:1]:
            f = pathlib.Path(a.work_dir) / f'fresh_{g}_{p}_{s}_{h}_{t}.json'
            f.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, __file__, 'fresh', '--library', a.library, '--resource-path', a.resource_path, '--row', g, '--parent', str(p),
                            '--seed', str(s), '--hit', str(h), '--timing', t, '--out', str(f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            out.append(json.loads(f.read_text()) if f.exists() else {'row': g, 'equal': False, 'failed': True, 'decisions': 0})
    r = {'checked': len(out), 'equal': sum(x['equal'] for x in out), 'decisions': sum(x['decisions'] for x in out), 'forks': out}
    (OUT_DIR / 'fidelity.json').write_text(json.dumps(r, indent=1) + '\n')
    print(json.dumps({k: r[k] for k in ('checked', 'equal', 'decisions')}))
    return 0 if r['equal'] == r['checked'] else 1


# ------------------------------------------------------------------ runner / summary
def child_env(a):
    e = dict(os.environ, TAISEI_LOG_ASYNC='0', OMP_NUM_THREADS='1')
    e['LD_PRELOAD'] = a.nothreads_shim
    return e


def cmd_run(a):
    todo = [x for x in episodes() if not (OUT_DIR / 'episodes' / f'{x[0]}_{x[1]}_{x[2]}.json.gz').exists()]
    lock, errs = threading.Lock(), []

    def used():
        return sum((lambda r: r['decisions'] + r['fork_decisions'])(read_gz(f)[0]) for f in (OUT_DIR / 'episodes').glob('*.json.gz'))

    def work():
        while True:
            with lock:
                if not todo or (OUT_DIR / 'episodes').exists() and used() > BUDGET - 80_000:
                    return
                g, p, s = todo.pop(0)
            log = pathlib.Path(a.work_dir) / f'{g}_{p}_{s}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, 'w') as f:
                rc = subprocess.run([sys.executable, __file__, 'episode', '--library', a.library, '--resource-path', a.resource_path, '--row', g,
                                     '--parent', str(p), '--seed', str(s), '--out', str(OUT_DIR / 'episodes' / f'{g}_{p}_{s}.json.gz')],
                                    env=child_env(a), stdout=f, stderr=subprocess.STDOUT).returncode
            if rc:
                errs.append((g, p, s, rc))
            print(g, p, s, 'rc', rc, flush=True)
    ts = [threading.Thread(target=work) for _ in range(a.nproc)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print('errors', errs)
    return 1 if errs else 0


def summarize():
    eps = [read_gz(f)[0] for f in sorted((OUT_DIR / 'episodes').glob('*.json.gz'))]
    good = [e for e in eps if e['digest_equal']]
    out = {'task': TASK_ID, 'episodes': len(eps), 'dropped': [[e['row'], e['lineage'], e['seed']] for e in eps if not e['digest_equal']],
           'decisions': sum(e['decisions'] + e['fork_decisions'] for e in eps), 'rows': {}}
    for g in ROWS:
        x = [e for e in good if e['row'] == g]
        it = [dict(i, e=n) for n, e in enumerate(x) for i in e['items']]
        ls = [h for e in x for h in e['losses']]
        r = {'episodes': len(x), 'clears': sum(e['cleared'] for e in x), 'items': {}, 'lost_stock_per_episode': [round(lost_stock(e['items']), 4) for e in x]}
        for t, (name, kind, w) in STOCK.items():
            y = [i for i in it if i['type'] == t]
            lost = [i for i in y if i['fate'] == 'lost']
            r['items'][name] = {'appeared': len(y), 'collected': sum(i['fate'] == 'collected' for i in y), 'lost': len(lost),
                                'still_there': sum(i['fate'] == 'still_there' for i in y), 'unit': kind, 'worth': w,
                                'lost_worth_per_episode': len(lost) * w / max(1, len(x)),
                                'lost_near_and_safe': sum(i['near_safe'] for i in lost),
                                'source': {s: sum(i['source'] == s for i in y) for s in sorted({i['source'] for i in y})},
                                'median_birth_decision': sorted(i['born'] for i in y)[len(y) // 2] if y else None,
                                'median_birth_y': sorted(i['y0'] for i in y)[len(y) // 2] if y else None,
                                'lost_median_min_dist': sorted(i['min_dist'] for i in lost)[len(lost) // 2] if lost else None}
        r['stock_gains'] = {'lives': sum(1 for e in x for c in e['stock_changes'] if c[5] > c[1]),
                            'bombs_without_life_loss': sum(1 for e in x for c in e['stock_changes'] if c[6] > c[2] and c[5] >= c[1])}
        r['surges'] = {'starts': sum(1 for e in x for q in e['surges'] if q[1] == 1), 'ended_by_hit': sum(1 for e in x for q in e['surges']
                                                                                                    if q[1] == 0 and q[6] and not q[7])}
        r['empty_losses'] = len(ls)
        r['surge_active_at_hit'] = sum(1 for h in ls if h.get('at_hit', {}).get('surge'))
        r['power_200_no_surge_at_hit'] = sum(1 for h in ls if not h['at_hit']['surge'] and h['at_hit']['power'] >= SURGE_COST)
        r['power_at_hit'] = sorted(h['at_hit']['power'] for h in ls)
        r['rescue'] = rescue_rates(ls)
        out['rows'][g] = r
    al = [h for e in good for h in e['losses']]
    out['rescue_all'], out['surge_gate'] = rescue_rates(al), surge_gate(al)
    out['rescue_by_lineage'] = {str(p): rescue_rates([h for e in good if e['lineage'] == p for h in e['losses']]) for p in PARENTS}
    out['any_timing_rescues'] = sum(1 for h in al if any(h[t] and h[t]['rescued'] for t in TIMINGS))
    out['item_gate'] = item_gate({g: r['lost_stock_per_episode'] for g, r in out['rows'].items()})
    lost = [i for e in good for i in e['items'] if i['fate'] == 'lost']
    big = [i for i in lost if i['type'] != 6]
    out['lost_near_and_safe_share'] = {'all': sum(i['near_safe'] for i in lost) / len(lost) if lost else None,
                                       'without_voltage': sum(i['near_safe'] for i in big) / len(big) if big else None, 'n': len(lost), 'n_without_voltage': len(big)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('episode', 'probe', 'fresh', 'run', 'probes', 'fidelity'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if name in ('episode', 'probe', 'fresh'):
            s.add_argument('--row', choices=list(ROWS), required=True)
            s.add_argument('--out', required=True)
        if name in ('episode', 'fresh'):
            s.add_argument('--parent', required=True)
            s.add_argument('--seed', required=True)
        if name == 'fresh':
            s.add_argument('--hit', required=True)
            s.add_argument('--timing', choices=TIMINGS, required=True)
        if name == 'fidelity':
            s.add_argument('--work-dir', required=True)
        if name in ('probe', 'probes'):
            s.add_argument('--steps', type=int, default=4000)
            s.add_argument('--hold', type=int, default=120)
            s.add_argument('--power', type=int, default=500)
        if name in ('run', 'probes'):
            s.add_argument('--nothreads-shim', required=True)
            s.add_argument('--work-dir', required=True)
            s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('summarize')
    a = ap.parse_args(argv)
    if a.mode == 'episode':
        return cmd_episode(a)
    if a.mode == 'probe':
        return cmd_probe(a)
    if a.mode in ('fresh', 'fidelity'):
        return {'fresh': cmd_fresh, 'fidelity': cmd_fidelity}[a.mode](a)
    if a.mode == 'run':
        return cmd_run(a)
    if a.mode == 'probes':
        for g in ROWS:
            f = OUT_DIR / 'probes' / f'{g}_power{a.power}_hold{a.hold}.json'
            f.parent.mkdir(parents=True, exist_ok=True)
            rc = subprocess.run([sys.executable, __file__, 'probe', '--library', a.library, '--resource-path', a.resource_path, '--row', g, '--steps',
                                 str(a.steps), '--hold', str(a.hold), '--power', str(a.power), '--out', str(f)],
                                env=child_env(a), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            print(g, 'rc', rc)
        return 0
    r = summarize()
    (OUT_DIR / 'm154.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    print(json.dumps(r, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
