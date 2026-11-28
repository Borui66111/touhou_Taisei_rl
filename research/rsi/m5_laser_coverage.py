#!/usr/bin/env python3
"""M5: laser coverage and a renderer check of the rebuilt simulator's laser export (brief M4/M5).

Preregistration: ledger T-20261128-74 (claude/taisei-rsi-worker-brief-20261129.md, task M5).
Measurement only, no training. The E2 risk teacher drives (deterministic, movement only).

Survey (one process per episode; Taisei cannot re-initialise in-process):
  A1/A2  Stage 1 Easy, dev seeds 42159 and 42167 (T-66 teacher timeouts), 10k frames.
  B1/B2  only if A has no laser: Stage 1 Normal (difficulty 2) and Stage 2 Easy, dev seed 42152.
Each episode logs, on every observation, the simulator's raw laser export (all lasers, all
exported points in game px: the quantized collision segments, laser_sample_step <= 0), the
player position, and saves the replay (.tsr).

Render check (if any laser appears): in the first laser-bearing episode, take the frames with
>= 1 collision-active laser and pick the 10%, 50% and 90% quantiles. Play the .tsr in the
patched game with the genuine gl33 renderer (Mesa llvmpipe, Xvfb), with the m5_frame_probe.c
LD_PRELOAD shim, which logs the game's own frame counter / player position / laser count on
every presented frame and dumps the back buffer at the chosen frames. The sim-to-game frame
mapping is the unique constant offset under which every logged game frame reproduces the sim's
player position and projectile count; it must exist and be unique. Overlay: sim point (x, y) -> screen (x + VIEWPORT_X, y + VIEWPORT_Y) at
scale (window width / 800).
  Pixel test: a point is 'on a drawn laser' if some pixel within radius max(3, half_width) px is
  at least as bright (max RGB channel) as the 95th percentile of the playfield in that frame.
  Control: the same test at 200 fixed-seed random playfield points per frame.
  PASS: game laser count == sim laser count at every logged mapped frame, AND hit rate >= 0.8
  over the 3 frames, AND hit rate >= control rate + 0.4. Label: self-consistent vs renderer
  (there is no original-simulator laser reference).
Budget: <= 60k decisions, <= 60 min per job.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import random
import shlex
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

PREREGISTRATION = 'T-20261128-74'
SURVEY_A = [('A1', 1, 1, 42159), ('A2', 1, 1, 42167)]
SURVEY_B = [('B1', 1, 2, 42152), ('B2', 2, 1, 42152)]
MAX_FRAMES = 10_000
BUDGET = 60_000
VIEWPORT_X, VIEWPORT_Y, BASE_W = 40.0, 20.0, 800
DEV = set(range(42152, 42168))
SEALED = set(range(43000, 43100))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_gz(path, rows):
    with gzip.GzipFile(path, 'xb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r) + '\n').encode())


# ------------------------------------------------------------------ pure analysis (tested)
def laser_segments(rows):
    """Contiguous logical-frame ranges with laser_count > 0 -> [(first, last, max_count)]."""
    segs, cur = [], None
    for r in rows:
        f, n = r['logical_frame'], r['laser_count']
        if n > 0 and cur and f == cur[1] + 1:
            cur = (cur[0], f, max(cur[2], n))
        elif n > 0:
            if cur:
                segs.append(cur)
            cur = (f, f, n)
        elif cur:
            segs.append(cur)
            cur = None
    if cur:
        segs.append(cur)
    return segs


def pick_frames(rows):
    """10/50/90% quantiles of the frames with >= 1 collision-active laser (sorted, unique)."""
    act = sorted({r['logical_frame'] for r in rows
                  if any(l['collision_active'] and l['points'] for l in r.get('lasers', []))})
    if not act:
        return []
    return sorted({act[min(len(act) - 1, int(q * len(act)))] for q in (0.1, 0.5, 0.9)})


def frame_offset(sim, game_log, tol=1e-3):
    """The unique constant c with game.frames == sim.logical_frame + c under which every logged
    game frame reproduces the sim's player position (within tol px) and projectile count.
    sim: {logical_frame: (x, y, projectile_count)}. Returns (c, pairs) or (None, n_matching)."""
    game = {}
    for g in game_log:
        game.setdefault(g['frames'], g)
    ok = []
    for c in range(-3, 4):
        pairs = [(sim[f], game[f + c]) for f in sim if f + c in game]
        if len(pairs) >= 100 and all(abs(s[0] - g['x']) <= tol and abs(s[1] - g['y']) <= tol
                                     and s[2] == g['projectiles'] for s, g in pairs):
            ok.append((c, len(pairs)))
    return ok[0] if len(ok) == 1 else (None, len(ok))


def brightness_hits(img, w, h, points, scale, threshold):
    """Fraction of points with a pixel within max(3, half_width) px of brightness >= threshold."""
    hits = 0
    for x, y, hw in points:
        sx, sy = (x + VIEWPORT_X) * scale, (y + VIEWPORT_Y) * scale
        r = max(3.0, hw) * scale
        ok = False
        for yy in range(int(sy - r), int(sy + r) + 1):
            for xx in range(int(sx - r), int(sx + r) + 1):
                if 0 <= xx < w and 0 <= yy < h and (xx - sx) ** 2 + (yy - sy) ** 2 <= r * r:
                    i = (yy * w + xx) * 3
                    if max(img[i], img[i + 1], img[i + 2]) >= threshold:
                        ok = True
                        break
            if ok:
                break
        hits += ok
    return hits / len(points) if points else None


def read_ppm(path):
    data = pathlib.Path(path).read_bytes()
    parts = data.split(b'\n', 3)
    w, h = map(int, parts[1].split())
    return w, h, parts[3]


def playfield_threshold(img, w, h, scale, q=0.95):
    vals = []
    for yy in range(int(VIEWPORT_Y * scale), int((VIEWPORT_Y + 560) * scale), 2):
        for xx in range(int(VIEWPORT_X * scale), int((VIEWPORT_X + 480) * scale), 2):
            i = (yy * w + xx) * 3
            vals.append(max(img[i], img[i + 1], img[i + 2]))
    vals.sort()
    return vals[int(q * (len(vals) - 1))]


# ------------------------------------------------------------------ native child: one episode
def cmd_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_action
    if a.seed not in DEV or a.seed in SEALED:
        sys.exit('development seeds only')
    out = pathlib.Path(a.out_prefix)
    rows = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def _observe(self, snapshot):
            st, arr = snapshot
            rec = {'logical_frame': int(st.logical_frame), 'laser_count': int(st.laser_count),
                   'laser_point_count': int(st.laser_point_count), 'projectile_count': int(st.projectile_count),
                   'player': [float(st.player.position.x), float(st.player.position.y)],
                   'alive': bool(st.player.alive)}
            if st.laser_count:
                pts = arr['laser_points']
                rec['lasers'] = [{'spawn_id': int(l.spawn_id), 'origin': [l.origin.x, l.origin.y],
                                  'age_frames': int(l.age_frames), 'width': l.width,
                                  'collision_active': bool(l.collision_active),
                                  'points': [[q.position.x, q.position.y, q.half_width, q.time, int(q.flags)]
                                             for q in pts[l.first_point:l.first_point + l.point_count]]}
                                 for l in arr['lasers']]
            rows.append(rec)
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage,
                    difficulty=a.difficulty, practice=False, max_frames=MAX_FRAMES)
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=risk_aware_action,
                                 trace_callback=trace.append)
    write_gz(str(out) + '.lasers.jsonl.gz', rows)
    write_gz(str(out) + '.trace.jsonl.gz', trace)
    write_gz(str(out) + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def summarize_episode(prefix):
    rows = read_jsonl(str(prefix) + '.lasers.jsonl.gz')
    rep = read_jsonl(str(prefix) + '.report.jsonl.gz')[0]
    segs = laser_segments(rows)
    active = [r['logical_frame'] for r in rows
              if any(l['collision_active'] for l in r.get('lasers', []))]
    return {'decisions': rep['frames'], 'alive_frames': rep['alive_frames'], 'deaths': rep['deaths'],
            'truncated': rep['truncated'], 'frames_observed': len(rows),
            'frames_with_lasers': sum(r['laser_count'] > 0 for r in rows),
            'frames_with_active_laser': len(active),
            'first_laser_frame': segs[0][0] if segs else None,
            'first_active_laser_frame': active[0] if active else None,
            'max_laser_count': max((r['laser_count'] for r in rows), default=0),
            'max_laser_points': max((r['laser_point_count'] for r in rows), default=0),
            'laser_segments': [list(s) for s in segs]}


def cmd_survey(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    res = {'schema': 'm5_laser_coverage_v1', 'brief_task': 'M5', 'preregistration': PREREGISTRATION,
           'library_sha256': sha256(a.library), 'episodes': {}, 'jobs': []}
    spent = 0

    def run(plan):
        nonlocal spent
        for name, stage, diff, seed in plan:
            if spent + MAX_FRAMES + 15 > BUDGET:
                res['jobs'].append({'episode': name, 'skipped': 'budget'})
                continue
            t0 = time.time()
            p = subprocess.run([sys.executable, __file__, 'episode', '--stage', str(stage), '--difficulty', str(diff),
                                '--seed', str(seed), '--out-prefix', str(out / name)] + lib,
                               capture_output=True, text=True)
            res['jobs'].append({'episode': name, 'rc': p.returncode, 'wall_s': round(time.time() - t0, 1)})
            if p.returncode != 0:
                (out / f'{name}.stderr.txt').write_text(p.stderr[-5000:])
                continue
            s = summarize_episode(out / name)
            s.update(stage_id=stage, difficulty=diff, seed=seed, tsr_bytes=(out / f'{name}.tsr').stat().st_size)
            spent += s['decisions']
            res['episodes'][name] = s
            print(json.dumps({name: {k: s[k] for k in ('decisions', 'frames_with_lasers', 'first_laser_frame')}}),
                  flush=True)

    run(SURVEY_A)
    if not any(e['frames_with_lasers'] for e in res['episodes'].values()):
        run(SURVEY_B)
    res['decisions_total'] = spent
    laser_eps = [n for n, e in res['episodes'].items() if e['frames_with_lasers']]
    res['first_laser_episode'] = laser_eps[0] if laser_eps else None
    if laser_eps:
        res['render_frames_sim'] = pick_frames(read_jsonl(out / f'{laser_eps[0]}.lasers.jsonl.gz'))
    (out / 'survey.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'first_laser_episode': res['first_laser_episode'], 'decisions': spent,
                      'render_frames_sim': res.get('render_frames_sim')}))


def cmd_render(a):
    """Play the first laser episode's .tsr with the probe; capture the chosen frames."""
    out = pathlib.Path(a.out_dir)
    survey = json.loads((out / 'survey.json').read_text())
    ep = survey['first_laser_episode']
    frames = survey['render_frames_sim']
    nm = subprocess.run(['nm', a.taisei_exe], capture_output=True, text=True).stdout
    off = next(l.split()[0] for l in nm.splitlines() if l.split()[-1:] == ['global'] and l.split()[1] in 'BbDd')
    rdir = out / 'render'
    rdir.mkdir(exist_ok=False)
    storage = rdir / '.storage'
    # capture game frames for offsets -3..3 so the mapping can be fixed afterwards from positions
    cap = sorted({f + c for f in frames for c in range(-3, 4)})
    env = dict(os.environ, LD_LIBRARY_PATH=a.sdl_x11_libdir, LD_PRELOAD=a.probe, SDL_VIDEODRIVER='x11',
               SDL_AUDIODRIVER='dummy', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
               TAISEI_RES_PATH=a.resource_path, TAISEI_STORAGE_PATH=str(storage), TAISEI_SIM_SKIP_DIALOG_WAITS='1',
               M5_GLOBAL_OFF='0x' + off, M5_LOG=str(rdir / 'probe.jsonl'), M5_OUT_DIR=str(rdir),
               M5_CAPTURE=','.join(map(str, cap)), M5_EXIT_AFTER_CAPTURE='1')
    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x960x24', a.taisei_exe, '--replay', str(out / f'{ep}.tsr'),
           '--width', '800', '--height', '600']
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
    (rdir / 'game.log').write_text((p.stdout + p.stderr)[-200000:])
    meta = {'episode': ep, 'sim_frames': frames, 'captured_game_frames': cap, 'returncode': p.returncode,
            'wall_s': round(time.time() - t0, 1), 'global_symbol_offset': '0x' + off, 'command': shlex.join(cmd),
            'taisei_exe_sha256': sha256(a.taisei_exe), 'probe_so_sha256': sha256(a.probe)}
    (rdir / 'render_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(json.dumps(meta))


def check(out_dir):
    """Pure: frame mapping, game-vs-sim laser counts, pixel test + control on the captured frames."""
    out = pathlib.Path(out_dir)
    survey = json.loads((out / 'survey.json').read_text())
    rdir = out / 'render'
    meta = json.loads((rdir / 'render_meta.json').read_text())
    rows = read_jsonl(out / f"{survey['first_laser_episode']}.lasers.jsonl.gz")
    by_frame = {r['logical_frame']: r for r in rows}
    game_log = [g for g in read_jsonl(rdir / 'probe.jsonl') if 'frames' in g]
    c, npairs = frame_offset({f: (*r['player'], r['projectile_count']) for f, r in by_frame.items()}, game_log)
    res = {'frame_offset_game_minus_sim': c, 'position_pairs_matched': npairs}
    if c is None:
        res['pass'] = False
        res['failure'] = 'no constant sim->game frame offset reproduces the player positions'
        return res
    game = {}
    for g in game_log:
        game.setdefault(g['frames'], g)
    mism = [f for f, r in by_frame.items() if f + c in game and game[f + c]['lasers'] != r['laser_count']]
    res['laser_count_frames_compared'] = sum(f + c in game for f in by_frame)
    res['laser_count_mismatches'] = len(mism)
    res['laser_count_first_mismatches'] = mism[:10]
    rng = random.Random(42)
    hit_n = hit_d = ctl_n = ctl_d = 0
    res['frames'] = []
    for f in meta['sim_frames']:
        ppm = rdir / f'frame_{f + c:06d}.ppm'
        if not ppm.exists():
            res['frames'].append({'sim_frame': f, 'captured': False})
            continue
        w, h, img = read_ppm(ppm)
        scale = w / BASE_W
        thr = playfield_threshold(img, w, h, scale)
        pts = [(q[0], q[1], q[2]) for l in by_frame[f].get('lasers', []) if l['collision_active'] for q in l['points']]
        ctl = [(rng.uniform(0, 480), rng.uniform(0, 560), 0.0) for _ in range(200)]
        hr, cr = brightness_hits(img, w, h, pts, scale, thr), brightness_hits(img, w, h, ctl, scale, thr)
        hit_n += round(hr * len(pts)) if pts else 0
        hit_d += len(pts)
        ctl_n += round(cr * 200)
        ctl_d += 200
        res['frames'].append({'sim_frame': f, 'game_frame': f + c, 'ppm_sha256': sha256(ppm), 'width': w,
                              'height': h, 'brightness_threshold': thr, 'points': len(pts),
                              'hit_rate': hr, 'control_hit_rate': cr})
    res['hit_rate'] = hit_n / hit_d if hit_d else None
    res['control_hit_rate'] = ctl_n / ctl_d if ctl_d else None
    res['pass'] = (res['laser_count_mismatches'] == 0 and res['hit_rate'] is not None
                   and all(fr.get('captured', True) for fr in res['frames'])
                   and res['hit_rate'] >= 0.8 and res['hit_rate'] >= res['control_hit_rate'] + 0.4)
    res['label'] = 'self-consistent vs renderer (no original-simulator laser reference)'
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('episode', 'survey', 'render'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=name != 'render')
        s.add_argument('--resource-path', required=name == 'render')
        if name == 'episode':
            s.add_argument('--stage', type=int, required=True)
            s.add_argument('--difficulty', type=int, required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--out-dir', required=True)
        if name == 'render':
            s.add_argument('--taisei-exe', required=True)
            s.add_argument('--sdl-x11-libdir', required=True)
            s.add_argument('--probe', required=True)
            s.add_argument('--timeout', type=int, default=3000)
    c = sub.add_parser('check')
    c.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'episode':
        return cmd_episode(a)
    if a.mode == 'survey':
        return cmd_survey(a)
    if a.mode == 'render':
        return cmd_render(a)
    print(json.dumps(check(a.out_dir), indent=2, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
