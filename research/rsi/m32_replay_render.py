#!/usr/bin/env python3
"""M32: replay + render gate for the best verified agent (brief 2026-11-30-b, task M32).

Agent (fixed a priori by the brief): E17 `aux_oracle_48700` (committed model.pt, T-20261128-112),
dev seed 42152, deterministic argmax, wall mask on, skills NONE, run through E17's own evaluation
child (`e17_ppo_aux_oracle.cmd_eval_episode`, unchanged). The brief's optional ride-along
(E13 ORACLE-48500) is not run.

Steps (one native process per episode; Taisei cannot re-initialise in-process):
  record   re-run the committed evaluation episode with a read-only observer (per-observation
           logical frame, player position, projectile count, laser count; bullet positions in a
           window around the first hit) and save the replay (.tsr) when the env closes.
  compare  pure: new trace vs the committed eval trace. Pipeline check = same decisions, same alive
           frames, same per-step movement actions (and every compared trace field identical).
  verify   `taisei --verify-replay` (m3_replay_gate.verify, unchanged): rc 0 and no desync line.
  tamper   one-key EV_PRESS swap (m3_replay_gate.tamper, unchanged): verify must then fail.
  render   play the .tsr in the patched game (gl33, Mesa llvmpipe, Xvfb, X11 SDL3) with the
           m5_frame_probe.c LD_PRELOAD probe; it logs the game's own frame counter, player position
           and projectile/laser counts on every presented frame and dumps back-buffer frames for a
           contiguous window around the first hit (also used for the clip).
  check    pure: T-74 rules restricted to what Stage 1 has (no lasers): a unique sim->game frame
           offset exists, equals 0, and under it every logged game frame reproduces the sim's player
           position (<= 1e-3 px) and projectile count; laser counts equal (0 = 0). Report-only: bullet
           pixel test on the stills (traced bullet centres vs random control points).
Accept (brief): .tsr > 44 B verifies rc 0; tamper desyncs; render check PASS; frames show the player
and bullets at the traced positions (overlays). Stop: <= 60 min, <= 50k decisions.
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

SEED = 42152
DEV = set(range(42152, 42168))
SEALED = set(range(43000, 43100))
DECISION_CAP = 50_000
VIEWPORT_X, VIEWPORT_Y, BASE_W = 40.0, 20.0, 800
# stills: sim logical frames relative to the first hit (post-step logical frame of the hit transition)
STILL_OFFSETS = (-60, -40, -25, -10, -3, 0, 15)
CLIP_BEFORE, CLIP_AFTER = 180, 60           # contiguous capture window for the clip (game frames)
BULLET_WINDOW = (-200, 70)                  # observer logs bullet centres in this window around the hit
AGENTS = {
    'e17_aux_oracle_48700': {
        'driver': 'e17',
        'checkpoint': 'research/rsi/evidence/e17_ppo_aux_oracle_20261130/aux_oracle_48700/model.pt',
        'committed_trace': 'research/rsi/evidence/e17_ppo_aux_oracle_20261130/aux_oracle_48700/eval_42152.trace.jsonl.gz',
        'committed_report': 'research/rsi/evidence/e17_ppo_aux_oracle_20261130/aux_oracle_48700/eval_42152.report.jsonl.gz',
        'ledger': 'T-20261128-112'},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_gz(path, rows):
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def committed_sha(rel):
    """sha256 of a committed evidence file from its directory's SHA256SUMS (fail closed)."""
    p = ROOT / rel
    d = p.parent
    while d != ROOT and not (d / 'SHA256SUMS').exists():
        d = d.parent
    rel_in = str(p.relative_to(d))
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        h, _, name = line.partition('  ')
        if name.strip().lstrip('./') == rel_in:
            return h
    raise SystemExit(f'{rel} not listed in {d}/SHA256SUMS')


# ------------------------------------------------------------------ pure helpers
def first_hit(trace):
    """(action_index, post logical frame) of the first alive -> not-alive transition, or None."""
    for r in trace:
        if r['pre']['alive'] and not r['post']['alive']:
            return r['action_index'], int(r['post']['logical_frame'])
    return None


def alive_frames(trace):
    return sum(bool(r['post']['alive']) for r in trace)


def compare(committed, new):
    """Pipeline check: identical decision count, alive frames, per-step movement actions, and rows."""
    n = min(len(committed), len(new))
    act_mismatch = [i for i in range(n) if committed[i]['movement_action'] != new[i]['movement_action']]
    row_mismatch = [i for i in range(n) if committed[i] != new[i]]
    return {'decisions_committed': len(committed), 'decisions_new': len(new),
            'alive_frames_committed': alive_frames(committed), 'alive_frames_new': alive_frames(new),
            'movement_action_mismatches': len(act_mismatch), 'first_action_mismatch': act_mismatch[:1],
            'row_mismatches': len(row_mismatch), 'first_row_mismatch': row_mismatch[:1],
            'pass': (len(committed) == len(new) and not act_mismatch
                     and alive_frames(committed) == alive_frames(new))}


def frame_offset(sim, game_log, tol=1e-3):
    """m5_laser_coverage.frame_offset (T-74 rule): the unique constant c under which every logged game
    frame reproduces the sim's player position and projectile count."""
    from m5_laser_coverage import frame_offset as f
    return f(sim, game_log, tol)


def still_frames(hit_lf):
    return [hit_lf + o for o in STILL_OFFSETS]


def clip_frames(hit_lf):
    return list(range(hit_lf - CLIP_BEFORE, hit_lf + CLIP_AFTER + 1))


def render_check(frames_rows, game_log, hit_lf, tol=1e-3):
    """Pure: T-74 mapping rules on Stage 1 (laser count must match too; it is 0 on Stage 1)."""
    sim = {r['logical_frame']: (r['player'][0], r['player'][1], r['projectile_count']) for r in frames_rows}
    lasers = {r['logical_frame']: r['laser_count'] for r in frames_rows}
    c, npairs = frame_offset(sim, game_log, tol)
    res = {'frame_offset_game_minus_sim': c, 'position_pairs_matched': npairs,
           'sim_frames_observed': len(sim), 'game_frames_logged': len({g['frames'] for g in game_log})}
    if c is None:
        res.update(pass_=False, failure='no unique constant sim->game frame offset reproduces positions')
        return res
    game = {}
    for g in game_log:
        game.setdefault(g['frames'], g)
    common = [f for f in sim if f + c in game]
    pos_bad = [f for f in common if abs(sim[f][0] - game[f + c]['x']) > tol or abs(sim[f][1] - game[f + c]['y']) > tol]
    proj_bad = [f for f in common if sim[f][2] != game[f + c]['projectiles']]
    las_bad = [f for f in common if lasers[f] != game[f + c]['lasers']]
    res.update(frames_compared=len(common), position_mismatches=len(pos_bad), projectile_mismatches=len(proj_bad),
               laser_count_mismatches=len(las_bad), max_laser_count_sim=max(lasers.values(), default=0),
               hit_logical_frame=hit_lf, hit_frame_logged_in_game=(hit_lf + c) in game,
               sim_frames_not_in_game=len(sim) - len(common))
    res['pass_'] = (c == 0 and not pos_bad and not proj_bad and not las_bad and len(common) >= 100
                    and res['hit_frame_logged_in_game'])
    return res


def bullet_pixel_test(img, w, h, bullets, scale, rng):
    """Report only: share of traced bullet centres whose neighbourhood (r = max(3, 0.5*max axis) px)
    differs from the frame's playfield median colour by >= 60 (max channel), vs 200 random points."""
    def px(x, y):
        i = (y * w + x) * 3
        return img[i], img[i + 1], img[i + 2]
    vals = []
    for yy in range(int(VIEWPORT_Y * scale), int((VIEWPORT_Y + 560) * scale), 3):
        for xx in range(int(VIEWPORT_X * scale), int((VIEWPORT_X + 480) * scale), 3):
            vals.append(px(xx, yy))
    med = tuple(sorted(v[k] for v in vals)[len(vals) // 2] for k in range(3))

    def hit(x, y, r):
        sx, sy = (x + VIEWPORT_X) * scale, (y + VIEWPORT_Y) * scale
        rr = r * scale
        for yy in range(int(sy - rr), int(sy + rr) + 1):
            for xx in range(int(sx - rr), int(sx + rr) + 1):
                if 0 <= xx < w and 0 <= yy < h and (xx - sx) ** 2 + (yy - sy) ** 2 <= rr * rr:
                    p = px(xx, yy)
                    if max(abs(p[k] - med[k]) for k in range(3)) >= 60:
                        return True
        return False
    inb = [b for b in bullets if 0 <= b[0] <= 480 and 0 <= b[1] <= 560]
    hits = sum(hit(b[0], b[1], max(3.0, 0.5 * b[2])) for b in inb)
    ctl = [(rng.uniform(0, 480), rng.uniform(0, 560)) for _ in range(200)]
    chits = sum(hit(x, y, 3.0) for x, y in ctl)
    return {'bullets_in_view': len(inb), 'bullet_hit_rate': hits / len(inb) if inb else None,
            'control_hit_rate': chits / 200, 'playfield_median_rgb': list(med)}


# ------------------------------------------------------------------ native child: record
def cmd_record(a):
    spec = AGENTS[a.agent]
    if a.seed not in DEV or a.seed in SEALED:
        sys.exit('development evaluation seeds only')
    ck = ROOT / spec['checkpoint']
    if sha256(ck) != committed_sha(spec['checkpoint']):
        sys.exit('checkpoint sha256 differs from the committed SHA256SUMS')
    from native_rl import torch_ppo
    committed = read_jsonl(ROOT / spec['committed_trace'])
    hit = first_hit(committed)
    lo, hi = (hit[1] + BULLET_WINDOW[0], hit[1] + BULLET_WINDOW[1]) if hit else (0, -1)
    out = pathlib.Path(a.out_prefix)
    rows = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def _observe(self, snapshot):
            st, arr = snapshot
            lf = int(st.logical_frame)
            rec = {'logical_frame': lf, 'player': [float(st.player.position.x), float(st.player.position.y)],
                   'projectile_count': int(st.projectile_count), 'laser_count': int(st.laser_count),
                   'alive': bool(st.player.alive)}
            if lo <= lf <= hi:
                rec['bullets'] = [[float(p.position.x), float(p.position.y),
                                   float(max(p.collision_size.x, p.collision_size.y))]
                                  for p in arr['projectiles'] if int(p.category) == 1]
            rows.append(rec)
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = SpyEnv
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, checkpoint=str(ck), seed=a.seed,
                            trace_out=str(out) + '.trace.jsonl.gz', report_out=str(out) + '.report.jsonl.gz')
    import e17_ppo_aux_oracle as drv
    drv.cmd_eval_episode(ns)
    write_gz(str(out) + '.frames.jsonl.gz', rows)


def cmd_compare(a):
    spec = AGENTS[a.agent]
    committed = read_jsonl(ROOT / spec['committed_trace'])
    new = read_jsonl(a.out_prefix + '.trace.jsonl.gz')
    res = compare(committed, new)
    res['committed_trace_sha256'] = sha256(ROOT / spec['committed_trace'])
    res['committed_report'] = read_jsonl(ROOT / spec['committed_report'])[0]
    res['new_report'] = read_jsonl(a.out_prefix + '.report.jsonl.gz')[0]
    res['first_hit'] = first_hit(new)
    print(json.dumps(res, sort_keys=True))


# ------------------------------------------------------------------ render (native game, not the sim)
def build_probe(a):
    """Compile m5_frame_probe.c with the compile flags of src/global.c from the game build."""
    cc = json.loads(pathlib.Path(a.compile_commands).read_text())
    ent = next(e for e in cc if e['file'].endswith('src/global.c'))
    args = shlex.split(ent['command']) if 'command' in ent else list(ent['arguments'])
    keep, skip = [], False
    for x in args[1:]:
        if skip:
            skip = False
            continue
        if x in ('-o', '-MF', '-MQ', '-MT', '-c'):
            skip = x != '-c'
            continue
        if x.startswith(('-MD', '-flto', '-W')) or x.endswith('global.c'):
            continue
        keep.append(x)
    cmd = [args[0]] + keep + ['-shared', '-fPIC', str(HERE / 'm5_frame_probe.c'), '-o', a.out, '-ldl', '-lm']
    p = subprocess.run(cmd, cwd=ent['directory'], capture_output=True, text=True)
    print(json.dumps({'rc': p.returncode, 'stderr_tail': p.stderr[-2000:], 'so_sha256': sha256(a.out) if p.returncode == 0 else None}))
    if p.returncode:
        sys.exit(1)


def cmd_render(a):
    out = pathlib.Path(a.render_dir)
    out.mkdir(parents=True, exist_ok=False)
    trace = read_jsonl(a.out_prefix + '.trace.jsonl.gz')
    hit = first_hit(trace)
    cap = sorted(set(clip_frames(hit[1])) | set(still_frames(hit[1])))
    nm = subprocess.run(['nm', a.taisei_exe], capture_output=True, text=True).stdout
    off = next(l.split()[0] for l in nm.splitlines() if l.split()[-1:] == ['global'] and l.split()[1] in 'BbDd')
    env = dict(os.environ, LD_LIBRARY_PATH=a.sdl_x11_libdir, LD_PRELOAD=a.probe, SDL_VIDEODRIVER='x11',
               SDL_AUDIODRIVER='dummy', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
               TAISEI_RES_PATH=a.resource_path, TAISEI_STORAGE_PATH=str(out / '.storage'),
               TAISEI_SIM_SKIP_DIALOG_WAITS='1', M5_GLOBAL_OFF='0x' + off, M5_LOG=str(out / 'probe.jsonl'),
               M5_OUT_DIR=str(out), M5_CAPTURE=','.join(map(str, cap)))
    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x960x24', a.taisei_exe, '--replay', a.out_prefix + '.tsr',
           '--width', '800', '--height', '600']
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
        rc, log = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, log = 'timeout', str(e)
    (out / 'game.log').write_text(log[-200000:])
    meta = {'hit_logical_frame': hit[1], 'hit_action_index': hit[0], 'still_frames_sim': still_frames(hit[1]),
            'captured_game_frames': [cap[0], cap[-1], len(cap)], 'returncode': rc, 'wall_s': round(time.time() - t0, 1),
            'global_symbol_offset': '0x' + off, 'command': shlex.join(cmd),
            'taisei_exe_sha256': sha256(a.taisei_exe), 'probe_so_sha256': sha256(a.probe),
            'sdl_x11_libdir': a.sdl_x11_libdir}
    (out / 'render_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(json.dumps(meta))


def read_ppm(path):
    data = pathlib.Path(path).read_bytes()
    parts = data.split(b'\n', 3)
    w, h = map(int, parts[1].split())
    return w, h, parts[3]


def cmd_check(a):
    """Pure (plus PIL for overlays): mapping check, stills + overlays, clip, report-only pixel test."""
    from PIL import Image, ImageDraw
    rdir = pathlib.Path(a.render_dir)
    meta = json.loads((rdir / 'render_meta.json').read_text())
    frames_rows = read_jsonl(a.out_prefix + '.frames.jsonl.gz')
    game_log = load_probe(rdir)
    hit_lf = meta['hit_logical_frame']
    res = render_check(frames_rows, game_log, hit_lf)
    c = res.get('frame_offset_game_minus_sim') or 0
    by_lf = {r['logical_frame']: r for r in frames_rows}
    rng = random.Random(42)
    res['stills'] = []
    for f in still_frames(hit_lf):
        ppm = rdir / f'frame_{f + c:06d}.ppm'
        if not ppm.exists():
            res['stills'].append({'sim_frame': f, 'captured': False})
            continue
        w, h, img = read_ppm(ppm)
        scale = w / BASE_W
        r = by_lf.get(f, {})
        im = Image.frombytes('RGB', (w, h), img)
        png = rdir / f'frame_{f + c:06d}_hit{f - hit_lf:+d}.png'
        im.save(png)
        ov = im.copy()
        d = ImageDraw.Draw(ov)
        bl = r.get('bullets', [])
        for bx, by, sz in bl:
            sx, sy, rr = (bx + VIEWPORT_X) * scale, (by + VIEWPORT_Y) * scale, max(3.0, 0.5 * sz) * scale
            d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], outline=(255, 0, 255))
        if r:
            px, py = (r['player'][0] + VIEWPORT_X) * scale, (r['player'][1] + VIEWPORT_Y) * scale
            d.ellipse([px - 8, py - 8, px + 8, py + 8], outline=(0, 255, 0), width=2)
            d.line([px - 12, py, px + 12, py], fill=(0, 255, 0))
            d.line([px, py - 12, px, py + 12], fill=(0, 255, 0))
        d.text((8, 8), f'sim lf {f} (hit{f - hit_lf:+d}) game frame {f + c}: green = traced player, '
                       f'magenta = traced enemy bullets', fill=(255, 255, 255))
        ovp = rdir / f'overlay_{f + c:06d}_hit{f - hit_lf:+d}.png'
        ov.save(ovp)
        pt = bullet_pixel_test(img, w, h, bl, scale, rng)
        res['stills'].append({'sim_frame': f, 'game_frame': f + c, 'offset_from_hit': f - hit_lf,
                              'ppm_sha256': sha256(ppm), 'png': png.name, 'overlay': ovp.name,
                              'player_xy': r.get('player'), 'alive': r.get('alive'),
                              'bullets_traced': len(bl), **pt})
    rates = [s['bullet_hit_rate'] for s in res['stills'] if s.get('bullet_hit_rate') is not None]
    ctl = [s['control_hit_rate'] for s in res['stills'] if s.get('control_hit_rate') is not None]
    res['bullet_pixel_test_report_only'] = {'mean_bullet_hit_rate': sum(rates) / len(rates) if rates else None,
                                            'mean_control_hit_rate': sum(ctl) / len(ctl) if ctl else None}
    # clip from the contiguous captured window (genuine back-buffer frames), 60 fps = game speed
    clip = [f for f in clip_frames(hit_lf) if (rdir / f'frame_{f + c:06d}.ppm').exists()]
    res['clip_frames_captured'] = len(clip)
    res['clip_frames_expected'] = len(clip_frames(hit_lf))
    if clip:
        lst = rdir / '.clip_list.txt'
        lst.write_text(''.join(f"file '{rdir / f'frame_{f + c:06d}.ppm'}'\nduration {1/60:.6f}\n" for f in clip))
        mp4 = rdir / 'first_hit_clip.mp4'
        p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst),
                            '-vf', 'fps=60', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                            '-pix_fmt', 'yuv420p', str(mp4)], capture_output=True, text=True)
        res['clip'] = {'file': mp4.name, 'rc': p.returncode, 'sim_frames': [clip[0], clip[-1]],
                       'sha256': sha256(mp4) if p.returncode == 0 else None}
    res['pass'] = bool(res.pop('pass_')) and all(s.get('captured', True) for s in res['stills'])
    (rdir / 'render_check.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'stills'}, sort_keys=True))


def load_probe(rdir):
    rdir = pathlib.Path(rdir)
    p = rdir / 'probe.jsonl'
    return [g for g in read_jsonl(p if p.exists() else rdir / 'probe.jsonl.gz') if 'frames' in g]


MAPPING_KEYS = ('frame_offset_game_minus_sim', 'position_pairs_matched', 'frames_compared', 'position_mismatches',
                'projectile_mismatches', 'laser_count_mismatches', 'hit_logical_frame', 'hit_frame_logged_in_game')


def recompute(evidence_dir):
    """Pure: re-derive the pipeline check and the render mapping check from committed files."""
    d = pathlib.Path(evidence_dir)
    res = json.loads((d / 'result.json').read_text())
    pre = str(d / res['agent'])
    committed = read_jsonl(ROOT / AGENTS[res['agent']]['committed_trace'])
    cmp_ = compare(committed, read_jsonl(pre + '.trace.jsonl.gz'))
    rc = render_check(read_jsonl(pre + '.frames.jsonl.gz'), load_probe(d / 'render'),
                      res['render_check']['hit_logical_frame'])
    ok = (all(cmp_[k] == res['pipeline_check'][k] for k in cmp_)
          and all(rc[k] == res['render_check'][k] for k in MAPPING_KEYS)
          and bool(rc['pass_']) == bool(res['render_check']['pass']))
    return {'recompute_identical': ok, 'pipeline_check': cmp_, 'render_mapping': {k: rc[k] for k in MAPPING_KEYS}}


def cmd_recompute(a):
    r = recompute(a.evidence_dir)
    print(json.dumps(r, sort_keys=True))
    if not r['recompute_identical']:
        sys.exit(1)


def cmd_verify(a):
    import m3_replay_gate
    m3_replay_gate.verify(a)


def cmd_tamper(a):
    import m3_replay_gate
    m3_replay_gate.tamper(a)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('record')
    r.add_argument('--library', required=True)
    r.add_argument('--resource-path', required=True)
    r.add_argument('--agent', choices=sorted(AGENTS), required=True)
    r.add_argument('--seed', type=int, default=SEED)
    r.add_argument('--out-prefix', required=True)
    c = sub.add_parser('compare')
    c.add_argument('--agent', choices=sorted(AGENTS), required=True)
    c.add_argument('--out-prefix', required=True)
    v = sub.add_parser('verify')
    v.add_argument('--exe', required=True)
    v.add_argument('--resource-path', required=True)
    v.add_argument('--tsr', required=True)
    v.add_argument('--log-out', required=True)
    t = sub.add_parser('tamper')
    t.add_argument('--tsr', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--min-frame', type=int, default=1000)
    b = sub.add_parser('build-probe')
    b.add_argument('--compile-commands', required=True)
    b.add_argument('--out', required=True)
    rr = sub.add_parser('render')
    rr.add_argument('--taisei-exe', required=True)
    rr.add_argument('--sdl-x11-libdir', required=True)
    rr.add_argument('--probe', required=True)
    rr.add_argument('--resource-path', required=True)
    rr.add_argument('--out-prefix', required=True)
    rr.add_argument('--render-dir', required=True)
    rr.add_argument('--timeout', type=int, default=1500)
    k = sub.add_parser('check')
    k.add_argument('--out-prefix', required=True)
    k.add_argument('--render-dir', required=True)
    q = sub.add_parser('recompute')
    q.add_argument('evidence_dir')
    a = p.parse_args(argv)
    if getattr(a, 'seed', SEED) in SEALED:
        sys.exit('sealed seed refused')
    {'record': cmd_record, 'compare': cmd_compare, 'verify': cmd_verify, 'tamper': cmd_tamper,
     'build-probe': build_probe, 'render': cmd_render, 'check': cmd_check,
     'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    main()
