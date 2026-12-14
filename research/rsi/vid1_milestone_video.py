#!/usr/bin/env python3
"""VID-1 (brief 2026-12-01-d rank 2; governance G4): milestone-1 video of E24-48500 on dev seed 42152.

Agent: the SEALED-1 milestone agent E24 research/rsi/evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_48500/
model.pt (sha256 c41c68ca...2fe8). Seed: dev 42152 = the lowest-numbered dev seed it clears (M54: won, 1 death).
Never fake or reconstruct footage: every video frame is a back buffer the genuine gl33 renderer presented while the
patched game played the replay (Mesa llvmpipe, Xvfb, X11 SDL3), read by the m5_frame_probe.c LD_PRELOAD probe in
M47's swap-indexed mode.

Steps (rendering evidence only; no competence claim beyond the committed M54 result):
  record   re-simulate the episode with the SEALED-1 agent child (sealed_eval._agent_episode = M54's Stage 1 eval
           path, dev seed 42152 via the check guard) and M46's read-only per-frame observer underneath it; saves the
           .tsr (won). Pipeline identity: trace / report / observer / laser rows == M54's committed s1_42152 rows.
  verify   `taisei --verify-replay` of the re-recorded .tsr (m3_replay_gate.verify): rc 0, no desync.
  tamper   one-key EV_PRESS swap (m3_replay_gate.tamper) must desync.
  render   play the re-recorded .tsr; swap-indexed capture of EVERY presented swap from the first stage frame
           (M5_CAPTURE_SWAPS=1, M5_SWAP_MAX=40000, tail 180). A watcher streams each completed PPM, in swap order,
           into ffmpeg (image2pipe, 60 fps, libx264 CRF 16 veryfast = the master, not committed), records its
           sha256 and deletes it, keeping only the PPMs of the still frames.
  check    pure: M47's mapping rule (unique sim->game offset 0; position / projectile / laser count equal on every
           logged frame; >= 100 frames; B and D logged) and, for every captured swap with a stage active, its
           global.frames is a simulated frame whose position equals the sim (offset 0 on every captured frame).
  encode   from the master: full-episode MP4 <= 30 MB and a 60-90 s highlight around the boss fight
           (highlight rule below); 3-5 decoded PNG stills (first death, boss appearance, defeat frame).
Highlight rule (fixed before rendering): end = D + 60 frames (1 s after the boss defeat), start = max(B - 60,
end - 5400) (<= 90 s); if a hit falls in [B, D] and before start, start = that hit - 60 and end = start + 5400.
If end - start < 3600 the window is extended backwards to 60 s.
Budget <= 0.05M simulator decisions (one re-simulation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m32_replay_render as m32  # noqa: E402
import m46_clear_render as m46  # noqa: E402
import m47_clear_swap_render as m47  # noqa: E402
import sealed_eval as se  # noqa: E402

TASK_ID = 'VID-1'
SEED = 42152
DECISION_CAP = 50_000
REF = se.AGENT_DEV_DIR / f's1_{SEED}'
SWAP_MAX = 40_000
SWAP_TAIL = 180
FULL_MAX_BYTES = 30 * 1024 * 1024
read_jsonl = m32.read_jsonl
write_gz = m32.write_gz
sha256 = m32.sha256


# ------------------------------------------------------------------ pure helpers
def hits(rows):
    rows = sorted(rows, key=lambda r: r['logical_frame'])
    return [{'frame': b['logical_frame'], 'last_alive_frame': a['logical_frame'], 'player': b['player'],
             'boss_active': b['boss']['active']} for a, b in zip(rows, rows[1:]) if a['alive'] and not b['alive']]


def highlight_window(ev, hit_frames, last_frame):
    end = min(ev['D'] + 60, last_frame)
    start = max(ev['B'] - 60, end - 5400)
    early = [h for h in hit_frames if ev['B'] <= h <= ev['D'] and h < start]
    if early:
        start = early[0] - 60
        end = min(start + 5400, last_frame)
    if end - start < 3600:
        start = max(1, end - 3600)
    return start, end


def captured_frame_check(probe, frames_rows, tol=1e-3):
    """Every captured swap with a stage active: its global.frames is a sim frame and the player position logged for
    that swap equals the sim's (offset 0)."""
    sim = {r['logical_frame']: r['player'] for r in frames_rows}
    pos = {g['swap']: g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g and 'swap_capture' not in g}
    caps = [g for g in probe if 'swap_capture' in g]
    staged = [g for g in caps if g['stage']]
    bad, not_sim = [], []
    for g in staged:
        f = g['frames']
        if f not in sim:
            not_sim.append(g['swap_capture'])
            continue
        lg = pos.get(g['swap_capture'])
        if lg is None or abs(lg['x'] - sim[f][0]) > tol or abs(lg['y'] - sim[f][1]) > tol:
            bad.append(g['swap_capture'])
    frames_seen = sorted({g['frames'] for g in staged})
    return {'captured_swaps': len(caps), 'captured_with_stage': len(staged), 'captured_frames_not_in_sim': len(not_sim),
            'captured_position_mismatches': len(bad), 'first_mismatch': bad[:3],
            'distinct_frames_captured': len(frames_seen),
            'sim_frames_never_captured': len(set(sim) - set(frames_seen)),
            'pass_': bool(staged) and not bad and len(not_sim) <= SWAP_TAIL + 5}


# ------------------------------------------------------------------ native child: record
def cmd_record(a):
    se.check_episode_seed(a.seed, False)
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    out = pathlib.Path(a.out_prefix)
    rows = []
    m54._install()           # TSKILL3 first (idempotent), then the observer on top of it
    base = torch_ppo.TaiseiEnv

    class Observer(base):    # read-only; sealed_eval's Spy subclasses this one (looked up at call time)
        def _observe(self, snapshot):
            st, arr = snapshot
            b = st.boss
            rows.append({'logical_frame': int(st.logical_frame),
                         'player': [float(st.player.position.x), float(st.player.position.y)],
                         'projectile_count': int(st.projectile_count), 'laser_count': int(st.laser_count),
                         'alive': bool(st.player.alive), 'stage_clear': int(st.stage_clear),
                         'episode_status': int(st.episode_status), 'deaths': int(st.deaths),
                         'boss': {k: (float(getattr(b, k)) if k in ('hp', 'max_hp') else int(getattr(b, k)))
                                  for k in m46.BOSS_KEYS}})
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            r = super().__exit__(*exc)
            write_gz(str(out) + '.frames.jsonl.gz', rows)
            return r

    torch_ppo.TaiseiEnv = Observer
    a.model = str(se.AGENT_MODEL)
    return se._agent_episode(a, SEED, out)


def cmd_compare(a):
    p = a.out_prefix
    res = {}
    for s in ('trace', 'report', 'obs', 'lasers'):
        x, y = read_jsonl(f'{p}.{s}.jsonl.gz'), read_jsonl(f'{REF}.{s}.jsonl.gz')
        res[f'{s}_rows'], res[f'{s}_ref_rows'], res[f'{s}_identical'] = len(x), len(y), x == y
        res[f'{s}_first_difference'] = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
    res['fatal_identical'] = (json.loads(pathlib.Path(f'{p}.fatal.json').read_text())
                              == json.loads(pathlib.Path(f'{REF}.fatal.json').read_text()))
    res['new_tsr_sha256'] = sha256(p + '.tsr')
    res['committed_tsr_sha256'] = sha256(f'{REF}.tsr')
    res['tsr_byte_identical_report_only'] = res['new_tsr_sha256'] == res['committed_tsr_sha256']
    rep = read_jsonl(p + '.report.jsonl.gz')[0]
    res['report'] = {k: rep[k] for k in ('frames', 'alive_frames', 'won', 'cleared', 'deaths', 'bombs_used', 'boss_damage')}
    rows = read_jsonl(p + '.frames.jsonl.gz')
    res['events'] = m46.events(rows)
    res['hits'] = hits(rows)
    res['highlight_window'] = list(highlight_window(res['events'], [h['frame'] for h in res['hits']],
                                                    res['events']['last_observed_frame']))
    res['pass'] = all(res[f'{s}_identical'] for s in ('trace', 'report', 'obs', 'lasers')) and res['fatal_identical']
    pathlib.Path(p + '.compare.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'trace_rows', 'tsr_byte_identical_report_only', 'events', 'hits',
                                          'highlight_window')}, sort_keys=True))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ render: genuine game + streaming encode
def _stream(rdir, ff, keep_frames, done_evt, log):
    """Feed swap_*.ppm to ffmpeg in swap order, each exactly once. A PPM is complete once the probe has logged its
    swap_capture record (written after fclose, flushed at the end of the swap) or the game has exited."""
    sums = open(rdir / 'swap_ppm_sha256.txt', 'w')
    probe_path = rdir / 'probe.jsonl'
    swap_frames, kept, done_names, fed, pos = {}, [], set(), 0, 0
    kept_frames = set()
    while True:
        finished = done_evt.is_set()
        with open(probe_path) as f:
            f.seek(pos)
            chunk = f.read()
        cut = chunk.rfind('\n') + 1
        pos += cut
        for line in chunk[:cut].splitlines():
            try:
                g = json.loads(line)
            except ValueError:
                continue
            if 'swap_capture' in g:
                swap_frames[g['swap_capture']] = (g['frames'], g['stage'])
        names = sorted(p.name for p in rdir.glob('swap_*.ppm') if p.name not in done_names)
        ready = [n for n in names if finished or int(n[5:12]) in swap_frames]
        # strictly in swap order: stop at the first file that is not ready yet
        if not finished:
            ok = []
            for n in names:
                if n not in ready:
                    break
                ok.append(n)
            ready = ok
        for n in ready:
            path = rdir / n
            data = path.read_bytes()
            ff.stdin.write(data)
            fed += 1
            done_names.add(n)
            s = int(n[5:12])
            sums.write(f'{hashlib.sha256(data).hexdigest()}  {n}\n')
            fr, stg = swap_frames.get(s, (None, None))
            if stg and fr in keep_frames and fr not in kept_frames:
                kept.append((s, fr))
                kept_frames.add(fr)
                continue
            path.unlink()
        if finished and not ready:
            break
        if not ready:
            time.sleep(0.05)
    sums.close()
    log['fed'] = fed
    log['kept'] = kept


def cmd_render(a):
    rdir = pathlib.Path(a.render_dir).resolve()
    rdir.mkdir(parents=True, exist_ok=False)
    cmpj = json.loads(pathlib.Path(a.out_prefix + '.compare.json').read_text())
    if not cmpj['pass']:
        sys.exit('pipeline identity failed; not rendering')
    ev = cmpj['events']
    keep = set()
    for h in cmpj['hits'][:1]:
        keep |= {h['last_alive_frame'], h['frame'] + 30}
    keep |= {ev['B'], ev['B'] + 60, ev['D'] - 10, ev['D']}
    tsr = pathlib.Path(a.out_prefix + '.tsr').resolve()
    nm = subprocess.run(['nm', a.taisei_exe], capture_output=True, text=True).stdout
    off = next(l.split()[0] for l in nm.splitlines() if l.split()[-1:] == ['global'] and l.split()[1] in 'BbDd')
    env = dict(os.environ, LD_LIBRARY_PATH=a.sdl_x11_libdir, LD_PRELOAD=a.probe, SDL_VIDEODRIVER='x11',
               SDL_AUDIODRIVER='dummy', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
               TAISEI_RES_PATH=a.resource_path, TAISEI_STORAGE_PATH=str(rdir / '.storage'),
               TAISEI_SIM_SKIP_DIALOG_WAITS='1', M5_GLOBAL_OFF='0x' + off, M5_LOG=str(rdir / 'probe.jsonl'),
               M5_OUT_DIR=str(rdir), M5_CAPTURE_SWAPS='1', M5_SWAP_TAIL=str(SWAP_TAIL), M5_SWAP_MAX=str(SWAP_MAX))
    for k in ('M5_EXIT_AFTER_CAPTURE', 'M5_SWAP_EXIT', 'M5_CAPTURE'):
        env.pop(k, None)
    master = rdir.parent / 'master_crf16.mp4'
    ffcmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', '60', '-c:v', 'ppm', '-i', '-',
             '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p', str(master)]
    ff = subprocess.Popen(ffcmd, stdin=subprocess.PIPE)
    (rdir / 'probe.jsonl').touch()
    done, log = threading.Event(), {}
    th = threading.Thread(target=_stream, args=(rdir, ff, keep, done, log))
    th.start()
    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x960x24', a.taisei_exe, '--replay', str(tsr),
           '--width', '800', '--height', '600']
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
        rc, glog = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, glog = 'timeout', str(e)
    done.set()
    th.join()
    ff.stdin.close()
    ffrc = ff.wait()
    (rdir / 'game.log').write_text(glog[-200000:])
    meta = {'events': ev, 'keep_frames': sorted(keep), 'returncode': rc, 'ffmpeg_rc': ffrc,
            'wall_s': round(time.time() - t0, 1), 'global_symbol_offset': '0x' + off, 'command': shlex.join(cmd),
            'master_ffmpeg': shlex.join(ffcmd), 'ppm_fed_to_master': log.get('fed'), 'kept_swaps': log.get('kept'),
            'tsr_sha256': sha256(tsr), 'taisei_exe_sha256': sha256(a.taisei_exe), 'probe_so_sha256': sha256(a.probe),
            'sdl_x11_libdir': a.sdl_x11_libdir, 'swap_max': SWAP_MAX, 'swap_tail': SWAP_TAIL,
            'master_sha256_not_committed': sha256(master) if ffrc == 0 else None}
    (rdir / 'render_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: meta[k] for k in ('returncode', 'ffmpeg_rc', 'wall_s', 'ppm_fed_to_master', 'kept_swaps')}))
    return 0 if rc == 0 and ffrc == 0 else 1


def _probe(d):
    return m46.load_probe_all(d)


def derive(d):
    d = pathlib.Path(d)
    rows = read_jsonl(d / 'resim' / f'{SEED}.frames.jsonl.gz')
    probe = _probe(d / 'render')
    ev = m46.events(rows)
    game_log = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g and 'swap_capture' not in g]
    mc = m47.mapping_check(rows, game_log, ev)
    cc = captured_frame_check(probe, rows)
    sw = m47.swap_analysis(probe, ev['D'], SWAP_TAIL, SWAP_MAX)
    return ev, mc, cc, sw


def _ffprobe(path):
    p = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration,size:stream=width,height,nb_frames,codec_name,r_frame_rate',
                        '-of', 'json', str(path)], capture_output=True, text=True)
    return json.loads(p.stdout) if p.returncode == 0 else {'error': p.stderr[-500:]}


def cmd_encode(a):
    """Full-episode MP4 (<= 30 MB) and the highlight from the master; stills from the kept PPMs."""
    from PIL import Image
    d = pathlib.Path(a.evidence_dir)
    rdir = d / 'render'
    vdir = pathlib.Path(a.video_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((rdir / 'render_meta.json').read_text())
    cmpj = json.loads((d / 'resim' / f'{SEED}.compare.json').read_text())
    master = pathlib.Path(a.master)
    probe = _probe(rdir)
    caps = [g for g in probe if 'swap_capture' in g]
    res = {'master': _ffprobe(master)}
    full = vdir / 'e24_48500_s1_42152_full.mp4'
    tries = [('640x480', 26), ('640x480', 30), ('480x360', 30), ('480x360', 34)]
    for scale, crf in tries:
        cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(master), '-vf', f'scale={scale.replace("x", ":")}:flags=lanczos',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
               str(full)]
        rc = subprocess.run(cmd).returncode
        if rc == 0 and full.stat().st_size <= FULL_MAX_BYTES:
            res['full'] = {'file': full.name, 'command': shlex.join(cmd), 'bytes': full.stat().st_size,
                           'sha256': sha256(full), 'probe': _ffprobe(full)}
            break
    s0, s1 = cmpj['highlight_window']
    idx = [i for i, g in enumerate(caps) if g['stage'] and s0 <= g['frames'] <= s1]
    i0, i1 = idx[0], idx[-1]
    hl = vdir / 'e24_48500_s1_42152_boss_highlight.mp4'
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(master), '-vf',
           f'select=between(n\\,{i0}\\,{i1}),setpts=N/60/TB,scale=640:480:flags=lanczos', '-an', '-c:v', 'libx264',
           '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(hl)]
    rc = subprocess.run(cmd).returncode
    res['highlight'] = {'file': hl.name, 'rc': rc, 'sim_frames': [s0, s1], 'master_frame_index': [i0, i1],
                        'swaps': [caps[i0]['swap_capture'], caps[i1]['swap_capture']], 'command': shlex.join(cmd),
                        'bytes': hl.stat().st_size if rc == 0 else None, 'sha256': sha256(hl) if rc == 0 else None,
                        'probe': _ffprobe(hl) if rc == 0 else None}
    labels = {}
    ev = meta['events']
    for h in cmpj['hits'][:1]:
        labels[h['last_alive_frame']] = 'first_death_last_alive'
        labels[h['frame'] + 30] = 'first_death_plus30'
    labels.update({ev['B']: 'boss_appearance', ev['B'] + 60: 'boss_appearance_plus60', ev['D'] - 10: 'defeat_minus10',
                   ev['D']: 'defeat_spell_card_captured'})
    stills = []
    for s, fr in meta['kept_swaps']:
        ppm = rdir / f'swap_{s:07d}.ppm'
        if not ppm.exists():
            continue
        w, h, img = m32.read_ppm(ppm)
        name = f'still_f{fr:06d}_{labels.get(fr, "frame")}.png'
        Image.frombytes('RGB', (w, h), img).save(vdir / name)
        stills.append({'swap': s, 'frames': fr, 'label': labels.get(fr), 'png': name, 'ppm_sha256': sha256(ppm),
                       'png_sha256': sha256(vdir / name), 'mean_pixel': round(sum(img) / len(img), 2)})
    res['stills'] = stills
    (d / 'encode.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'full': res.get('full', {}).get('bytes'), 'highlight': res['highlight'].get('bytes'),
                      'stills': [s['png'] for s in stills]}))
    return 0 if 'full' in res and rc == 0 else 1


def cmd_finalize(a):
    d = pathlib.Path(a.evidence_dir)
    ev, mc, cc, sw = derive(d)
    cmpj = json.loads((d / 'resim' / f'{SEED}.compare.json').read_text())
    vc = json.loads((d / 'verify' / 'verify.json').read_text())
    vt = json.loads((d / 'verify' / 'verify_tampered.json').read_text())
    enc = json.loads((d / 'encode.json').read_text())
    meta = json.loads((d / 'render' / 'render_meta.json').read_text())
    acc = {'pipeline_identity': bool(cmpj['pass']), 'verify_rc0': bool(vc['pass']),
           'tamper_desyncs': vt['returncode'] != 0 or bool(vt['desync_lines']),
           'mapping_offset0': bool(mc.get('pass_')), 'captured_frames_offset0': bool(cc['pass_']),
           'render_rc0': meta['returncode'] == 0 and meta['ffmpeg_rc'] == 0,
           'full_mp4_le_30MB': bool(enc.get('full')) and enc['full']['bytes'] <= FULL_MAX_BYTES,
           'highlight_60_90s': enc['highlight']['rc'] == 0 and 3600 <= (enc['highlight']['master_frame_index'][1]
                                                                       - enc['highlight']['master_frame_index'][0] + 1) <= 5401}
    acc['pass'] = all(acc.values())
    res = {'task': TASK_ID, 'agent': {'model': str(se.AGENT_MODEL.relative_to(ROOT)), 'sha256': se.AGENT_SHA256},
           'seed': SEED, 'events': ev, 'pipeline_identity': {k: v for k, v in cmpj.items() if k not in ('events',)},
           'verify': vc, 'verify_tampered': vt, 'mapping': {k: v for k, v in mc.items() if k != 'pass_'} | {'pass': bool(mc.get('pass_'))},
           'captured_frame_check': {k: v for k, v in cc.items() if k != 'pass_'} | {'pass': bool(cc['pass_'])},
           'swap_capture': {k: sw.get(k) for k in ('swap_captures', 'first_swap_captured', 'last_swap_captured', 'contiguous',
                                                   'tail_exhausted', 'cap_hit', 'last_swap_logged', 'swap_of_last_frames_change')},
           'render_meta': {k: v for k, v in meta.items() if k != 'events'}, 'encode': enc, 'acceptance': acc,
           'decisions': {'resim': cmpj['trace_rows'], 'hard_stop': DECISION_CAP}}
    (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(acc))
    return 0 if acc['pass'] else 1


def cmd_recompute(a):
    d = pathlib.Path(a.evidence_dir)
    res = json.loads((d / 'result.json').read_text())
    ev, mc, cc, sw = derive(d)
    ok = (ev == res['events'] and bool(mc.get('pass_')) == res['mapping']['pass']
          and all(mc[k] == res['mapping'][k] for k in mc if k != 'pass_')
          and all(cc[k] == res['captured_frame_check'][k] for k in cc if k != 'pass_'))
    print(json.dumps({'recompute_identical': ok}))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('record')
    r.add_argument('--library', required=True); r.add_argument('--resource-path', required=True)
    r.add_argument('--seed', type=int, default=SEED); r.add_argument('--out-prefix', required=True)
    c = sub.add_parser('compare'); c.add_argument('--out-prefix', required=True)
    v = sub.add_parser('verify')
    for k in ('--exe', '--resource-path', '--tsr', '--log-out'):
        v.add_argument(k, required=True)
    t = sub.add_parser('tamper'); t.add_argument('--tsr', required=True); t.add_argument('--out', required=True)
    t.add_argument('--min-frame', type=int, default=1000)
    b = sub.add_parser('build-probe'); b.add_argument('--compile-commands', required=True); b.add_argument('--out', required=True)
    rr = sub.add_parser('render')
    for k in ('--taisei-exe', '--sdl-x11-libdir', '--probe', '--resource-path', '--out-prefix', '--render-dir'):
        rr.add_argument(k, required=True)
    rr.add_argument('--timeout', type=int, default=6000)
    e = sub.add_parser('encode'); e.add_argument('evidence_dir'); e.add_argument('--master', required=True)
    e.add_argument('--video-dir', required=True)
    for name in ('finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    fn = {'record': cmd_record, 'compare': cmd_compare, 'verify': m46.cmd_verify, 'tamper': m46.cmd_tamper,
          'build-probe': m32.build_probe, 'render': cmd_render, 'encode': cmd_encode, 'finalize': cmd_finalize,
          'recompute': cmd_recompute}[a.mode]
    rc = fn(a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == '__main__':
    main()
