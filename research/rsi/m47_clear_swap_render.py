#!/usr/bin/env python3
"""M47: re-render the first Stage 1 clear with a swap-indexed capture (brief 2026-11-30-f, task M47).

Why: M46 (T-20261128-149) was NOT MET only because its capture rule keyed every capture on the game's
`global.frames`, which freezes at 12561 for the last 15 presented swaps, so the end of playback (where a
stage-clear screen would be drawn) was never captured.

Episode, build and protocol = M46: the committed
research/rsi/evidence/m37_teacher_policy_20261130/eval/s1_m3/42160.tsr (v3-m3 teacher policy, Stage 1 Easy,
Reimu A, dev seed 42160; committed report: 0 deaths, won = cleared = true, 12,575 frames). A teacher
(handcrafted policy), not a learned agent. Rendering is evidence of gameplay only.

Steps (M46's own code where unchanged; one native process per episode):
  record    m46.cmd_record (unchanged): re-simulate through M37's episode child with the read-only observer.
  compare   m46.compare (unchanged): pipeline identity vs the committed M37 trace/report; events B / D / C.
  verify    `taisei --verify-replay` on the COMMITTED .tsr (m3_replay_gate.verify, unchanged).
  tamper    one-key EV_PRESS swap of the committed .tsr (m3_replay_gate.tamper, unchanged): must desync.
  render    play the committed .tsr in the patched game (gl33, Mesa llvmpipe, Xvfb, X11 SDL3) with the
            m5_frame_probe.c LD_PRELOAD probe. Frame-keyed capture list = M46's list (unchanged rule,
            m46.capture_frames). NEW (opt-in probe mode): M5_CAPTURE_SWAPS = D (12451): from the first
            swap with a stage active and global.frames >= D, EVERY presented swap is captured as
            swap_<swap>.ppm until SWAP_TAIL = 180 swaps have passed since the last change of
            global.frames (cap SWAP_MAX = 600 captures). Playback is not cut short (M5_SWAP_EXIT unset); the
            game ends playback itself, or the job timeout ends it.
  check     pure (+PIL for PNGs): (a) M46's mapping rules (unique sim->game offset = 0, every logged game
            frame reproduces the sim's position <= 1e-3 px, projectile count and laser count; >= 100 frames;
            B and D logged by the game); C logged is reported, not required (M46 showed global.frames
            freezes 15 frames before the sim's WON frame). (b) swap capture: >= 5 swap captures carrying
            global.frames >= D; contiguous swap indices from the first swap capture to the end (no gap);
            END COVERED = the last swap the probe logged is captured, or the tail was exhausted (then the
            game kept presenting the same counter for > 180 swaps); every swap after the last
            global.frames change up to the end is captured. (c) frame-keyed regression: the set of
            frame-keyed captures equals M46's committed set (597 frames); pixel identity of those PPMs vs
            M46's committed sha256 list is REPORT ONLY (different session build).
Accept (preregistered): verify rc 0; tamper desyncs; pipeline identity; (a); (b); (c) set identity.
Then, by visual inspection of the committed PNGs of the final swaps (stated in the README, no OCR), the
outcome is named CLEAR_SCREEN_SHOWN (a stage-clear / results screen is visible) or, per the brief,
"clear confirmed by the boss-defeat frame + the sim's WON status; results screen not drawn in replay
mode" (CLEAR_SCREEN_NOT_DRAWN). No input is faked.
Stop: <= 0.05M decisions, <= 60 min.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m32_replay_render as m32  # noqa: E402  (pure helpers)
import m46_clear_render as m46  # noqa: E402  (pure helpers + record / verify / tamper, unchanged)

SEED = m46.SEED
DECISION_CAP = 50_000
COMMITTED = m46.COMMITTED
M46_DIR = 'research/rsi/evidence/m46_clear_render_20261130'
SWAP_TAIL = 180
SWAP_MAX = 600
MIN_SWAPS_AFTER_D = 5

sha256 = m32.sha256
read_jsonl = m32.read_jsonl


# ------------------------------------------------------------------ pure helpers
def m46_frame_keyed_set(path=None):
    """Frames M46 captured (frame-keyed), from its committed sha256 list `<sha>  frame_XXXXXX.ppm`."""
    p = pathlib.Path(path or ROOT / M46_DIR / 'render' / 'captured_ppm_sha256.txt')
    out = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        sha, name = line.split()
        out[int(name.split('_')[1].split('.')[0])] = sha
    return out


def swap_analysis(probe, d_frame, swap_tail=SWAP_TAIL, swap_max=SWAP_MAX):
    """(b) of the module docstring, from the probe log records (pure)."""
    caps = [g for g in probe if 'swap_capture' in g]
    logged_swaps = sorted({g['swap'] for g in probe if 'swap' in g})
    done = next((g for g in probe if 'swap_capture_done' in g), None)
    res = {'swap_captures': len(caps), 'swaps_logged': len(logged_swaps),
           'last_swap_logged': logged_swaps[-1] if logged_swaps else None,
           'tail_exhausted': done is not None and done['swaps_since_frames_change'] > swap_tail,
           'cap_hit': done is not None and done['captures'] >= swap_max,
           'done_record': done}
    if not caps:
        res.update(pass_=False, failure='no swap captures')
        return res
    idx = [g['swap_capture'] for g in caps]
    res['first_swap_captured'], res['last_swap_captured'] = idx[0], idx[-1]
    res['contiguous'] = idx == list(range(idx[0], idx[-1] + 1))
    res['captures_with_frames_ge_D'] = sum(1 for g in caps if g['stage'] and g['frames'] >= d_frame)
    # stage-active swaps: global.frames per swap, last change of the counter
    stage_rows = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g]
    last_change = None
    prev = None
    for g in stage_rows:
        if prev is not None and g['frames'] != prev:
            last_change = g['swap']
        prev = g['frames']
    res['last_frames_value'] = stage_rows[-1]['frames'] if stage_rows else None
    res['swap_of_last_frames_change'] = last_change
    res['swaps_after_last_change_logged'] = (res['last_swap_logged'] - last_change) if last_change else None
    cap_set = set(idx)
    after = [s for s in logged_swaps if last_change is not None and s >= last_change]
    res['swaps_after_last_change_captured'] = sum(1 for s in after if s in cap_set)
    res['end_covered'] = bool(res['last_swap_logged'] in cap_set or res['tail_exhausted'])
    res['all_after_last_change_captured'] = bool(after) and (
        all(s in cap_set for s in after) or (res['tail_exhausted'] and
                                             all(s in cap_set for s in after if s - last_change <= swap_tail)))
    res['frozen_tail'] = [{'swap': g['swap_capture'], 'frames': g['frames'], 'stage': g['stage'],
                           'swaps_since_frames_change': g['swaps_since_frames_change']}
                          for g in caps if last_change is not None and g['swap_capture'] >= last_change]
    res['stage_inactive_swaps_logged'] = sum(1 for g in probe if 'swap' in g and g.get('stage') == 0
                                             and 'swap_capture' not in g)
    res['pass_'] = (res['contiguous'] and res['captures_with_frames_ge_D'] >= MIN_SWAPS_AFTER_D
                    and res['end_covered'] and res['all_after_last_change_captured'] and not res['cap_hit'])
    return res


def frame_keyed_regression(probe, m46_set, ppm_sha=None):
    """(c): set of frame-keyed captures == M46's committed set; pixel identity report-only."""
    caps = sorted({g['capture'] for g in probe if 'capture' in g})
    res = {'frame_keyed_captures': len(caps), 'm46_frame_keyed_captures': len(m46_set),
           'set_identical': caps == sorted(m46_set),
           'only_here': sorted(set(caps) - set(m46_set))[:10], 'only_m46': sorted(set(m46_set) - set(caps))[:10]}
    if ppm_sha is not None:
        same = [f for f in caps if ppm_sha.get(f) == m46_set.get(f)]
        res['pixel_identical_report_only'] = len(same)
        res['pixel_compared_report_only'] = len([f for f in caps if f in ppm_sha and f in m46_set])
    return res


def acceptance(cmpj, verify_c, verify_t, mapping, swaps, regression):
    a = {'pipeline_identity': bool(cmpj['pass']),
         'verify_rc0': bool(verify_c['pass']),
         'tamper_desyncs': verify_t['returncode'] != 0 or bool(verify_t['desync_lines']),
         'mapping_offset0_B_D_logged': bool(mapping['pass_']),
         'swap_capture_covers_end': bool(swaps['pass_']),
         'frame_keyed_regression_set_identical': bool(regression['set_identical'])}
    a['pass'] = all(a.values())
    return a


def mapping_check(frames_rows, game_log, ev, tol=1e-3):
    """M46's mapping check with C reported but not required (module docstring (a))."""
    mc = m46.mapping_check(frames_rows, game_log, ev, tol)
    if mc.get('frame_offset_game_minus_sim') is None:
        return mc
    logged = mc['events_logged_in_game']
    mc['pass_'] = (mc['frame_offset_game_minus_sim'] == 0 and mc['position_mismatches'] == 0
                   and mc['projectile_mismatches'] == 0 and mc['laser_count_mismatches'] == 0
                   and mc['frames_compared'] >= 100 and logged['B'] and logged['D'])
    return mc


# ------------------------------------------------------------------ render (native game, not the sim)
def cmd_render(a):
    out = pathlib.Path(a.render_dir)
    out.mkdir(parents=True, exist_ok=False)
    ev = m46.events(read_jsonl(a.out_prefix + '.frames.jsonl.gz'))
    cap = m46.capture_frames(ev)['all']
    nm = subprocess.run(['nm', a.taisei_exe], capture_output=True, text=True).stdout
    off = next(l.split()[0] for l in nm.splitlines() if l.split()[-1:] == ['global'] and l.split()[1] in 'BbDd')
    env = dict(os.environ, LD_LIBRARY_PATH=a.sdl_x11_libdir, LD_PRELOAD=a.probe, SDL_VIDEODRIVER='x11',
               SDL_AUDIODRIVER='dummy', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
               TAISEI_RES_PATH=a.resource_path, TAISEI_STORAGE_PATH=str(out / '.storage'),
               TAISEI_SIM_SKIP_DIALOG_WAITS='1', M5_GLOBAL_OFF='0x' + off, M5_LOG=str(out / 'probe.jsonl'),
               M5_OUT_DIR=str(out), M5_CAPTURE=','.join(map(str, cap)),
               M5_CAPTURE_SWAPS=str(ev['D']), M5_SWAP_TAIL=str(SWAP_TAIL), M5_SWAP_MAX=str(SWAP_MAX))
    env.pop('M5_EXIT_AFTER_CAPTURE', None)
    env.pop('M5_SWAP_EXIT', None)
    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x960x24', a.taisei_exe, '--replay', str(ROOT / COMMITTED['tsr']),
           '--width', '800', '--height', '600']
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
        rc, log = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, log = 'timeout', str(e)
    (out / 'game.log').write_text(log[-200000:])
    meta = {'events': ev, 'frame_keyed_requested': len(cap), 'swap_capture_from_frame': ev['D'],
            'swap_tail': SWAP_TAIL, 'swap_max': SWAP_MAX, 'returncode': rc,
            'wall_s': round(time.time() - t0, 1), 'global_symbol_offset': '0x' + off,
            'command': shlex.join(cmd), 'tsr_sha256': sha256(ROOT / COMMITTED['tsr']),
            'taisei_exe_sha256': sha256(a.taisei_exe), 'probe_so_sha256': sha256(a.probe),
            'sdl_x11_libdir': a.sdl_x11_libdir}
    (out / 'render_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(json.dumps(meta))


def _png(rdir, ppm, name, Image):
    w, h, img = m32.read_ppm(ppm)
    im = Image.frombytes('RGB', (w, h), img)
    im.save(rdir / name)
    return im


def cmd_check(a):
    from PIL import Image, ImageDraw
    rdir = pathlib.Path(a.render_dir)
    meta = json.loads((rdir / 'render_meta.json').read_text())
    frames_rows = read_jsonl(a.out_prefix + '.frames.jsonl.gz')
    ev = m46.events(frames_rows)
    if ev != meta['events']:
        sys.exit('events differ from render_meta')
    probe = m46.load_probe_all(rdir)
    game_log = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g]
    res = {'events': ev, 'mapping': mapping_check(frames_rows, game_log, ev)}
    res['swaps'] = swap_analysis(probe, ev['D'])
    m46_set = m46_frame_keyed_set()
    ppm_sha = {g['capture']: sha256(rdir / f"frame_{g['capture']:06d}.ppm") for g in probe if 'capture' in g
               and (rdir / f"frame_{g['capture']:06d}.ppm").exists()}
    res['frame_keyed_regression'] = frame_keyed_regression(probe, m46_set, ppm_sha)
    (rdir / 'captured_ppm_sha256.txt').write_text(''.join(f'{ppm_sha[f]}  frame_{f:06d}.ppm\n' for f in sorted(ppm_sha)))
    swap_caps = [g for g in probe if 'swap_capture' in g]
    swap_sha = {}
    for g in swap_caps:
        ppm = rdir / f"swap_{g['swap_capture']:07d}.ppm"
        if ppm.exists():
            swap_sha[g['swap_capture']] = sha256(ppm)
    (rdir / 'swap_ppm_sha256.txt').write_text(''.join(f'{swap_sha[s]}  swap_{s:07d}.ppm\n' for s in sorted(swap_sha)))
    # PNGs: first 6 swap captures (>= D), every swap from the last frames change on, every 15th otherwise
    last_change = res['swaps'].get('swap_of_last_frames_change')
    first = [g['swap_capture'] for g in swap_caps[:6]]
    keep = []
    for g in swap_caps:
        s = g['swap_capture']
        if s in first or (last_change is not None and s >= last_change - 2) or (s - swap_caps[0]['swap_capture']) % 15 == 0:
            keep.append(g)
    pngs = []
    by_lf = {r['logical_frame']: r for r in frames_rows}
    for g in keep:
        s = g['swap_capture']
        ppm = rdir / f'swap_{s:07d}.ppm'
        if not ppm.exists():
            continue
        name = f"swap_{s:07d}_f{g['frames']:06d}{'' if g['stage'] else '_nostage'}.png"
        im = _png(rdir, ppm, name, Image)
        rec = {'swap': s, 'frames': g['frames'], 'stage': g['stage'], 'png': name, 'ppm_sha256': swap_sha.get(s),
               'swaps_since_frames_change': g['swaps_since_frames_change']}
        r = by_lf.get(g['frames'])
        if r and g['stage']:
            ov = im.copy()
            d = ImageDraw.Draw(ov)
            scale = im.size[0] / m32.BASE_W
            px, py = (r['player'][0] + m32.VIEWPORT_X) * scale, (r['player'][1] + m32.VIEWPORT_Y) * scale
            d.ellipse([px - 8, py - 8, px + 8, py + 8], outline=(0, 255, 0), width=2)
            d.text((8, 8), f"swap {s}, global.frames {g['frames']} = sim lf: green = traced player position",
                   fill=(255, 255, 255))
            ovn = f"overlay_swap_{s:07d}_f{g['frames']:06d}.png"
            ov.save(rdir / ovn)
            rec['overlay'] = ovn
        pngs.append(rec)
    res['swap_pngs'] = pngs
    # clip of every captured swap (60 fps)
    if swap_caps:
        lst = rdir / '.swap_clip_list.txt'
        lst.write_text(''.join(f"file '{rdir / f'swap_{s:07d}.ppm'}'\nduration {1/60:.6f}\n" for s in sorted(swap_sha)))
        mp4 = rdir / 'swap_tail_clip.mp4'
        p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst),
                            '-vf', 'fps=60', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                            '-pix_fmt', 'yuv420p', str(mp4)], capture_output=True, text=True)
        res['clip'] = {'file': mp4.name, 'rc': p.returncode, 'swaps': [min(swap_sha), max(swap_sha)],
                       'frames': len(swap_sha), 'seconds': round(len(swap_sha) / 60, 2),
                       'sha256': sha256(mp4) if p.returncode == 0 else None}
    (rdir / 'render_check.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'mapping_pass': res['mapping']['pass_'], 'swaps_pass': res['swaps']['pass_'],
                      'regression_set_identical': res['frame_keyed_regression']['set_identical'],
                      'swap_captures': res['swaps']['swap_captures'],
                      'last_change': last_change, 'last_swap_logged': res['swaps']['last_swap_logged']}))


# ------------------------------------------------------------------ aggregate / recompute (pure)
def _load(d):
    d = pathlib.Path(d)
    cmpj = json.loads((d / 'resim' / '42160.compare.json').read_text())
    vc = json.loads((d / 'verify' / 'verify_committed.json').read_text())
    vt = json.loads((d / 'verify' / 'verify_tampered.json').read_text())
    probe = m46.load_probe_all(d / 'render')
    rows = read_jsonl(d / 'resim' / '42160.frames.jsonl.gz')
    return cmpj, vc, vt, probe, rows


def derive(d):
    d = pathlib.Path(d)
    cmpj, vc, vt, probe, rows = _load(d)
    ev = m46.events(rows)
    game_log = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g]
    mc = mapping_check(rows, game_log, ev)
    sw = swap_analysis(probe, ev['D'])
    reg = frame_keyed_regression(probe, m46_frame_keyed_set())
    return ev, mc, sw, reg, acceptance(cmpj, vc, vt, mc, sw, reg)


MAPPING_KEYS = m46.MAPPING_KEYS
SWAP_KEYS = ('swap_captures', 'first_swap_captured', 'last_swap_captured', 'contiguous', 'captures_with_frames_ge_D',
             'last_frames_value', 'swap_of_last_frames_change', 'last_swap_logged', 'end_covered',
             'all_after_last_change_captured', 'tail_exhausted', 'cap_hit', 'swaps_after_last_change_captured')


def cmd_finalize(a):
    d = pathlib.Path(a.evidence_dir)
    cmpj, vc, vt, probe, rows = _load(d)
    ev, mc, sw, reg, acc = derive(d)
    rc = json.loads((d / 'render' / 'render_check.json').read_text())
    meta = json.loads((d / 'render' / 'render_meta.json').read_text())
    res = {'task': 'M47', 'episode': COMMITTED, 'seed': SEED, 'events': ev,
           'pipeline_identity': {k: cmpj[k] for k in ('pass', 'row_mismatches', 'movement_action_mismatches',
                                                      'report_identical', 'decisions_new', 'alive_frames_new',
                                                      'committed_sha256_match_manifest', 'new_tsr_sha256',
                                                      'tsr_byte_identical_report_only', 'lasercount_identical')},
           'verify_committed': vc, 'verify_tampered': vt,
           'tamper': json.loads((d / 'verify' / 'tamper.json').read_text()),
           'render_meta': {k: meta[k] for k in meta if k != 'events'},
           'mapping': {k: mc[k] for k in MAPPING_KEYS if k in mc} | {'pass': bool(mc['pass_'])},
           'swap_capture': {k: sw.get(k) for k in SWAP_KEYS} | {'pass': bool(sw['pass_']),
                                                                'frozen_tail': sw.get('frozen_tail'),
                                                                'stage_inactive_swaps_logged': sw.get('stage_inactive_swaps_logged')},
           'frame_keyed_regression': rc['frame_keyed_regression'],
           'swap_pngs': rc.get('swap_pngs'), 'clip': rc.get('clip'),
           'acceptance': acc,
           'outcome': a.outcome, 'outcome_frames': a.outcome_swaps, 'outcome_note': a.note,
           'decisions': {'resim': cmpj['decisions_new'], 'hard_stop': DECISION_CAP}}
    (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(acc))


def recompute(evidence_dir):
    d = pathlib.Path(evidence_dir)
    res = json.loads((d / 'result.json').read_text())
    ev, mc, sw, reg, acc = derive(d)
    ok = (ev == res['events'] and acc == res['acceptance']
          and all(mc[k] == res['mapping'][k] for k in MAPPING_KEYS if k in mc)
          and all(sw.get(k) == res['swap_capture'][k] for k in SWAP_KEYS)
          and reg['set_identical'] == res['frame_keyed_regression']['set_identical'])
    return {'recompute_identical': ok, 'acceptance': acc}


def cmd_recompute(a):
    r = recompute(a.evidence_dir)
    print(json.dumps(r, sort_keys=True))
    if not r['recompute_identical']:
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    rr = sub.add_parser('render')
    rr.add_argument('--taisei-exe', required=True)
    rr.add_argument('--sdl-x11-libdir', required=True)
    rr.add_argument('--probe', required=True)
    rr.add_argument('--resource-path', required=True)
    rr.add_argument('--out-prefix', required=True)
    rr.add_argument('--render-dir', required=True)
    rr.add_argument('--timeout', type=int, default=2400)
    k = sub.add_parser('check')
    k.add_argument('--out-prefix', required=True)
    k.add_argument('--render-dir', required=True)
    q = sub.add_parser('recompute')
    q.add_argument('evidence_dir')
    fz = sub.add_parser('finalize')
    fz.add_argument('evidence_dir')
    fz.add_argument('--outcome', choices=('CLEAR_SCREEN_SHOWN', 'CLEAR_SCREEN_NOT_DRAWN', 'NOT_MET'), required=True)
    fz.add_argument('--outcome-swaps', type=int, nargs='*', default=[])
    fz.add_argument('--note', default='')
    a = p.parse_args(argv)
    {'render': cmd_render, 'check': cmd_check, 'recompute': cmd_recompute, 'finalize': cmd_finalize}[a.mode](a)


if __name__ == '__main__':
    main()
