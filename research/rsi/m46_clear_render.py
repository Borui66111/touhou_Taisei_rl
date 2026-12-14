#!/usr/bin/env python3
"""M46: replay + render gate for the project's first Stage 1 clear (brief 2026-11-30-e, task M46).

Episode (fixed a priori by the brief): the committed
research/rsi/evidence/m37_teacher_policy_20261130/eval/s1_m3/42160.tsr (v3-m3 teacher policy, Stage 1 Easy,
Reimu A, dev seed 42160, 20k cap; committed report: 0 deaths, won = cleared = true, 12,575 frames).
This is a teacher (handcrafted policy), not a learned agent. Rendering is evidence of gameplay only.

Steps (one native process per episode; Taisei cannot re-initialise in-process):
  record   re-simulate the episode through M37's own episode child (m37_teacher_policy.cmd_episode,
           unchanged: same planner, EnvConfig and torch_ppo.evaluate path) with a read-only observer
           underneath it that logs, per observation, the logical frame, player position, projectile and
           laser counts, alive flag, stage_clear / episode_status and the boss fields (active,
           phase_index, phase_type, hp, max_hp, attack_id, spell_id, phase_start/end_frame).
  compare  pure: pipeline identity = new trace vs the committed trace (same decision count, alive frames,
           per-step movement actions, every row identical) AND new report == committed report
           (frames, deaths, won, cleared, digest ...). Report only: is the re-recorded .tsr byte-identical
           to the committed one?
  events   pure, from the observer rows: boss segments = maximal runs of consecutive observed frames with
           boss.active = 1. The stage boss = the LAST segment. B = boss-phase start = the first frame of
           the last segment with phase_index >= 0 and max_hp > 0 (first frame an attack with HP is
           current). D = boss defeat = the first frame after the last segment (boss gone for the rest of
           the episode). C = stage-clear frame = the first frame with stage_clear = 1 or episode_status
           = WON (else the last observed frame).
  capture  game frames requested from the probe (fixed rule):
             boss start  B + {-30, -15, 0, 15, 30, 60}
             defeat      D + {-30, -10, 0, 10, 30, 60}
             clip        D-480 .. D+239 contiguous (720 frames = 12.0 s at 60 fps, <= 20 s)
             clear       C-60, C-30, C, and C+30k for k = 1..20 (frames after the sim's last observation:
                         the game keeps drawing the stage-clear screen; only frames the game still logs
                         with a stage active are captured)
  verify   `taisei --verify-replay` on the COMMITTED .tsr (m3_replay_gate.verify, unchanged): rc 0, no desync.
  tamper   one-key EV_PRESS swap (m3_replay_gate.tamper, unchanged) of the committed .tsr: verify must fail.
  render   play the committed .tsr in the patched game (gl33, Mesa llvmpipe, Xvfb, X11 SDL3) with the
           m5_frame_probe.c LD_PRELOAD probe (as M32).
  check    pure (+PIL for stills/overlays/clip): T-74 mapping rules (m5_laser_coverage.frame_offset): a
           unique sim->game frame offset exists and equals 0, and under it every logged game frame
           reproduces the sim's player position (<= 1e-3 px) and projectile count, laser counts equal;
           every requested capture frame that the game logged was written; B, D and C are logged.
Accept (brief): verify rc 0; tamper desyncs; mapping offset 0 on all captured frames; the clear screen is
visible in a decoded frame (visual inspection of the committed PNGs, stated in the README; no OCR).
Stop: <= 0.05M decisions, <= 60 min. If rendering fails, record the exact failure and make no visual claim.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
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

import m32_replay_render as m32  # noqa: E402  (pure helpers; no native code at module level)

SEED = 42160
DECISION_CAP = 50_000
M37 = 'research/rsi/evidence/m37_teacher_policy_20261130'
COMMITTED = {
    'tsr': f'{M37}/eval/s1_m3/42160.tsr',
    'trace': f'{M37}/eval/s1_m3/42160.trace.jsonl.gz',
    'report': f'{M37}/eval/s1_m3/42160.report.jsonl.gz',
    'lasercount': f'{M37}/eval/s1_m3/42160.lasercount.jsonl.gz',
    'ledger': 'T-20261128-138',
}
BOSS_START_OFFSETS = (-30, -15, 0, 15, 30, 60)
DEFEAT_OFFSETS = (-30, -10, 0, 10, 30, 60)
CLIP_BEFORE, CLIP_AFTER = 480, 239
CLEAR_OFFSETS = (-60, -30, 0) + tuple(30 * k for k in range(1, 21))
STATUS_WON = 2
BOSS_KEYS = ('active', 'phase_index', 'phase_type', 'hp', 'max_hp', 'attack_id', 'spell_id',
             'phase_start_frame', 'phase_end_frame')


sha256 = m32.sha256
read_jsonl = m32.read_jsonl
write_gz = m32.write_gz


# ------------------------------------------------------------------ pure helpers
def boss_segments(rows):
    """Maximal runs of consecutive observed frames with boss.active = 1: [(first_lf, last_lf), ...]."""
    segs, start, prev = [], None, None
    for r in rows:
        lf, act = r['logical_frame'], bool(r['boss']['active'])
        if act and start is None:
            start = lf
        if not act and start is not None:
            segs.append((start, prev))
            start = None
        prev = lf
    if start is not None:
        segs.append((start, prev))
    return segs


def events(rows):
    """B (boss-phase start), D (boss defeat), C (stage clear) from the observer rows (module docstring)."""
    rows = sorted(rows, key=lambda r: r['logical_frame'])
    segs = boss_segments(rows)
    res = {'boss_segments': [list(s) for s in segs], 'last_observed_frame': rows[-1]['logical_frame'] if rows else None}
    if not segs:
        res.update(B=None, D=None)
    else:
        s0, s1 = segs[-1]
        b = next((r['logical_frame'] for r in rows if s0 <= r['logical_frame'] <= s1
                  and r['boss']['phase_index'] >= 0 and r['boss']['max_hp'] > 0), None)
        d = next((r['logical_frame'] for r in rows if r['logical_frame'] > s1), None)
        res.update(B=b, D=d, stage_boss_segment=[s0, s1],
                   stage_boss_attacks=sorted({r['boss']['attack_id'] for r in rows
                                              if s0 <= r['logical_frame'] <= s1 and r['boss']['phase_index'] >= 0}))
    c = next((r['logical_frame'] for r in rows if r.get('stage_clear') or r.get('episode_status') == STATUS_WON),
             None)
    res['C_source'] = 'stage_clear_or_won' if c is not None else 'last_observed_frame'
    res['C'] = c if c is not None else res['last_observed_frame']
    return res


def capture_frames(ev):
    """Fixed capture rule (module docstring); returns {'boss_start': [...], 'defeat': [...], 'clip': [...],
    'clear': [...], 'all': sorted union}."""
    out = {'boss_start': [ev['B'] + o for o in BOSS_START_OFFSETS] if ev['B'] is not None else [],
           'defeat': [ev['D'] + o for o in DEFEAT_OFFSETS] if ev['D'] is not None else [],
           'clip': list(range(ev['D'] - CLIP_BEFORE, ev['D'] + CLIP_AFTER + 1)) if ev['D'] is not None else [],
           'clear': [ev['C'] + o for o in CLEAR_OFFSETS]}
    out['all'] = sorted({f for k in ('boss_start', 'defeat', 'clip', 'clear') for f in out[k] if f > 0})
    return out


def compare(committed_trace, new_trace, committed_report, new_report):
    res = m32.compare(committed_trace, new_trace)
    res['report_identical'] = committed_report == new_report
    res['committed_report'] = committed_report
    res['new_report'] = new_report
    res['pass'] = bool(res['pass'] and res['row_mismatches'] == 0 and res['report_identical'])
    return res


def mapping_check(frames_rows, game_log, ev, tol=1e-3):
    """T-74 mapping rules without a hit anchor (0 deaths): unique offset == 0, positions/projectiles/lasers
    equal on every logged frame, >= 100 frames compared, and B, D, C logged by the game."""
    sim = {r['logical_frame']: (r['player'][0], r['player'][1], r['projectile_count']) for r in frames_rows}
    lasers = {r['logical_frame']: r['laser_count'] for r in frames_rows}
    c, npairs = m32.frame_offset(sim, game_log, tol)
    res = {'frame_offset_game_minus_sim': c, 'position_pairs_matched': npairs, 'sim_frames_observed': len(sim),
           'game_frames_logged': len({g['frames'] for g in game_log})}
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
    logged = {k: (ev[k] is not None and ev[k] + c in game) for k in ('B', 'D', 'C')}
    res.update(frames_compared=len(common), position_mismatches=len(pos_bad), projectile_mismatches=len(proj_bad),
               laser_count_mismatches=len(las_bad), first_position_mismatch=pos_bad[:1],
               sim_frames_not_in_game=len(sim) - len(common),
               game_frames_after_last_sim_frame=sorted(f for f in game if f - c > max(sim))[:1] +
               sorted(f for f in game if f - c > max(sim))[-1:],
               events_logged_in_game=logged)
    res['pass_'] = (c == 0 and not pos_bad and not proj_bad and not las_bad and len(common) >= 100
                    and all(logged.values()))
    return res


def captures_written(game_log_all, requested, c=0):
    """Requested capture frames that the game logged with a stage active vs the probe's capture records."""
    logged = {g['frames'] for g in game_log_all if 'frames' in g}
    caps = {g['capture'] for g in game_log_all if 'capture' in g}
    want = [f + c for f in requested if f + c in logged]
    return {'requested': len(requested), 'logged_by_game': len(want), 'captured': len(set(want) & caps),
            'missing': sorted(set(want) - caps)[:10], 'not_logged': sorted(f + c for f in requested if f + c not in logged)[:40]}


# ------------------------------------------------------------------ native child: record
def cmd_record(a):
    if a.seed != SEED:
        sys.exit('M46 records dev seed 42160 only (the committed clear)')
    from native_rl import torch_ppo
    import m37_teacher_policy as m37
    out = pathlib.Path(a.out_prefix)
    rows = []
    base = torch_ppo.TaiseiEnv

    class Observer(base):  # read-only; m37's own SpyEnv subclasses this one
        def _observe(self, snapshot):
            st, arr = snapshot
            b = st.boss
            rows.append({'logical_frame': int(st.logical_frame),
                         'player': [float(st.player.position.x), float(st.player.position.y)],
                         'projectile_count': int(st.projectile_count), 'laser_count': int(st.laser_count),
                         'alive': bool(st.player.alive), 'stage_clear': int(st.stage_clear),
                         'episode_status': int(st.episode_status), 'deaths': int(st.deaths),
                         'boss': {k: (float(getattr(b, k)) if k in ('hp', 'max_hp') else int(getattr(b, k)))
                                  for k in BOSS_KEYS}})
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            r = super().__exit__(*exc)
            write_gz(str(out) + '.frames.jsonl.gz', rows)
            return r

    torch_ppo.TaiseiEnv = Observer
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, part='s1', variant='m3', seed=a.seed,
                            max_frames=20_000, out_prefix=str(out))
    m37.cmd_episode(ns)  # writes trace / report / lasercount / .tsr and calls os._exit(0)


def cmd_compare(a):
    new_trace = read_jsonl(a.out_prefix + '.trace.jsonl.gz')
    res = compare(read_jsonl(ROOT / COMMITTED['trace']), new_trace, read_jsonl(ROOT / COMMITTED['report'])[0],
                  read_jsonl(a.out_prefix + '.report.jsonl.gz')[0])
    res['committed_sha256'] = {k: sha256(ROOT / v) for k, v in COMMITTED.items() if k != 'ledger'}
    res['committed_sha256_match_manifest'] = all(m32.committed_sha(COMMITTED[k]) == res['committed_sha256'][k]
                                                 for k in res['committed_sha256'])
    res['new_tsr_sha256'] = sha256(a.out_prefix + '.tsr')
    res['tsr_byte_identical_report_only'] = res['new_tsr_sha256'] == res['committed_sha256']['tsr']
    res['lasercount_identical'] = (read_jsonl(a.out_prefix + '.lasercount.jsonl.gz')
                                   == read_jsonl(ROOT / COMMITTED['lasercount']))
    res['events'] = events(read_jsonl(a.out_prefix + '.frames.jsonl.gz'))
    res['capture_counts'] = {k: len(v) for k, v in capture_frames(res['events']).items()}
    print(json.dumps(res, sort_keys=True, indent=1))
    pathlib.Path(a.out_prefix + '.compare.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')


# ------------------------------------------------------------------ render (native game, not the sim)
def cmd_render(a):
    out = pathlib.Path(a.render_dir)
    out.mkdir(parents=True, exist_ok=False)
    ev = events(read_jsonl(a.out_prefix + '.frames.jsonl.gz'))
    cap = capture_frames(ev)['all']
    if len(cap) > 1024:
        sys.exit('capture list exceeds the probe capacity (1024)')
    nm = subprocess.run(['nm', a.taisei_exe], capture_output=True, text=True).stdout
    off = next(l.split()[0] for l in nm.splitlines() if l.split()[-1:] == ['global'] and l.split()[1] in 'BbDd')
    env = dict(os.environ, LD_LIBRARY_PATH=a.sdl_x11_libdir, LD_PRELOAD=a.probe, SDL_VIDEODRIVER='x11',
               SDL_AUDIODRIVER='dummy', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
               TAISEI_RES_PATH=a.resource_path, TAISEI_STORAGE_PATH=str(out / '.storage'),
               TAISEI_SIM_SKIP_DIALOG_WAITS='1', M5_GLOBAL_OFF='0x' + off, M5_LOG=str(out / 'probe.jsonl'),
               M5_OUT_DIR=str(out), M5_CAPTURE=','.join(map(str, cap)))
    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x960x24', a.taisei_exe, '--replay', str(ROOT / COMMITTED['tsr']),
           '--width', '800', '--height', '600']
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
        rc, log = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, log = 'timeout', str(e)
    (out / 'game.log').write_text(log[-200000:])
    meta = {'events': ev, 'captured_game_frames_requested': len(cap), 'returncode': rc,
            'wall_s': round(time.time() - t0, 1), 'global_symbol_offset': '0x' + off,
            'command': shlex.join(cmd), 'tsr_sha256': sha256(ROOT / COMMITTED['tsr']),
            'taisei_exe_sha256': sha256(a.taisei_exe), 'probe_so_sha256': sha256(a.probe),
            'sdl_x11_libdir': a.sdl_x11_libdir}
    (out / 'render_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(json.dumps(meta))


def load_probe_all(rdir):
    rdir = pathlib.Path(rdir)
    p = rdir / 'probe.jsonl'
    return read_jsonl(p if p.exists() else rdir / 'probe.jsonl.gz')


def _still(rdir, f, c, label, by_lf, Image, ImageDraw):
    ppm = rdir / f'frame_{f + c:06d}.ppm'
    if not ppm.exists():
        return {'sim_frame': f, 'label': label, 'captured': False}
    w, h, img = m32.read_ppm(ppm)
    scale = w / m32.BASE_W
    im = Image.frombytes('RGB', (w, h), img)
    png = rdir / f'frame_{f + c:06d}_{label}.png'
    im.save(png)
    r = by_lf.get(f)
    rec = {'sim_frame': f, 'game_frame': f + c, 'label': label, 'captured': True, 'ppm_sha256': sha256(ppm),
           'png': png.name, 'player_xy': r['player'] if r else None,
           'boss': r['boss'] if r else None, 'in_sim_trace': r is not None}
    if r:
        ov = im.copy()
        d = ImageDraw.Draw(ov)
        px, py = (r['player'][0] + m32.VIEWPORT_X) * scale, (r['player'][1] + m32.VIEWPORT_Y) * scale
        d.ellipse([px - 8, py - 8, px + 8, py + 8], outline=(0, 255, 0), width=2)
        d.line([px - 12, py, px + 12, py], fill=(0, 255, 0))
        d.line([px, py - 12, px, py + 12], fill=(0, 255, 0))
        d.text((8, 8), f'sim lf {f} = game frame {f + c} ({label}): green = traced player position',
               fill=(255, 255, 255))
        ovp = rdir / f'overlay_{f + c:06d}_{label}.png'
        ov.save(ovp)
        rec['overlay'] = ovp.name
    return rec


def cmd_check(a):
    from PIL import Image, ImageDraw
    rdir = pathlib.Path(a.render_dir)
    meta = json.loads((rdir / 'render_meta.json').read_text())
    frames_rows = read_jsonl(a.out_prefix + '.frames.jsonl.gz')
    ev = events(frames_rows)
    if ev != meta['events']:
        sys.exit('events differ from render_meta')
    probe = load_probe_all(rdir)
    game_log = [g for g in probe if 'frames' in g]
    res = mapping_check(frames_rows, game_log, ev)
    c = res.get('frame_offset_game_minus_sim') or 0
    capf = capture_frames(ev)
    res['captures'] = {k: captures_written(probe, capf[k], c) for k in ('boss_start', 'defeat', 'clip', 'clear')}
    by_lf = {r['logical_frame']: r for r in frames_rows}
    stills = []
    for k, lab in (('boss_start', 'boss_start'), ('defeat', 'defeat')):
        offs = BOSS_START_OFFSETS if k == 'boss_start' else DEFEAT_OFFSETS
        for f, o in zip(capf[k], offs):
            stills.append(_still(rdir, f, c, f'{lab}{o:+d}', by_lf, Image, ImageDraw))
    for f, o in zip(capf['clear'], CLEAR_OFFSETS):
        stills.append(_still(rdir, f, c, f'clear{o:+d}', by_lf, Image, ImageDraw))
    res['stills'] = [s for s in stills if s['captured']]
    res['stills_not_captured'] = [s['label'] for s in stills if not s['captured']]
    clip = [f for f in capf['clip'] if (rdir / f'frame_{f + c:06d}.ppm').exists()]
    res['clip_frames_captured'], res['clip_frames_expected'] = len(clip), len(capf['clip'])
    if clip:
        lst = rdir / '.clip_list.txt'
        lst.write_text(''.join(f"file '{rdir / f'frame_{f + c:06d}.ppm'}'\nduration {1/60:.6f}\n" for f in clip))
        mp4 = rdir / 'boss_defeat_clip.mp4'
        p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst),
                            '-vf', 'fps=60', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                            '-pix_fmt', 'yuv420p', str(mp4)], capture_output=True, text=True)
        res['clip'] = {'file': mp4.name, 'rc': p.returncode, 'sim_frames': [clip[0], clip[-1]],
                       'seconds': round(len(clip) / 60, 2), 'sha256': sha256(mp4) if p.returncode == 0 else None}
    n_bs = sum(1 for s in res['stills'] if s['label'].startswith('boss_start'))
    n_df = sum(1 for s in res['stills'] if s['label'].startswith('defeat'))
    res['boss_start_stills'], res['defeat_stills'] = n_bs, n_df
    res['pass'] = bool(res.pop('pass_')) and n_bs >= 5 and n_df >= 5 and all(
        not v['missing'] for v in res['captures'].values())
    (rdir / 'render_check.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'stills'}, sort_keys=True))


MAPPING_KEYS = ('frame_offset_game_minus_sim', 'position_pairs_matched', 'frames_compared', 'position_mismatches',
                'projectile_mismatches', 'laser_count_mismatches', 'events_logged_in_game')


def recompute(evidence_dir):
    """Pure: re-derive the pipeline identity, the events and the render mapping check from committed files."""
    d = pathlib.Path(evidence_dir)
    res = json.loads((d / 'result.json').read_text())
    pre = str(d / 'resim' / '42160')
    cmp_ = compare(read_jsonl(ROOT / COMMITTED['trace']), read_jsonl(pre + '.trace.jsonl.gz'),
                   read_jsonl(ROOT / COMMITTED['report'])[0], read_jsonl(pre + '.report.jsonl.gz')[0])
    rows = read_jsonl(pre + '.frames.jsonl.gz')
    ev = events(rows)
    probe = load_probe_all(d / 'render')
    mc = mapping_check(rows, [g for g in probe if 'frames' in g], ev)
    ok = (all(cmp_[k] == res['pipeline_identity'][k] for k in ('pass', 'row_mismatches', 'movement_action_mismatches',
                                                              'report_identical', 'decisions_new', 'alive_frames_new'))
          and ev == res['events']
          and all(mc[k] == res['render_check'][k] for k in MAPPING_KEYS)
          and bool(mc['pass_']) == bool(res['render_check']['mapping_pass']))
    return {'recompute_identical': ok, 'pipeline_pass': cmp_['pass'], 'events': ev,
            'render_mapping': {k: mc[k] for k in MAPPING_KEYS}}


def cmd_finalize(a):
    """Aggregate committed outputs into result.json (pure; written after the preregistration, before the
    render outputs existed; acceptance rules as preregistered)."""
    d = pathlib.Path(a.evidence_dir)
    cmpj = json.loads((d / 'resim' / '42160.compare.json').read_text())
    vc = json.loads((d / 'verify' / 'verify_committed.json').read_text())
    vt = json.loads((d / 'verify' / 'verify_tampered.json').read_text())
    tp = json.loads((d / 'verify' / 'tamper.json').read_text())
    vr = json.loads((d / 'verify' / 'verify_resim_report_only.json').read_text())
    rc = json.loads((d / 'render' / 'render_check.json').read_text())
    meta = json.loads((d / 'render' / 'render_meta.json').read_text())
    tamper_desyncs = vt['returncode'] != 0 or bool(vt['desync_lines'])
    mapping = {k: rc[k] for k in MAPPING_KEYS if k in rc}
    res = {'task': 'M46', 'episode': COMMITTED, 'seed': SEED,
           'pipeline_identity': {k: cmpj[k] for k in ('pass', 'row_mismatches', 'movement_action_mismatches',
                                                      'report_identical', 'decisions_new', 'alive_frames_new',
                                                      'decisions_committed', 'alive_frames_committed',
                                                      'committed_sha256', 'committed_sha256_match_manifest',
                                                      'new_tsr_sha256', 'tsr_byte_identical_report_only',
                                                      'lasercount_identical', 'new_report')},
           'events': cmpj['events'], 'verify_committed': vc, 'tamper': tp, 'verify_tampered': vt,
           'verify_resim_tsr_report_only': vr,
           'render_meta': {k: meta[k] for k in meta if k != 'events'},
           'render_check': dict(mapping, mapping_pass=bool(rc['pass']), captures=rc['captures'],
                                boss_start_stills=rc['boss_start_stills'], defeat_stills=rc['defeat_stills'],
                                stills=rc['stills'], stills_not_captured=rc['stills_not_captured'],
                                clip=rc.get('clip'), clip_frames_captured=rc['clip_frames_captured'],
                                game_frames_after_last_sim_frame=rc.get('game_frames_after_last_sim_frame'),
                                sim_frames_not_in_game=rc.get('sim_frames_not_in_game'),
                                game_frames_logged=rc.get('game_frames_logged')),
           'clear_screen_visible': a.clear_screen_visible, 'clear_screen_frames': a.clear_screen_frames,
           'decisions': {'resim': cmpj['decisions_new'], 'hard_stop': DECISION_CAP}}
    res['acceptance'] = {'verify_rc0': bool(vc['pass']), 'tamper_desyncs': tamper_desyncs,
                         'render_check_prereg_composite': bool(rc['pass']),
                         'clear_screen_visible': a.clear_screen_visible == 'yes',
                         'pipeline_identity': bool(cmpj['pass'])}
    res['acceptance']['pass'] = all(res['acceptance'].values())
    # report-only decomposition of the composite render check (not an acceptance key)
    res['render_check_components'] = {
        'offset0_all_logged_frames_match': (rc['frame_offset_game_minus_sim'] == 0 and rc['position_mismatches'] == 0
                                            and rc['projectile_mismatches'] == 0 and rc['laser_count_mismatches'] == 0),
        'events_logged_in_game': rc['events_logged_in_game'],
        'all_logged_capture_frames_written': all(not v['missing'] for v in rc['captures'].values()),
        'boss_start_stills_ge5': rc['boss_start_stills'] >= 5, 'defeat_stills_ge5': rc['defeat_stills'] >= 5}
    (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(res['acceptance']))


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
    r.add_argument('--seed', type=int, default=SEED)
    r.add_argument('--out-prefix', required=True)
    c = sub.add_parser('compare')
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
    rr.add_argument('--timeout', type=int, default=2400)
    k = sub.add_parser('check')
    k.add_argument('--out-prefix', required=True)
    k.add_argument('--render-dir', required=True)
    q = sub.add_parser('recompute')
    q.add_argument('evidence_dir')
    fz = sub.add_parser('finalize')
    fz.add_argument('evidence_dir')
    fz.add_argument('--clear-screen-visible', choices=('yes', 'no'), required=True)
    fz.add_argument('--clear-screen-frames', type=int, nargs='*', default=[])
    a = p.parse_args(argv)
    {'record': cmd_record, 'compare': cmd_compare, 'verify': cmd_verify, 'tamper': cmd_tamper,
     'build-probe': m32.build_probe, 'render': cmd_render, 'check': cmd_check,
     'recompute': cmd_recompute, 'finalize': cmd_finalize}[a.mode](a)


if __name__ == '__main__':
    main()
