#!/usr/bin/env python3
"""M53: replay + render gate of the first learned-agent Stage 1 clear (brief 2026-12-01, carried unchanged in
brief 2026-12-01-b, task M53).

Episode (fixed by the brief's rule before any M53 number existed): the E23 candidate with the most M51 mask-on
clears (e23_48500, 11/16; ties -> lowest parent ID), its lowest-numbered cleared seed (42154):
research/rsi/evidence/m51_stage1_clears_20261201/maskon/e23_48500/eval_42154.tsr. Committed M51 report: won =
cleared = true, 2 deaths, 0 Bombs, 13,311 frames, boss_damage 153,000. A LEARNED student (E23 anchored PPO,
TSKILL3 v1 inputs, wall mask on, deterministic argmax, skills NONE), not the teacher. Rendering is evidence of
gameplay only, not a competence claim.

Protocol = M46/M47 (swap-indexed capture), code reused where unchanged:
  record   re-simulate the episode through M51's own episode child (m51_stage1_clears.cmd_episode, unchanged:
           e17.cmd_eval_episode with the E23 TSKILL3 wrapper, mask on, 20k cap, the M51 read-only observer and
           .tsr save) with M46's read-only per-frame observer underneath it (logical frame, player position,
           projectile and laser counts, alive, stage_clear / episode_status, deaths, boss fields).
  compare  pure: pipeline identity = new trace == committed M51 trace (decisions, alive frames, every row),
           new report == committed report, new M51 observer rows == committed obs rows. Report only: is the
           re-recorded .tsr byte-identical to the committed one?
  events   m46.events (unchanged): B boss-phase start, D boss defeat, C stage clear (WON).
  hits     pure, report only: alive -> not-alive transitions in the observer rows (the student's deaths).
  verify   `taisei --verify-replay` on the COMMITTED .tsr (m3_replay_gate.verify, unchanged): rc 0, no desync.
  tamper   one-key EV_PRESS swap of the committed .tsr (m3_replay_gate.tamper, unchanged): must desync.
  render   play the committed .tsr in the patched game (gl33, Mesa llvmpipe, Xvfb, X11 SDL3) with the
           m5_frame_probe.c LD_PRELOAD probe: frame-keyed capture list = m46.capture_frames (unchanged rule:
           B+{-30..60}, D+{-30..60}, clip D-480..D+239 = 12.0 s, C offsets) plus M47's swap mode from D
           (SWAP_TAIL 180, SWAP_MAX 600).
  check    pure (+PIL for PNGs): (a) M47's mapping rule: unique sim->game offset 0, every logged game frame
           reproduces the sim's position (<= 1e-3 px), projectile and laser count, >= 100 frames, B and D logged
           (C reported, not required); (b) M47's swap analysis (>= 5 swaps with global.frames >= D, contiguous,
           end covered, every swap after the last counter change captured); (c) NEW for M53 (M47's (c) was a
           regression against M46's capture set of a different episode): every requested frame-keyed capture
           frame that the game logged was written, with >= 5 boss-start and >= 5 defeat stills decoded.
Accept (preregistered, = M47's rule adapted to this episode): pipeline identity; verify rc 0; tamper desyncs;
(a); (b); (c). Then, by visual inspection of the committed PNGs (stated in the README, no OCR), the outcome is
named CLEAR_SCREEN_SHOWN or, per the brief, CLEAR_SCREEN_NOT_DRAWN ("clear confirmed by the decoded boss-defeat
frame + the sim's WON + the verified replay; the results screen is not expected"). No input is faked.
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
import m46_clear_render as m46  # noqa: E402  (pure helpers, observer keys, verify / tamper)
import m47_clear_swap_render as m47  # noqa: E402  (swap analysis, mapping rule without C)

TASK_ID = 'M53'
MODEL = 'e23_48500'
SEED = 42154
DECISION_CAP = 50_000
M51 = 'research/rsi/evidence/m51_stage1_clears_20261201'
COMMITTED = {
    'tsr': f'{M51}/maskon/{MODEL}/eval_{SEED}.tsr',
    'trace': f'{M51}/maskon/{MODEL}/eval_{SEED}.trace.jsonl.gz',
    'report': f'{M51}/maskon/{MODEL}/eval_{SEED}.report.jsonl.gz',
    'obs': f'{M51}/maskon/{MODEL}/eval_{SEED}.obs.jsonl.gz',
    'ledger': 'T-20261128-167',
}
SWAP_TAIL = m47.SWAP_TAIL
SWAP_MAX = m47.SWAP_MAX
MIN_STILLS = 5
CLIP_MAX_SECONDS = 20.0

sha256 = m32.sha256
read_jsonl = m32.read_jsonl
write_gz = m32.write_gz


# ------------------------------------------------------------------ episode choice (brief rule, pure)
def choose_episode(m51_result):
    """Brief rule: E23 candidate with most mask-on clears (ties -> lowest parent), its lowest cleared seed; if E23
    has no clear, the same rule on E22c. Input: {cand: {seed: won_bool}}."""
    for fam in ('e23', 'e22c'):
        cands = sorted((c for c in m51_result if c.startswith(fam + '_')), key=lambda c: int(c.split('_')[1]))
        best = max(cands, key=lambda c: (sum(m51_result[c].values()), -int(c.split('_')[1])), default=None)
        if best is not None and sum(m51_result[best].values()) > 0:
            return best, min(s for s, w in m51_result[best].items() if w)
    return None


def committed_clears():
    out = {}
    for d in sorted((ROOT / M51 / 'maskon').iterdir()):
        out[d.name] = {int(p.name.split('_')[1].split('.')[0]): bool(read_jsonl(p)[-1].get('won'))
                       for p in d.glob('eval_*.report.jsonl.gz')}
    return out


# ------------------------------------------------------------------ pure helpers
def hits(rows):
    """Alive -> not-alive transitions in the observer rows (report only): [{'frame', 'player', 'deaths'}]."""
    rows = sorted(rows, key=lambda r: r['logical_frame'])
    out = []
    for a, b in zip(rows, rows[1:]):
        if a['alive'] and not b['alive']:
            out.append({'frame': b['logical_frame'], 'last_alive_frame': a['logical_frame'],
                        'player': b['player'], 'deaths_before': a['deaths'], 'boss_active': b['boss']['active'],
                        'boss_phase_index': b['boss']['phase_index']})
    return out


def compare(committed_trace, new_trace, committed_report, new_report, committed_obs, new_obs):
    res = m46.compare(committed_trace, new_trace, committed_report, new_report)
    res['obs_rows_identical'] = committed_obs == new_obs
    res['pass'] = bool(res['pass'] and res['obs_rows_identical'])
    return res


def frame_keyed_complete(probe, ev, c=0):
    """(c): every requested frame-keyed capture frame that the game logged was written; per group counts."""
    capf = m46.capture_frames(ev)
    groups = {k: m46.captures_written(probe, capf[k], c) for k in ('boss_start', 'defeat', 'clip', 'clear')}
    written = {g['capture'] for g in probe if 'capture' in g}
    n_bs = sum(1 for f in capf['boss_start'] if f + c in written)
    n_df = sum(1 for f in capf['defeat'] if f + c in written)
    clip = [f for f in capf['clip'] if f + c in written]
    res = {'groups': groups, 'boss_start_stills': n_bs, 'defeat_stills': n_df,
           'clip_frames_captured': len(clip), 'clip_frames_expected': len(capf['clip']),
           'clip_seconds': round(len(clip) / 60, 2), 'requested_total': len(capf['all'])}
    res['pass_'] = (all(not v['missing'] for v in groups.values()) and n_bs >= MIN_STILLS and n_df >= MIN_STILLS
                    and 0 < res['clip_seconds'] <= CLIP_MAX_SECONDS)
    return res


def acceptance(cmpj, verify_c, verify_t, mapping, swaps, keyed):
    a = {'pipeline_identity': bool(cmpj['pass']),
         'verify_rc0': bool(verify_c['pass']),
         'tamper_desyncs': verify_t['returncode'] != 0 or bool(verify_t['desync_lines']),
         'mapping_offset0_B_D_logged': bool(mapping['pass_']),
         'swap_capture_covers_end': bool(swaps['pass_']),
         'frame_keyed_captures_complete': bool(keyed['pass_'])}
    a['pass'] = all(a.values())
    return a


# ------------------------------------------------------------------ native child: record
def cmd_record(a):
    if a.seed != SEED:
        sys.exit('M53 records dev seed 42154 only (the committed clear)')
    from native_rl import torch_ppo
    import m51_stage1_clears as m51
    out = pathlib.Path(a.out_prefix)
    rows = []
    # E23's TSKILL3 switch refuses a pre-patched TaiseiEnv, so install it first (idempotent; M51's own _install
    # call inside cmd_episode is then a no-op) and put the observer on top of the TSKILL3 env class.
    m51._install(MODEL)
    base = torch_ppo.TaiseiEnv

    class Observer(base):  # read-only; M51's own Obs subclasses this one (looked up at call time)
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
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=MODEL, mode='maskon',
                            eval_seed=a.seed, out_prefix=str(out), stop_after=None, work_dir=a.work_dir,
                            compact_trace=True)
    rc = m51.cmd_episode(ns)  # writes trace / report / obs / .tsr (won)
    if not (pathlib.Path(str(out) + '.frames.jsonl.gz')).exists():
        sys.exit('observer frames not written')
    return rc


def cmd_compare(a):
    p = a.out_prefix
    res = compare(read_jsonl(ROOT / COMMITTED['trace']), read_jsonl(p + '.trace.jsonl.gz'),
                  read_jsonl(ROOT / COMMITTED['report'])[0], read_jsonl(p + '.report.jsonl.gz')[0],
                  read_jsonl(ROOT / COMMITTED['obs']), read_jsonl(p + '.obs.jsonl.gz'))
    res['committed_sha256'] = {k: sha256(ROOT / v) for k, v in COMMITTED.items() if k != 'ledger'}
    res['committed_sha256_match_manifest'] = all(m32.committed_sha(COMMITTED[k]) == res['committed_sha256'][k]
                                                 for k in res['committed_sha256'])
    res['new_tsr_sha256'] = sha256(p + '.tsr') if pathlib.Path(p + '.tsr').exists() else None
    res['tsr_byte_identical_report_only'] = res['new_tsr_sha256'] == res['committed_sha256']['tsr']
    rows = read_jsonl(p + '.frames.jsonl.gz')
    res['events'] = m46.events(rows)
    res['hits_report_only'] = hits(rows)
    res['capture_counts'] = {k: len(v) for k, v in m46.capture_frames(res['events']).items()}
    print(json.dumps({k: res[k] for k in ('pass', 'decisions_new', 'row_mismatches', 'report_identical',
                                          'obs_rows_identical', 'tsr_byte_identical_report_only', 'events',
                                          'hits_report_only')}, sort_keys=True))
    pathlib.Path(p + '.compare.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ render (native game, not the sim)
def cmd_render(a):
    out = pathlib.Path(a.render_dir)
    out.mkdir(parents=True, exist_ok=False)
    ev = m46.events(read_jsonl(a.out_prefix + '.frames.jsonl.gz'))
    cap = m46.capture_frames(ev)['all']
    if len(cap) > 1024:
        sys.exit('capture list exceeds the probe capacity (1024)')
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


def _ffmpeg_clip(lst, mp4):
    p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst),
                        '-vf', 'fps=60', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                        '-pix_fmt', 'yuv420p', str(mp4)], capture_output=True, text=True)
    return p.returncode


def cmd_check(a):
    from PIL import Image, ImageDraw
    rdir = pathlib.Path(a.render_dir).resolve()  # absolute: the ffmpeg concat lists resolve paths from their own dir
    meta = json.loads((rdir / 'render_meta.json').read_text())
    frames_rows = read_jsonl(a.out_prefix + '.frames.jsonl.gz')
    ev = m46.events(frames_rows)
    if ev != meta['events']:
        sys.exit('events differ from render_meta')
    probe = m46.load_probe_all(rdir)
    game_log = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g]
    res = {'events': ev, 'mapping': m47.mapping_check(frames_rows, game_log, ev)}
    res['swaps'] = m47.swap_analysis(probe, ev['D'])
    c = res['mapping'].get('frame_offset_game_minus_sim') or 0
    res['frame_keyed'] = frame_keyed_complete(probe, ev, c)
    # frame-keyed stills + overlays (M46's _still), boss-defeat clip (M46's rule)
    capf = m46.capture_frames(ev)
    by_lf = {r['logical_frame']: r for r in frames_rows}
    stills = []
    for k, offs in (('boss_start', m46.BOSS_START_OFFSETS), ('defeat', m46.DEFEAT_OFFSETS),
                    ('clear', m46.CLEAR_OFFSETS)):
        for f, o in zip(capf[k], offs):
            stills.append(m46._still(rdir, f, c, f'{k}{o:+d}', by_lf, Image, ImageDraw))
    res['stills'] = [s for s in stills if s['captured']]
    res['stills_not_captured'] = [s['label'] for s in stills if not s['captured']]
    ppm_sha = {g['capture']: sha256(rdir / f"frame_{g['capture']:06d}.ppm") for g in probe if 'capture' in g
               and (rdir / f"frame_{g['capture']:06d}.ppm").exists()}
    (rdir / 'captured_ppm_sha256.txt').write_text(''.join(f'{ppm_sha[f]}  frame_{f:06d}.ppm\n' for f in sorted(ppm_sha)))
    clip = [f for f in capf['clip'] if (rdir / f'frame_{f + c:06d}.ppm').exists()]
    if clip:
        lst = rdir / '.clip_list.txt'
        lst.write_text(''.join(f"file '{rdir / f'frame_{f + c:06d}.ppm'}'\nduration {1/60:.6f}\n" for f in clip))
        mp4 = rdir / 'boss_defeat_clip.mp4'
        rc = _ffmpeg_clip(lst, mp4)
        res['clip'] = {'file': mp4.name, 'rc': rc, 'sim_frames': [clip[0], clip[-1]],
                       'seconds': round(len(clip) / 60, 2), 'sha256': sha256(mp4) if rc == 0 else None}
    # swap captures: hashes, PNGs (first 6, every 15th, the frozen tail), overlays, clip (M47's rule)
    swap_caps = [g for g in probe if 'swap_capture' in g]
    swap_sha = {g['swap_capture']: sha256(rdir / f"swap_{g['swap_capture']:07d}.ppm") for g in swap_caps
                if (rdir / f"swap_{g['swap_capture']:07d}.ppm").exists()}
    (rdir / 'swap_ppm_sha256.txt').write_text(''.join(f'{swap_sha[s]}  swap_{s:07d}.ppm\n' for s in sorted(swap_sha)))
    last_change = res['swaps'].get('swap_of_last_frames_change')
    first = [g['swap_capture'] for g in swap_caps[:6]]
    pngs = []
    for g in swap_caps:
        s = g['swap_capture']
        if not (s in first or (last_change is not None and s >= last_change - 2)
                or (s - swap_caps[0]['swap_capture']) % 15 == 0):
            continue
        ppm = rdir / f'swap_{s:07d}.ppm'
        if not ppm.exists():
            continue
        name = f"swap_{s:07d}_f{g['frames']:06d}{'' if g['stage'] else '_nostage'}.png"
        im = m47._png(rdir, ppm, name, Image)
        rec = {'swap': s, 'frames': g['frames'], 'stage': g['stage'], 'png': name, 'ppm_sha256': swap_sha.get(s),
               'swaps_since_frames_change': g['swaps_since_frames_change']}
        w, h, img = m32.read_ppm(ppm)
        rec['mean_pixel'] = round(sum(img) / len(img), 2)
        pngs.append(rec)
    res['swap_pngs'] = pngs
    if swap_sha:
        lst = rdir / '.swap_clip_list.txt'
        lst.write_text(''.join(f"file '{rdir / f'swap_{s:07d}.ppm'}'\nduration {1/60:.6f}\n" for s in sorted(swap_sha)))
        mp4 = rdir / 'swap_tail_clip.mp4'
        rc = _ffmpeg_clip(lst, mp4)
        res['swap_clip'] = {'file': mp4.name, 'rc': rc, 'swaps': [min(swap_sha), max(swap_sha)],
                            'frames': len(swap_sha), 'seconds': round(len(swap_sha) / 60, 2),
                            'sha256': sha256(mp4) if rc == 0 else None}
    # report only: the student's hits as the game logged them (same offset)
    game = {}
    for g in game_log:
        game.setdefault(g['frames'], g)
    res['hits_report_only'] = [dict(h, game_logged=(h['last_alive_frame'] + c) in game,
                                    game_lives_before=game.get(h['last_alive_frame'] + c, {}).get('lives'),
                                    game_lives_after=game.get(h['frame'] + c + 1, {}).get('lives'))
                               for h in hits(frames_rows)]
    (rdir / 'render_check.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'mapping_pass': res['mapping']['pass_'], 'swaps_pass': res['swaps']['pass_'],
                      'frame_keyed_pass': res['frame_keyed']['pass_'], 'swap_captures': res['swaps']['swap_captures'],
                      'last_change': last_change, 'last_swap_logged': res['swaps']['last_swap_logged'],
                      'stills': len(res['stills']), 'not_captured': res['stills_not_captured']}))


# ------------------------------------------------------------------ aggregate / recompute (pure)
def _load(d):
    d = pathlib.Path(d)
    cmpj = json.loads((d / 'resim' / f'{SEED}.compare.json').read_text())
    vc = json.loads((d / 'verify' / 'verify_committed.json').read_text())
    vt = json.loads((d / 'verify' / 'verify_tampered.json').read_text())
    probe = m46.load_probe_all(d / 'render')
    rows = read_jsonl(d / 'resim' / f'{SEED}.frames.jsonl.gz')
    return cmpj, vc, vt, probe, rows


def derive(d):
    cmpj, vc, vt, probe, rows = _load(d)
    ev = m46.events(rows)
    game_log = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g]
    mc = m47.mapping_check(rows, game_log, ev)
    sw = m47.swap_analysis(probe, ev['D'])
    fk = frame_keyed_complete(probe, ev, mc.get('frame_offset_game_minus_sim') or 0)
    return ev, mc, sw, fk, acceptance(cmpj, vc, vt, mc, sw, fk)


def pipeline_identity(d):
    """Pure re-derivation of the pipeline identity from the committed re-sim files and the M51 evidence."""
    d = pathlib.Path(d)
    p = str(d / 'resim' / str(SEED))
    return compare(read_jsonl(ROOT / COMMITTED['trace']), read_jsonl(p + '.trace.jsonl.gz'),
                   read_jsonl(ROOT / COMMITTED['report'])[0], read_jsonl(p + '.report.jsonl.gz')[0],
                   read_jsonl(ROOT / COMMITTED['obs']), read_jsonl(p + '.obs.jsonl.gz'))


MAPPING_KEYS = m46.MAPPING_KEYS
SWAP_KEYS = m47.SWAP_KEYS
PIPE_KEYS = ('pass', 'row_mismatches', 'movement_action_mismatches', 'report_identical', 'obs_rows_identical',
             'decisions_new', 'alive_frames_new', 'decisions_committed', 'alive_frames_committed')


def cmd_finalize(a):
    d = pathlib.Path(a.evidence_dir)
    cmpj, vc, vt, probe, rows = _load(d)
    ev, mc, sw, fk, acc = derive(d)
    rc = json.loads((d / 'render' / 'render_check.json').read_text())
    meta = json.loads((d / 'render' / 'render_meta.json').read_text())
    res = {'task': TASK_ID, 'model': MODEL, 'episode': COMMITTED, 'seed': SEED, 'events': ev,
           'pipeline_identity': {k: cmpj[k] for k in PIPE_KEYS + ('committed_sha256_match_manifest', 'new_tsr_sha256',
                                                                  'tsr_byte_identical_report_only', 'new_report')},
           'verify_committed': vc, 'verify_tampered': vt,
           'tamper': json.loads((d / 'verify' / 'tamper.json').read_text()),
           'render_meta': {k: meta[k] for k in meta if k != 'events'},
           'mapping': {k: mc[k] for k in MAPPING_KEYS if k in mc} | {'pass': bool(mc['pass_'])},
           'swap_capture': {k: sw.get(k) for k in SWAP_KEYS} | {'pass': bool(sw['pass_']),
                                                                'frozen_tail': sw.get('frozen_tail'),
                                                                'stage_inactive_swaps_logged': sw.get('stage_inactive_swaps_logged')},
           'frame_keyed': {k: fk[k] for k in fk if k != 'pass_'} | {'pass': bool(fk['pass_'])},
           'stills': rc.get('stills'), 'stills_not_captured': rc.get('stills_not_captured'),
           'clip': rc.get('clip'), 'swap_pngs': rc.get('swap_pngs'), 'swap_clip': rc.get('swap_clip'),
           'hits_report_only': rc.get('hits_report_only'),
           'acceptance': acc,
           'outcome': a.outcome, 'outcome_swaps': a.outcome_swaps, 'outcome_note': a.note,
           'decisions': {'resim': cmpj['decisions_new'], 'hard_stop': DECISION_CAP}}
    (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(acc))


def recompute(evidence_dir):
    d = pathlib.Path(evidence_dir)
    res = json.loads((d / 'result.json').read_text())
    ev, mc, sw, fk, acc = derive(d)
    pi = pipeline_identity(d)
    ok = (ev == res['events'] and acc == res['acceptance']
          and all(pi[k] == res['pipeline_identity'][k] for k in PIPE_KEYS)
          and all(mc[k] == res['mapping'][k] for k in MAPPING_KEYS if k in mc)
          and all(sw.get(k) == res['swap_capture'][k] for k in SWAP_KEYS)
          and all(fk[k] == res['frame_keyed'][k] for k in fk if k != 'pass_'))
    return {'recompute_identical': ok, 'acceptance': acc}


def cmd_recompute(a):
    r = recompute(a.evidence_dir)
    print(json.dumps(r, sort_keys=True))
    if not r['recompute_identical']:
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('record')
    r.add_argument('--library', required=True)
    r.add_argument('--resource-path', required=True)
    r.add_argument('--seed', type=int, default=SEED)
    r.add_argument('--out-prefix', required=True)
    r.add_argument('--work-dir', default='/tmp/m53_work')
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
    fz.add_argument('--outcome', choices=('CLEAR_SCREEN_SHOWN', 'CLEAR_SCREEN_NOT_DRAWN', 'NOT_MET'), required=True)
    fz.add_argument('--outcome-swaps', type=int, nargs='*', default=[])
    fz.add_argument('--note', default='')
    a = p.parse_args(argv)
    fn = {'record': cmd_record, 'compare': cmd_compare, 'verify': m46.cmd_verify, 'tamper': m46.cmd_tamper,
          'build-probe': m32.build_probe, 'render': cmd_render, 'check': cmd_check,
          'recompute': cmd_recompute, 'finalize': cmd_finalize}[a.mode]
    rc = fn(a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == '__main__':
    main()
