#!/usr/bin/env python3
"""VID-2 (brief claude/taisei-rsi-worker-brief-20261210-d.md rank 1; governance G4): milestone-2 video of COMBO-48500
(M75 index-107 lineage 48500 + M81 shield h* = 30) on dev seed 42154, Stage 1 Hard.

Seed rule (G4): the lowest-numbered dev seed the milestone agent clears = 42154 (M89 CP2: won, 1 death; audit doc).
Never fake or reconstruct footage: every video frame is a back buffer the genuine gl33 renderer presented while the
patched game played the replay (Mesa llvmpipe, Xvfb, X11 SDL3 taisei-3.4.12), read by the m5_frame_probe.c LD_PRELOAD
probe in M47's swap-indexed mode (VID-1's pipeline, vid1_milestone_video.py, reused unchanged where generic).

Steps (rendering evidence only; no competence claim beyond the committed M89 result):
  record   re-simulate the episode with the SEALED-2 agent child (sealed2_eval._agent_episode = M89's COMBO path,
           Hard, M56 observer) and M46's read-only per-frame observer underneath it; saves the .tsr (won).
  compare  pipeline identity: report (incl. the final state digest), M89-format trace, shield rows and M56 observer rows
           == M89's committed cp2/combo/m75_arm_of_48500/42154.* ("digest-equal replay").
  verify   `taisei --verify-replay` of the re-recorded .tsr: rc 0, no desync; tamper: one-key swap must desync.
  render   VID-1's render (every presented swap captured, streamed in swap order into a CRF-16 master; not committed).
  check    M47 mapping rule + VID-1's captured-frame check (offset 0 on every captured frame).
  encode   full-episode MP4 <= 30 MB and a 60-90 s highlight around the boss fight by VID-1's fixed rule; stills.
Budget <= 0.05M simulator decisions (one re-simulation).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m32_replay_render as m32  # noqa: E402
import m46_clear_render as m46  # noqa: E402
import m47_clear_swap_render as m47  # noqa: E402
import sealed2_eval as s2  # noqa: E402
import vid1_milestone_video as v1  # noqa: E402

TASK_ID = 'VID-2'
SEED = 42154
DECISION_CAP = 50_000
REF = s2.AGENT_DEV_DIR / f'{SEED}'
NAME = 'combo48500_s1hard_42154'
FULL_MAX_BYTES = v1.FULL_MAX_BYTES
read_jsonl, write_gz, sha256 = m32.read_jsonl, m32.write_gz, m32.sha256


def cmd_record(a):
    if int(a.seed) != SEED:
        sys.exit(f'VID-2 records dev seed {SEED} only')
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    m54._install()           # TSKILL3 first (idempotent), then the observer underneath the SEALED-2 child's wrappers
    base = torch_ppo.TaiseiEnv

    class Observer(base):    # read-only (VID-1's M46 per-frame observer)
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
    a.model = str(s2.AGENT_MODEL)
    return s2._agent_episode(a, SEED, out)


def cmd_compare(a):
    p = a.out_prefix
    mine, theirs = json.loads(pathlib.Path(f'{p}.json').read_text()), json.loads(pathlib.Path(f'{REF}.json').read_text())
    res = {'report_identical': mine['report'] == theirs['report'], 'digest': mine['report'].get('digest'),
           'committed_digest': theirs['report'].get('digest'),
           'overrides_identical': mine['overrides'] == theirs['overrides'],
           'death_decisions_identical': mine['death_decisions'] == theirs['death_decisions']}
    for s, (x, y) in {'trace': (f'{p}.m89trace.jsonl.gz', f'{REF}.trace.jsonl.gz'),
                      'shield': (f'{p}.shield.jsonl.gz', f'{REF}.shield.jsonl.gz'),
                      'm56obs': (f'{p}.m56obs.jsonl.gz', f'{REF}.m56obs.jsonl.gz')}.items():
        u, v = read_jsonl(x), read_jsonl(y)
        res[f'{s}_rows'], res[f'{s}_ref_rows'], res[f'{s}_identical'] = len(u), len(v), u == v
        res[f'{s}_first_difference'] = next((i for i, (q, r) in enumerate(zip(u, v)) if q != r), None)
    res['digest_equal'] = res['digest'] is not None and res['digest'] == res['committed_digest']
    res['new_tsr_sha256'] = sha256(p + '.tsr')
    rep = mine['report']
    res['report'] = {k: rep[k] for k in ('frames', 'alive_frames', 'won', 'cleared', 'deaths', 'bombs_used', 'boss_damage')}
    rows = read_jsonl(p + '.frames.jsonl.gz')
    res['events'] = m46.events(rows)
    res['hits'] = v1.hits(rows)
    res['highlight_window'] = list(v1.highlight_window(res['events'], [h['frame'] for h in res['hits']],
                                                       res['events']['last_observed_frame']))
    res['pass'] = bool(res['report_identical'] and res['digest_equal'] and res['overrides_identical']
                       and res['death_decisions_identical']
                       and all(res[f'{s}_identical'] for s in ('trace', 'shield', 'm56obs')))
    pathlib.Path(p + '.compare.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'trace_rows', 'digest_equal', 'events', 'hits', 'highlight_window')},
                     sort_keys=True))
    return 0 if res['pass'] else 1


def derive(d):
    d = pathlib.Path(d)
    rows = read_jsonl(d / 'resim' / f'{SEED}.frames.jsonl.gz')
    probe = m46.load_probe_all(d / 'render')
    ev = m46.events(rows)
    game_log = [g for g in probe if 'frames' in g and 'swap' in g and 'capture' not in g and 'swap_capture' not in g]
    mc = m47.mapping_check(rows, game_log, ev)
    cc = v1.captured_frame_check(probe, rows)
    sw = m47.swap_analysis(probe, ev['D'], v1.SWAP_TAIL, v1.SWAP_MAX)
    return ev, mc, cc, sw


def cmd_encode(a):
    """VID-1's encode with VID-2 names: full MP4 (<= 30 MB) and the highlight from the master; stills."""
    from PIL import Image
    d = pathlib.Path(a.evidence_dir)
    rdir = d / 'render'
    vdir = pathlib.Path(a.video_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((rdir / 'render_meta.json').read_text())
    cmpj = json.loads((d / 'resim' / f'{SEED}.compare.json').read_text())
    master = pathlib.Path(a.master)
    probe = m46.load_probe_all(rdir)
    caps = [g for g in probe if 'swap_capture' in g]
    res = {'master': v1._ffprobe(master)}
    full = vdir / f'{NAME}_full.mp4'
    for scale, crf in [('640x480', 26), ('640x480', 30), ('480x360', 30), ('480x360', 34)]:
        cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(master), '-vf', f'scale={scale.replace("x", ":")}:flags=lanczos',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
               str(full)]
        rc = subprocess.run(cmd).returncode
        if rc == 0 and full.stat().st_size <= FULL_MAX_BYTES:
            res['full'] = {'file': full.name, 'command': shlex.join(cmd), 'bytes': full.stat().st_size,
                           'sha256': sha256(full), 'probe': v1._ffprobe(full)}
            break
    s0, s1 = cmpj['highlight_window']
    idx = [i for i, g in enumerate(caps) if g['stage'] and s0 <= g['frames'] <= s1]
    i0, i1 = idx[0], idx[-1]
    hl = vdir / f'{NAME}_boss_highlight.mp4'
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(master), '-vf',
           f'select=between(n\\,{i0}\\,{i1}),setpts=N/60/TB,scale=640:480:flags=lanczos', '-an', '-c:v', 'libx264',
           '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(hl)]
    rc = subprocess.run(cmd).returncode
    res['highlight'] = {'file': hl.name, 'rc': rc, 'sim_frames': [s0, s1], 'master_frame_index': [i0, i1],
                        'swaps': [caps[i0]['swap_capture'], caps[i1]['swap_capture']], 'command': shlex.join(cmd),
                        'bytes': hl.stat().st_size if rc == 0 else None, 'sha256': sha256(hl) if rc == 0 else None,
                        'probe': v1._ffprobe(hl) if rc == 0 else None}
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
    acc = {'pipeline_identity_digest_equal': bool(cmpj['pass']), 'verify_rc0': bool(vc['pass']),
           'tamper_desyncs': vt['returncode'] != 0 or bool(vt['desync_lines']),
           'mapping_offset0': bool(mc.get('pass_')), 'captured_frames_offset0': bool(cc['pass_']),
           'render_rc0': meta['returncode'] == 0 and meta['ffmpeg_rc'] == 0,
           'full_mp4_le_30MB': bool(enc.get('full')) and enc['full']['bytes'] <= FULL_MAX_BYTES,
           'highlight_60_90s': enc['highlight']['rc'] == 0 and 3600 <= (enc['highlight']['master_frame_index'][1]
                                                                       - enc['highlight']['master_frame_index'][0] + 1) <= 5401}
    acc['pass'] = all(acc.values())
    res = {'task': TASK_ID, 'agent': {'name': 'COMBO-48500', 'model': str(s2.AGENT_MODEL.relative_to(ROOT)),
                                      'sha256': s2.AGENT_SHA256, 'shield_h': s2.H_STAR},
           'seed': SEED, 'stage': 1, 'difficulty': 3, 'events': ev,
           'pipeline_identity': {k: v for k, v in cmpj.items() if k != 'events'},
           'verify': vc, 'verify_tampered': vt,
           'mapping': {k: v for k, v in mc.items() if k != 'pass_'} | {'pass': bool(mc.get('pass_'))},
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
          'build-probe': m32.build_probe, 'render': v1.cmd_render, 'encode': cmd_encode, 'finalize': cmd_finalize,
          'recompute': cmd_recompute}[a.mode]
    rc = fn(a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == '__main__':
    main()
