#!/usr/bin/env python3
"""M3: replay + rendered-frame gate for the best neural reference (brief M3; T-20261128-71).

record  One deterministic episode (E7 DAgger 48700 student, or the E2 risk teacher) on the rebuilt
        simulator, Stage 1 Easy, 10k frames, skills NONE, with a per-action env trace; at the episode
        end env.native.save_replay(tsr). One process per episode (Taisei cannot re-init in-process).
        The action loop is the planner path of native_rl.torch_ppo.evaluate (int movement action,
        argmax over skill_features), and alive frames are checked against T-66.
verify  `taisei --verify-replay TSR` with TAISEI_SIM_SKIP_DIALOG_WAITS=1, dummy SDL video/audio,
        clean TAISEI_STORAGE_PATH (the validate_rebuilt_sim.check_replay_roundtrip path).

Rendering (Xvfb + Mesa llvmpipe + ffmpeg x11grab of `taisei --replay`) is driven by
m3_render.sh; this file only records and verifies.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(ROOT / 'research' / 'rsi'))

POLICIES = {
    'e7_dagger_seed48700': {'checkpoint': 'research/rsi/checkpoints/e7_20261127/e7_dagger_seed48700.pt',
                            'sha256': '85c480bcc27519f015fb9ebf5fc8fe4d007a3a159c61051235b42deaad68a71d',
                            'expected_alive_42152': 4797},
    'e2_risk_teacher': {'checkpoint': None, 'sha256': None, 'expected_alive_42152': 3184},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def record(a):
    import torch
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.torch_ppo import load_policy, skill_features
    from risk_aware_teacher import risk_aware_action

    spec = POLICIES[a.policy]
    if spec['checkpoint']:
        ck = ROOT / spec['checkpoint']
        if sha256(ck) != spec['sha256']:
            sys.exit('checkpoint sha256 mismatch')
        model, _ = load_policy(str(ck), 'cpu')
        model.eval()

        def act(obs):
            with torch.no_grad():
                logits, _, _ = model(torch.as_tensor(skill_features(obs), dtype=torch.float32).unsqueeze(0))
            return int(logits.argmax(dim=1).item())
    else:
        act = risk_aware_action
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                    practice=False, max_frames=10000, frames_per_action=1)
    rows, alive_frames, first_hit = [], 0, None
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=a.seed)
        deaths0 = obs['deaths']
        i = 0
        while True:
            pre_alive = bool(obs['skill_state'][0])
            pre_lf = int(obs.get('logical_frame', 0))
            move = act(obs)
            obs, _, term, trunc, info = env.step(move)
            post_alive = bool(obs['skill_state'][0])
            alive_frames += int(post_alive)
            hit = pre_alive and not post_alive
            if hit and first_hit is None:
                first_hit = {'action_index': i, 'logical_frame_before': pre_lf,
                             'logical_frame_after': int(obs.get('logical_frame', 0))}
            p = obs['player']
            rows.append({'i': i, 'move': move, 'lf': int(obs.get('logical_frame', 0)), 'alive': post_alive,
                         'hit': hit, 'deaths': int(obs['deaths']), 'x': float(p[0]), 'y': float(p[1]),
                         'projectiles': int(obs.get('projectile_count', 0))})
            i += 1
            if term or trunc:
                break
        env.native.save_replay(a.tsr)
    with gzip.GzipFile(a.trace_out, 'xb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r) + '\n').encode())
    summary = {'policy': a.policy, 'seed': a.seed, 'decisions': len(rows), 'alive_frames': alive_frames,
               'alive_frames_match_t66': alive_frames == spec['expected_alive_42152'] if a.seed == 42152 else None,
               'deaths': int(obs['deaths']) - deaths0, 'hits': sum(r['hit'] for r in rows),
               'first_hit': first_hit, 'final_logical_frame': rows[-1]['lf'], 'status': info['status'],
               'terminated': bool(term), 'truncated': bool(trunc), 'torch': torch.__version__,
               'checkpoint': spec['checkpoint'], 'checkpoint_sha256': spec['sha256'],
               'tsr_bytes': os.path.getsize(a.tsr), 'tsr_sha256': sha256(a.tsr)}
    print(json.dumps(summary, sort_keys=True))


def verify(a):
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, TAISEI_SIM_SKIP_DIALOG_WAITS='1', TAISEI_RES_PATH=a.resource_path,
                   TAISEI_STORAGE_PATH=str(pathlib.Path(td) / 'storage'), SDL_AUDIODRIVER='dummy',
                   SDL_VIDEODRIVER='dummy')
        cmd = [a.exe, '--verify-replay', a.tsr]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    log = p.stdout + p.stderr
    desync = [line for line in log.splitlines() if 'desync detected' in line]
    pathlib.Path(a.log_out).write_text(log)
    print(json.dumps({'argv': cmd, 'env': {k: env[k] for k in ('TAISEI_SIM_SKIP_DIALOG_WAITS', 'SDL_AUDIODRIVER',
                                                              'SDL_VIDEODRIVER')},
                      'returncode': p.returncode, 'desync_lines': desync[:3], 'pass': p.returncode == 0 and not desync,
                      'tsr_bytes': os.path.getsize(a.tsr), 'tsr_sha256': sha256(a.tsr)}, sort_keys=True))


ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'
EV_PRESS = 0x00


def tamper(a):
    """Negative control: swap the key of one mid-episode EV_PRESS event for a different pressed key.

    TSR v14 (compressed): ...header, meta zstd segment, events zstd segment (last). Events are
    7-byte records (u32 frame, u8 type, u16 value). The stage metadata checksum covers the event
    count, not event content, so the file still loads; playback must then desync.
    """
    import struct
    try:
        from compression import zstd  # Python >= 3.14
    except ImportError:
        from backports import zstd
    data = pathlib.Path(a.tsr).read_bytes()
    starts = [i for i in range(len(data) - 3) if data[i:i + 4] == ZSTD_MAGIC]
    ev_off = starts[-1]
    dec = zstd.ZstdDecompressor()
    events = bytearray(dec.decompress(data[ev_off:]))
    trailer = dec.unused_data  # bytes after the events frame are preserved verbatim
    if len(events) % 7:
        sys.exit('unexpected event stream length')
    recs = [struct.unpack_from('<IBH', events, k * 7) for k in range(len(events) // 7)]
    pressed = sorted({v for _, t, v in recs if t == EV_PRESS})
    idx = next(k for k, (f, t, v) in enumerate(recs) if t == EV_PRESS and f >= a.min_frame)
    frame, _, old = recs[idx]
    new = next(v for v in pressed if v != old)
    struct.pack_into('<IBH', events, idx * 7, frame, EV_PRESS, new)
    out = data[:ev_off] + zstd.compress(bytes(events)) + trailer
    pathlib.Path(a.out).write_bytes(out)
    print(json.dumps({'source_sha256': sha256(a.tsr), 'tampered_sha256': sha256(a.out),
                      'events': len(recs), 'event_index': idx, 'frame': frame,
                      'old_value': old, 'new_value': new, 'trailer_bytes': len(trailer)}, sort_keys=True))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('record')
    r.add_argument('--library', required=True)
    r.add_argument('--resource-path', required=True)
    r.add_argument('--policy', choices=sorted(POLICIES), required=True)
    r.add_argument('--seed', type=int, default=42152)
    r.add_argument('--tsr', required=True)
    r.add_argument('--trace-out', required=True)
    v = sub.add_parser('verify')
    v.add_argument('--exe', required=True)
    v.add_argument('--resource-path', required=True)
    v.add_argument('--tsr', required=True)
    v.add_argument('--log-out', required=True)
    t = sub.add_parser('tamper')
    t.add_argument('--tsr', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--min-frame', type=int, default=1000)
    a = p.parse_args(argv)
    if getattr(a, 'seed', 42152) in range(43000, 43100):
        sys.exit('sealed seed refused')
    {'record': record, 'verify': verify, 'tamper': tamper}[a.mode](a)


if __name__ == '__main__':
    main()
