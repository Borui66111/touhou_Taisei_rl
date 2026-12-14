#!/usr/bin/env python3
"""Play Taisei with a TSKILL3 (612-input) learned policy, exactly as the research evaluation does.

This is the live-demo runner for the HN-107 release (release/demo-hn107-20261212/). It drives the SAME native game
library the research uses (Taisei 5668c41b + the sim reconstruction patch) through my_test/native_rl, and chooses each
frame's action with the evaluation policy of M110 (research/rsi/m110_hn_bomb.py, learned-only dev child):

  x      = torch_ppo.skill_features(obs) (546, TSKILL2)  ++  obs_tskill3.tskill3_block(env.prev) (66, schema tskill3_v1)
  move   = argmax of the 18 movement logits after the wall mask (ppo_v2.movement_action_mask)
  skill  = argmax of the 3 skill logits (None / Bomb / Special) after torch_ppo.skill_action_mask (mask v2 respawn)
  config = EnvConfig(stage, difficulty, Reimu A, practice off, frames_per_action 1, v2.1 preset), torch 1 thread

No shield, no Bomb rule, no simulator lookahead: the policy alone (it chooses its own Bombs).

Live window: with a render-enabled build of the library (see my_test/sim_rebuild/0002-sim-render-mode.patch) set
TAISEI_SIM_RENDER=1 and every logic frame is drawn to a real game window, paced to --fps. The game logic is identical
with or without rendering, so a live run reproduces the evaluation episode of the same (model, stage, difficulty,
seed) frame for frame; --expect-digest checks that.

Usage:
  python live_tskill3_demo.py --library PATH/libtaisei_sim.{so,dll} --resource-path PATH/share/taisei \\
      --model hn107_lineage48600.pt --stage 1 --difficulty 3 --seed 42152 [--save-replay out.tsr] [--fps 60]
Difficulty: 1 Easy, 2 Normal, 3 Hard, 4 Lunatic. Sealed seeds 43000-43099 are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # my_test/ (for native_rl)

N_BASE, N_NEW = 546, 66
SEALED = range(43000, 43100)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_tskill3_policy(path):
    """SkillActorCritic(546) widened by obs_tskill3.expand_input(66), as e23.install_tskill3's loader builds it."""
    import torch
    from native_rl import obs_tskill3 as t3
    from native_rl.torch_ppo import SkillActorCritic, SKILL_ACTION_MASK_VERSION
    obj = torch.load(path, map_location='cpu', weights_only=False)
    if obj.get('policy_type') != 'skill' or int(obj['input_dim']) != N_BASE + N_NEW:
        raise SystemExit(f'not a TSKILL3 skill checkpoint (policy_type={obj.get("policy_type")!r}, '
                         f'input_dim={obj.get("input_dim")!r}); this runner needs 612 inputs')
    if (int(obj['actions']), int(obj['skills']), int(obj['width'])) != (18, 3, 128):
        raise SystemExit('unexpected heads / width')
    if obj.get('skill_action_mask_version') != SKILL_ACTION_MASK_VERSION:
        raise SystemExit(f'unexpected skill mask version {obj.get("skill_action_mask_version")!r}')
    if t3.SCHEMA != 'tskill3_v1' or t3.N_BASE != N_BASE or t3.N_NEW != N_NEW:
        raise SystemExit('obs_tskill3 schema differs from the one HN-107 was trained and evaluated with')
    model = SkillActorCritic(N_BASE, 18, 3, 128)
    t3.expand_input(model, N_NEW)
    model.load_state_dict(obj['model'])
    model.eval()
    return model, obj


def play(a, control=None):
    import numpy as np
    import torch
    from native_rl import obs_tskill3 as t3
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    from native_rl.ppo_v2 import apply_movement_mask, movement_action_mask
    torch.set_num_threads(1)
    model, meta = load_tskill3_policy(a.model)
    library = str(pathlib.Path(a.library).resolve())
    if os.name == 'nt':  # let Windows find SDL3.dll and the other DLLs shipped next to libtaisei_sim.dll
        dll_scope = os.add_dll_directory(str(pathlib.Path(library).parent))
    # A fresh, empty storage directory per run, as the research runs' temporary storage (no saved config/progress).
    storage = tempfile.mkdtemp(prefix='taisei-live-')
    cfg = EnvConfig(library_path=library, resource_path=a.resource_path, storage_path=storage, stage_id=a.stage,
                    difficulty=a.difficulty, practice=False, max_frames=a.max_frames, **REWARD_PRESETS['v2.1'])
    frame_s = 1.0 / a.fps if a.fps > 0 else 0.0
    steps = bombs = deaths = 0
    t0 = time.time()
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=a.seed)
        info, nxt = {}, time.perf_counter()
        while True:
            manual = control.poll() if control is not None else None
            if manual is None:
                x = np.concatenate((torch_ppo.skill_features(obs),
                                    np.asarray(t3.tskill3_block(env.prev), dtype=np.float32)))
                with torch.no_grad():
                    logits, skill_logits, _ = model(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0))
                logits = apply_movement_mask(logits, [movement_action_mask(obs)])
                skill_logits = torch_ppo.apply_skill_action_mask(skill_logits, [torch_ppo.skill_action_mask(obs)])
                move, skill = int(logits.argmax(dim=1).item()), int(skill_logits.argmax(dim=1).item())
            else:
                move, skill = manual
            obs, _, term, trunc, info = env.step((move, skill))
            steps += 1
            bombs += int(skill == 1)
            if frame_s:  # pace a rendered run to real time; logic is unaffected
                nxt += frame_s
                d = nxt - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                else:
                    nxt = time.perf_counter()
            if term or trunc:
                break
        deaths = int(obs['deaths'])
        if a.save_replay:
            env.native.save_replay(str(pathlib.Path(a.save_replay).resolve()))
    rep = {'model': str(a.model), 'model_sha256': sha256(a.model), 'stage': a.stage, 'difficulty': a.difficulty,
           'seed': a.seed, 'max_frames': a.max_frames, 'steps': steps, 'frames': int(info.get('frames', steps)),
           'deaths': deaths, 'cleared': bool(info.get('won')), 'bomb_requests': bombs,
           'digest': str(int(info['digest'])), 'wall_s': round(time.time() - t0, 1),
           'rendered': os.environ.get('TAISEI_SIM_RENDER') == '1'}
    if control is not None:
        rep.update(human_frames=control.human_frames, takeovers=control.takeovers,
                   rl_frames=steps-control.human_frames)
    if a.expect_digest:
        rep['expected_digest'] = a.expect_digest
        rep['digest_equal'] = rep['digest'] == a.expect_digest
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--library', required=True)
    ap.add_argument('--resource-path', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--stage', type=int, default=1, choices=range(1, 7))
    ap.add_argument('--difficulty', type=int, default=1, choices=range(1, 5))
    ap.add_argument('--seed', type=int, default=42152)
    ap.add_argument('--max-frames', type=int, default=20000, help='episode cap (evaluation used 20,000)')
    ap.add_argument('--fps', type=float, default=0.0, help='pace to this many frames/s (60 for a live window; 0 = '
                                                            'as fast as possible)')
    ap.add_argument('--save-replay', help='write a .tsr replay playable by the matching game build')
    ap.add_argument('--expect-digest', help='committed evaluation digest; reports digest_equal')
    ap.add_argument('--report', help='write the JSON report here too')
    ap.add_argument('--keyboard-takeover', action='store_true', help='Windows render: tap Tab to switch control')
    a = ap.parse_args(argv)
    if a.seed in SEALED:
        sys.exit('sealed seeds 43000-43099 are reserved for G2 sealed checks')
    control = None
    if a.keyboard_takeover:
        if os.name != 'nt' or os.environ.get('TAISEI_SIM_RENDER') != '1':
            ap.error('--keyboard-takeover requires a rendered Windows run')
        if a.expect_digest:
            ap.error('Keyboard takeover cannot be combined with --expect-digest')
        from windows_demo_keys import KeyboardTakeover
        control = KeyboardTakeover.windows()
        print('Tap Tab to switch control. Arrows move, Shift focuses, X bombs, C uses Special.', flush=True)
    rep = play(a, control)
    txt = json.dumps(rep, sort_keys=True)
    print(txt)
    if a.report:
        pathlib.Path(a.report).write_text(txt + '\n')
    if a.expect_digest and not rep['digest_equal']:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())

