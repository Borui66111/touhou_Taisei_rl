#!/usr/bin/env python3
"""Train the ONE live-compatible Taisei policy family: SkillActorCritic mask-v2.

New checkpoints use 546 inputs, 18 movement actions, 3 skill actions and
``taisei_skill_mask_v2_respawn``. Historical 528-feature BC artifacts can be
adapted *for live comparison*, never misrepresented as newly trained skill PPO.
All dynamics still require the authentic pinned native Taisei simulator.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from native_rl.env import EnvConfig
from native_rl.torch_ppo import train, SKILL_ACTION_MASK_VERSION
from native_rl.ppo_v2 import parse_kl_anchor


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',required=True)
    p.add_argument('--resource-path')
    p.add_argument('--stage',type=int,default=1)
    p.add_argument('--difficulty',type=int,default=2)
    p.add_argument('--practice',action='store_true')
    p.add_argument('--frames-per-action',type=int,default=1)
    p.add_argument('--max-frames',type=int,default=10000)
    p.add_argument('--steps',type=int,default=200000)
    p.add_argument('--rollout-steps',type=int,default=512)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gamma',type=float,default=0.995)
    # PPO v2 (brief M10); every option defaults to the v1 behaviour.
    p.add_argument('--reward-version',choices=['v1','v2'],default='v1')
    p.add_argument('--shaping-scale',type=float,help='reward v2: S (fixed in M10 evidence)')
    p.add_argument('--shaping-weight',type=float,default=1.0)
    p.add_argument('--entropy-coef',type=float,default=0.01)
    p.add_argument('--movement-mask',action='store_true',help='wall action mask (rollout + update)')
    p.add_argument('--kl-anchor',help='start:end KL(pi||parent) coefficient, linear decay; needs --init-from')
    p.add_argument('--critic-warmup',type=int,default=0,help='decisions with value-head-only updates')
    p.add_argument('--force-skill-none',action='store_true',help='skill head masked to NONE')
    p.add_argument('--game-seed-base',type=int,help='training game seeds base+k (47000-47999)')
    p.add_argument('--device',default='cpu')
    # Accept the old option only as an explicit assertion of the one supported
    # training contract. Do not permit it to silently create legacy PT files.
    p.add_argument('--policy-type',choices=['skill'],default='skill',
                   help='Only live-compatible skill PPO; legacy 528 training retired')
    p.add_argument('--skill-action-mask',action='store_true',default=True,
                   help='Compatibility flag; canonical mask-v2 is always enabled')
    p.add_argument('--skill-action-mask-version',choices=[SKILL_ACTION_MASK_VERSION],
                   default=SKILL_ACTION_MASK_VERSION,
                   help='Only the current live-control mask ABI is supported')
    resume_group=p.add_mutually_exclusive_group()
    resume_group.add_argument('--init','--init-from',dest='init')
    resume_group.add_argument('--resume')
    p.add_argument('--resume-log')
    p.add_argument('--out',default='results/ppo_taisei_native.pt')
    p.add_argument('--log',default='results/ppo_training.jsonl')
    a=p.parse_args(argv)
    if a.steps <= 0 or a.rollout_steps <= 0:
        p.error('--steps and --rollout-steps must be positive')
    if a.skill_action_mask_version != SKILL_ACTION_MASK_VERSION:
        p.error('noncanonical mask version is not permitted')
    v2={}
    if a.reward_version=='v2':
        v2=dict(reward_version='v2',shaping_scale=a.shaping_scale,shaping_weight=a.shaping_weight,
                shaping_gamma=a.gamma)
    cfg=EnvConfig(library_path=a.library,resource_path=a.resource_path,
                  stage_id=a.stage,difficulty=a.difficulty,practice=a.practice,
                  frames_per_action=a.frames_per_action,max_frames=a.max_frames,**v2)
    # The underlying train API in this branch accepts skill_action_mask but
    # NOT a skill_action_mask_version kwarg; it records the pinned v2 itself.
    return train(cfg,outfile=a.out,total_steps=a.steps,rollout_steps=a.rollout_steps,
                 learning_rate=a.lr,seed=a.seed,device=a.device,gamma=a.gamma,
                 init=a.init,resume=a.resume,resume_log=a.resume_log,
                 log_path=a.log,policy_type='skill',skill_action_mask=True,
                 entropy_coef=a.entropy_coef,movement_mask=a.movement_mask,
                 kl_anchor=parse_kl_anchor(a.kl_anchor),critic_warmup=a.critic_warmup,
                 force_skill_none=a.force_skill_none,game_seed_base=a.game_seed_base)


if __name__ == '__main__':
    main()
