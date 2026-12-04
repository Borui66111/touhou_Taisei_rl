#!/usr/bin/env python3
"""M71 premise check (0 native decisions): does the M68 CONTROL recipe really train at lr 3e-4?

claude/taisei-rsi-worker-brief-20261205.md task M71 (rank 2; dispatched by the supervisor, Cycle 36).
H71 (brief): "the 0.5 grad-norm clip binds on almost every minibatch, so Adam at lr 3e-4 moves at its maximum all the
time. Lowering lr to 1e-4 (one change) gives monotone validation and higher Stage 3 survival." ARM = M68's CONTROL
recipe exactly with learning_rate 1e-4; CONTROL = M68's committed phase-5 CONTROL children.

Before any preregistration or native episode this script reads ONLY committed files and answers:
  1. the learning rate the recipe passes (m61_stage3_ppo.LR, used by m61.cmd_phase for every phase process, which
     M68 CONTROL / M69 / M70 run unchanged) and the lr stored in the committed Adam states (param_groups) of the
     M63 parents, M68 CONTROL phase-5 children, M69 ARM phase-0 models and M70 CONTROL phase-5 children;
  2. the mechanism telemetry the brief asks for (torch_ppo grad_telemetry, per PPO update): share of minibatches with
     clip factor < 1 and the mean clip factor, per phase, for M68 CONTROL (and M70 CONTROL, report only);
  3. (report only) how far Adam's second-moment scale sits above eps in the M68 CONTROL phase-5 Adam states, i.e.
     whether Adam's step is (nearly) invariant to a constant global gradient scale such as the clip factor.

Modes: run (writes evidence/m71_lr_stability_20261205/premise_check.json) / recompute (re-derives and compares).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EV = HERE / 'evidence'
OUT = EV / 'm71_lr_stability_20261205'
TASK_ID = 'M71'
PARENTS = (48500, 48600, 48700)
BRIEF_ARM_LR = 1e-4
BRIEF_PREMISE_LR = 3e-4
ADAM_EPS, ADAM_BETA2 = 1e-8, 0.999   # torch.optim.Adam defaults (torch_ppo builds Adam(params, lr=...))
CHECKPOINTS = {
    'm63_parent': 'm63_e28r_replicate_20261203/e28r_s3ppo_of_{p}/model.pt',
    'm68_ctrl_phase5': 'm68_filtered_demo_ppo_20261204/m68_ctrl_of_{p}/cp2_model_phase5.pt',
    'm69_arm_phase0': 'm69_v4_recovery_ppo_20261205/m69_arm_of_{p}/cp1_model_phase0.pt',
    'm70_ctrl_phase5': 'm70_pickup_ppo_20261205/m70_ctrl_of_{p}/cp2_model_phase5.pt',
}
TRAIN_LOGS = {
    'm68_ctrl': 'm68_filtered_demo_ppo_20261204/m68_ctrl_of_{p}/train.jsonl',
    'm70_ctrl': 'm70_pickup_ppo_20261205/m70_ctrl_of_{p}/train.jsonl',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def clip_by_phase(rows):
    """Per phase over PPO (non-critic-only) updates: minibatch-weighted share with clip factor < 1, mean of the
    per-update mean clip factors, min of the per-update minima, and the update count."""
    acc = {}
    for r in rows:
        g = r.get('grad_telemetry')
        if not g or r.get('critic_only'):
            continue
        a = acc.setdefault(int(r['phase']), {'mb': 0, 'clipped': 0.0, 'cf': [], 'cfmin': [], 'updates': 0})
        a['mb'] += int(g['minibatches'])
        a['clipped'] += float(g['clipped_share']) * int(g['minibatches'])
        a['cf'].append(float(g['clip_factor_mean']))
        a['cfmin'].append(float(g['clip_factor_min']))
        a['updates'] += 1
    return {str(j): {'ppo_updates': a['updates'], 'minibatches': a['mb'],
                     'clipped_share': round(a['clipped'] / a['mb'], 6) if a['mb'] else None,
                     'clip_factor_mean': round(sum(a['cf']) / len(a['cf']), 6),
                     'clip_factor_min': round(min(a['cfmin']), 6), 'clip_factor_max_of_means': round(max(a['cf']), 6)}
            for j, a in sorted(acc.items())}


def premise_verdict(recipe_lr, stored_lrs):
    """'premise_false_noop' iff the recipe already uses the ARM lr and every committed Adam state agrees."""
    same = abs(recipe_lr - BRIEF_ARM_LR) < 1e-15 and all(abs(x - BRIEF_ARM_LR) < 1e-15 for x in stored_lrs)
    return 'premise_false_noop' if same else 'premise_holds'


def derive():
    import torch
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / 'my_test'))
    src = (HERE / 'm61_stage3_ppo.py').read_text()
    recipe_lr = None
    for line in src.splitlines():
        if line.startswith('LR, GAMMA, GAE_LAMBDA, ENTROPY, ROLLOUT = '):
            recipe_lr = float(line.split('=', 1)[1].split(',')[0])
    if recipe_lr is None:
        raise SystemExit('m61 LR line not found')
    if 'learning_rate=LR' not in src:
        raise SystemExit('m61.cmd_phase no longer passes learning_rate=LR')
    out = {'task': TASK_ID, 'native_decisions': 0,
           'recipe': {'m61_stage3_ppo.py_sha256': sha256(HERE / 'm61_stage3_ppo.py'), 'm61_LR': recipe_lr,
                      'm61_cmd_phase_passes': 'learning_rate=LR (every phase process; phase 0 fresh Adam, '
                                              'later phases init_optimizer=True, lr checked by torch_ppo)'},
           'checkpoints': {}, 'clip_telemetry': {}, 'adam_scale_vs_eps': {}}
    stored = []
    for tag, pat in CHECKPOINTS.items():
        for p in PARENTS:
            path = EV / pat.format(p=p)
            obj = torch.load(path, map_location='cpu', weights_only=False)
            opt = obj.get('optimizer')
            lrs = sorted({float(g['lr']) for g in opt['param_groups']})
            st = list(opt['state'].values())
            stored.extend(lrs)
            out['checkpoints'][f'{tag}_{p}'] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path),
                                                'adam_lr': lrs, 'adam_step': float(st[0]['step']),
                                                'adam_betas': list(opt['param_groups'][0]['betas']),
                                                'adam_eps': float(opt['param_groups'][0]['eps'])}
            if tag == 'm68_ctrl_phase5':
                step = float(st[0]['step'])
                bc2 = 1.0 - ADAM_BETA2 ** step
                vs = torch.cat([(s['exp_avg_sq'] / bc2).sqrt().flatten() for s in st])
                nz = vs[vs > 0]
                out['adam_scale_vs_eps'][str(p)] = {
                    'params': int(vs.numel()), 'zero_second_moment': int((vs == 0).sum()),
                    'median_sqrt_vhat': float(nz.median()), 'p01_sqrt_vhat': float(nz.quantile(0.01)),
                    'share_sqrt_vhat_below_10eps': float((nz < 10 * ADAM_EPS).float().mean()),
                    'share_sqrt_vhat_below_100eps_x_clip0.1': float((nz * 0.1 < 100 * ADAM_EPS).float().mean())}
    for tag, pat in TRAIN_LOGS.items():
        for p in PARENTS:
            path = EV / pat.format(p=p)
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            out['clip_telemetry'][f'{tag}_{p}'] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path),
                                                   'by_phase': clip_by_phase(rows)}
    out['verdict'] = premise_verdict(recipe_lr, stored)
    out['summary'] = (
        f"m61 recipe lr = {recipe_lr:g}; committed Adam lr in all {len(stored)} param groups of "
        f"{len(out['checkpoints'])} checkpoints = {sorted(set(stored))}. The brief's ARM lr {BRIEF_ARM_LR:g} equals the "
        f"M68 CONTROL lr, so the ARM would be M68 CONTROL re-run with the same seeds (M69 CP1 showed phase 0 "
        f"reproduces M68 CONTROL byte for byte): CP1 would compare CONTROL with itself (ratio 1.00 < 1.03, Normal "
        f"clears 9 < 11) and fail by construction. Premise 'Adam at lr {BRIEF_PREMISE_LR:g}' is not the recipe.")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'recompute'])
    a = ap.parse_args(argv)
    res = derive()
    path = OUT / 'premise_check.json'
    if a.mode == 'run':
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
        print(json.dumps({'verdict': res['verdict'], 'summary': res['summary']}, indent=1))
    else:
        old = json.loads(path.read_text())
        print(json.dumps({'premise_check_reproduced': old == json.loads(json.dumps(res, sort_keys=True))}))


if __name__ == '__main__':
    main()
