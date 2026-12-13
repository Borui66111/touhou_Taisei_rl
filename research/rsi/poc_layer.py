"""M130 POC pickup layer (brief claude/taisei-rsi-worker-brief-20261214-c.md, lane A, task M130) -- pure,
observation-only.

The layer sits between a deployed student policy and the unchanged M81 TTI shield. It reads ONLY
  (i)  the TSKILL3 v1 feature row the policy consumed at this decision (612 floats; used: x[1] = player y / 560,
       x[8] = boss active flag, x[570:610] = the 8 nearest items x [dx/480, dy/560, power, point, other]), and
  (ii) the policy's own movement logits after the deployed wall mask (-inf = masked) and the action it chose.
It never sees the simulator: no get_state, no fork, no oracle, no environment object. This module imports nothing
but `math`; the gate function is injected by the caller (the M130 driver passes the pinned
m74_gate_teacher.gate1_from_features, ab7034c3...), so the tests can check both the AST and the gate binding.

Rule (brief, fixed before any data):
  gate G1 = gate_fn(x[8], x[570:610]) (m74: boss inactive AND >= 1 of the 8 nearest items has dy < -28 px);
  G1 true  -> proposal = the policy action's horizontal direction and focus flag, with vertical = UP if the player's
              y (x[1] * 560) > 140.0 (m73.POC_TARGET_Y), else vertical = none; if that proposal is masked (wall
              mask, logit -inf), keep the policy action;
  G1 false -> the policy action unchanged.
The proposal then goes through the M81 shield (tti_shield.shield_action, h* = 30) exactly as the policy's action
would; the shield's fallback ordering still uses the policy's masked logits.
"""
from __future__ import annotations

import math

N_ACTIONS = 18
HEIGHT = 560.0                 # ppo_v2.HEIGHT / env: obs['player'][1] = py / 560
PLAYER_Y_INDEX = 1             # env obs['player'] = [px/480, py/560, vx, vy, focused, lives, bombs, invulnerable]
BOSS_ACTIVE_INDEX = 8          # len(obs['player']) = 8 -> obs['boss'][0] = boss active (torch_ppo.features order)
ITEM_OFFSET = 570              # obs_tskill3: N_BASE 546 + 4 walls + 2 velocity + 18 TTI
N_ITEM_FEATURES = 40           # 8 items x 5
POC_TARGET_Y = 140.0           # m73_poc_teacher.POC_TARGET_Y
# ppo_v2.DIRECTIONS (index 0 stay, then the 8 directions; actions 9-17 = the same with Focus); checked in the tests.
DIRECTIONS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))
UP = -1


def action_of(dx, dy, focus):
    """The movement action with direction (dx, dy) and the given focus flag."""
    return DIRECTIONS.index((int(dx), int(dy))) + (9 if focus else 0)


def proposal_for(policy_action, player_y):
    """The gate-true proposal: the policy action's horizontal direction and focus flag, vertical UP iff
    player_y > 140.0, else vertical none."""
    a = int(policy_action)
    if not 0 <= a < N_ACTIONS:
        raise ValueError('movement action out of range')
    dx, _ = DIRECTIONS[a % 9]
    return action_of(dx, UP if float(player_y) > POC_TARGET_Y else 0, a >= 9)


def propose(x, masked_logits, policy_action, gate_fn):
    """(proposed action, info). x: the policy's feature row; masked_logits: its 18 masked movement logits;
    policy_action: the action the policy chose (must be unmasked); gate_fn(boss_active, item_features) -> bool."""
    lg = [float(v) for v in masked_logits]
    if len(lg) != N_ACTIONS:
        raise ValueError('need 18 movement logits')
    a = int(policy_action)
    if lg[a] == -math.inf:
        raise ValueError('policy action is masked')
    if len(x) < ITEM_OFFSET + N_ITEM_FEATURES:
        raise ValueError('feature row too short')
    y = float(x[PLAYER_Y_INDEX]) * HEIGHT
    boss = float(x[BOSS_ACTIVE_INDEX])
    items = [float(v) for v in x[ITEM_OFFSET:ITEM_OFFSET + N_ITEM_FEATURES]]
    if not all(math.isfinite(v) for v in items + [y, boss]):
        raise ValueError('non-finite layer input')
    g = bool(gate_fn(boss, items))
    info = {'gate': g, 'player_y': y, 'masked_proposal': False}
    if not g:
        return a, info
    p = proposal_for(a, y)
    if lg[p] == -math.inf:
        info['masked_proposal'] = True
        return a, info
    return p, info
