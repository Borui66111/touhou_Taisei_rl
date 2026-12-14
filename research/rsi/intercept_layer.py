"""M133 lower-band horizontal intercept layer (brief claude/taisei-rsi-worker-brief-20261214-d.md, lane A, task M133)
-- pure, observation-only.

The layer sits between a deployed student policy and the unchanged M81 TTI shield, like M130's poc_layer, but it never
climbs: it only changes the HORIZONTAL component of the policy's action, toward a falling item the player can reach,
while the player stays in the lower band. It reads ONLY
  (i)  the TSKILL3 v1 feature row the policy consumed at this decision (612 floats), and
  (ii) the policy's own movement logits after the deployed wall mask (-inf = masked) and the action it chose.
It never sees the simulator: no get_state, no fork, no oracle, no environment object. This module imports nothing but
`math`.

Feature conventions (my_test/native_rl/obs_tskill3.py item_block and the TSKILL3 v1 layout; same as poc_layer.py):
  player y (px)  = x[1] * 560                  (env obs['player'][1] = py / 560; screen y grows DOWNWARD)
  boss active    = x[8]                         (obs['boss'][0]; 1.0 while a boss fight is active)
  item k (k = 0..7, the 8 nearest by distance; empty slot = all zeros):
      dx_k (px)  = x[570 + 5k] * 480            (item.x - player.x)
      dy_k (px)  = x[570 + 5k + 1] * 560        (item.y - player.y; dy < 0 = the item is ABOVE the player)

Rule (brief, fixed before any data):
  gate = boss inactive (x[8] < 0.5) AND player y >= 300 px AND among the 8 nearest items at least one QUALIFIES:
         |dx| > 10 px (outside the grab radius) AND dy < 0 (above the player) AND |dx| <= |dy| (reachable at the
         player's speed before it passes);
  target = the qualifying item with the smallest |dy| (ties: the nearer slot, i.e. the lower index k);
  gate true  -> proposal = horizontal direction sign(dx_target), the policy action's OWN vertical component and focus
                flag kept (never vertical up unless the policy chose it); if that proposal is masked (logit -inf), keep
                the policy action;
  gate false -> the policy action unchanged.
The proposal then goes through the M81 shield (tti_shield.shield_action, h* = 30) exactly as the policy's action would.
"""
from __future__ import annotations

import math

N_ACTIONS = 18
WIDTH, HEIGHT = 480.0, 560.0
PLAYER_Y_INDEX = 1
BOSS_ACTIVE_INDEX = 8
ITEM_OFFSET = 570
N_ITEMS, ITEM_STRIDE = 8, 5
N_ITEM_FEATURES = N_ITEMS * ITEM_STRIDE
MIN_PLAYER_Y = 300.0            # lower band: player y >= 300 px
GRAB_DX = 10.0                  # |dx| > 10 px: outside the grab radius
# ppo_v2.DIRECTIONS (index 0 stay, then the 8 directions; actions 9-17 = the same with Focus); checked in the tests.
DIRECTIONS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))


def action_of(dx, dy, focus):
    return DIRECTIONS.index((int(dx), int(dy))) + (9 if focus else 0)


def items_px(x):
    """[(dx px, dy px)] of the 8 nearest-item slots."""
    return [(float(x[ITEM_OFFSET + ITEM_STRIDE * k]) * WIDTH, float(x[ITEM_OFFSET + ITEM_STRIDE * k + 1]) * HEIGHT)
            for k in range(N_ITEMS)]


def qualifies(dx, dy):
    return abs(dx) > GRAB_DX and dy < 0 and abs(dx) <= abs(dy)


def select_target(boss_active, player_y, items):
    """-> slot index of the target item, or None when the gate is false. items = [(dx px, dy px)] x 8."""
    if float(boss_active) >= 0.5 or float(player_y) < MIN_PLAYER_Y:
        return None
    best = None
    for k, (dx, dy) in enumerate(items):
        if qualifies(dx, dy) and (best is None or abs(dy) < abs(items[best][1])):
            best = k
    return best


def proposal_for(policy_action, target_dx):
    """Horizontal toward the target, the policy action's own vertical component and focus flag kept."""
    a = int(policy_action)
    if not 0 <= a < N_ACTIONS:
        raise ValueError('movement action out of range')
    _, vy = DIRECTIONS[a % 9]
    return action_of(1 if float(target_dx) > 0 else -1, vy, a >= 9)


def propose(x, masked_logits, policy_action, gate_fn=None):
    """(proposed action, info). x: the policy's feature row; masked_logits: its 18 masked movement logits;
    policy_action: the action the policy chose (must be unmasked). gate_fn(boss, player_y, items) -> target slot or
    None (default: select_target)."""
    gate_fn = select_target if gate_fn is None else gate_fn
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
    items = items_px(x)
    if not all(math.isfinite(v) for v in [y, boss] + [c for it in items for c in it]):
        raise ValueError('non-finite layer input')
    k = gate_fn(boss, y, items)
    info = {'gate': k is not None, 'target': k, 'player_y': y, 'masked_proposal': False}
    if k is None:
        return a, info
    p = proposal_for(a, items[k][0])
    if lg[p] == -math.inf:
        info['masked_proposal'] = True
        return a, info
    return p, info
