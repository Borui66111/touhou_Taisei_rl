"""M156 LIFE5 rule (brief claude/taisei-rsi-worker-brief-20261216-g.md, lane A 3) -- pure, observation-only, no parameter to tune.

While an extra-LIFE item (that type only) is on screen in the agent's own observation and the player is alive, the player walks under it:
  target     (item x, max(item y, 430)): the item falls to the bottom, so the player never climbs for it.
  candidates the unmasked movement actions for which the active shield predicts no hit within 30 frames and whose next position is not above y = 430
             (a player who is already higher may stay level or go down, never up).
  choice     the candidate whose next position (one decision = one frame, clamped to the playable bounds) is nearest to the target; ties by the
             policy's logit order, then the lower index.
  The rule is silent, and the stack acts as usual, when no such item is on screen, the player is not alive, the shield predicts a hit within 30 frames
  for the policy's own action (the shield is about to act), or there is no candidate.
Nothing here knows the stage, the frame or the place of the item. Imports only math and the pure helpers of native_rl.obs_tskill3.
"""
from __future__ import annotations

import math

from native_rl import obs_tskill3 as t3

ITEM_LIFE = 10                         # src/item.h: ITEM_PIV = 1 ... ITEM_LIFE = 10
FLOOR_Y, H = 430.0, 30
WIDTH, HEIGHT = 480.0, 560.0           # observation scales (native_rl/env.py _observe)


def player_xy(obs):
    return float(obs['player'][0]) * WIDTH, float(obs['player'][1]) * HEIGHT


def life_items(obs):
    """[(x, y)] of the LIFE items on screen, from obs['items'] rows [type, dx / 480, dy / 560, ...]."""
    px, py = player_xy(obs)
    xy = [(px + float(r[1]) * WIDTH, py + float(r[2]) * HEIGHT) for r in obs['items'] if int(round(float(r[0]))) == ITEM_LIFE]
    return [(x, y) for x, y in xy if 0.0 <= x <= WIDTH and 0.0 <= y <= HEIGHT]


def next_xy(px, py, a):
    vx, vy = t3.action_velocity(a)
    return min(max(px + vx, t3.X_MIN), t3.X_MAX), min(max(py + vy, t3.Y_MIN), t3.Y_MAX)


def safe(first):
    """First-hit frame (0 = none within the horizon) -> no hit predicted within H frames."""
    return int(first) <= 0 or int(first) > H


def choose(obs, move, first, logits):
    """(action, target) or (None, reason). first = the shield's 18 predicted first-hit frames; logits = masked movement logits (-inf = masked)."""
    if not bool(obs['skill_state'][0]):
        return None, 'not alive'
    items = life_items(obs)
    if not items:
        return None, 'no item'
    if not safe(first[int(move)]):
        return None, 'shield acts'
    px, py = player_xy(obs)
    ix, iy = min(items, key=lambda q: math.hypot(q[0] - px, q[1] - py))
    target, top = (ix, max(iy, FLOOR_Y)), min(py, FLOOR_Y)
    best = None
    for a in range(18):
        if logits[a] == -math.inf or not safe(first[a]):
            continue
        x, y = next_xy(px, py, a)
        if y < top - 1e-6:
            continue
        key = (round(math.hypot(x - target[0], y - target[1]), 6), -float(logits[a]), a)
        if best is None or key < best:
            best = key
    return (None, 'no candidate') if best is None else (best[2], target)
