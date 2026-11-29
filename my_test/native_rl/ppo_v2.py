"""PPO v2 helpers (brief M10): wall action mask and KL anchor. Torch-free at import time.

Wall bounds are VERIFIED at source (taisei-project/taisei@5668c41b, the rebuilt simulator):
  src/player.c:170-177 player_move(): plr->pos = cwclamp(lastpos + delta, ofs, vp - ofs) with
  ofs = PLR_MIN_BORDER_DIST (src/player.h:53, = 16) and vp = (VIEWPORT_W, VIEWPORT_H)
  (src/global.h:29-30, = 480.0, 560.0); src/sim/taisei_sim.c exports plr->pos unchanged.
  Hence the player centre is clamped to x in [16, 464], y in [16, 544] (y grows downward).
"""
from __future__ import annotations

WALL_MASK_VERSION = 'taisei_wall_mask_v1_margin12'
PLAYABLE_BOUNDS = (16.0, 464.0, 16.0, 544.0)  # left, right, top, bottom (px), verified above
DIRECTIONS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0),
              (-1, -1), (1, -1), (-1, 1), (1, 1))  # env.DIRECTIONS contract; 9-17 = Focus
STAY_ACTIONS = (0, 9)
WIDTH, HEIGHT = 480.0, 560.0


def player_px(obs):
    p = obs['player']
    return float(p[0]) * WIDTH, float(p[1]) * HEIGHT


def movement_action_mask(obs, bounds=PLAYABLE_BOUNDS, margin=12.0):
    """18 booleans: False for a movement whose x or y component points outward while the
    player is within `margin` px of that boundary. Stay actions (0, 9) are always valid."""
    px, py = player_px(obs)
    return movement_mask_px(px, py, bounds, margin)


def movement_mask_px(px, py, bounds=PLAYABLE_BOUNDS, margin=12.0):
    left, right, top, bottom = bounds
    near_l, near_r = px <= left + margin, px >= right - margin
    near_t, near_b = py <= top + margin, py >= bottom - margin
    mask = []
    for a in range(18):
        dx, dy = DIRECTIONS[a % 9]
        outward = ((near_l and dx < 0) or (near_r and dx > 0)
                   or (near_t and dy < 0) or (near_b and dy > 0))
        mask.append(not outward)
    for a in STAY_ACTIONS:
        mask[a] = True
    return mask


def apply_movement_mask(logits, masks):
    import torch
    m = torch.as_tensor(masks, dtype=torch.bool, device=logits.device)
    if m.shape != logits.shape:
        raise ValueError('Movement mask shape must match movement logits')
    if not torch.all(m.any(dim=-1)):
        raise ValueError('Movement mask must leave at least one action valid')
    return logits.masked_fill(~m, -torch.inf)


def categorical_kl(child_logits, parent_logits):
    """KL(pi_child || pi_parent) per row; masked (-inf) entries contribute 0."""
    import torch
    lp = torch.log_softmax(child_logits, dim=-1)
    lq = torch.log_softmax(parent_logits, dim=-1)
    p = lp.exp()
    keep = p > 0  # mask before subtracting, so no -inf - -inf (nan) reaches the backward pass
    zero = torch.zeros_like(lp)
    term = p * (torch.where(keep, lp, zero) - torch.where(keep, lq, zero))
    return term.sum(dim=-1)


def kl_coef(start, end, progress):
    """Linear decay from start to end, progress clipped to [0, 1]."""
    progress = min(1.0, max(0.0, float(progress)))
    return float(start) + (float(end) - float(start)) * progress


def parse_kl_anchor(text):
    if text is None:
        return None
    a, b = text.split(':')
    a, b = float(a), float(b)
    if a < 0 or b < 0:
        raise ValueError('KL anchor coefficients must be >= 0')
    return a, b


def game_seed(base, episode_index, cycle=1000):
    """Training game seeds base, base+1, ... cycled within `cycle` (47000-47999 for v2)."""
    return int(base) + int(episode_index) % int(cycle)
