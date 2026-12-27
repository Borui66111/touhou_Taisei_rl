"""M159 rules AIM and AIMB (brief claude/taisei-rsi-worker-brief-20261217.md, lane B 3) -- pure, observation-only, nothing to tune.

AIM: while a very big fairy is on screen well above the player, the player stands under it, so that the shots that need alignment hit it until it dies.
  active     the player is alive, no boss is active, no LIFE item is on screen (then LIFE5 acts), and a damageable enemy with max HP >= 20,000 is on screen at
             least 100 px above the player (only super fairies, 28,000 HP, qualify).
  target     (enemy x, 500). With several such enemies: the one nearest in x, then the lower spawn id.
  candidates the unmasked movement actions for which the active shield predicts no hit within 30 frames and whose next position is not above y = 430 (a player
             who is already higher may stay level or go down, never up) -- exactly LIFE5's candidates.
  choice     the candidate whose next position is nearest to the target; ties by the policy's logit order, then the lower index (LIFE5's).
  The rule is silent, and the stack acts as usual, when it is not active, when the shield predicts a hit within 30 frames for the policy's own action, or when
  there is no candidate.
AIMB: AIM, plus one Bomb for each such enemy: requested once, at the first decision >= 600 frames after the enemy was first seen at which it is still alive, the
  player is alive and within 60 px of its x, and the stock is >= 2. (The brief fixes these numbers; AIMB is played only if AIM fails the mechanism gate on
  collection.)
Enemies are read from the player's own snapshot, as tti_fork_swept.body_rows does. Nothing here knows the stage, the frame or the place. Imports only math, the
LIFE5 rule's helpers and the pure helpers of native_rl.obs_tskill3."""
from __future__ import annotations

import math

import life5_layer as ll

MIN_HP, ABOVE, TARGET_Y = 20_000.0, 100.0, 500.0
BOMB_AGE, BOMB_DX, BOMB_STOCK = 600, 60.0, 2


def big_enemies(snapshot):
    """[(spawn_id, x, y, hp, max_hp, damageable)] of the enemies with max HP >= 20,000 whose centre is on screen."""
    return [(int(e.spawn_id), float(e.position.x), float(e.position.y), float(e.hp), float(e.max_hp), int(bool(e.damageable)))
            for e in snapshot[1]['enemies'] if e.max_hp >= MIN_HP and 0.0 <= e.position.x <= ll.WIDTH and 0.0 <= e.position.y <= ll.HEIGHT]


def target_enemy(obs, bigs):
    """(enemy, None) or (None, reason)."""
    if not bool(obs['skill_state'][0]):
        return None, 'not alive'
    px, py = ll.player_xy(obs)
    q = [e for e in bigs if e[5] and e[2] <= py - ABOVE]
    if not q:
        return None, 'no enemy'
    if float(obs['boss'][0]):
        return None, 'boss'
    if ll.life_items(obs):
        return None, 'life item'
    return min(q, key=lambda e: (abs(e[1] - px), e[0])), None


def choose(obs, move, first, logits, bigs):
    """(action, enemy) or (None, reason). first = the shield's 18 predicted first-hit frames; logits = masked movement logits (-inf = masked)."""
    e, why = target_enemy(obs, bigs)
    if e is None:
        return None, why
    if not ll.safe(first[int(move)]):
        return None, 'shield acts'
    px, py = ll.player_xy(obs)
    top, best = min(py, ll.FLOOR_Y), None
    for a in range(18):
        if logits[a] == -math.inf or not ll.safe(first[a]):
            continue
        x, y = ll.next_xy(px, py, a)
        if y < top - 1e-6:
            continue
        key = (round(math.hypot(x - e[1], y - TARGET_Y), 6), -float(logits[a]), a)
        if best is None or key < best:
            best = key
    return (None, 'no candidate') if best is None else (best[2], e)


def bomb_wanted(obs, stock, bigs, first_seen, bombed, i):
    """AIMB: the spawn id of the enemy to Bomb at observation i, or None. first_seen = {spawn id: observation index}; bombed = ids already served."""
    if not bool(obs['skill_state'][0]) or float(obs['boss'][0]) or int(stock) < BOMB_STOCK:
        return None
    px, py = ll.player_xy(obs)
    for e in sorted(bigs):
        if e[5] and e[0] not in bombed and e[2] <= py - ABOVE and abs(e[1] - px) <= BOMB_DX and i - first_seen[e[0]] >= BOMB_AGE:
            return e[0]
    return None
