"""Gymnasium-compatible (five-value step) adapter over the real Taisei game runtime.

Intentionally no fallback/toy physics: without a compiled upstream engine, it fails.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import pathlib
import sys
from .taisei_ffi import (NativeTaisei, BUTTON_UP, BUTTON_DOWN, BUTTON_LEFT,
    BUTTON_RIGHT, BUTTON_FOCUS, BUTTON_SHOT, BUTTON_BOMB, BUTTON_SPECIAL, PROJECTILE_ENEMY,
    STATUS_WON, STATUS_LOST, STATUS_RUNNING, STATUS_ABORTED, STATUS_ERROR)

DIRECTIONS = (0, BUTTON_UP, BUTTON_DOWN, BUTTON_LEFT, BUTTON_RIGHT,
              BUTTON_UP | BUTTON_LEFT, BUTTON_UP | BUTTON_RIGHT,
              BUTTON_DOWN | BUTTON_LEFT, BUTTON_DOWN | BUTTON_RIGHT)

def action_buttons(action: int, auto_shoot: bool = True) -> int:
    if not 0 <= action < 18:
        raise ValueError("Action index must be 0..17")
    return DIRECTIONS[action % 9] | (BUTTON_FOCUS if action >= 9 else 0) | (BUTTON_SHOT if auto_shoot else 0)

@dataclass
class EnvConfig:
    library_path: str
    resource_path: str | None = None
    storage_path: str | None = None
    stage_id: int = 1
    difficulty: int = 2
    character: int = 0
    shot_mode: int = 0
    practice: bool = False
    frames_per_action: int = 1
    max_frames: int = 30000
    max_projectiles: int = 64
    max_laser_samples: int = 16
    survival_weight: float = 1.0
    damage_weight: float = 0.02
    graze_weight: float = 0.001
    death_penalty: float = -10.0
    loss_penalty: float = -10.0
    win_bonus: float = 20.0
    no_bomb_bonus: float = 0.0
    # Reward v2 (PPO v2, brief M10). Inert unless reward_version == 'v2'; v1 is unchanged.
    reward_version: str = 'v1'
    reward_scale: float = 0.01          # v2 only: applied to the total (units: alive frames)
    v2_death_penalty: float = -300.0    # per death increment
    v2_bomb_cost: float = -100.0        # per confirmed Bomb (bombs_used_delta)
    shaping_weight: float = 1.0         # w in Phi(s) = w * clip(max_a score / S, -1, 0)
    shaping_scale: float | None = None  # S; required (> 0) when shaping_weight != 0
    shaping_gamma: float = 0.999        # must equal the learner's gamma
    stay_penalty: float = -0.5
    stay_regret_threshold: float = 5.0  # M2 high-regret threshold
    # Stay-term definition (M28 / v2.2). 'command' = v2.0/v2.1 (keyed on the stay command move % 9 == 0;
    # unchanged). 'displacement' = v2.2: keyed on the realised net player displacement over the last
    # stay_window_frames frames (incl. this step) being < stay_min_displacement_px, with the regret
    # rule evaluated for the stay action (scores[0]) regardless of the command.
    stay_rule: str = 'command'
    stay_window_frames: int = 16
    stay_min_displacement_px: float = 5.625  # Reimu unfocused speed, src/plrmodes/reimu.c:39-41

REWARD_V2_FIELDS = ('reward_version', 'reward_scale', 'v2_death_penalty', 'v2_bomb_cost',
                    'shaping_weight', 'shaping_scale', 'shaping_gamma', 'stay_penalty',
                    'stay_regret_threshold', 'stay_rule', 'stay_window_frames',
                    'stay_min_displacement_px')
REWARD_V2_DEFAULTS = {k: EnvConfig.__dataclass_fields__[k].default for k in REWARD_V2_FIELDS}

# Named reward presets (QA-3). The dataclass defaults above are v2.0 (shaping inert at w = 1, stay -0.5:
# both falsified in E11); the standing PPO v2.1 values (strategy §3; E12/E14 drivers) live here so CLI and
# workflow runs cannot silently train with v2.0. S = 29.4489 is the M10 scale (T-20261128-81).
REWARD_PRESETS = {
    'v2.1': dict(reward_version='v2', shaping_scale=29.4489, shaping_weight=250.0, shaping_gamma=0.999,
                 stay_penalty=-3.0),
    # v2.2 (brief 2026-11-30 M28): v2.1 field for field except the stay term, which is keyed on the
    # realised net displacement over W = 16 frames < d = 5.625 px (Reimu's unfocused per-frame speed:
    # src/plrmodes/reimu.c:39-41 PLR_PROP_SPEED 5.625 unfocused / 2.5 focused; src/player.c:1350-1351
    # normalises the input direction, src/player.c:171-179 scales it by PLR_PROP_SPEED and clamps).
    'v2.2': dict(reward_version='v2', shaping_scale=29.4489, shaping_weight=250.0, shaping_gamma=0.999,
                 stay_penalty=-3.0, stay_rule='displacement', stay_window_frames=16,
                 stay_min_displacement_px=5.625),
}
STAY_RULES = ('command', 'displacement')


def reward_v1(cfg, *, survival_reward, graze_delta, boss_damage, death_delta, won, lost):
    """The unchanged v1 reward (same operations in the same order as before M10)."""
    reward=(survival_reward
           +max(0,int(graze_delta))*cfg.graze_weight
           +max(0.0,float(boss_damage))*cfg.damage_weight
           +cfg.death_penalty*max(0,int(death_delta)))
    if won:
        reward+=cfg.win_bonus
    if lost:
        reward+=cfg.loss_penalty
    return reward


def _default_score_fn():
    """Lazy import of the unchanged E2 teacher risk model (research/rsi/risk_aware_teacher.py)."""
    here = pathlib.Path(__file__).resolve().parents[2] / 'research' / 'rsi'
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from risk_aware_teacher import risk_aware_scores
    return risk_aware_scores


def shaping_potential(scores, weight, scale):
    """Phi(s) = w * clip(max_a scores[a] / S, -1, 0)."""
    if not weight:
        return 0.0
    return float(weight) * min(0.0, max(-1.0, max(scores) / float(scale)))


def is_vulnerable_alive(obs):
    """Pre-step alive and not invulnerable (same state set as survival_dodge_audit v2)."""
    return bool(obs['skill_state'][0]) and not bool(obs['player'][7])


def reward_v2_components(cfg, *, survival_reward, graze_delta, boss_damage, death_delta,
                         bombs_used_delta, won, terminated, move, pre_obs, pre_scores,
                         post_scores, net_displacement=None):
    """Per-step reward v2 components in alive-frame units (unscaled). Pure; tested.

    Phi of a terminal (WON/LOST) successor is 0, so the shaping telescopes to -Phi(s_0)
    over a terminated episode and cannot change the optimal policy (Ng et al. 1999)."""
    phi_s = shaping_potential(pre_scores, cfg.shaping_weight, cfg.shaping_scale) if pre_scores else 0.0
    phi_next = (0.0 if terminated or not post_scores else
                shaping_potential(post_scores, cfg.shaping_weight, cfg.shaping_scale))
    stay = 0.0
    rule = getattr(cfg, 'stay_rule', 'command')
    if rule == 'command':
        if (move % 9 == 0 and pre_scores and is_vulnerable_alive(pre_obs)
                and max(pre_scores) - pre_scores[move] > cfg.stay_regret_threshold):
            stay = float(cfg.stay_penalty)
    elif rule == 'displacement':
        if (net_displacement is not None and pre_scores and is_vulnerable_alive(pre_obs)
                and max(pre_scores) - pre_scores[0] > cfg.stay_regret_threshold
                and net_displacement < cfg.stay_min_displacement_px):
            stay = float(cfg.stay_penalty)
    else:
        raise ValueError(f'unknown stay_rule {rule!r}')
    comp = {
        'survival': float(survival_reward),
        'death': float(cfg.v2_death_penalty) * max(0, int(death_delta)),
        'bomb': float(cfg.v2_bomb_cost) * max(0, int(bombs_used_delta)),
        'graze': max(0, int(graze_delta)) * cfg.graze_weight,
        'damage': max(0.0, float(boss_damage)) * cfg.damage_weight,
        'win': float(cfg.win_bonus) if won else 0.0,
        'shaping': float(cfg.shaping_gamma) * phi_next - phi_s,
        'stay': stay,
    }
    comp['total_unscaled'] = sum(comp.values())
    comp['phi_s'] = phi_s
    comp['phi_next'] = phi_next
    comp['reward_scale'] = float(cfg.reward_scale)
    comp['total'] = comp['total_unscaled'] * float(cfg.reward_scale)
    if rule == 'displacement':   # report-only telemetry (counts; summed per rollout by torch_ppo)
        comp['tele_v22_stay_fired'] = 1.0 if stay else 0.0
        comp['tele_v22_window_full'] = 0.0 if net_displacement is None else 1.0
        comp['tele_v21_stay_would_fire'] = 1.0 if (
            move % 9 == 0 and pre_scores and is_vulnerable_alive(pre_obs)
            and max(pre_scores) - pre_scores[move] > cfg.stay_regret_threshold) else 0.0
    return comp


def window_net_displacement(history, post_pos, window):
    """history: pre-step player positions (px) of the consecutive alive steps since the last
    reset/respawn, newest last, already including this step's pre-step position. Returns the net
    displacement |post_pos - pre-step position W-1 steps ago| covering exactly `window` frames, or
    None while fewer than `window` steps are available (the v2.2 term cannot fire then)."""
    if len(history) < window:
        return None
    x0, y0 = history[-window]
    return math.hypot(post_pos[0] - x0, post_pos[1] - y0)


def update_stay_window(history, pre_alive, pre_pos, post_pos, window):
    """In-place v2.2 window update for one step; returns the net displacement (or None). The window
    resets on death/respawn: a step whose pre-step state is not alive clears it, so only consecutive
    pre-step-alive steps count; it keeps at most `window` pre-step positions."""
    if not pre_alive:
        history.clear()
        return None
    history.append(pre_pos)
    del history[:-int(window)]
    return window_net_displacement(history, post_pos, window)

class TaiseiEnv:
    def __init__(self, cfg: EnvConfig, native=None, score_fn=None):
        if cfg.reward_version not in ('v1', 'v2'):
            raise ValueError("reward_version must be 'v1' or 'v2'")
        if cfg.reward_version == 'v2':
            if cfg.frames_per_action != 1:
                raise ValueError('reward v2 requires one-frame actions')
            if cfg.stay_rule not in STAY_RULES:
                raise ValueError(f'stay_rule must be one of {STAY_RULES}')
            if cfg.stay_rule == 'displacement' and not (int(cfg.stay_window_frames) >= 1
                                                        and float(cfg.stay_min_displacement_px) > 0):
                raise ValueError('displacement stay rule needs stay_window_frames >= 1 and d > 0')
            if cfg.shaping_weight and not (cfg.shaping_scale and cfg.shaping_scale > 0):
                raise ValueError('reward v2 shaping needs shaping_scale S > 0 (fixed in M10 evidence)')
        if cfg.frames_per_action < 1 or cfg.max_frames < 1:
            raise ValueError("frame counts must be positive")
        if cfg.max_projectiles < 1 or cfg.max_laser_samples < 1:
            raise ValueError("observation capacities must be positive")
        self.cfg = cfg
        self.native = native if native is not None else NativeTaisei(cfg.library_path,
            resource_path=cfg.resource_path, storage_path=cfg.storage_path)
        self.prev = None
        self.elapsed = 0
        self._score_fn = score_fn
        self._obs = None
        self._scores = None
        self._pos_hist = []   # v2.2 only: pre-step positions of consecutive alive steps

    def _risk_scores(self, obs):
        if self._score_fn is None:
            self._score_fn = _default_score_fn()
        return list(self._score_fn(obs))

    def _observe(self, snapshot):
        st, arrays = snapshot
        p, b = st.player, st.boss
        px, py = p.position.x, p.position.y
        # Sort by predicted closest approach, not just current distance.
        threats = []
        for z in arrays["projectiles"]:
            if z.category != PROJECTILE_ENEMY:
                continue
            dx, dy = z.position.x-px, z.position.y-py
            vx, vy = z.velocity.x-p.velocity.x, z.velocity.y-p.velocity.y
            v2 = vx*vx+vy*vy
            t = min(30.0, max(0.0, -(dx*vx+dy*vy)/v2)) if v2 > 1e-9 else 0.0
            closest = math.hypot(dx+vx*t,dy+vy*t)
            threats.append((closest, math.hypot(dx,dy), z))
        threats.sort(key=lambda x:(x[0],x[1]))
        bullets = []
        for _,__,z in threats[:self.cfg.max_projectiles]:
            bullets.append([(z.position.x-px)/480,(z.position.y-py)/560,
                z.velocity.x/20,z.velocity.y/20,z.collision_size.x/30,
                z.collision_size.y/30,1.0])
        while len(bullets)<self.cfg.max_projectiles:
            bullets.append([0.0]*7)
        laser_points = []
        for laser in arrays["lasers"]:
            if not laser.collision_active:
                continue
            for q in arrays["laser_points"][laser.first_point:laser.first_point+laser.point_count]:
                laser_points.append((math.hypot(q.position.x-px,q.position.y-py),q))
        laser_points.sort(key=lambda item:item[0])
        lasers = [[(q.position.x-px)/480,(q.position.y-py)/560,q.half_width/30,1.0]
                  for _,q in laser_points[:self.cfg.max_laser_samples]]
        while len(lasers) < self.cfg.max_laser_samples:
            lasers.append([0.0]*4)
        items=[]
        for item in arrays["items"]:
            items.append([float(item.item_type), (item.position.x-px)/480,
                (item.position.y-py)/560, float(item.age_frames)/3600,
                float(item.collect_frame)/3600, float(item.attracted),
                float(item.pickup_value)])
        timing=[float(st.logical_frame)/3600.0,float(p.death_timer)/120.0,
            float(p.respawn_timer)/120.0,float(p.recovery_timer)/120.0,
            float(p.bomb_progress),float(p.bomb_trigger_frame)/3600.0,
            float(p.bomb_end_frame)/3600.0]
        skill_state=[float(p.alive),float(p.invulnerable),float(p.recovering),
            float(p.bombs)/8.0,float(p.bomb_fragments)/8.0,
            float(p.stored_power)/400.0,float(p.effective_power)/400.0,
            float(p.bomb_active),float(p.power_surge_active),
            float(p.power_surge_positive)/100.0,float(p.power_surge_negative)/100.0]
        return {"player": [px/480,py/560,p.velocity.x/20,p.velocity.y/20,
                    float(p.focused),float(p.lives),float(p.bombs),float(p.invulnerable)],
                "boss": [float(b.active),(b.position.x-px)/480,(b.position.y-py)/560,
                    b.hp/max(b.max_hp,1.0),float(b.phase_type),float(b.remaining_timeout_frames)/3600],
                "bullets":bullets,"lasers":lasers,"projectile_count":int(st.projectile_count),
                "laser_count":int(st.laser_count),"graze":int(st.graze),
                "deaths":int(st.deaths),"status":int(st.episode_status),
                "gameplay_digest":int(st.gameplay_digest),"timing":timing,
                "skill_state":skill_state,"items":items,"score":int(st.score),
                "point_item_value":int(p.point_item_value),"bombs_used":int(st.bombs_used),
                "logical_frame":int(st.logical_frame)}

    def reset(self, seed=1234):
        self.elapsed = 0
        self.prev = self.native.reset(seed=seed,stage_id=self.cfg.stage_id,
            difficulty=self.cfg.difficulty,character=self.cfg.character,
            shot_mode=self.cfg.shot_mode,practice=self.cfg.practice)
        obs = self._observe(self.prev)
        if self.cfg.reward_version == 'v2':
            self._obs = obs
            self._scores = self._risk_scores(obs)
            self._pos_hist = []
        return obs,{"seed":seed,"stage_id":self.cfg.stage_id}

    def step(self, action):
        if self.prev is None:
            raise RuntimeError("Reset before step")
        before = self.prev[0]
        if before.episode_status != STATUS_RUNNING:
            raise RuntimeError("Game episode is no longer running; reset")
        frames=min(self.cfg.frames_per_action,self.cfg.max_frames-self.elapsed)
        if frames <= 0:
            raise RuntimeError("Time limit reached; reset")
        skill = 0
        move = action
        if isinstance(action, (tuple, list)):
            if len(action) != 2:
                raise ValueError("Skill action must be (movement, skill)")
            move, skill = action
            if not 0 <= int(skill) <= 2:
                raise ValueError("Skill index must be 0 (none), 1 (bomb), or 2 (special)")
            move = int(move)
            skill = int(skill)
        buttons = action_buttons(move)
        if skill == 1:
            buttons |= BUTTON_BOMB
        elif skill == 2:
            buttons |= BUTTON_SPECIAL
        after=self.native.step(buttons,frames=frames)
        self.elapsed += frames
        st=after[0]
        if st.episode_status in (STATUS_ABORTED, STATUS_ERROR):
            raise RuntimeError(f"Native Taisei episode aborted/errored: status={st.episode_status}")
        survival_frames=max(0,int(st.logical_frame)-int(before.logical_frame))
        player_before, player_after = before.player, st.player
        bombs_used_delta = int(st.bombs_used) - int(before.bombs_used)
        skill_telemetry = {
            "requested_skill": int(skill),
            "logical_frame_before": int(before.logical_frame),
            "logical_frame_after": int(st.logical_frame),
            "player_alive_before": bool(player_before.alive),
            "player_alive_after": bool(player_after.alive),
            "bombs_before": int(player_before.bombs),
            "bombs_after": int(player_after.bombs),
            "bombs_used_before": int(before.bombs_used),
            "bombs_used_after": int(st.bombs_used),
            "bombs_used_delta": bombs_used_delta,
            "bomb_use_confirmed": bombs_used_delta > 0,
            "bomb_active_before": int(player_before.bomb_active),
            "bomb_active_after": int(player_after.bomb_active),
            "power_surge_active_before": int(player_before.power_surge_active),
            "power_surge_active_after": int(player_after.power_surge_active),
            "power_surge_positive_before": float(player_before.power_surge_positive),
            "power_surge_positive_after": float(player_after.power_surge_positive),
            "power_surge_negative_before": float(player_before.power_surge_negative),
            "power_surge_negative_after": float(player_after.power_surge_negative),
        }
        # At one-frame action boundaries, the resulting native alive flag tells
        # whether this frame was survived. Wider strides hide intermediate states.
        survival_reward=(survival_frames*self.cfg.survival_weight
            if self.cfg.frames_per_action == 1 and bool(st.player.alive) else 0.0)
        terminated=st.episode_status in (STATUS_WON,STATUS_LOST)
        truncated=not terminated and self.elapsed>=self.cfg.max_frames
        reward=reward_v1(self.cfg, survival_reward=survival_reward,
            graze_delta=int(st.graze)-int(before.graze), boss_damage=float(st.boss.recent_damage),
            death_delta=int(st.deaths)-int(before.deaths), won=st.episode_status==STATUS_WON,
            lost=terminated and st.episode_status==STATUS_LOST)
        obs=self._observe(after)
        reward_components=None
        if self.cfg.reward_version == 'v2':
            post_scores = self._risk_scores(obs)
            net_displacement = None
            if self.cfg.stay_rule == 'displacement':
                net_displacement = update_stay_window(
                    self._pos_hist, bool(player_before.alive),
                    (float(player_before.position.x), float(player_before.position.y)),
                    (float(player_after.position.x), float(player_after.position.y)),
                    int(self.cfg.stay_window_frames))
            reward_components = reward_v2_components(self.cfg,
                survival_reward=survival_reward, graze_delta=int(st.graze)-int(before.graze),
                boss_damage=float(st.boss.recent_damage),
                death_delta=int(st.deaths)-int(before.deaths), bombs_used_delta=bombs_used_delta,
                won=st.episode_status==STATUS_WON, terminated=terminated, move=int(move),
                pre_obs=self._obs, pre_scores=self._scores, post_scores=post_scores,
                net_displacement=net_displacement)
            reward = reward_components['total']
            self._obs, self._scores = obs, post_scores
        info={"frames":self.elapsed,"survival_reward":float(survival_reward),
              "boss_damage":float(st.boss.recent_damage),
              "graze_delta":int(st.graze)-int(before.graze),
              "death_delta":int(st.deaths)-int(before.deaths),
              "won":st.episode_status==STATUS_WON,"digest":int(st.gameplay_digest),
              "status":int(st.episode_status), **skill_telemetry}
        if reward_components is not None:
            info["reward_components"] = reward_components
        self.prev=after
        return obs,float(reward),bool(terminated),bool(truncated),info

    def close(self): self.native.close()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()
