"""M98 shield-triggered Bomb wrapper ("skills for nowhere to hide") -- a fixed rule, no training, no tuning.

Brief claude/taisei-rsi-worker-brief-20261210-g.md task M98 (lane A; unchanged in brief 2026-12-11). Thin wrapper:
tti_shield.py (M81) and tti_shield_ext.py (M93) are NOT edited; the movement decision is M93's S30F guard
(tti_shield_ext.shield_action_ext(h = 30, fallback = True), as wrapped by m93_shield_sweep.ExtGuard) unchanged.
Lane B's M100 pins this file by sha256 -- never edit it after its first commit; add a new file instead.

Rule (fixed before any M98 episode):
  BOMB at a decision iff
    the S30F shield's reason at this decision is 'fallback' (t(a*) <= 30 and NO valid action free of a predicted
      hit within 30 frames -> the least-bad action was played), AND
    the played fallback action's predicted first hit t_new <= T_BOMB = 10 frames, AND
    the Bomb stock > 0 (decision-state observation player[6] = native player.bombs), AND
    no Bomb is active (decision-state observation skill_state[7] = native player.bomb_active == 0).
  The Bomb is issued on the same step as the fallback movement (action (move, 1)); everything else is identical
  (movement = the fallback action). CONTROL = S30F unchanged (no Bomb ever).

Pieces (all generic over stage / difficulty; task drivers bind seeds and gates):
  bomb_rule(...)        pure rule above (tested);
  BombGuard(inner, st)  wraps a guard with M93 ExtGuard rows [move, a, over, t_chosen, t_new, fallback_flag]: calls it
                        unchanged, reads its last row, applies bomb_rule on the decision observation and sets
                        st.pending; exposes .rows = inner.rows (so M93's fail-closed row checks run unchanged);
  make_bomb_env(base, st, out_path, force_step=None)
                        TaiseiEnv subclass: if st.pending, the step's skill becomes 1 (Bomb); records per Bomb request
                        the native confirmation (bombs_used delta, stock before / after, bomb_active transition), every
                        life loss (step, stock and bomb_active before), native bomb-active and invulnerable alive frames;
                        writes <out_path> (json) on __exit__. force_step (plumbing checks only, never in a counted
                        episode) requests a Bomb at that step index regardless of the rule;
  replay(env_cls, cfg, seed, moves, bomb_steps)
                        open-loop re-simulation of an episode from its executed movement actions and Bomb steps.
One native Taisei init per process (the caller runs one episode per process); action_repeat must be 1 (one decision =
one env step), checked fail-closed.
"""
from __future__ import annotations

import json
import pathlib

H = 30
FALLBACK = True
T_BOMB = 10
STOCK_INDEX = 6          # obs['player'][6] = float(native player.bombs)
BOMB_ACTIVE_INDEX = 7    # obs['skill_state'][7] = float(native player.bomb_active)
INVULN_INDEX = 7         # obs['player'][7] = float(native player.invulnerable)
SKILL_NONE, SKILL_BOMB = 0, 1
ROW_T_NEW, ROW_FALLBACK = 4, 5


def bomb_rule(fallback, t_new, stock, bomb_active, t_max=T_BOMB):
    """Pure rule: True iff fallback AND t_new is a predicted hit frame <= t_max AND stock > 0 AND no Bomb active."""
    return bool(fallback) and t_new is not None and int(t_new) <= int(t_max) and int(stock) > 0 and not bool(bomb_active)


def obs_stock(obs):
    return int(round(float(obs['player'][STOCK_INDEX])))


def obs_bomb_active(obs):
    return bool(round(float(obs['skill_state'][BOMB_ACTIVE_INDEX])))


class BombState:
    """Shared between the guard (decides) and the env (executes); one episode per process."""
    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self.pending = False
        self.decisions = 0           # guard calls
        self.steps = 0               # env steps
        self.requests = []           # [decision index, stock, t_new]


class BombGuard:
    """inner: a guard with M93 ExtGuard semantics (callable (obs, move) -> action; .rows rows as above)."""
    def __init__(self, inner, state):
        self.inner, self.state = inner, state

    @property
    def rows(self):
        return self.inner.rows

    def __call__(self, obs, move):
        st = self.state
        if st.pending or st.decisions != st.steps:
            raise RuntimeError('bomb guard: decision / step out of sync (action_repeat must be 1; fail closed)')
        a = self.inner(obs, move)
        row = self.inner.rows[-1]
        if int(row[1]) != int(a):
            raise RuntimeError('bomb guard: inner row != returned action (fail closed)')
        stock, active = obs_stock(obs), obs_bomb_active(obs)
        if st.enabled and bomb_rule(row[ROW_FALLBACK], row[ROW_T_NEW], stock, active):
            st.pending = True
            st.requests.append([st.decisions, stock, row[ROW_T_NEW]])
        st.decisions += 1
        return a


def make_bomb_env(base, state, out_path, force_step=None):
    rec = {'bombs': [], 'life_losses': [], 'bomb_active_alive_frames': 0, 'invulnerable_alive_frames': 0,
           'steps': 0, 'bomb_steps': [], 'forced_step': force_step, 'rule': {'h': H, 'fallback': FALLBACK,
                                                                              't_bomb': T_BOMB}}

    class BombEnv(base):
        def step(self, action):
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            skill = int(action[1]) if isinstance(action, (tuple, list)) else SKILL_NONE
            if skill != SKILL_NONE:
                raise RuntimeError('bomb env: the policy harness must request skill 0 (fail closed)')
            i = state.steps
            forced = force_step is not None and i == int(force_step)
            if state.pending or forced:
                skill = SKILL_BOMB
                state.pending = False
            obs, reward, term, trunc, info = super().step((move, skill))
            state.steps += 1
            rec['steps'] = state.steps
            if skill == SKILL_BOMB:
                rec['bomb_steps'].append(i)
                rec['bombs'].append({'step': i, 'forced': bool(forced),
                                     'requested_skill': int(info.get('requested_skill', -1)),
                                     'bombs_before': info.get('bombs_before'), 'bombs_after': info.get('bombs_after'),
                                     'bombs_used_delta': int(info.get('bombs_used_delta', 0)),
                                     'bomb_active': [info.get('bomb_active_before'), info.get('bomb_active_after')],
                                     'alive': [info.get('player_alive_before'), info.get('player_alive_after')]})
            if info.get('player_alive_before') and not info.get('player_alive_after'):
                rec['life_losses'].append({'step': i, 'stock_before': info.get('bombs_before'),
                                           'bomb_active_before': info.get('bomb_active_before')})
            if info.get('player_alive_after'):
                rec['bomb_active_alive_frames'] += int(bool(info.get('bomb_active_after')))
                rec['invulnerable_alive_frames'] += int(bool(round(float(obs['player'][INVULN_INDEX]))))
            return obs, reward, term, trunc, info

        def __exit__(self, *exc):
            rec['requests'] = list(state.requests)
            rec['decisions'] = state.decisions
            rec['confirmed'] = sum(1 for b in rec['bombs'] if b['bombs_used_delta'] > 0)
            pathlib.Path(out_path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    return BombEnv


def replay(env_cls, cfg, seed, moves, bomb_steps):
    """Open-loop re-simulation: step i plays (moves[i], 1 if i in bomb_steps else 0). -> dict."""
    bs = set(int(s) for s in bomb_steps)
    steps, info, term, obs = 0, {}, False, None
    with env_cls(cfg) as env:
        obs, info = env.reset(seed=int(seed))
        for i, m in enumerate(moves):
            obs, _, term, trunc, info = env.step((int(m), SKILL_BOMB if i in bs else SKILL_NONE))
            steps += 1
            if term or trunc:
                break
        deaths, bombs_used = int(obs['deaths']), int(obs['bombs_used'])
    return {'steps': steps, 'final_digest': str(int(info['digest'])), 'frames': int(info['frames']),
            'deaths': deaths, 'won': bool(info.get('won')), 'terminated': bool(term), 'bombs_used': bombs_used}
