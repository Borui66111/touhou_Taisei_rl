"""M108 Bomb rule v2 ("Bomb-rule coverage v2") -- a fixed rule, no training; thin wrapper over the pinned M98 rule.

STATUS: prepared before the step-0 selection, NEVER RUN. M108 stopped at step 0 (no trigger met the preregistered
rate bound -> FALSIFIED at step 0; evidence/m108_bomb2_20261211/README.md), so EXTRA_FAMILY / EXTRA_T stay unset and
rule v2 fails closed. Kept for a possible re-brief; it is not allowlisted for runners and has no preregistration.

Brief claude/taisei-rsi-worker-brief-20261211-d.md task M108 (lane B). tti_shield_bomb.py (M98, sha256 c3c14a5b...)
is NOT edited: its pure rule bomb_rule, its observation readers, BombState, make_bomb_env (Bomb execution + native
confirmation record) and replay are reused unchanged. Only the decision of WHEN to request a Bomb changes:

  Rule v2: request a Bomb at a decision iff
      ALIVE   (decision-state observation skill_state[0] = native player.alive; new gate: no request while dead /
               respawning -- M104/M105 issued most Stage 6 requests while dead, all no-ops), AND
      stock > 0 AND no Bomb active (as M98), AND
      ( the M98 rule fires (S30F reason 'fallback' AND t_new <= 10), OR
        the ONE extra trigger fires: EXTRA = (family, T) chosen in M108 step 0 on spent logs only
        (research/rsi/evidence/m108_bomb2_20261211/step0/selection.json), from the pre-declared family
          A(T): the policy's own pick a* (before the shield) has predicted first hit <= T   (ExtGuard row col 3),
          B(T): the action played after the shield's pick has predicted first hit <= T     (row col 4 / col 3),
          C(T): min over the valid (wall-masked) movement actions of the predicted first hit <= T
                (tti_shield.predicted_first_hit of the policy's own TSKILL3 v1 vector, ppo_v2 wall mask) ).
  The Bomb is issued on the same step as the shield's movement, exactly as M98 (via tsb.make_bomb_env).
  Requests are recorded as [decision, stock, t_new, source] with source 'm98' / 'extra' / 'both' (M98 records 3).

Pieces: extra_trigger(...) and rule_v2(...) pure (tested); BombGuard2(inner, state) = tsb.BombGuard semantics with
rule v2 (same fail-closed sync checks).
"""
from __future__ import annotations

import tti_shield
import tti_shield_bomb as tsb

TSB_SHA = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'
FAMILIES = ('A', 'B', 'C')
EXTRA_FAMILY = None      # set from the step-0 selection before the first M108 episode (see module docstring)
EXTRA_T = None
ALIVE_INDEX = 0          # obs['skill_state'][0] = float(native player.alive)
ROW_MOVE, ROW_A, ROW_OVER, ROW_T_CHOSEN = 0, 1, 2, 3


def obs_alive(obs):
    return bool(round(float(obs['skill_state'][ALIVE_INDEX])))


def played_t(row):
    """TTI of the action actually played: t_new if the shield overrode / fell back, else t_chosen."""
    return row[tsb.ROW_T_NEW] if (int(row[ROW_OVER]) or int(row[tsb.ROW_FALLBACK])) else row[ROW_T_CHOSEN]


def min_valid_t(t, valid):
    vt = [t[a] for a in valid if t[a] is not None]
    return min(vt) if vt else None


def extra_trigger(family, T, row, min_valid=None):
    """Pure: does the extra trigger (family, T) fire on this decision? row = ExtGuard row; min_valid for family C."""
    if family not in FAMILIES:
        raise ValueError(family)
    v = {'A': row[ROW_T_CHOSEN], 'B': played_t(row), 'C': min_valid}[family]
    return v is not None and int(v) <= int(T)


def rule_v2(alive, stock, bomb_active, m98_fires, extra_fires):
    """Pure rule v2 -> source string ('m98' / 'extra' / 'both') or None."""
    if not alive or int(stock) <= 0 or bool(bomb_active) or not (m98_fires or extra_fires):
        return None
    return 'both' if m98_fires and extra_fires else ('m98' if m98_fires else 'extra')


class BombGuard2:
    """inner: M93 ExtGuard (callable (obs, move) -> action; .rows; .cap.x = the policy's observation vector)."""
    def __init__(self, inner, state, family=None, T=None):
        self.inner, self.state = inner, state
        self.family = EXTRA_FAMILY if family is None else family
        self.T = EXTRA_T if T is None else T
        if self.family not in FAMILIES or self.T is None:
            raise RuntimeError('rule v2: the extra trigger is not set (fail closed)')

    @property
    def rows(self):
        return self.inner.rows

    def __call__(self, obs, move):
        st = self.state
        if st.pending or st.decisions != st.steps:
            raise RuntimeError('bomb guard v2: decision / step out of sync (action_repeat must be 1; fail closed)')
        a = self.inner(obs, move)
        row = self.inner.rows[-1]
        if int(row[ROW_A]) != int(a):
            raise RuntimeError('bomb guard v2: inner row != returned action (fail closed)')
        mv = None
        if self.family == 'C':
            from native_rl.ppo_v2 import movement_action_mask
            t = tti_shield.predicted_first_hit(self.inner.cap.x[0].tolist())
            if t[int(row[ROW_MOVE])] != row[ROW_T_CHOSEN]:
                raise RuntimeError('bomb guard v2: recomputed TTI != shield row (fail closed)')
            mask = movement_action_mask(obs)
            mv = min_valid_t(t, [k for k in range(tti_shield.N_ACTIONS) if bool(mask[k])])
        stock, active = tsb.obs_stock(obs), tsb.obs_bomb_active(obs)
        m98 = tsb.bomb_rule(row[tsb.ROW_FALLBACK], row[tsb.ROW_T_NEW], stock, active)
        ex = extra_trigger(self.family, self.T, row, mv)
        src = rule_v2(obs_alive(obs), stock, active, m98, ex)
        if st.enabled and src is not None:
            st.pending = True
            st.requests.append([st.decisions, stock, row[tsb.ROW_T_NEW], src])
        st.decisions += 1
        return a
