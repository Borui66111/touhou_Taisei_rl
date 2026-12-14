"""M81 test-time TTI shield (brief claude/taisei-rsi-worker-brief-20261209-d.md, task M81) -- pure, observation-only.

The shield is a fixed reflex layer on top of a deployed student policy. It reads ONLY
  (i)  the observation vector the policy consumed at this decision (the 612-feature TSKILL3 v1 vector the E28r /
       E24 children are fed; only the 18 per-action time-to-impact entries x[552:570] are used), and
  (ii) the policy's own decision output at this decision: its movement logits after the deployed wall mask
       (masked actions are -inf) and the action it chose.
It never sees the simulator: no get_state, no fork, no oracle, no environment object (fail closed by construction;
this module imports nothing but `math`, and the tests check that by AST and with poisoned inputs).

TSKILL3 v1 time-to-impact encoding (obs_tskill3.py, features 552-569): for movement action a = 0..17, 1 - t/60 where t
in 1..60 is the first frame at which the linearly extrapolated player point is inside an enemy bullet's collision
ellipse or a collision-active laser segment's half-width; 0 = no impact within 60 frames (t = 60 also encodes as 0).

Rule (brief, fixed before any data): let a* be the policy's chosen action and t(a) the predicted first-hit frame
(None = none within the horizon). If t(a*) <= h and some valid (unmasked) action predicts no hit within h, override a*
with the valid action of LATEST predicted first hit (no predicted hit counts as later than any frame); ties are broken
by the policy's logit order (higher logit first), then by the lower action index. Otherwise keep a*.
"""
from __future__ import annotations

import math

TTI_OFFSET = 552          # obs_tskill3: N_BASE 546 + 4 wall + 2 velocity
N_ACTIONS = 18
HORIZON = 60
H_CHOICES = (8, 15, 30)   # brief: h in {8, 15, 30}


def predicted_first_hit(x):
    """Per action, the predicted first-hit frame t in 1..59 (int) or None (no hit predicted within the horizon),
    decoded from the TSKILL3 v1 entries x[552:570] = 1 - t/60."""
    out = []
    for a in range(N_ACTIONS):
        v = float(x[TTI_OFFSET + a])
        if not math.isfinite(v) or v < -1e-6 or v > 1.0 + 1e-6:
            raise ValueError(f'time-to-impact feature out of range at action {a}: {v!r}')
        if v <= 1e-6:
            out.append(None)
        else:
            t = int(round(HORIZON * (1.0 - v)))
            if not 0 <= t < HORIZON:
                raise ValueError(f'decoded first-hit frame out of range at action {a}: {t}')
            out.append(max(t, 1))
    return out


def shield_action(x, masked_logits, chosen, h):
    """(action, overridden, info). x: the policy's observation vector; masked_logits: its 18 movement logits after
    the wall mask (-inf = masked); chosen: the action the policy picked; h: the shield horizon in frames."""
    if int(h) not in H_CHOICES:
        raise ValueError(f'h must be one of {H_CHOICES}')
    lg = [float(v) for v in masked_logits]
    if len(lg) != N_ACTIONS:
        raise ValueError('need 18 movement logits')
    valid = [a for a in range(N_ACTIONS) if lg[a] != -math.inf]
    chosen = int(chosen)
    if chosen not in valid:
        raise ValueError('chosen action is masked')
    t = predicted_first_hit(x)
    later = lambda a: HORIZON + 1 if t[a] is None else t[a]   # noqa: E731  (no predicted hit = latest)
    info = {'t_chosen': t[chosen]}
    danger = t[chosen] is not None and t[chosen] <= h
    escape = [a for a in valid if later(a) > h]
    if not danger or not escape:
        info['reason'] = 'safe' if not danger else 'no_escape'
        return chosen, False, info
    best = sorted(valid, key=lambda a: (-later(a), -lg[a], a))[0]
    info.update(reason='override', t_new=t[best])
    return best, best != chosen, info
