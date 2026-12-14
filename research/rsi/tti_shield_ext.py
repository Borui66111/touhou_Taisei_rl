"""M93 test-time shield wrapper (brief claude/taisei-rsi-worker-brief-20261210-d.md, task M93) -- pure,
observation-only; tti_shield.py (M81, sha256 1ceaa6d4...) is left unchanged and reused.

Same inputs as tti_shield.shield_action (the policy's own TSKILL3 v1 observation vector x, its masked movement
logits, its chosen action) and the same decoding (tti_shield.predicted_first_hit, t in 1..59, None = no hit predicted
within the 60-frame window; t = 60 encodes as 0, so h = 59 is the largest decodable horizon). Two parameters:
  h         horizon in frames, 1 <= h <= 59 (M81 allowed only 8 / 15 / 30);
  fallback  False = M81 rule exactly (override a* only if t(a*) <= h AND some valid action predicts no hit within h);
            True  = additionally, when t(a*) <= h and NO valid action is free of a predicted hit within h, play the
                    valid action with the latest predicted first hit (ties: higher logit, then lower index) instead of
                    a*.
In both modes the override target is the same: the valid action of latest predicted first hit (no predicted hit counts
as later than any frame), ties by the policy's logit order (higher first), then the lower action index.
"""
from __future__ import annotations

import math

import tti_shield

H_MIN, H_MAX = 1, tti_shield.HORIZON - 1


def shield_action_ext(x, masked_logits, chosen, h, fallback=False):
    """(action, overridden, info); see the module docstring."""
    h = int(h)
    if not H_MIN <= h <= H_MAX:
        raise ValueError(f'h must be in {H_MIN}..{H_MAX}')
    lg = [float(v) for v in masked_logits]
    if len(lg) != tti_shield.N_ACTIONS:
        raise ValueError('need 18 movement logits')
    valid = [a for a in range(tti_shield.N_ACTIONS) if lg[a] != -math.inf]
    chosen = int(chosen)
    if chosen not in valid:
        raise ValueError('chosen action is masked')
    t = tti_shield.predicted_first_hit(x)
    later = lambda a: tti_shield.HORIZON + 1 if t[a] is None else t[a]   # noqa: E731
    info = {'t_chosen': t[chosen]}
    danger = t[chosen] is not None and t[chosen] <= h
    escape = [a for a in valid if later(a) > h]
    if not danger or (not escape and not fallback):
        info['reason'] = 'safe' if not danger else 'no_escape'
        return chosen, False, info
    best = sorted(valid, key=lambda a: (-later(a), -lg[a], a))[0]
    info.update(reason='override' if escape else 'fallback', t_new=t[best])
    return best, best != chosen, info
