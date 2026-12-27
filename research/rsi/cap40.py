"""M159: play Stage 6 to 40,000 frames with the pinned drivers (brief claude/taisei-rsi-worker-brief-20261217.md, lane B 3, "Cap").

The frame cap is ours, not the game's, and nothing the policy, the shield or a rule reads depends on it (native_rl/env.py uses max_frames for the truncation
test only; obs timing = frame / 3600). The pinned M112 driver knows two caps (20k, 30k). install() adds a third one around M139's bind (every child and
loader goes through it), in the three places where M112 branches on the cap:
  1. e9.EPW[40000] = 40,015, the worst case of one episode;
  2. m112.apply at the 40k cap: m93.value20 = 40,000 if cleared else alive frames (M105's value_cap with the cap 40,000);
  3. m112.genuine at the 40k cap: M98's check with "before the cap" meaning frames < 40,000 (M105's genuine30 with the cap 40,000), + M104's stage check.
At any other cap all three behave exactly as before. No pinned file is edited."""
from __future__ import annotations

CAP40, CAP30 = 40_000, 30_000


def value40(rep):
    return CAP40 if rep.get('cleared') else int(rep['alive_frames'])


def cap_fails(fails, frames, cap):
    """Pure (tested). M98's failed checks with M97's 'before_cap' (frames < 20,000) replaced by frames < cap."""
    rest = set(fails) - {'before_cap'}
    if not int(frames) < int(cap):
        rest.add('before_cap')
    return sorted(rest)


def install(e9):
    """Wrap e9.bind once. Returns the wrapped bind."""
    if getattr(e9.bind, 'cap40', False):
        return e9.bind
    m112, m105, m104 = e9.m112, e9.m112.m105, e9.m104
    e9.EPW[CAP40] = CAP40 + m112.EP_SLACK
    bind0, apply0, genuine0 = e9.bind, e9._PRISTINE['apply'], e9._PRISTINE['genuine']

    def apply(group, cp='cp1'):
        m93 = apply0(group, cp)
        if m112.STAGES[group][2] == CAP40:
            m93.value20 = value40
        return m93

    def genuine(x, group):
        st, d, cap, _ = m112.STAGES[group]
        if cap != CAP40:
            return genuine0(x, group)
        fails = cap_fails(m105._ORIG['m98_genuine'](x['ep'], x['obs'], m112.BOMB, d)[1], x['ep']['report']['frames'], CAP40)
        if not m104.stage_ok(m104._stage_rec(x['prefix']), x['obs'], st):
            fails = sorted(set(fails) | {'stage_values'})
        return not fails, fails

    def bind():
        r = bind0()
        m112.apply, m112.genuine = apply, genuine
        return r
    bind.cap40 = True
    e9.bind = bind
    return bind


def cleared_by(ep, frames=CAP30):
    """A clear that the older 30k tables would have counted."""
    return bool(ep['report'].get('cleared')) and int(ep['report']['frames']) < int(frames)
