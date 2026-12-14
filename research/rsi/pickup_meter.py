#!/usr/bin/env python3
"""Item-pickup meter (M70, brief claude/taisei-rsi-worker-brief-20261205.md): read-only, from get_state only.

No simulator patch and no core-module change: the meter reads the FFI snapshots that native_rl.taisei_ffi already
returns (`Item`: spawn_id, item_type, position, collect_frame, attracted, pickup_value; `PlayerState`: position,
stored_power, alive; `State`: deaths, score) and compares consecutive snapshots (one decision = one frame).

Definition (source facts, Taisei public source at the my_test/sim_rebuild lock):
* An item spawn_id present in the pre-step snapshot and absent from the post-step snapshot has **disappeared**.
  In `process_items` (src/item.c:255-374) an item leaves the list only when it is grabbed (src/item.c:316, distance
  to the player < ITEM_GRAB_RADIUS = 10 px, src/item.c:17-20) or when it moves downward out of bounds
  (src/item.c:367, `item_out_of_bounds` src/item.c:218-226).
* A disappeared item is **collected** iff at its last sighting `attracted = 1` (the game's `auto_collect != 0`,
  src/sim/taisei_sim.c:789: attracted items fly to the player at 7 + auto_collect px/frame, src/item.c:195-196, and
  cannot leave the screen) **or** its last-seen distance to the player (player position of the last-seen snapshot
  or of the snapshot where it vanished, whichever is closer) is <= ITEM_GRAB_RADIUS. Otherwise it is **lost**.
* `collect_frame >= 0` is NOT used: the game initialises `collecttime = 0` for every item (src/item.c:143) and keeps
  it after a released attraction (src/item.c:309-313), so `collect_frame >= 0` holds for every item (also for items
  that fall off the screen); using it would count every lost item as collected.
* Power ground truth: a grabbed ITEM_POWER adds POWER_VALUE = 5 and an ITEM_POWER_MINI adds POWER_VALUE_MINI = 1 to
  `power_stored` (src/item.c:323-333, src/item.h:106-107), clamped to [0, PLR_MAX_POWER_STORED = 600]
  (src/player.c:131-134, src/player.h:33). `pickup_value` is the 0.1-1.0 collect value (src/item.c:239-243,
  ITEM_MIN/MAX_VALUE src/item.h:109-110), not a power amount (the brief's literal formula is reported, not gated).
* Types (src/item.h:21-30): 1 PIV, 2 POINTS, 3 POWER_MINI, 4 POWER, 5 SURGE, 6 VOLTAGE, 7 BOMB_FRAGMENT,
  8 LIFE_FRAGMENT, 9 BOMB, 10 LIFE. Classes as obs_tskill3: point = {1, 2}, power = {3, 4}, other = the rest.
* Auto-collect line: an alive player above y < VIEWPORT_H / 3.5 = 160 (Reimu PLR_PROP_POC, src/plrmodes/reimu.c:43-44)
  attracts every item (src/item.c:294-296); report-only y-band histogram of where pickups happen.
"""
from __future__ import annotations

import math

ITEM_GRAB_RADIUS = 10.0          # src/item.c:20
IMPOSSIBLE_FACTOR = 2.0          # brief CP1 (b): > 2 x radius, not attracted, no collect frame
POWER_VALUE = {4: 5, 3: 1}       # src/item.h:106-107 (ITEM_POWER, ITEM_POWER_MINI)
PLR_MAX_POWER_STORED = 600       # src/player.h:33
POC_Y = 560.0 / 3.5              # VIEWPORT_H / 3.5 (Reimu), src/plrmodes/reimu.c:43-44
POINT_TYPES = frozenset((1, 2))
POWER_TYPES = frozenset((3, 4))
CLASSES = ('point', 'power', 'other')
Y_BANDS = ('above_poc', 'below_poc')


def item_class(t):
    t = int(t)
    return 'point' if t in POINT_TYPES else 'power' if t in POWER_TYPES else 'other'


def items_of(snapshot):
    """{spawn_id: (type, x, y, attracted, collect_frame, pickup_value)} of an FFI snapshot (state, arrays)."""
    _, arr = snapshot
    return {int(z.spawn_id): (int(z.item_type), float(z.position.x), float(z.position.y), int(z.attracted),
                              int(z.collect_frame), float(z.pickup_value)) for z in arr['items']}


def player_of(snapshot):
    """(x, y, alive, stored_power, deaths, score) of an FFI snapshot."""
    st, _ = snapshot
    p = st.player
    return (float(p.position.x), float(p.position.y), int(p.alive), int(p.stored_power), int(st.deaths),
            int(st.score))


def diff(pre_items, pre_player, post_items, post_player):
    """One decision. Pure (plain tuples in, dict out); tested.

    Returns {'collected': [(spawn_id, type, class, d_last, attracted, collect_frame, pickup_value, y_band)],
             'lost': [...same...], 'power_check': {...}}."""
    px0, py0 = pre_player[0], pre_player[1]
    px1, py1 = post_player[0], post_player[1]
    collected, lost = [], []
    for sid in sorted(set(pre_items) - set(post_items)):
        t, x, y, att, cf, pv = pre_items[sid]
        d0 = math.hypot(x - px0, y - py0)
        d1 = math.hypot(x - px1, y - py1)
        d = min(d0, d1)
        rec = (sid, t, item_class(t), round(d0, 3), att, cf, pv, 'above_poc' if py0 < POC_Y else 'below_poc')
        (collected if (att or d <= ITEM_GRAB_RADIUS) else lost).append(rec)
    n_power = [r for r in collected if r[2] == 'power']
    exp = sum(POWER_VALUE[r[1]] for r in n_power)
    literal = sum(r[6] for r in n_power)
    d_pow = int(post_player[3]) - int(pre_player[3])
    eligible = bool(n_power) and bool(pre_player[2]) and bool(post_player[2]) \
        and int(post_player[4]) == int(pre_player[4]) and int(post_player[3]) < PLR_MAX_POWER_STORED \
        and int(pre_player[3]) < PLR_MAX_POWER_STORED
    return {'collected': collected, 'lost': lost,
            'power_check': {'eligible': eligible, 'expected': exp, 'delta_stored_power': d_pow,
                            'consistent': eligible and exp == d_pow,
                            'literal_pickup_value_sum': literal,
                            'literal_consistent': eligible and abs(literal - d_pow) < 1e-6}}


def impossible(rec):
    """Brief CP1 (b): collected, last-seen distance > 2 x radius, attracted = 0 and collect_frame < 0. Because the
    game never sets collect_frame < 0 (src/item.c:143), the strict reading below (attracted = 0, d > 2 R) is used."""
    return rec[4] == 0 and rec[3] > IMPOSSIBLE_FACTOR * ITEM_GRAB_RADIUS


class EpisodeMeter:
    """Accumulates one episode; `step(pre_snapshot, post_snapshot)` per decision."""

    def __init__(self, keep_decisions=False):
        self.keep = keep_decisions
        self.reset()

    def reset(self):
        self.counts = {c: 0 for c in CLASSES}
        self.lost = {c: 0 for c in CLASSES}
        self.by_type = {}
        self.y_band = {b: 0 for b in Y_BANDS}
        self.power = {'eligible': 0, 'consistent': 0, 'literal_consistent': 0, 'decisions_with_power_pickup': 0,
                      'first_inconsistent': []}
        self.impossible = []
        self.point_score = {'decisions': 0, 'score_delta_ge_expected': 0}
        self.decisions = 0
        self.rows = []

    def step(self, pre, post):
        pi, pp = items_of(pre), player_of(pre)
        qi, qp = items_of(post), player_of(post)
        r = diff(pi, pp, qi, qp)
        k = self.decisions
        self.decisions += 1
        for c in r['collected']:
            self.counts[c[2]] += 1
            self.by_type[str(c[1])] = self.by_type.get(str(c[1]), 0) + 1
            self.y_band[c[7]] += 1
            if impossible(c):
                self.impossible.append([k] + list(c))
        for c in r['lost']:
            self.lost[c[2]] += 1
        pc = r['power_check']
        if any(c[2] == 'power' for c in r['collected']):
            self.power['decisions_with_power_pickup'] += 1
        if pc['eligible']:
            self.power['eligible'] += 1
            self.power['consistent'] += int(pc['consistent'])
            self.power['literal_consistent'] += int(pc['literal_consistent'])
            if not pc['consistent'] and len(self.power['first_inconsistent']) < 20:
                self.power['first_inconsistent'].append([k, pc['expected'], pc['delta_stored_power']])
        pts = [c for c in r['collected'] if c[1] == 2]
        if pts and pp[2] and qp[2]:      # report only: score gain >= sum round(point_item_value * pickup_value)
            st0 = pre[0]
            expp = sum(round(int(st0.player.point_item_value) * c[6]) for c in pts)
            self.point_score['decisions'] += 1
            self.point_score['score_delta_ge_expected'] += int(qp[5] - pp[5] >= expp)
        if self.keep:
            self.rows.append([k, [list(c[:3]) for c in r['collected']], [list(c[:3]) for c in r['lost']]])
        return len(r['collected'])

    def summary(self):
        return {'confirmed_item_pickups': int(sum(self.counts.values())), 'point_pickups': int(self.counts['point']),
                'power_pickups': int(self.counts['power']), 'other_pickups': int(self.counts['other']),
                'items_lost': int(sum(self.lost.values())), 'lost_by_class': dict(self.lost),
                'pickups_by_type': dict(sorted(self.by_type.items(), key=lambda kv: int(kv[0]))),
                'pickups_by_y_band': dict(self.y_band), 'power_check': dict(self.power),
                'impossible_pickups': len(self.impossible), 'impossible_first': self.impossible[:20],
                'point_score_report': dict(self.point_score), 'decisions': self.decisions,
                'grab_radius_px': ITEM_GRAB_RADIUS}


def make_meter_env(base, meter, on_step=None):
    """Subclass of a TaiseiEnv class that feeds every (pre, post) snapshot pair to `meter` (read-only: the returned
    tuple is unchanged unless on_step returns a replacement)."""

    class MeterEnv(base):
        def step(self, action):
            pre = self.prev
            out = super().step(action)
            n = meter.step(pre, self.prev)
            if on_step is not None:
                rep = on_step(self, n, out)
                if rep is not None:
                    return rep
            return out
    return MeterEnv
