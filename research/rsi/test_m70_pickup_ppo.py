"""Pure tests for research/rsi/pickup_meter.py and research/rsi/m70_pickup_ppo.py (no simulator)."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import pickup_meter as pm  # noqa: E402
import m70_pickup_ppo as m  # noqa: E402


def it(t, x, y, att=0, cf=0, pv=1.0):
    return (t, float(x), float(y), att, cf, pv)


def pl(x=100.0, y=400.0, alive=1, power=100, deaths=0, score=0):
    return (x, y, alive, power, deaths, score)


class Meter(unittest.TestCase):
    def test_constants_from_source(self):
        self.assertEqual(pm.ITEM_GRAB_RADIUS, 10.0)
        self.assertEqual(pm.POWER_VALUE, {4: 5, 3: 1})
        self.assertEqual(pm.PLR_MAX_POWER_STORED, 600)
        self.assertAlmostEqual(pm.POC_Y, 160.0)
        self.assertEqual(pm.item_class(1), 'point')
        self.assertEqual(pm.item_class(2), 'point')
        self.assertEqual(pm.item_class(3), 'power')
        self.assertEqual(pm.item_class(4), 'power')
        self.assertEqual(pm.item_class(6), 'other')

    def test_attracted_disappearance_is_collected(self):
        r = pm.diff({7: it(4, 300, 100, att=1)}, pl(), {}, pl(power=105))
        self.assertEqual([c[0] for c in r['collected']], [7])
        self.assertEqual(r['lost'], [])
        self.assertTrue(r['power_check']['eligible'])
        self.assertTrue(r['power_check']['consistent'])

    def test_close_unattracted_is_collected_far_is_lost(self):
        pre = {1: it(2, 105, 405), 2: it(2, 100, 590)}
        r = pm.diff(pre, pl(), {}, pl())
        self.assertEqual([c[0] for c in r['collected']], [1])
        self.assertEqual([c[0] for c in r['lost']], [2])

    def test_collect_frame_is_not_used(self):
        # the game initialises collecttime = 0 for every item: a far, unattracted item that vanishes is lost
        r = pm.diff({3: it(1, 50, 580, att=0, cf=0)}, pl(), {}, pl())
        self.assertEqual(r['collected'], [])
        self.assertEqual(len(r['lost']), 1)

    def test_post_player_position_counts(self):
        r = pm.diff({4: it(2, 112, 400)}, pl(x=100), {}, pl(x=105))
        self.assertEqual(len(r['collected']), 1)

    def test_present_items_are_ignored(self):
        r = pm.diff({5: it(2, 0, 0)}, pl(), {5: it(2, 0, 2)}, pl())
        self.assertEqual((r['collected'], r['lost']), ([], []))

    def test_power_check_mini_and_full(self):
        r = pm.diff({1: it(4, 0, 0, att=1), 2: it(3, 0, 0, att=1)}, pl(power=10), {}, pl(power=16))
        self.assertEqual(r['power_check']['expected'], 6)
        self.assertTrue(r['power_check']['consistent'])
        r = pm.diff({1: it(4, 0, 0, att=1)}, pl(power=10), {}, pl(power=14))
        self.assertFalse(r['power_check']['consistent'])

    def test_power_check_exclusions(self):
        pre = {1: it(4, 0, 0, att=1)}
        self.assertFalse(pm.diff(pre, pl(power=598), {}, pl(power=600))['power_check']['eligible'])
        self.assertFalse(pm.diff(pre, pl(), {}, pl(deaths=1))['power_check']['eligible'])
        self.assertFalse(pm.diff(pre, pl(), {}, pl(alive=0))['power_check']['eligible'])
        self.assertFalse(pm.diff({1: it(2, 0, 0, att=1)}, pl(), {}, pl())['power_check']['eligible'])

    def test_literal_formula_reported(self):
        r = pm.diff({1: it(4, 0, 0, att=1, pv=0.5)}, pl(power=0), {}, pl(power=5))
        self.assertEqual(r['power_check']['literal_pickup_value_sum'], 0.5)
        self.assertFalse(r['power_check']['literal_consistent'])

    def test_impossible(self):
        self.assertTrue(pm.impossible((1, 2, 'point', 25.0, 0, 0, 1.0, 'below_poc')))
        self.assertFalse(pm.impossible((1, 2, 'point', 25.0, 1, 0, 1.0, 'below_poc')))
        self.assertFalse(pm.impossible((1, 2, 'point', 15.0, 0, 0, 1.0, 'below_poc')))

    def test_y_band(self):
        r = pm.diff({1: it(2, 0, 0, att=1)}, pl(y=100), {}, pl(y=100))
        self.assertEqual(r['collected'][0][7], 'above_poc')


class _V(types.SimpleNamespace):
    pass


def snap(items, x=100.0, y=400.0, alive=1, power=50, deaths=0, score=0, piv=10000):
    player = _V(position=_V(x=x, y=y), alive=alive, stored_power=power, point_item_value=piv)
    st = _V(player=player, deaths=deaths, score=score)
    arr = {'items': [_V(spawn_id=s, item_type=t, position=_V(x=a, y=b), attracted=att, collect_frame=0,
                        pickup_value=1.0) for s, t, a, b, att in items]}
    return st, arr


class EpisodeMeter(unittest.TestCase):
    def test_accumulates(self):
        em = pm.EpisodeMeter(keep_decisions=True)
        s0 = snap([(1, 4, 100, 395, 1), (2, 2, 300, 500, 0), (3, 1, 10, 590, 0)])
        s1 = snap([(2, 2, 300, 505, 0)], power=55)
        self.assertEqual(em.step(s0, s1), 1)
        s2 = snap([], power=55)
        em.step(s1, s2)
        out = em.summary()
        self.assertEqual(out['confirmed_item_pickups'], 1)
        self.assertEqual(out['power_pickups'], 1)
        self.assertEqual(out['items_lost'], 2)
        self.assertEqual(out['power_check']['eligible'], 1)
        self.assertEqual(out['power_check']['consistent'], 1)
        self.assertEqual(out['decisions'], 2)
        self.assertEqual(len(em.rows), 2)


class Gates(unittest.TestCase):
    def test_constants_from_brief(self):
        self.assertEqual(m.BETA, 30.0)
        self.assertAlmostEqual(m.bonus_scaled(1), 0.30)
        self.assertEqual(m.CP1_POWER_MIN, Fraction(99, 100))
        self.assertEqual((m.CP2_PICK_RATIO, m.CP2_CLEAR_SLACK, m.CP2_COLLAPSE),
                         (Fraction(115, 100), 1, Fraction(80, 100)))
        self.assertEqual((m.FIN_RATIO, m.FIN_FALSIFY_RATIO), (Fraction(125, 100), Fraction(105, 100)))
        self.assertEqual(m.TOTAL_BUDGET, 5_000_000)
        self.assertEqual(m.STAGE_DIFF, {3: 1, 1: 1})
        self.assertEqual(m.CP2_LAST_PHASE, 5)
        self.assertEqual(m.actual_torch_seed(48500, 0), 5_850_000)
        self.assertEqual(m.VAL_SEEDS, {1: [96400, 96401, 96402, 96403], 3: [96500, 96501, 96502, 96503]})
        self.assertEqual(m.METER_SEEDS, [96600, 96601, 96602, 96603])

    def test_seed_audit(self):
        self.assertTrue(m.seed_audit()['pass'])
        for lo, hi in m.NEW_BLOCKS:
            self.assertFalse(lo <= 42152 <= hi or lo <= 43000 <= hi)
        self.assertTrue(m.allowed_seed('val', 1, 96400))
        self.assertFalse(m.allowed_seed('val', 1, 96500))
        self.assertFalse(m.allowed_seed('dev', 1, 43000))
        self.assertFalse(m.allowed_seed('meter', 3, 96600))

    def _ep(self, elig=100, cons=100, imp=0, pick=50):
        return {'power_check': {'eligible': elig, 'consistent': cons, 'literal_consistent': 0},
                'impossible_pickups': imp, 'confirmed_item_pickups': pick, 'point_pickups': 1, 'power_pickups': 1,
                'other_pickups': 0, 'items_lost': 3, 'pickups_by_type': {'2': 1}, 'rows_sha256': 'x', 'digest': 9}

    def test_cp1(self):
        e = self._ep()
        self.assertTrue(m.cp1_pass([e], [dict(e)])['pass'])
        self.assertTrue(m.cp1_pass([self._ep(100, 99)], [self._ep(100, 99)])['pass'])
        self.assertFalse(m.cp1_pass([self._ep(100, 98)], [self._ep(100, 98)])['pass'])
        self.assertFalse(m.cp1_pass([self._ep(imp=1)], [self._ep(imp=1)])['pass'])
        self.assertFalse(m.cp1_pass([e], [dict(e, rows_sha256='y')])['pass'])
        self.assertFalse(m.cp1_pass([e], [dict(e, digest=8)])['pass'])
        self.assertFalse(m.cp1_pass([self._ep(pick=0)], [self._ep(pick=0)])['pass'])
        self.assertFalse(m.cp1_pass([self._ep(elig=0, cons=0)], [self._ep(elig=0, cons=0)])['pass'])

    def test_cp2(self):
        par = {48500: Fraction(8000), 48600: Fraction(7000), 48700: Fraction(6000)}
        ok = {48500: Fraction(7000), 48600: Fraction(7000), 48700: Fraction(6000)}
        self.assertTrue(m.cp2_pass(115, 100, 11, 12, ok, par)['pass'])
        self.assertFalse(m.cp2_pass(114, 100, 12, 12, ok, par)['pass'])
        self.assertFalse(m.cp2_pass(200, 100, 10, 12, ok, par)['pass'])
        bad = {**ok, 48500: Fraction(6399)}
        self.assertFalse(m.cp2_pass(200, 100, 12, 12, bad, par)['pass'])
        self.assertTrue(m.cp2_pass(200, 100, 12, 12, {**ok, 48500: Fraction(6400)}, par)['pass'])

    def test_final(self):
        lin_a, lin_c = {1: 50, 2: 50, 3: 25}, {1: 40, 2: 40, 3: 40}
        v = m.final_verdict(125, 100, 100, lin_a, lin_c, 46, 20, 20, 0, 0)
        self.assertEqual(v['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_verdict(124, 100, 100, lin_a, lin_c, 46, 20, 20, 0, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_verdict(105, 100, 100, lin_a, lin_c, 48, 0, 0, 0, 0)['verdict'], 'FALSIFIED')
        self.assertEqual(m.final_verdict(200, 100, 100, lin_a, lin_c, 43, 0, 0, 0, 0)['verdict'], 'FALSIFIED')
        self.assertEqual(m.final_verdict(200, 100, 100, lin_a, lin_c, 45, 0, 0, 0, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_verdict(200, 100, 100, lin_a, lin_c, 48, 25, 19, 0, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_verdict(200, 100, 100, lin_a, lin_c, 48, 24, 10, 0, 0)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_verdict(200, 100, 100, lin_a, lin_c, 48, 0, 0, 1, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_verdict(200, 100, 100, {1: 50, 2: 30, 3: 30}, lin_c, 48, 0, 0, 0, 0)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m.final_verdict(200, 100, 100, lin_a, lin_c, 48, 0, 0, 0, 0, complete=False)['verdict'],
                         'INDETERMINATE')


class PickupEnv(unittest.TestCase):
    def _base(self, snaps):
        class Base:
            def __init__(self):
                self.cfg = types.SimpleNamespace(reward_scale=0.01)
                self.i = 0
                self.prev = snaps[0]

            def step(self, action):
                self.i += 1
                self.prev = snaps[self.i]
                return {'o': self.i}, 1.0, False, False, {'reward_components': {'total': 1.0, 'total_unscaled': 100.0},
                                                          'digest': self.i}
        return Base

    def test_arm_adds_bonus_ctrl_untouched(self):
        snaps = [snap([(1, 2, 100, 400, 1), (2, 2, 100, 400, 1)]), snap([])]
        tel = {'decisions': 0, 'episodes': 0, 'collected': {c: 0 for c in pm.CLASSES},
               'lost': {c: 0 for c in pm.CLASSES}, 'bonus_scaled_sum': 0.0, 'per_decision': []}
        env = m.make_pickup_env(self._base(snaps), m.BETA, tel)()
        _, r, _, _, info = env.step(0)
        self.assertAlmostEqual(r, 1.0 + 0.6)
        self.assertEqual(info['reward_components']['pickup'], 60.0)
        self.assertAlmostEqual(info['reward_components']['total_unscaled'], 160.0)
        self.assertEqual(tel['per_decision'], [2])
        tel2 = {'decisions': 0, 'episodes': 0, 'collected': {c: 0 for c in pm.CLASSES},
                'lost': {c: 0 for c in pm.CLASSES}, 'bonus_scaled_sum': 0.0, 'per_decision': []}
        env2 = m.make_pickup_env(self._base(snaps), 0.0, tel2)()
        out = env2.step(0)
        self.assertEqual(out[1], 1.0)
        self.assertNotIn('pickup', out[4]['reward_components'])
        self.assertEqual(tel2['per_decision'], [2])


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertTrue(m.m67_file_ok())
        self.assertTrue(m.m67.m61_file_ok())


if __name__ == '__main__':
    unittest.main()
