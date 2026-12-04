"""Pure tests for research/rsi/m72_s1_pickup_ppo.py (no simulator, no torch)."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m72_s1_pickup_ppo as m  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import pickup_meter as pm  # noqa: E402


def snap(px, py, alive=1, items=()):
    p = types.SimpleNamespace(position=types.SimpleNamespace(x=px, y=py), alive=alive, stored_power=100)
    st = types.SimpleNamespace(player=p, deaths=0, score=0)
    arr = {'items': [types.SimpleNamespace(spawn_id=i, item_type=t, position=types.SimpleNamespace(x=x, y=y),
                                           attracted=att, collect_frame=0, pickup_value=1.0)
                     for i, t, x, y, att in items]}
    return (st, arr)


class Pins(unittest.TestCase):
    def test_m70_pinned_and_unchanged(self):
        self.assertTrue(m.m70_file_ok())

    def test_constants(self):
        self.assertEqual(m.PREREGISTRATION, 'T-20261128-219')
        self.assertEqual(m.TASK_ID, 'M72')
        self.assertEqual(m.ARMS, ('ctrl', 'pick'))
        self.assertEqual(m.VAL_SEEDS, {1: [96400, 96401, 96402, 96403]})
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertEqual(m.LAST_PHASE, 5)
        self.assertEqual((m.CP1_HARD_STOP, m.CP2_HARD_STOP, m.TOTAL_BUDGET), (2_200_000, 2_000_000, 4_200_000))
        self.assertEqual(m70.BETA, 30.0)
        self.assertAlmostEqual(m70.bonus_scaled(1), 0.30)


class Seeds(unittest.TestCase):
    def test_blocks_disjoint_from_everything_used(self):
        self.assertTrue(m.seed_audit()['pass'])
        for blk in m.NEW_BLOCKS:
            self.assertFalse(m.overlaps(blk, (43000, 43099)))
            self.assertFalse(m.overlaps(blk, (42152, 42167)))
            for b in m.M70_BLOCKS:
                self.assertFalse(m.overlaps(blk, b))

    def test_choose_blocks_rule(self):
        busy = {86000, 87000, 88000, 89000}.__contains__
        self.assertEqual(m.choose_blocks([85000, 86000, 87000], busy), [85000, 90000, 91000])
        self.assertEqual(m.choose_blocks([85000, 86000, 87000], lambda s: False), [85000, 86000, 87000])
        busy2 = lambda s: 86000 <= s <= 99000  # noqa: E731
        self.assertEqual(m.choose_blocks([85000, 86000, 87000], busy2), [85000, 100000, 101000])

    def test_blocks_are_the_scan_choice(self):
        self.assertEqual([m.BLOCK[p] for p in m.PARENTS], [85000, 100000, 101000])


class Gates(unittest.TestCase):
    def test_cp1_pass(self):
        self.assertTrue(m.cp1_pass(1150, 1000, 11, 12, 16, 10)['pass'])
        self.assertFalse(m.cp1_pass(1149, 1000, 12, 12, 0, 0)['pass'])
        self.assertFalse(m.cp1_pass(2000, 1000, 10, 12, 0, 0)['pass'])
        self.assertFalse(m.cp1_pass(2000, 1000, 12, 12, 17, 10)['pass'])
        self.assertTrue(m.cp1_pass(5, 0, 12, 12, 0, 0)['pass'])
        self.assertFalse(m.cp1_pass(0, 0, 12, 12, 0, 0)['pass'])
        self.assertEqual(m.CP1_PICK_RATIO, Fraction(115, 100))

    def test_final_verdict_is_m70s(self):
        args = (1250, 1000, 1000, {1: 3, 2: 3, 3: 1}, {1: 2, 2: 2, 3: 2}, 46, 20, 20, 0, 0)
        self.assertEqual(m.final_verdict(*args), m70.final_verdict(*args))
        self.assertEqual(m.final_verdict(*args)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_verdict(1050, 1000, 1000, {}, {}, 48, 0, 0, 0, 0)['verdict'], 'FALSIFIED')

    def test_mech_summary(self):
        mech = {'decisions': 10, 'alive_decisions': 8, 'alive_above_poc': 2, 'reward_sum_scaled': 4.0,
                'pickups_y_band': {'above_poc': 1, 'below_poc': 3}}
        pick = {'confirmed_item_pickups': 4, 'lost': {'point': 1, 'power': 0, 'other': 0},
                'collected': {'point': 4}, 'bonus_scaled_sum': 1.2, 'episodes': 1}
        s = m.mech_summary(mech, pick)
        self.assertAlmostEqual(s['bonus_share_of_return'], 0.3)
        self.assertAlmostEqual(s['share_alive_above_poc'], 0.25)
        self.assertEqual(s['lost'], 1)


class Wiring(unittest.TestCase):
    def test_apply_makes_every_phase_stage1(self):
        m.apply()
        self.assertEqual([m61.phase_stage(j) for j in range(6)], [1] * 6)
        self.assertEqual(m70.PREREGISTRATION, 'T-20261128-219')
        self.assertEqual(m70.cand(48500, 'pick'), 'm72_pick_of_48500')
        self.assertEqual(m70.BLOCK, m.BLOCK)
        self.assertEqual(m61.BLOCK, m.BLOCK)
        self.assertEqual(m61.ME[-1], str(pathlib.Path(m.__file__).resolve()))
        self.assertIs(m70.make_pickup_env, m.make_pickup_env)
        self.assertEqual(m70.SMOKE_CHAIN, ((0, 1, 2048, 1024), (1, 1, 2048, 0)))
        self.assertEqual(m61.seed_audit()['training_blocks']['m61_48600'], [100000, 100999])
        self.assertTrue(m70.allowed_seed('val', 1, 96400))
        self.assertFalse(m70.allowed_seed('val', 1, 96500))
        self.assertTrue(m70.allowed_seed('dev', 1, 42152))
        self.assertFalse(m70.allowed_seed('dev', 1, 43000))

    def test_mech_env_is_read_only(self):
        seq = [snap(100, 400, items=[(1, 1, 100, 300, 1)]), snap(100, 150, items=[]), snap(100, 150, items=[])]

        class Base:
            def __init__(self):
                self.i, self.prev = 0, seq[0]

            def step(self, action):
                self.i += 1
                self.prev = seq[self.i]
                return 'obs', 0.25, False, False, {'x': 1}
        mech = {'decisions': 0, 'alive_decisions': 0, 'alive_above_poc': 0, 'reward_sum_scaled': 0.0,
                'pickups_y_band': {b: 0 for b in pm.Y_BANDS}}
        env = m.make_mech_env(Base, mech)()
        self.assertEqual(env.step((0, 0)), ('obs', 0.25, False, False, {'x': 1}))
        self.assertEqual(env.step((0, 0)), ('obs', 0.25, False, False, {'x': 1}))
        self.assertEqual(mech['decisions'], 2)
        self.assertEqual(mech['alive_decisions'], 2)
        self.assertEqual(mech['alive_above_poc'], 1)          # second decision starts at y = 150 < 160
        self.assertEqual(mech['pickups_y_band'], {'above_poc': 0, 'below_poc': 1})
        self.assertAlmostEqual(mech['reward_sum_scaled'], 0.5)


if __name__ == '__main__':
    unittest.main()
