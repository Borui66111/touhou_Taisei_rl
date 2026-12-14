"""Pure tests for research/rsi/m19_oracle_horizon.py (M19). No native library, no torch."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'my_test'))
import m19_oracle_horizon as m19  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
from test_oracle_lookahead import FakeEnv  # noqa: E402

EVID = pathlib.Path(__file__).resolve().parent / 'evidence' / 'm19_oracle_horizon_20261129'


class Continuation(unittest.TestCase):
    def test_h60_k8_equals_m16_continuation(self):
        for hit, counter in ((None, None), (10, 22), (55, 67), (90, 102)):
            for action in (0, 3, 17):
                a, b = FakeEnv(hit, counter), FakeEnv(hit, counter)
                ref = ol.continuation(a, a.obs(), action, 0, 'alive_drop')
                new = m19.continuation_ext(b, b.obs(), action, 0, horizon=60, k_hold=8)
                self.assertEqual({k: new[k] for k in ref}, ref)
                self.assertEqual(new['prefix'], ref)

    def test_h120_prefix_is_the_h60_outcome(self):
        for hit, counter in ((None, None), (10, 22), (55, 67), (90, 102)):
            a, b = FakeEnv(hit, counter), FakeEnv(hit, counter)
            ref = ol.continuation(a, a.obs(), 5, 0, 'alive_drop')
            new = m19.continuation_ext(b, b.obs(), 5, 0)
            self.assertEqual(new['prefix'], ref)
            self.assertEqual(new['frames'], 120)

    def test_late_hit_seen_only_at_h120(self):
        env = FakeEnv(hit=90, counter=102)
        out = m19.continuation_ext(env, env.obs(), 3, 0)
        self.assertEqual((out['alive'], out['death_frame']), (False, 90))
        self.assertEqual((out['prefix']['alive'], out['prefix']['death_frame']), (True, None))

    def test_k0_uses_teacher_from_first_frame(self):
        moves = []

        class Rec(FakeEnv):
            def step(self, action):
                moves.append(action[0])
                return super().step(action)
        env = Rec()
        m19.continuation_ext(env, env.obs(), 17, 0, k_hold=0, horizon=10)
        from risk_aware_teacher import risk_aware_action
        self.assertEqual(moves, [risk_aware_action(FakeEnv().obs())] * 10)
        moves.clear()
        env = Rec()
        m19.continuation_ext(env, env.obs(), 17, 0, k_hold=8, horizon=10)
        self.assertEqual(moves[:8], [17] * 8)


class Helpers(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(m19.h19_verdict(17, 175, True), 'SUPPORTED')
        self.assertEqual(m19.h19_verdict(18, 175, True), 'FALSIFIED')
        self.assertEqual(m19.h19_verdict(0, 175, False), 'INDETERMINATE')
        self.assertEqual(m19.h19_verdict(0, 0, True), 'INDETERMINATE')

    def test_hold_split(self):
        st = [{'teacher': 1, 'safe_h60': [0], 'death_frames_h60': [None, 5] + [None] * 16},
              {'teacher': 2, 'safe_h60': [0], 'death_frames_h60': [None, None, 30] + [None] * 15},
              {'teacher': 0, 'safe_h60': [0], 'death_frames_h60': [None] * 18},
              {'teacher': 0, 'safe_h60': [], 'death_frames_h60': [3] * 18}]
        out = m19.hold_split(st, 'teacher', 'h60')
        self.assertEqual((out['nonempty_safe_set'], out['oracle_fatal'], out['death_within_hold'],
                          out['death_after_hold']), (3, 2, 1, 1))
        self.assertAlmostEqual(out['within_hold_rate'], 1 / 3)

    def test_fidelity_selection(self):
        audit = [{'seed': s, 'i': i} for s in ol.TRAIN_SEEDS for i in range(50)]
        a, b = m19.select_fidelity(audit), m19.select_fidelity(list(reversed(audit)))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)
        self.assertEqual([f['action'] for f in a[-2:]], [m19.K0, m19.K0])
        self.assertTrue(all(isinstance(f['action'], int) for f in a[:-2]))

    def test_constants(self):
        self.assertEqual((m19.H_SHORT, m19.H_LONG, m19.K_HOLD, m19.HIT_RULE), (60, 120, 8, 'alive_drop'))
        self.assertEqual((ol.HORIZON, ol.K_HOLD), (60, 8))  # M16 defaults untouched (M17 depends on them)


@unittest.skipUnless((EVID / 'result.json').exists(), 'M19 evidence not committed yet')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        class A:
            out_dir = str(EVID)
        self.assertEqual(m19.cmd_recompute(A()), 0)


if __name__ == '__main__':
    unittest.main()
