"""Pure tests for research/rsi/m25_best_of_continuation.py (M25). No native library, no torch."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'my_test'))
import m25_best_of_continuation as m25  # noqa: E402
import m19_oracle_horizon as m19  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
from test_oracle_lookahead import FakeEnv  # noqa: E402
from risk_aware_teacher import risk_aware_action  # noqa: E402

EVID = pathlib.Path(__file__).resolve().parent / 'evidence' / 'm25_best_of_continuation_20261130'


class Continuation(unittest.TestCase):
    def test_teacher_policy_equals_m19_continuation(self):
        for hit, counter in ((None, None), (5, 17), (55, 67), (90, 102)):
            for action in (0, 3, 17):
                for k in (0, 8):
                    a, b = FakeEnv(hit, counter), FakeEnv(hit, counter)
                    ref = m19.continuation_ext(a, a.obs(), action, 0, k_hold=k)
                    new = m25.continuation_policy(b, b.obs(), action, 0, risk_aware_action, k_hold=k)
                    self.assertEqual(new, ref)

    def test_policy_used_after_hold_only(self):
        moves = []

        class Rec(FakeEnv):
            def step(self, action):
                moves.append(action[0])
                return super().step(action)
        env = Rec()
        m25.continuation_policy(env, env.obs(), 4, 0, lambda obs: 11, horizon=12)
        self.assertEqual(moves, [4] * 8 + [11] * 4)
        moves.clear()
        env = Rec()
        m25.continuation_policy(env, env.obs(), 4, 0, lambda obs: 11, horizon=5, k_hold=0)
        self.assertEqual(moves, [11] * 5)

    def test_late_hit_and_prefix(self):
        env = FakeEnv(hit=90, counter=102)
        out = m25.continuation_policy(env, env.obs(), 3, 0, lambda obs: 0)
        self.assertEqual((out['alive'], out['death_frame']), (False, 90))
        self.assertEqual((out['prefix']['alive'], out['prefix']['death_frame']), (True, None))


class Helpers(unittest.TestCase):
    def test_best_of_is_monotone(self):
        A = {'alive': True, 'death_frame': None}
        D = lambda f: {'alive': False, 'death_frame': f}  # noqa: E731
        self.assertEqual(m25.best_of(A, D(30)), {'alive': True, 'death_frame': None, 'witness': 'teacher'})
        self.assertEqual(m25.best_of(D(30), A), {'alive': True, 'death_frame': None, 'witness': 'student'})
        self.assertEqual(m25.best_of(D(30), D(70)), {'alive': False, 'death_frame': 70, 'witness': None})
        self.assertEqual(m25.best_of(D(None), D(None))['death_frame'], None)

    def test_flip_stats(self):
        st = {'teacher_alive': [False, False, False, True] + [True] * 14,
              'teacher_death_frame': [5, 40, 90, None] + [None] * 14,
              'student_alive': [False, True, False, False] + [True] * 14}
        out = m25.flip_stats([st])
        self.assertEqual((out['teacher_fatal_outcomes'], out['witnessed_safe_by_student'],
                          out['teacher_fatal_death_within_hold'], out['after_hold_flips']), (3, 1, 1, 1))
        self.assertAlmostEqual(out['flip_share'], 1 / 3)
        self.assertAlmostEqual(out['flip_share_after_hold'], 1 / 2)

    def test_verdict(self):
        self.assertEqual(m25.h25_verdict(0.10, True), 'SUPPORTED')
        self.assertEqual(m25.h25_verdict(0.0999, True), 'FALSIFIED')
        self.assertEqual(m25.h25_verdict(0.5, False), 'INDETERMINATE')
        self.assertEqual(m25.h25_verdict(None, True), 'INDETERMINATE')

    def test_selections_deterministic(self):
        audit = [{'seed': s, 'i': i} for s in ol.TRAIN_SEEDS for i in range(50)]
        self.assertEqual(m25.select_identity(audit), m25.select_identity(list(reversed(audit))))
        self.assertEqual(len(m25.select_identity(audit)), 12)
        f = m25.select_fidelity(audit)
        self.assertEqual(f, m25.select_fidelity(list(reversed(audit))))
        self.assertEqual([x['action'] for x in f[-2:]], [m25.K0, m25.K0])
        self.assertTrue(all(isinstance(x['action'], int) for x in f[:-2]))

    def test_constants(self):
        self.assertEqual((m25.H, m25.H_PREFIX, m25.K_HOLD, m25.HIT_RULE, m25.FLIP_THRESHOLD), (120, 60, 8, 'alive_drop', 0.10))
        self.assertEqual((ol.HORIZON, ol.K_HOLD), (60, 8))  # M16 defaults untouched
        self.assertEqual((m19.H_SHORT, m19.H_LONG), (60, 120))


@unittest.skipUnless((EVID / 'result.json').exists(), 'M25 evidence not committed yet')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        class A:
            out_dir = str(EVID)
        self.assertEqual(m25.cmd_recompute(A()), 0)


if __name__ == '__main__':
    unittest.main()
