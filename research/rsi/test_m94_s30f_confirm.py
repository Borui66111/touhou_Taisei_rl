"""Tests for research/rsi/m94_s30f_confirm.py (pure; no simulator): the preregistered M94 rule, the seed gate, the
episode schedule, the pinned m93 driver and the fan-out allowlist entry."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'fanout'))
import m94_s30f_confirm as m94  # noqa: E402
import m93_shield_sweep as m93  # noqa: E402


def st(hard_clears, hard_mean, s3_mean, normal, bombs=0, override=Fraction(2, 100)):
    return {'s1h': {'clears': hard_clears, 'mean_value20': Fraction(hard_mean), 'bombs': 0},
            's3e': {'clears': 0, 'mean_value20': Fraction(s3_mean), 'bombs': 0},
            's1n': {'clears': normal, 'mean_value20': Fraction(20000), 'bombs': 0},
            'override_rate': override, 'bombs': bombs}


class Rule(unittest.TestCase):
    def test_supported(self):
        r = m94.rule94({'s30': st(10, 13000, 12000, 12), 's30f': st(16, 14040, 12000, 11)})
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['default_shield'], 's30f')

    def test_supported_but_s3_lower_keeps_s30_default(self):
        r = m94.rule94({'s30': st(10, 13000, 12000, 12), 's30f': st(16, 14040, 11999, 12)})
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['default_shield'], 's30')

    def test_clear_margin_boundary(self):
        r = m94.rule94({'s30': st(10, 13000, 12000, 12), 's30f': st(15, 15000, 12000, 12)})
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        self.assertFalse(r['conditions']['hard_clears'])

    def test_hard_ratio_boundary(self):
        r = m94.rule94({'s30': st(10, 13000, 12000, 12), 's30f': st(20, 14039, 12000, 12)})
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m94.rule94({'s30': st(10, 13000, 12000, 12), 's30f': st(20, 14040, 12000, 12)})
        self.assertEqual(r['verdict'], 'SUPPORTED')

    def test_normal_bombs_override(self):
        base = {'s30': st(10, 13000, 12000, 12)}
        self.assertEqual(m94.rule94({**base, 's30f': st(20, 16000, 12000, 10)})['verdict'], 'INDETERMINATE')
        self.assertEqual(m94.rule94({**base, 's30f': st(20, 16000, 12000, 12, bombs=1)})['verdict'], 'INDETERMINATE')
        self.assertEqual(m94.rule94({**base, 's30f': st(20, 16000, 12000, 12, override=Fraction(151, 1000))}
                                    )['verdict'], 'INDETERMINATE')
        self.assertEqual(m94.rule94({**base, 's30f': st(20, 16000, 12000, 12, override=Fraction(15, 100))}
                                    )['verdict'], 'SUPPORTED')

    def test_falsified(self):
        base = {'s30': st(10, 13000, 12000, 12)}
        self.assertEqual(m94.rule94({**base, 's30f': st(10, 14000, 12000, 12)})['verdict'], 'FALSIFIED')
        self.assertEqual(m94.rule94({**base, 's30f': st(14, 12999, 12000, 12)})['verdict'], 'FALSIFIED')
        self.assertEqual(m94.rule94({**base, 's30f': st(11, 13000, 12000, 12)})['verdict'], 'INDETERMINATE')


class Seeds(unittest.TestCase):
    def a(self, **k):
        d = dict(seed=134000, stage=1, difficulty=3, arm='s30f', cand='m75_arm_of_48500', dev=False, identity=False,
                 check=False)
        d.update(k)
        return types.SimpleNamespace(**d)

    def test_blocks(self):
        self.assertEqual(m94.VAL['s1h'][2], list(range(134000, 134016)))
        self.assertEqual(m94.VAL['s3e'][2], list(range(134100, 134116)))
        self.assertEqual(m94.VAL['s1n'][2], list(range(134200, 134204)))
        allseeds = [s for v in m94.VAL.values() for s in v[2]] + [m94.CHECK_SEED]
        self.assertTrue(all(130000 <= s <= 139999 for s in allseeds))
        self.assertFalse(set(allseeds) & (set(range(42152, 42168)) | set(range(43000, 43100))))

    def test_gate(self):
        orig = m93.prereg_id
        try:
            m93.prereg_id = lambda: None
            self.assertFalse(m94.seed_allowed(self.a()))
            m93.prereg_id = lambda: 'T-x'
            self.assertTrue(m94.seed_allowed(self.a()))
            self.assertTrue(m94.seed_allowed(self.a(seed=134100, stage=3, difficulty=1)))
            self.assertFalse(m94.seed_allowed(self.a(seed=134100)))                 # wrong stage for the seed
            self.assertFalse(m94.seed_allowed(self.a(seed=42152, dev=True)))
            self.assertFalse(m94.seed_allowed(self.a(seed=43016)))
            self.assertFalse(m94.seed_allowed(self.a(seed=134300)))                 # M95 block, not M94
            self.assertTrue(m94.seed_allowed(self.a(seed=134250, check=True)))
            self.assertFalse(m94.seed_allowed(self.a(seed=134001, check=True)))
            c, s, d, x = m93.IDENTITY
            self.assertTrue(m94.seed_allowed(self.a(cand=c, stage=s, difficulty=d, seed=x, arm='s30', identity=True)))
            self.assertFalse(m94.seed_allowed(self.a(cand=c, stage=s, difficulty=d, seed=x, arm='s30f', identity=True)))
        finally:
            m93.prereg_id = orig


class Schedule(unittest.TestCase):
    def test_specs(self):
        s = m94.specs('m75_arm_of_48600')
        self.assertEqual(len(s), (16 + 16 + 4) * 2)
        self.assertEqual(s[0][0], 's1h')
        self.assertEqual({x[5] for x in s}, {'s30', 's30f'})
        self.assertTrue(all(x[6] is False for x in s))
        for g in ('s1h', 's3e', 's1n'):
            for arm in m94.ARMS:
                self.assertEqual(sorted(x[4] for x in s if x[0] == g and x[5] == arm), m94.VAL[g][2])
        self.assertEqual([x[0] for x in s[-8:]], ['s1n'] * 8)

    def test_budget(self):
        self.assertLessEqual(m94.CHECKS_LIMIT + m94.RUN_HARD_STOP, m94.M94_HARD_STOP)


class Pins(unittest.TestCase):
    def test_m93_pinned(self):
        self.assertEqual(m93.sha256(HERE / 'm93_shield_sweep.py'), m94.M93_SHA)

    def test_apply(self):
        saved = {k: getattr(m93, k) for k in ('TASK_ID', 'PREREG_MARK', 'ARMS', 'CHALLENGERS', 'VAL', 'BLOCK',
                                               'CHECK_SEED', 'ME', 'seed_allowed', 'cp1_compute', 'cp2_compute')}
        try:
            m94.apply()
            self.assertEqual((m93.TASK_ID, m93.ARMS, m93.VAL), ('M94', ('s30', 's30f'), m94.VAL))
            self.assertIs(m93.seed_allowed, m94.seed_allowed)
            self.assertEqual(m93.ME[-1], str(HERE / 'm94_s30f_confirm.py'))
        finally:
            for k, v in saved.items():
                setattr(m93, k, v)

    def test_fanout_allowlist(self):
        import plan
        self.assertIn('research/rsi/m94_s30f_confirm.py', plan.ALLOWED_ENTRIES)
        self.assertIn('m94-run', plan.ALLOWED_MODES)


if __name__ == '__main__':
    unittest.main()
