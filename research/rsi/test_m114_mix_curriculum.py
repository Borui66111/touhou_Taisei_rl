"""Tests for research/rsi/m114_mix_curriculum.py (M114 merged curriculum on HN-107: pure rules, schedule, seeds, budget,
gates, pins, plan allowlist)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m114_mix_curriculum as m  # noqa: E402


def _split(n, i):
    return n // 3 + (1 if i < n % 3 else 0)


def _v(n56, nhn, n3, mix, ref, easy, normal=None):
    """mix / ref = (s56 value, hn value, s3 value)."""
    v = {}
    for who, (a, b, c) in (('mix', mix), ('ref', ref)):
        v[who] = {}
        for i, p in enumerate(m.PARENTS):
            v[who][p] = {'s56': [a] * n56, 'hn': [b] * nhn, 's3': [c] * n3}
            if who == 'mix':
                v[who][p]['e_clears'] = _split(easy, i)
                if normal is not None:
                    v[who][p]['n_clears'] = _split(normal, i)
    return v


def cp1(mix, ref, easy=12):
    return m.cp1_rule(_v(16, 16, 8, mix, ref, easy))


def cp2(mix, ref, normal=48, easy=48):
    return m.cp2_rule(_v(32, 32, 16, mix, ref, easy, normal))


class Design(unittest.TestCase):
    def test_indices_and_pins(self):
        self.assertEqual((m.START, m.LO, m.CP1_INDEX, m.HI), (107, 108, 119, 131))
        self.assertEqual(m.N_PHASES114, 132)
        self.assertEqual(m.M110_SHA256[:8], '8199fb56')
        self.assertEqual(m.M111_SHA256[:8], 'f180d4f7')
        self.assertEqual(m.M106_SHA256[:8], '2e6ad936')
        self.assertEqual(m.M109_SHA256[:8], 'c3e08e47')
        self.assertEqual(m.WHO, ('mix', 'ref'))

    def test_pinned_files_match(self):
        for name, h in (('m110_hn_bomb.py', m.M110_SHA256), ('m111_late_exposure.py', m.M111_SHA256),
                        ('m106_learned_bomb.py', m.M106_SHA256), ('m109_stage_exposure.py', m.M109_SHA256)):
            self.assertEqual(m.sha256(HERE / name), h, name)

    def test_mix_schedule(self):
        sched = [m.mix_sd(j) for j in range(108, 132)]
        # j mod 8 -> S3E, S5E, S3E, S1H, S3E, S6E, S3E, S3N (brief 2026-12-12-c)
        self.assertEqual([m.mix_sd(j) for j in range(112, 120)],
                         [(3, 1), (5, 1), (3, 1), (1, 3), (3, 1), (6, 1), (3, 1), (3, 2)])
        self.assertEqual(m.mix_sd(108), (3, 1))      # 108 mod 8 = 4
        self.assertEqual(m.mix_sd(109), (6, 1))
        self.assertEqual(m.mix_sd(111), (3, 2))
        self.assertEqual(sched.count((3, 1)), 12)    # S3 Easy share 1/2
        self.assertEqual((sched.count((5, 1)), sched.count((6, 1)), sched.count((1, 3)), sched.count((3, 2))),
                         (3, 3, 3, 3))
        to119 = [m.mix_sd(j) for j in range(108, 120)]
        self.assertEqual((to119.count((5, 1)), to119.count((6, 1)), to119.count((1, 3)), to119.count((3, 2))),
                         (1, 2, 1, 2))
        with self.assertRaises(ValueError):
            m.mix_sd(107)

    def test_hn_schedule_equals_m110(self):
        import m110_hn_bomb as m110
        for j in range(90, 108):
            self.assertEqual(m.hn_sd(j), m110.phase_sd('hn', j))
        self.assertEqual((m.hn_sd(99), m.hn_sd(100)), ((3, 2), (3, 1)))
        with self.assertRaises(ValueError):
            m.hn_sd(108)

    def test_seed_blocks(self):
        blocks = [(b, b + m.BLOCK_WIDTH114 - 1) for b in m.BLOCK114.values()]
        self.assertEqual(blocks, [(138000, 138199), (138200, 138399), (138400, 138599)])
        lo, hi = m.LANE_A114
        self.assertTrue(all(lo <= a and b < m.RESERVED[0] for a, b in blocks))
        seeds = [s for v in m.VAL114.values() for s in v[2]] + m.PIPELINE_SEEDS
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(m.RESERVED[0] <= s <= m.RESERVED[1] for s in seeds))
        self.assertEqual({k: (v[2][0], v[2][-1]) for k, v in m.VAL114.items()},
                         {'s5e': (138800, 138807), 's6e': (138810, 138817), 's1h': (138820, 138827),
                          's3n': (138830, 138837), 's3e': (138840, 138847), 's1e': (138850, 138853)})
        self.assertEqual((m.PIPELINE_SEEDS[0], m.PIPELINE_SEEDS[-1]), (138990, 138999))
        self.assertFalse(any(s in m.SEALED or s in m.DEV_SEEDS for s in seeds))
        # lane B (140000-149999) never touched
        self.assertTrue(hi < 140000)

    def test_val_dev_design(self):
        self.assertEqual({k: (v[0], v[1], v[3]) for k, v in m.VAL114.items()},
                         {'s5e': (5, 1, 30000), 's6e': (6, 1, 30000), 's1h': (1, 3, 20000), 's3n': (3, 2, 20000),
                          's3e': (3, 1, 20000), 's1e': (1, 1, 20000)})
        self.assertEqual(set(m.DEV114), {'s5e', 's6e', 's1h', 's3n', 's3e', 's1n', 's1e'})
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        mixb = [b for w, b in m.CP2_ENTRIES if w == 'mix']
        refb = [b for w, b in m.CP2_ENTRIES if w == 'ref']
        self.assertEqual(sorted(mixb), sorted(m.DEV114))
        self.assertEqual(refb, ['s5e', 's6e'])
        self.assertEqual(set(refb) | set(m.CP2_REUSE), {'s5e', 's6e', 's1h', 's3n', 's3e'})
        self.assertEqual(m.CP2_IDENTITY, ('s3e', 42152))

    def test_budget_lines(self):
        self.assertEqual(m.WINDOW_DECISIONS, 200_704)
        self.assertEqual(m.TRAIN_JOB, 602_112)
        self.assertEqual(m.VAL_MODEL_WORST, 1_040_660)
        self.assertLessEqual(3 * m.JOB_HARD_STOP + m.CHECKS_HARD_STOP, m.TOTAL_HARD_STOP)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (12_000_000, 14_000_000))
        self.assertEqual(m.cp2_job_stop(5_000_000), 2_000_000)
        self.assertEqual(m.cp2_job_stop(9_000_000), 1_666_666)
        self.assertEqual(m.cp2_job_stop(15_000_000), 0)
        self.assertLessEqual(3 * m.cp2_job_stop(8_500_000) + 8_500_000, m.TOTAL_HARD_STOP)

    def test_value_cap(self):
        self.assertEqual(m.value_cap({'cleared': True, 'alive_frames': 5}, 30000), 30000)
        self.assertEqual(m.value_cap({'cleared': False, 'alive_frames': 5}, 20000), 5)


class Rules(unittest.TestCase):
    def test_cp1_unambiguous(self):
        r = cp1((6500, 9700, 9700), (5000, 10000, 10000))
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(r['ratios']['s56'], Fraction(13, 10))

    def test_cp1_pass_stop(self):
        self.assertEqual(cp1((6400, 10000, 10000), (5000, 10000, 10000))['verdict'], 'PASS_STOP')   # 1.28
        self.assertEqual(cp1((7000, 9600, 10000), (5000, 10000, 10000))['verdict'], 'PASS_STOP')    # hn 0.96
        self.assertEqual(cp1((7000, 10000, 9600), (5000, 10000, 10000))['verdict'], 'PASS_STOP')    # s3 0.96
        self.assertEqual(cp1((7000, 10000, 10000), (5000, 10000, 10000), easy=11)['verdict'], 'PASS_STOP')

    def test_cp1_boundaries(self):
        self.assertTrue(cp1((6000, 9200, 9200), (5000, 10000, 10000), easy=11)['pass'])           # exactly at bars
        self.assertEqual(cp1((5999, 10000, 10000), (5000, 10000, 10000))['verdict'], 'INDETERMINATE')
        self.assertEqual(cp1((7000, 9199, 10000), (5000, 10000, 10000))['verdict'], 'INDETERMINATE')
        self.assertEqual(cp1((7000, 10000, 10000), (5000, 10000, 10000), easy=10)['verdict'], 'INDETERMINATE')

    def test_cp1_falsified(self):
        self.assertEqual(cp1((5499, 10000, 10000), (5000, 10000, 10000))['verdict'], 'FALSIFIED')
        self.assertEqual(cp1((5500, 8000, 8000), (5000, 10000, 10000))['verdict'], 'INDETERMINATE')

    def test_cp2(self):
        ref = (5000, 10000, 10000)
        self.assertEqual(cp2((6500, 9500, 9500), ref, 42, 46)['verdict'], 'SUPPORTED')
        self.assertEqual(cp2((6499, 10000, 10000), ref)['verdict'], 'INDETERMINATE')
        self.assertEqual(cp2((7000, 9499, 10000), ref)['verdict'], 'INDETERMINATE')
        self.assertEqual(cp2((7000, 10000, 10000), ref, 41, 48)['verdict'], 'INDETERMINATE')
        self.assertEqual(cp2((7000, 10000, 10000), ref, 48, 45)['verdict'], 'INDETERMINATE')
        self.assertEqual(cp2((5499, 10000, 10000), ref)['verdict'], 'FALSIFIED')

    def test_cp2_gate(self):
        ev = [{'event_id': 'T-1', 'kind': 'measurement', 'intervention': 'M114 CP1 (x)', 'status': 'failed',
               'metrics': {'cp1_unambiguous': False}}]
        self.assertIsNone(m.cp2_gate(ev))
        ev.append({'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M114 CP1 (y)', 'status': 'succeeded',
                   'metrics': {'cp1_unambiguous': True}})
        self.assertEqual(m.cp2_gate(ev), 'T-2')
        self.assertIsNone(m.cp2_gate([{'event_id': 'T-3', 'kind': 'measurement', 'intervention': 'M110 CP1',
                                       'status': 'succeeded', 'metrics': {'cp1_unambiguous': True}}]))

    def test_classify_text_hits(self):
        un, cl = m.classify_text_hits([['T-20261128-347', 138123], ['T-20261128-999', 138500]])
        self.assertEqual(un, [['T-20261128-999', 138500]])
        self.assertEqual(cl, [['T-20261128-347', 138123]])


class Plan(unittest.TestCase):
    def test_plan_allowlist(self):
        sys.path.insert(0, str(HERE / 'fanout'))
        import plan
        self.assertIn('research/rsi/m114_mix_curriculum.py', plan.ALLOWED_ENTRIES)
        self.assertTrue({'m114-cp1', 'm114-cp2'} <= plan.ALLOWED_MODES)


if __name__ == '__main__':
    unittest.main()
