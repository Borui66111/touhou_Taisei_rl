"""Tests for gate v3 (idle_audit.u3_estimate / freeze_gate_v3) and the M39 backfill (pure, no numpy/torch)."""
import hashlib
import inspect
import json
import pathlib
import random
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))

import idle_audit as ia  # noqa: E402
import m39_gate_v3_backfill as m39  # noqa: E402

EVIDENCE = HERE / 'evidence' / 'm39_gate_v3_backfill_20261130'
# sha256 of the v1/v2 function sources and of analyze_v2 on a fixed synthetic trace, both taken from
# idle_audit.py at d8fe497 (before M39): gate v3 must leave the v1/v2 path bit-identical.
V2_SOURCE_SHA = '7cf33a06b629b619eda05a51c0bd5531c4826e4bff041d8bcc038027b81c8242'
V2_NAMES = ('first_argmax', '_vulnerable', '_reverses', 'freeze_gate', 'analyze', 'teacher_shadow_jitter',
            'freeze_gate_v2', 'analyze_v2', 'read_rows')
V2_OUTPUT_SHA = {False: '8f7b2a5b3985f8b528ec282e928485b61792e22492d1169cc474925835b04728',
                 True: 'fbebbd3f39c3fedee44827b8a20980ba2e754fa8efe57cb11e92121a795313bf'}


def synthetic_rows(seed=7, n=400):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        sc = [round(rng.uniform(-30, 0), 3) for _ in range(18)]
        out.append({'seed': 1, 'episode_index': 0, 'action_index': i,
                    'movement_action': rng.choice([0, 0, 0, 1, 3, 5, 9, 12, 17]),
                    'pre': {'alive': rng.random() > 0.05, 'invulnerable': rng.random() < 0.1, 'risk_scores': sc,
                            'player_x': rng.uniform(0.02, 0.98), 'player_y': rng.uniform(0.02, 0.98),
                            'enemy_bullets': []}})
    return out


def decisions(cells_n, moves=0):
    out = []
    for c, n in cells_n.items():
        w, f = c.split('/')
        out += [{'vulnerable': True, 'stay': True, 'flagged': f == 'flagged', 'pre_hit': w == 'pre_hit'}] * n
    out += [{'vulnerable': True, 'stay': False, 'flagged': False, 'pre_hit': False}] * moves
    out += [{'vulnerable': False, 'stay': True, 'flagged': False, 'pre_hit': True}] * 7   # ignored
    return out


class V2Unchanged(unittest.TestCase):
    def test_v2_sources_identical_to_base(self):
        src = ''.join(inspect.getsource(getattr(ia, n)) for n in V2_NAMES)
        self.assertEqual(hashlib.sha256(src.encode()).hexdigest(), V2_SOURCE_SHA)

    def test_v2_output_identical_to_base(self):
        for mm in (False, True):
            m = ia.analyze_v2(synthetic_rows(), movement_mask=mm)
            self.assertEqual(hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest(), V2_OUTPUT_SHA[mm])


class GateV3(unittest.TestCase):
    def test_census_known_u3(self):
        n = {'pre_hit/flagged': 10, 'pre_hit/not_flagged': 30, 'elsewhere/flagged': 60, 'elsewhere/not_flagged': 600}
        counts = ia.gate_v3_counts(decisions(n, moves=300))
        self.assertEqual(counts['vulnerable'], 1000)
        self.assertEqual(counts['stays'], n)
        self.assertEqual(counts['moves'], {'pre_hit': 0, 'elsewhere': 300})
        fatal = {'pre_hit/flagged': 5, 'pre_hit/not_flagged': 6, 'elsewhere/flagged': 0, 'elsewhere/not_flagged': 6}
        samples = {c: [(1, 1.0)] * fatal[c] + [(0, 1.0)] * (n[c] - fatal[c]) for c in n}
        e = ia.u3_estimate(counts, samples)
        self.assertAlmostEqual(e['U3'], 17 / 1000, places=12)
        self.assertAlmostEqual(e['cells']['pre_hit/flagged']['u'], 0.5)
        self.assertAlmostEqual(e['stays_per_vulnerable'], 0.7)
        lo, hi = e['U3_ci95_bound_sum']
        self.assertLessEqual(lo, e['U3'])
        self.assertGreaterEqual(hi, e['U3'])
        qlo, qhi = e['U3_ci95_wilson_quadrature']
        self.assertTrue(lo <= qlo <= e['U3'] <= qhi <= hi)

    def test_subsample_uniform_share(self):
        n = {'pre_hit/flagged': 100, 'pre_hit/not_flagged': 0, 'elsewhere/flagged': 0, 'elsewhere/not_flagged': 900}
        counts = ia.gate_v3_counts(decisions(n))
        samples = {'pre_hit/flagged': [(1, 1.0)] * 2 + [(0, 1.0)] * 8, 'elsewhere/not_flagged': [(0, 1.0)] * 20}
        e = ia.u3_estimate(counts, samples)
        self.assertAlmostEqual(e['U3'], 0.1 * 0.2)
        self.assertEqual(e['cells']['pre_hit/not_flagged']['status'], 'empty')
        self.assertEqual(e['cells']['elsewhere/not_flagged']['u'], 0.0)

    def test_hajek_weights(self):
        # two bins of one cell: 90 stays with weight 9 (10 sampled, 0 fatal), 10 stays with weight 1 (10 sampled, 5 fatal)
        n = {'pre_hit/flagged': 0, 'pre_hit/not_flagged': 100, 'elsewhere/flagged': 0, 'elsewhere/not_flagged': 0}
        counts = ia.gate_v3_counts(decisions(n))
        samples = {'pre_hit/not_flagged': [(0, 9.0)] * 10 + [(1, 1.0)] * 5 + [(0, 1.0)] * 5}
        c = ia.u3_estimate(counts, samples)['cells']['pre_hit/not_flagged']
        self.assertAlmostEqual(c['u'], 5 / 100)
        self.assertAlmostEqual(c['u_unweighted'], 5 / 20)
        self.assertAlmostEqual(c['n_eff'], 100 ** 2 / (10 * 81 + 10))

    def test_unmeasured_and_empty_by_construction(self):
        n = {'pre_hit/flagged': 0, 'pre_hit/not_flagged': 50, 'elsewhere/flagged': 0, 'elsewhere/not_flagged': 50}
        counts = ia.gate_v3_counts(decisions(n))
        e = ia.u3_estimate(counts, {'pre_hit/not_flagged': [(1, 1.0), (0, 1.0)]},
                           empty_by_construction=('pre_hit/flagged', 'elsewhere/flagged'))
        self.assertEqual(e['cells']['pre_hit/flagged']['status'], 'empty_by_construction')
        self.assertEqual(e['cells']['elsewhere/not_flagged']['status'], 'unmeasured')
        self.assertAlmostEqual(e['U3'], 0.5 * 0.5)
        self.assertAlmostEqual(e['unmeasured_share_of_vulnerable'], 0.5)
        self.assertAlmostEqual(e['u3_hi_with_unmeasured_as_1'], e['U3_ci95_bound_sum'][1] + 0.5)

    def test_input_errors(self):
        with self.assertRaises(ia.InvalidTrace):
            ia.gate_v3_counts([{'vulnerable': True, 'stay': False, 'flagged': True, 'pre_hit': False}])
        counts = ia.gate_v3_counts(decisions({'pre_hit/flagged': 1}))
        with self.assertRaises(ValueError):
            ia.u3_estimate(counts, {'elsewhere/flagged': [(1, 1.0)]})
        with self.assertRaises(ValueError):
            ia.u3_estimate(counts, {'pre_hit/flagged': [(1, 0.0)]})

    def test_wilson(self):
        lo, hi = ia.wilson_interval(0.0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, ia.V3_Z ** 2 / (10 + ia.V3_Z ** 2), places=12)
        lo, hi = ia.wilson_interval(0.5, 100)
        self.assertAlmostEqual(lo + hi, 1.0, places=12)
        self.assertEqual(ia.wilson_interval(0.3, 0), (0.0, 1.0))

    def test_rule(self):
        self.assertEqual(ia.freeze_gate_v3(0.0049, 0.0)['gate_v3'], 'PASS')
        self.assertEqual(ia.freeze_gate_v3(0.0051, 0.0)['gate_v3'], 'FAIL')
        g = ia.freeze_gate_v3(0.009, 0.004)
        self.assertEqual((g['gate_v3'], g['limit'], g['report_only']), ('FAIL', 0.008, True))
        self.assertEqual(ia.freeze_gate_v3(0.008, 0.004)['gate_v3'], 'PASS')

    def test_sample_deterministic_uniform(self):
        keys = {'pre_hit/flagged': [(1, i) for i in range(50)], 'elsewhere/not_flagged': [(2, i) for i in range(5)]}
        a = ia.gate_v3_sample(keys, 10, 99)
        self.assertEqual(a, ia.gate_v3_sample(keys, 10, 99))
        self.assertEqual(len(a['pre_hit/flagged']), 10)
        self.assertEqual(a['elsewhere/not_flagged'], sorted(keys['elsewhere/not_flagged']))
        self.assertEqual(a['pre_hit/not_flagged'], [])
        self.assertNotEqual(a, ia.gate_v3_sample(keys, 10, 100))


class Backfill(unittest.TestCase):
    def test_helpers(self):
        self.assertTrue(m39.fatal_while_safe(0, [1, 2]))
        self.assertFalse(m39.fatal_while_safe(0, []))
        self.assertFalse(m39.fatal_while_safe(1, [1]))
        self.assertEqual(m39.bin_of([-5.0, -1.0], -5.0), 0)
        self.assertEqual(m39.bin_of([-5.0, -1.0], -4.0), 1)
        self.assertEqual(m39.bin_of([-5.0, -1.0], 0.0), 2)
        self.assertEqual(m39.safe_from_outcomes({'0': {'alive': True}, '3': {'alive': False}, '9': {'alive': True}}), [0, 9])
        self.assertTrue(m39.checks_pass({'a': True, 'flag_rule_mismatches': 0, 'n': 5}))
        self.assertFalse(m39.checks_pass({'a': False}))
        self.assertFalse(m39.checks_pass({'flag_rule_mismatches': 1}))

    def test_zero_event_n(self):
        n = m39.zero_event_n_needed(0.672)
        self.assertLessEqual(0.672 * ia.wilson_interval(0.0, n)[1], ia.V3_FLOOR)
        self.assertGreater(0.672 * ia.wilson_interval(0.0, n - 1)[1], ia.V3_FLOOR)
        self.assertEqual(m39.zero_event_n_needed(0.004), 0)

    @unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'M39 evidence not committed yet')
    def test_recompute_committed(self):
        committed = (EVIDENCE / 'result.json').read_text()
        self.assertEqual(json.dumps(m39.compute(), indent=1, sort_keys=True) + '\n', committed)
        r = json.loads(committed)
        self.assertTrue(r['all_checks_pass'])
        self.assertEqual(r['simulator_decisions'], 0)
        for c in ('pre_hit/flagged', 'elsewhere/flagged'):
            self.assertEqual(r['e2_reference']['estimate']['cells'][c]['status'], 'empty_by_construction')


if __name__ == '__main__':
    unittest.main()
