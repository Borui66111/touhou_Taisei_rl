"""Tests for research/rsi/m92_long_s3.py (pure parts; no simulator, no torch)."""
import hashlib
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m92_long_s3 as m  # noqa: E402


def _v(arm, ctrl, parent, n=(4, 4, 4), e=(4, 4, 4), bombs=0):
    """Synthetic CP1 input: per who a constant per-lineage S3 value (8 seeds)."""
    out = {}
    for who, val in (('arm', arm), ('ctrl', ctrl), ('parent', parent)):
        out[who] = {p: {'s3_values': [val] * 8, 'n_clears': n[i] if who == 'arm' else 4,
                        'e_clears': e[i] if who == 'arm' else 4, 'bombs': bombs if who == 'arm' else 0}
                    for i, p in enumerate(m.PARENTS)}
    return out


class Seeds(unittest.TestCase):
    def test_blocks_lane_b_disjoint(self):
        blocks = [(b, b + m.BLOCK_WIDTH92 - 1) for b in m.BLOCK92.values()]
        self.assertEqual(blocks, [(122000, 122299), (122300, 122599), (122600, 122899)])
        val = [s for _, _, seeds in m.VAL92.values() for s in seeds]
        for lo, hi in blocks:
            self.assertTrue(m.LANE_B92[0] <= lo and hi <= m.LANE_B92[1])
            self.assertFalse(lo <= 42167 and 42152 <= hi)            # dev
            self.assertFalse(lo <= 43099 and 43000 <= hi)            # sealed
            self.assertFalse(lo <= 109999 and 104000 <= hi)          # lane A
            self.assertFalse(lo <= 139999 and 130000 <= hi)          # lane A
            self.assertFalse(lo <= 121999 and 121000 <= hi)          # M90
            self.assertFalse(any(lo <= s <= hi for s in val))
            self.assertFalse(lo <= m.VAL_RANGE[1] and m.VAL_RANGE[0] <= hi)
        for s in val:
            self.assertTrue(m.VAL_RANGE[0] <= s <= m.VAL_RANGE[1])
        self.assertEqual(len(set(val)), 16)
        self.assertEqual(m.SCAN_BLOCKS, [(122000, 122999)])
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))

    def test_val_blocks(self):
        self.assertEqual(m.VAL92['s3e'][:2], (3, 1))
        self.assertEqual(m.VAL92['s1n'][:2], (1, 2))
        self.assertEqual(m.VAL92['s1e'][:2], (1, 1))
        self.assertEqual([len(v[2]) for v in m.VAL92.values()], [8, 4, 4])

    def test_indices_caps_budget(self):
        self.assertEqual((m.START, m.LO, m.HI, m.CP1_INDEX), (71, 72, 89, 89))
        self.assertEqual((m.S3_TRAIN_CAP, m.S1_TRAIN_CAP), (20_000, 20_000))
        self.assertGreaterEqual(m.JOB_HARD_STOP, 8 * 25_088 + 18 * 25_088 + 48 * 20_015)
        self.assertLessEqual(m.CP1_HARD_STOP, m.TOTAL_HARD_STOP)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (6_200_000, 7_000_000))
        self.assertEqual(m.CP2_JOB_MAX, 80 * 20_015)     # Amendment B: + 16 CONTROL S3 dev episodes (report)

    def test_m90_pin(self):
        h = hashlib.sha256((HERE / 'm90_scale_distill.py').read_bytes()).hexdigest()
        self.assertEqual(h, m.M90_SHA256)


class Values(unittest.TestCase):
    def test_value20_value10(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 15000, 'frames': 15100}), 20_000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 12345, 'frames': 12400}), 12345)
        self.assertEqual(m.value10({'cleared': False, 'alive_frames': 12345, 'frames': 12400}), 10_000)
        self.assertEqual(m.value10({'cleared': False, 'alive_frames': 9000, 'frames': 9050}), 9000)
        self.assertEqual(m.value10({'cleared': True, 'alive_frames': 15000, 'frames': 15100}), 10_000)

    def test_arm_mean(self):
        self.assertEqual(m.arm_mean({1: [1, 3], 2: [5, 5], 3: [0, 0]}), Fraction(7, 3))


class CP1(unittest.TestCase):
    def test_pass_unambiguous(self):
        r = m.cp1_rule(_v(12000, 10000, 11000))
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_ctrl_ratio_boundary(self):
        r = m.cp1_rule(_v(10500, 10000, 9000))
        self.assertTrue(r['conditions']['s3_vs_ctrl'])
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])                     # margin 0 % <= 2 %
        r = m.cp1_rule(_v(10499, 10000, 9000))
        self.assertFalse(r['conditions']['s3_vs_ctrl'])
        self.assertFalse(r['pass'])

    def test_parent_condition(self):
        r = m.cp1_rule(_v(11000, 10000, 11001))
        self.assertFalse(r['conditions']['s3_vs_parent'])
        self.assertFalse(r['pass'])

    def test_normal_and_easy(self):
        r = m.cp1_rule(_v(12000, 10000, 10000, n=(4, 4, 3)))       # 11 vs ctrl 12 - 1 = 11
        self.assertTrue(r['conditions']['normal'])
        self.assertFalse(r['unambiguous_by_condition']['normal'])
        r = m.cp1_rule(_v(12000, 10000, 10000, n=(4, 3, 3)))       # 10 < 11
        self.assertFalse(r['conditions']['normal'])
        r = m.cp1_rule(_v(12000, 10000, 10000, e=(4, 4, 2)))       # 10 >= 10
        self.assertTrue(r['conditions']['easy'])
        self.assertFalse(r['unambiguous_by_condition']['easy'])
        r = m.cp1_rule(_v(12000, 10000, 10000, e=(4, 3, 2)))
        self.assertFalse(r['conditions']['easy'])

    def test_bombs(self):
        r = m.cp1_rule(_v(12000, 10000, 10000, bombs=1))
        self.assertFalse(r['pass'])


class CP2(unittest.TestCase):
    def _arm(self, val, n=14, e=16, ed=0, bombs=0):
        return {p: {'s3_values': [val] * 16, 'n_clears': n, 'e_clears': e, 'e_deaths': ed, 'bombs': bombs}
                for p in m.PARENTS}

    def test_threshold(self):
        self.assertEqual(m.M87_ARM71_DEV, Fraction(141781, 16))
        self.assertEqual(m.CP2_RATIO * m.M87_ARM71_DEV, Fraction(9304378125, 10 ** 6))

    def test_verdicts(self):
        self.assertEqual(m.cp2_rule(self._arm(9305))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(self._arm(9304))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self._arm(8861))['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(self._arm(9400, n=13))['verdict'], 'INDETERMINATE')   # 39 < 42
        self.assertEqual(m.cp2_rule(self._arm(9400, ed=9))['verdict'], 'INDETERMINATE')   # 27 deaths > 24
        self.assertEqual(m.cp2_rule(self._arm(9400, bombs=1))['verdict'], 'INDETERMINATE')


class Cp2GateAmendmentB(unittest.TestCase):
    """CP2 gate: unambiguous CP1, or a passed CP1 followed by an 'M92 Amendment B' experiment_plan citing it."""
    CP1 = {'event_id': 'T-1', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M92 CP1 (cites M92)',
           'metrics': {'cp1_pass': True, 'cp1_unambiguous': False}}

    def _amend(self, parents=('T-1',), kind='experiment_plan', mark='M92 Amendment B (supervisor Cycle 61)'):
        return {'event_id': 'T-2', 'kind': kind, 'intervention': mark, 'parent_ids': list(parents), 'metrics': {}}

    def test_borderline_without_amendment_closed(self):
        self.assertIsNone(m.cp2_gate([self.CP1]))

    def test_borderline_with_amendment_opens(self):
        self.assertEqual(m.cp2_gate([self.CP1, self._amend()]), 'T-1')

    def test_amendment_before_cp1_or_not_citing_closed(self):
        self.assertIsNone(m.cp2_gate([self._amend(), self.CP1]))
        self.assertIsNone(m.cp2_gate([self.CP1, self._amend(parents=('T-0',))]))
        self.assertIsNone(m.cp2_gate([self.CP1, self._amend(kind='measurement')]))
        self.assertIsNone(m.cp2_gate([self.CP1, self._amend(mark='M93 Amendment B')]))

    def test_failed_cp1_closed_even_with_amendment(self):
        bad = dict(self.CP1, metrics={'cp1_pass': False, 'cp1_unambiguous': False})
        self.assertIsNone(m.cp2_gate([bad, self._amend()]))
        self.assertIsNone(m.cp2_gate([dict(self.CP1, status='failed'), self._amend()]))

    def test_unambiguous_cp1_opens_alone(self):
        ok = dict(self.CP1, metrics={'cp1_pass': True, 'cp1_unambiguous': True})
        self.assertEqual(m.cp2_gate([ok]), 'T-1')

    def test_queue_order_and_budget(self):
        q = m.cp2_episodes()
        self.assertEqual(len(q), 80)
        self.assertEqual([w for w, _, _ in q[:48]], ['arm'] * 48)
        self.assertEqual(q[48:64], [('ctrl', 's3e', s) for s in m.DEV_SEEDS])
        self.assertEqual([w for w, _, _ in q[64:]], ['combo'] * 16)
        self.assertEqual(len(m.cp2_episodes(combo=False, ctrl=False)), 48)
        self.assertEqual(m.CP2_JOB_HARD_STOP_B, 866_666)
        self.assertLessEqual(3 * m.CP2_JOB_HARD_STOP_B, m.CP2_TOTAL_HARD_STOP_B)
        self.assertLessEqual(m.CP2_JOB_HARD_STOP_B, m.CP2_JOB_MAX)
        self.assertNotEqual(m.dev_prefix('/o', 48500, 'ctrl', 's3e', 42152).parts[2],
                            m.dev_prefix('/o', 48500, 'arm', 's3e', 42152).parts[2])

    def test_real_ledger_gate_state(self):
        """On the branch: the M92 CP1 event is a borderline pass; the gate is open iff Amendment B is in the ledger."""
        ev = m._ledger_events()
        cp1 = [e for e in ev if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith('M92 CP1')]
        self.assertEqual(len(cp1), 1)
        self.assertFalse(cp1[0]['metrics']['cp1_unambiguous'])
        has_b = any(str(e.get('intervention', '')).startswith('M92 Amendment B') for e in ev)
        self.assertEqual(m.cp2_gate(ev) is not None, has_b)


class Spec(unittest.TestCase):
    def test_job_specs_valid(self):
        sys.path.insert(0, str(HERE / 'fanout'))
        import plan
        self.assertIn('research/rsi/m92_long_s3.py', plan.ALLOWED_ENTRIES)
        self.assertTrue({'m92-cp1', 'm92-cp2'} <= plan.ALLOWED_MODES)
        for f in sorted((HERE / 'fanout' / 'jobs').glob('m92-*.json')):
            spec = json.loads(f.read_text())
            self.assertEqual(plan.validate(spec), [], f.name)
            self.assertEqual(spec['entry'], 'research/rsi/m92_long_s3.py')


if __name__ == '__main__':
    unittest.main()
