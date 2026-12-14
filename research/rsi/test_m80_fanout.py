"""Tests for research/rsi/m80_fanout.py and research/rsi/fanout/plan.py (no simulator, no torch): job-spec validation,
the parallel labeller's row patching, the M78 CP1 rule (brief thresholds verbatim), the projection arithmetic, and
the committed F0 evidence (if present)."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'fanout'))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m80_fanout as m  # noqa: E402
import plan  # noqa: E402
from m58_oracle_relabel import read_gz  # noqa: E402

F0 = m.OUT_DIR / 'f0'
GOOD = {'job_id': 'f0-test', 'entry': 'research/rsi/m80_fanout.py', 'timeout_minutes': 120, 'label_procs': 4,
        'matrix': [{'name': 'replay', 'args': ['f0-replay', '--seed', '110000']}, {'name': 'smoke-a1', 'args': ['f0-smoke']}]}


class Spec(unittest.TestCase):
    def test_good(self):
        self.assertEqual(plan.validate(GOOD), [])

    def test_rejects(self):
        bad = [dict(GOOD, entry='research/rsi/other.py'), dict(GOOD, timeout_minutes=331), dict(GOOD, timeout_minutes=True),
               dict(GOOD, matrix=GOOD['matrix'] * 2), dict(GOOD, matrix=[]), dict(GOOD, job_id='X Y'),
               dict(GOOD, matrix=[{'name': 'a', 'args': ['f0-replay', '--out-dir', 'x']}]),
               dict(GOOD, matrix=[{'name': 'a', 'args': ['rm', '-rf']}]),
               dict(GOOD, matrix=[{'name': 'a', 'args': ['f0-smoke; echo']}]),
               dict(GOOD, matrix=[{'name': 'a', 'args': ['f0-smoke']}, {'name': 'a', 'args': ['f0-smoke']}]),
               dict(GOOD, label_procs=0), dict(GOOD, secret='x')]
        for b in bad:
            self.assertTrue(plan.validate(b), b)

    def test_committed_specs_valid(self):
        for p in sorted((HERE / 'fanout' / 'jobs').glob('*.json')):
            self.assertEqual(plan.validate(json.loads(p.read_text())), [], p.name)


class Labeller(unittest.TestCase):
    def setUp(self):
        m.ASYNC['results'].clear()

    def test_apply_results_waits_for_rows(self):
        log = [{'v31': 0, 'label_mask_valid': True} for _ in range(3)]
        masks = [[True] * 9 for _ in range(3)]
        masks[1][4] = False
        m.ASYNC['results'].update({1: 4, 2: 7, 5: 3})
        self.assertEqual(m.apply_results(log, masks), 2)
        self.assertEqual((log[1]['v31'], log[1]['label_mask_valid']), (4, False))
        self.assertEqual((log[2]['v31'], log[2]['label_mask_valid']), (7, True))
        self.assertEqual(m.ASYNC['results'], {5: 3})            # row 5 not yet appended: kept
        m.ASYNC['results'].clear()

    def test_rule_is_t76(self):
        self.assertEqual(m.label_from_outcome(3, 0, False), 3)
        self.assertEqual(m.label_from_outcome(3, 0, True), 0)

    def test_ceiling(self):
        self.assertEqual(m.phase_ceiling(25088), 25088 * 60)


class CP1Rule(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((m.CP1_MIN_PICKUPS, m.CP1_MAX_LOST, m.CP1_MIN_CLEARS, m.CP1_MAX_DEATHS), (13403, 3763, 11, 9))
        self.assertEqual((m.CP1_MIN_PICKUPS, m.CP1_MAX_LOST), (m.m78.CP1_MIN_PICKUPS, m.m78.CP1_MAX_LOST))
        self.assertLessEqual(m.CHAIN_HARD_STOP * 3, m.CP1_HARD_STOP)                          # F0': 3 x 7,985,000
        self.assertLessEqual(1_202_280 + 191_503 + 3 * (m.GATE_HARD_STOP + m.CHAIN_HARD_STOP), m.M80_BUDGET)
        self.assertEqual((m.M80_BUDGET, m.CP1_HARD_STOP, m.CP2_HARD_STOP), (26_000_000, 24_000_000, 2_000_000))

    def test_pass_and_margins(self):
        g = m.cp1_rule(13403, 3763, 11, 9, 0, 0)
        self.assertTrue(g['pass'])
        self.assertFalse(g['unambiguous_pass'])
        g = m.cp1_rule(14000, 3000, 12, 5, 0, 0)
        self.assertTrue(g['unambiguous_pass'])
        self.assertTrue(m.cp1_rule(14000, 3000, 12, 5, 0, 0)['unambiguous_by_condition']['pickups'])
        self.assertFalse(m.cp1_rule(13403 * 102 // 100, 3000, 12, 5, 0, 0)['unambiguous_by_condition']['pickups'])
        for args in ((13402, 3000, 12, 5, 0, 0), (14000, 3764, 12, 5, 0, 0), (14000, 3000, 10, 5, 0, 0),
                     (14000, 3000, 12, 10, 0, 0), (14000, 3000, 12, 5, 1, 0), (14000, 3000, 12, 5, 0, 1)):
            self.assertFalse(m.cp1_rule(*args)['pass'], args)

    def test_projection(self):
        p = m.chain_projection(0.66015625, 59.8801775147929, 1000.0)
        self.assertEqual(p['chain_training_incl_lookahead'], round(175616 * (1 + 0.66015625 * 59.8801775147929)))
        self.assertAlmostEqual(p['chain_training_wall_h'], p['chain_training_incl_lookahead'] / 1000 / 3600, places=3)


class VendorGate(unittest.TestCase):
    """F0' (brief 2026-12-09-d): per-job CPU-vendor gate and budget-capped phase reservations."""
    RES = m.EVIDENCE.parent / 'fanout' / 'results' / 'f0b-20261209'

    def test_cpu_vendor_parse(self):
        txt = 'processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7763 64-Core Processor\n'
        self.assertEqual(m.cpu_vendor(txt), ('AuthenticAMD', 'AMD EPYC 7763 64-Core Processor'))
        self.assertEqual(m.cpu_vendor(''), (None, None))

    def test_references_are_committed_smokes(self):
        if not (self.RES / 'smoke-b1' / 'smoke.json').exists():
            self.skipTest('f0b results not present')
        b = {n: json.loads((self.RES / n / 'smoke.json').read_text()) for n in ('smoke-b1', 'smoke-b2', 'smoke-b3')}
        self.assertEqual(m.VENDOR_REF['GenuineIntel'], b['smoke-b1']['model_state_sha256'])
        self.assertEqual(m.VENDOR_REF['AuthenticAMD'], b['smoke-b2']['model_state_sha256'])
        self.assertEqual(b['smoke-b2']['model_state_sha256'], b['smoke-b3']['model_state_sha256'])
        f0 = json.loads((F0 / 'f0.json').read_text())
        self.assertEqual(m.VENDOR_REF['GenuineIntel'], f0['local_reference']['pinned_model_state_sha256'])

    def test_gate_verdict(self):
        ok = {'rc': 0, 'rebuild_ok': True, 'model_state_sha256': m.VENDOR_REF['AuthenticAMD']}
        self.assertTrue(m.gate_verdict('AuthenticAMD', ok)['pass'])
        self.assertFalse(m.gate_verdict('GenuineIntel', ok)['pass'])           # no cross-vendor acceptance
        self.assertFalse(m.gate_verdict('HygonGenuine', ok)['pass'])           # unknown vendor fails closed
        self.assertFalse(m.gate_verdict('AuthenticAMD', dict(ok, rc=1))['pass'])
        self.assertFalse(m.gate_verdict('AuthenticAMD', dict(ok, rebuild_ok=False))['pass'])
        self.assertFalse(m.gate_verdict('AuthenticAMD', None)['pass'])

    def test_phase_reservation(self):
        base = 25_088
        self.assertEqual(m.phase_reservation(base, 0, 8_000_000), base + 60 * base)
        r = m.phase_reservation(base, 7_000_000, 8_000_000)
        self.assertEqual(r, 8_000_000 - 7_000_000 - m.TAIL_RESERVE)
        self.assertIsNone(m.phase_reservation(base, 8_000_000 - m.TAIL_RESERVE - base + 1, 8_000_000))
        self.assertEqual(m.TAIL_RESERVE, 4 * 20_015 + 7 * 20_061)


@unittest.skipUnless((F0 / 'local_smoke' / 'smoke.json').exists(), 'local F0 smoke not committed')
class LocalSmoke(unittest.TestCase):
    def test_parallel_equals_serial(self):
        s = json.loads((F0 / 'local_smoke' / 'smoke.json').read_text())
        self.assertEqual(s['rc'], 0)
        L = m.EVIDENCE / 'm78_t76_student_20261209' / 'checks' / 'smoke_A'
        A = F0 / 'local_smoke' / 'smoke_A'
        self.assertEqual(read_gz(A / 'steps' / 'phase0.steps.jsonl.gz'), read_gz(L / 'steps' / 'phase0.steps.jsonl.gz'))
        self.assertEqual(read_gz(A / 't76' / 'phase0.forks.jsonl.gz'), read_gz(L / 't76' / 'phase0.forks.jsonl.gz'))


if __name__ == '__main__':
    unittest.main()
