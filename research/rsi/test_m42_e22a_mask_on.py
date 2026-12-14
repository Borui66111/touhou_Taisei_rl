"""Tests for M42 (research/rsi/m42_e22a_mask_on.py). The recompute test needs the committed evidence."""
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m42_e22a_mask_on as m42  # noqa: E402

EVIDENCE = HERE / 'evidence' / 'm42_e22a_mask_on_20261130'
UNM = {48500: 6508.1875, 48600: 7289.125, 48700: 6482.5625}


def scaled(f):
    return {p: v * f[i] for i, (p, v) in enumerate(UNM.items())}


class Verdict(unittest.TestCase):
    def test_supported(self):
        v, ev = m42.verdict(UNM, scaled([0.95, 1.0, 1.1]), 0, 0, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['parents_ge_0.95'], 3)

    def test_supported_needs_zero_fatal_outward_and_bombs(self):
        self.assertEqual(m42.verdict(UNM, scaled([1, 1, 1]), 1, 0, True)[0], 'INDETERMINATE')
        self.assertEqual(m42.verdict(UNM, scaled([1, 1, 1]), 0, 1, True)[0], 'INDETERMINATE')

    def test_supported_needs_three_of_three(self):
        self.assertEqual(m42.verdict(UNM, scaled([0.949, 1, 1]), 0, 0, True)[0], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m42.verdict(UNM, scaled([0.89, 0.85, 1.2]), 0, 0, True)[0], 'FALSIFIED')
        self.assertEqual(m42.verdict(UNM, scaled([0.89, 0.95, 1.2]), 0, 0, True)[0], 'INDETERMINATE')

    def test_boundary_090_is_not_falsified(self):
        self.assertEqual(m42.verdict(UNM, scaled([0.90, 0.90, 0.90]), 0, 0, True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(m42.verdict(UNM, scaled([1, 1, 1]), 0, 0, False)[0], 'INDETERMINATE')
        m = scaled([1, 1, 1])
        m.pop(48700)
        self.assertEqual(m42.verdict(UNM, m, 0, 0, True)[0], 'INDETERMINATE')


class Shadow(unittest.TestCase):
    def test_compact_and_swap(self):
        sc = [0.0] * 18
        sc[4], sc[9] = 3.0, 3.0
        c = m42.compact_scores(sc, 9)
        self.assertEqual(c, {'best': 3.0, 'chosen': 3.0, 'argmax': 4})
        rows = [{'movement_action': 9, 'pre': {'risk_compact': {'best': 1, 'chosen': 0, 'argmax': 2}}},
                {'movement_action': 1, 'pre': {'alive': False}}]
        out = m42.with_shadow(rows, [dict(c, move=9), dict(c, move=1)])
        self.assertEqual(out[0]['pre']['risk_compact'], c)
        self.assertEqual(out[1], rows[1])
        self.assertEqual(rows[0]['pre']['risk_compact']['argmax'], 2)  # input not mutated

    def test_move_mismatch_fails_closed(self):
        rows = [{'movement_action': 3, 'pre': {'risk_compact': {'best': 1, 'chosen': 0, 'argmax': 2}}}]
        with self.assertRaises(ValueError):
            m42.with_shadow(rows, [{'best': 1, 'chosen': 1, 'argmax': 1, 'move': 4}])
        with self.assertRaises(ValueError):
            m42.with_shadow(rows, [])


class References(unittest.TestCase):
    def test_seeds_and_budget(self):
        self.assertEqual(m42.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertFalse(set(m42.EVAL_SEEDS) & m42.SEALED)
        self.assertLessEqual(len(m42.ARMS) * len(m42.EVAL_SEEDS) * m42.MAX_EPISODE, m42.HARD_STOP)

    def test_committed_references(self):
        if not (m42.E22A_DIR / 'result.json').exists():
            self.skipTest('E22a evidence missing')
        u = m42.e22a_unmasked()
        self.assertEqual({p: u[p]['mean'] for p in m42.PARENTS}, UNM)
        self.assertEqual([u[p]['fatal_outward'] for p in m42.PARENTS], [1, 3, 1])
        b = m42.e22b_masked()
        self.assertEqual([b[p]['mean'] for p in m42.PARENTS], [6492.5, 6456.4375, 6405.8125])
        e2, m3 = m42.teacher_refs()
        self.assertEqual(e2[42152], 3184)
        self.assertEqual(sorted(m3), m42.EVAL_SEEDS)
        for name in list(m42.MODELS):
            self.assertEqual(len(m42.committed_sha(name)), 64)


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'M42 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as dd:
            dst = pathlib.Path(dd) / 'm42'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(m42.finalize(dst), sort_keys=True))
        self.assertEqual(again, committed)
        self.assertTrue(committed['checks']['pipeline_check_pass'])


if __name__ == '__main__':
    unittest.main()
