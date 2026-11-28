"""Source tests for E8a analysis helpers and preregistered verdict rules (no simulator/torch)."""
import json
import unittest
from pathlib import Path

import e8a_imitation_gap as e8a

EVIDENCE = Path(__file__).resolve().parent / 'evidence' / 'e8a_imitation_gap_20261128'


def step(student, teacher, regret, margin=5.0, ep=1, hit=False, alive=True, inv=False):
    return {'episode': ep, 'alive': alive, 'invulnerable': inv, 'hit': hit, 'student': student,
            'teacher': teacher, 'regret': regret, 'margin': margin, 'dir_margin': margin}


class E8aTest(unittest.TestCase):
    def test_margins(self):
        scores = [0.0] * 18
        scores[3], scores[12] = 10.0, 9.5  # left vs focused-left
        self.assertAlmostEqual(e8a.top2_margin(scores), 0.5)
        self.assertAlmostEqual(e8a.direction_margin(scores), 10.0)

    def test_pre_hit_window_stays_inside_episode(self):
        steps = [step(0, 0, 0, ep=1) for _ in range(5)] + [step(0, 0, 0, ep=2) for _ in range(70)]
        steps[-1]['hit'] = True
        e8a.mark_pre_hit(steps)
        self.assertEqual(sum(s['pre_hit'] for s in steps), 60)
        self.assertFalse(any(s['pre_hit'] for s in steps[:5]))
        steps2 = [step(0, 0, 0, ep=1) for _ in range(10)] + [step(0, 0, 0, ep=2, hit=True)]
        e8a.mark_pre_hit(steps2)
        self.assertEqual([s['pre_hit'] for s in steps2], [False] * 10 + [True])

    def test_summary_excludes_invulnerable_and_dead(self):
        s = e8a.summarize([step(1, 1, 0), step(2, 1, 9, inv=True), step(2, 1, 9, alive=False),
                           step(2, 11, 0.5, margin=0.5)])
        self.assertEqual(s['n'], 2)
        self.assertEqual(s['exact_agreement'], .5)
        self.assertEqual(s['direction_agreement'], 1.0)
        self.assertEqual(s['disagreement']['frac_focus_only'], 1.0)

    def test_verdict_precedence(self):
        amb = e8a.summarize([step(1, 2, 0.3, margin=0.3)] * 8 + [step(1, 2, 9)] * 2 + [step(1, 1, 0)] * 90)
        self.assertEqual(e8a.verdict(amb, amb, amb, amb)[0], 'LABEL_AMBIGUITY')
        hi = e8a.summarize([step(1, 2, 9)] * 30 + [step(1, 1, 0)] * 70)
        lo = e8a.summarize([step(1, 2, 9)] * 2 + [step(1, 1, 0)] * 98)
        self.assertEqual(e8a.verdict(hi, hi, lo, hi)[0], 'COMPOUNDING_BEFORE_HITS')
        v, sub, _ = e8a.verdict(hi, hi, hi, hi)
        self.assertEqual((v, sub), ('GENERALISATION_OR_CAPACITY', 'CAPACITY'))
        v, sub, _ = e8a.verdict(hi, hi, hi, lo)
        self.assertEqual((v, sub), ('GENERALISATION_OR_CAPACITY', 'GENERALISATION'))


    @unittest.skipUnless(EVIDENCE.is_dir(), 'committed E8a evidence absent')
    def test_committed_report_recomputes_exactly(self):
        committed = json.loads((EVIDENCE / 'report.json').read_text())
        again = e8a.aggregate(EVIDENCE, committed['library_sha256'])
        self.assertEqual(again, committed)
        self.assertTrue(committed['validity_gate_passed'])
        self.assertEqual(committed['verdict'], 'GENERALISATION_OR_CAPACITY')
        self.assertEqual(committed['verdict_sublabel'], 'GENERALISATION')


if __name__ == '__main__':
    unittest.main()
