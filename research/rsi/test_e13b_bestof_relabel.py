"""Tests for M27 / E13b (research/rsi/e13b_bestof_relabel.py). Pure tests need only the stdlib; the recompute
test needs numpy (CI torch step)."""
import importlib.util
import json
import pathlib
import random
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e13b_bestof_relabel as b  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import e9_dagger_continue as e9  # noqa: E402
import m25_best_of_continuation as m25  # noqa: E402
import oracle_lookahead as ol  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
EVIDENCE = HERE / 'evidence' / 'e13b_bestof_relabel_20261130'


def outcome(alive, df=None):
    return {'alive': alive, 'death_frame': None if alive else df}


class Lazy(unittest.TestCase):
    def _random_case(self, rng):
        scores = [round(rng.uniform(-30, 2), 1) for _ in range(18)]
        if rng.random() < 0.5:   # ties
            scores[rng.randrange(18)] = scores[rng.randrange(18)]
        t = {a: outcome(rng.random() < 0.5, rng.randrange(1, 121)) for a in range(18)}
        s = {a: outcome(rng.random() < 0.5, rng.randrange(1, 121)) for a in range(18)}
        return scores, t, s

    def test_lazy_equals_full_on_random_cases(self):
        rng = random.Random(7)
        for _ in range(3000):
            scores, t, s = self._random_case(rng)
            calls = []

            def ev(a, t=t, s=s):
                calls.append(a)
                return b.bestof_outcome(t[a], None if t[a]['alive'] else s[a])
            memo = {}

            def evm(a):
                if a not in memo:
                    memo[a] = ev(a)
                return memo[a]
            lab, _, danger = b.lazy_label(scores, evm)
            self.assertEqual(lab, b.full_bestof_pruned_label(scores, t, s))
            self.assertEqual(danger, ol.is_danger(scores))
            if not danger:
                self.assertEqual(calls, [])

    def test_empty_safe_set_fallback(self):
        scores = [-5.0] * 18
        t = {a: outcome(False, 10 + a) for a in range(18)}
        s = {a: outcome(False, 5) for a in range(18)}
        lab, safe, _ = b.lazy_label(scores, lambda a: b.bestof_outcome(t[a], s[a]))
        self.assertEqual(safe, [])
        cands = ol.prune_candidates(scores)
        self.assertEqual(lab, max(cands, key=lambda a: (10 + a, -5.0, -a)))

    def test_teacher_survival_skips_student(self):
        o = b.bestof_outcome(outcome(True), None)
        self.assertTrue(o['alive'])
        self.assertEqual(o['witness'], 'teacher')
        with self.assertRaises(ValueError):
            b.bestof_outcome(outcome(False, 3), None)

    def test_query(self):
        scores = [float(-a) for a in range(18)]
        alive = {a: a >= 5 for a in range(18)}
        q = b.lazy_query(scores, [2, 7], lambda a: {'alive': alive[a]})
        self.assertEqual(q['alive'], {'2': False, '7': True})
        self.assertTrue(q['nonempty'])
        self.assertEqual(q['first_safe'], 5)
        q = b.lazy_query(scores, [2], lambda a: {'alive': False})
        self.assertFalse(q['nonempty'])


class Verdicts(unittest.TestCase):
    O = b.E13_ORACLE_MEANS

    def pairs(self, rel):
        return {p: (self.O[p], self.O[p] * (1 + r)) for p, r in zip(b.PARENTS, rel)}

    def test_h27a(self):
        self.assertEqual(b.h27a_verdict(self.pairs([0.06, 0.06, 0.06]), True, True)[0], 'SUPPORTED')
        self.assertEqual(b.h27a_verdict(self.pairs([0.10, 0.10, -0.11]), True, True)[0], 'INDETERMINATE')
        self.assertEqual(b.h27a_verdict(self.pairs([0.20, -0.01, -0.01]), True, True)[0], 'INDETERMINATE')
        self.assertEqual(b.h27a_verdict(self.pairs([0.06, 0.06, 0.06]), False, True)[0], 'INDETERMINATE')
        self.assertEqual(b.h27a_verdict(self.pairs([0.02, -0.02, -0.01]), True, True)[0], 'FALSIFIED')
        self.assertEqual(b.h27a_verdict(self.pairs([0.06, 0.06, 0.06]), True, False)[0], 'INDETERMINATE')

    def test_h27b(self):
        C = b.E13_CONTROL_MEANS
        pairs = lambda rel: {p: (C[p], C[p] * (1 + r)) for p, r in zip(b.PARENTS, rel)}  # noqa: E731
        self.assertEqual(b.h27b_verdict(pairs([0.12, 0.12, 0.12]), True)[0], 'SUPPORTED')
        self.assertEqual(b.h27b_verdict(pairs([0.30, 0.10, -0.11]), True)[0], 'INDETERMINATE')
        self.assertEqual(b.h27b_verdict(pairs([0.0, 0.0, 0.0]), True)[0], 'FALSIFIED')


class Design(unittest.TestCase):
    def test_single_factor_constants(self):
        self.assertEqual(b.SPEC, dict(e9.ARMS['ON']))
        self.assertEqual(b.PARENTS, [48500, 48600, 48700])
        self.assertEqual([e9.train_seed('ON', p) for p in b.PARENTS], [53500, 54600, 55700])
        self.assertEqual((b.H, b.K_HOLD, b.CONFIG_NAME), (120, 8, 'M25_BESTOF_H120'))
        self.assertEqual(b.WORST_PER_TARGET, 2160)
        self.assertEqual(m25.STUDENT_SHA256, 'cec33e9371c24ba301898c7c2157e6e74a727acc5f3010239a4a4eac9c9674cd')
        self.assertFalse(set(b.EVAL_SEEDS) & set(range(43000, 43100)))

    def test_references_match_committed_e13(self):
        p = HERE.parents[1] / b.E13_DIR / 'result.json'
        if not p.exists():
            self.skipTest('E13 evidence missing')
        r = json.loads(p.read_text())
        for parent in b.PARENTS:
            self.assertEqual(r['candidates'][e13.cand('ORACLE', parent)]['mean_alive'], b.E13_ORACLE_MEANS[parent])
            self.assertEqual(r['candidates'][e13.cand('CONTROL', parent)]['mean_alive'], b.E13_CONTROL_MEANS[parent])
        self.assertAlmostEqual(r['mechanism_check']['oracle_student_prehit_fatal_rate'], b.E13_MECH_ORACLE_RATE, places=3)

    def test_e13_defaults_untouched_on_import(self):
        self.assertEqual(e13.LABEL_CAP, 4_200_000)
        self.assertEqual(e13.PRUNED_WORST_FRAMES, 540)
        self.assertEqual(e13.PREREGISTRATION, 'T-20261128-97')


@unittest.skipUnless((EVIDENCE / 'result.json').exists() and HAS_NUMPY, 'E13b evidence not committed yet / numpy missing')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as dd:
            dst = pathlib.Path(dd) / 'e13b'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(b.aggregate(dst), sort_keys=True))
        self.assertEqual(again, committed)


if __name__ == '__main__':
    unittest.main()
