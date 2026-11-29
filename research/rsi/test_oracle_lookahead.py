"""Pure-helper tests for research/rsi/oracle_lookahead.py (M13). No native library, no torch."""
import os
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import oracle_lookahead as ol  # noqa: E402


def outc(alive, death=None):
    return {a: {'alive': a in alive, 'death_frame': None if a in alive else (death or {}).get(a, 10)}
            for a in range(18)}


class OracleLabel(unittest.TestCase):
    def test_teacher_argmax_within_safe_set(self):
        sc = [-1.0] * 18
        sc[3], sc[5] = 0.0, -0.5
        a, safe = ol.oracle_label(sc, outc({5, 7}))
        self.assertEqual((a, safe), (5, [5, 7]))

    def test_first_max_tie(self):
        sc = [0.0] * 18
        a, _ = ol.oracle_label(sc, outc({4, 2, 9}))
        self.assertEqual(a, 2)

    def test_empty_safe_latest_death(self):
        sc = [float(-a) for a in range(18)]
        a, safe = ol.oracle_label(sc, outc(set(), {a: 5 for a in range(18)} | {11: 40, 12: 40}))
        self.assertEqual((a, safe), (11, []))  # tie on death frame -> higher score (11 > 12)

    def test_candidates_restrict(self):
        sc = [float(-a) for a in range(18)]
        a, safe = ol.oracle_label(sc, outc({1, 15}), candidates=[0, 15])
        self.assertEqual((a, safe), (15, [15]))


class Pruned(unittest.TestCase):
    def test_candidates_top8_plus_stay(self):
        sc = [float(a) for a in range(18)]  # top 8 are 10..17
        self.assertEqual(ol.prune_candidates(sc), [0] + list(range(10, 18)))
        sc2 = [5.0] + [float(-a) for a in range(1, 18)]
        self.assertEqual(len(ol.prune_candidates(sc2)), 8)

    def test_non_danger_uses_teacher(self):
        sc = [-0.5] + [-2.0] * 17
        a, safe = ol.pruned_label(sc, outc({4}))
        self.assertEqual((a, safe), (0, None))

    def test_danger_restricted(self):
        sc = [float(-a) - 2 for a in range(18)]  # max -2 < -1: danger; top 8 = 0..7
        a, _ = ol.pruned_label(sc, outc({12}))
        self.assertEqual(a, max(range(8), key=lambda x: (10, sc[x], -x)))  # empty pruned safe set
        a2, _ = ol.pruned_label(sc, outc({6, 12}))
        self.assertEqual(a2, 6)


class Selection(unittest.TestCase):
    def rollouts(self):
        out = {}
        for s in ol.TRAIN_SEEDS:
            steps = []
            for i in range(600):
                d = 1 if i in (200, 450) else 0
                prev = sum(1 for j in (200, 450) if j < i)
                steps.append({'i': i, 'alive': True, 'invulnerable': 200 < i < 260, 'pre_deaths': prev,
                              'post_deaths': prev + d, 'scores': [0.0] * 18})
            out[s] = steps
        return out

    def test_pre_hit_indices(self):
        steps = [{'i': i, 'pre_deaths': 0, 'post_deaths': int(i == 130)} for i in range(200)]
        ph = ol.pre_hit_indices(steps)
        self.assertEqual(min(ph), 11)
        self.assertEqual(max(ph), 130)
        self.assertEqual(len(ph), 120)

    def test_select_deterministic_and_stratified(self):
        r = self.rollouts()
        a, b = ol.select_states(r), ol.select_states(r)
        self.assertEqual(a, b)
        self.assertEqual(len(a['audit']), 200)
        self.assertEqual(sum(d['stratum'] == 'pre_hit' for d in a['audit']), 100)
        self.assertEqual(len({(d['seed'], d['i']) for d in a['audit']}), 200)
        self.assertEqual(len(a['fidelity']), 36)
        self.assertEqual(len(a['benchmark']), 300)
        for d in a['audit']:
            st = r[d['seed']][d['i']]
            self.assertTrue(st['alive'] and not st['invulnerable'])

    def test_seeds_are_training_only(self):
        self.assertFalse(set(ol.TRAIN_SEEDS) & ol.FORBIDDEN)


class Rules(unittest.TestCase):
    def test_decision_rule(self):
        self.assertEqual(ol.decision_rule(0.10), 'MATERIAL')
        self.assertEqual(ol.decision_rule(0.0299), 'FINE')
        self.assertEqual(ol.decision_rule(0.05), 'BETWEEN')
        self.assertEqual(ol.decision_rule(None), 'INDETERMINATE')

    def test_m14_choice(self):
        self.assertEqual(ol.m14_oracle_choice(0.02), 'pruned')
        self.assertEqual(ol.m14_oracle_choice(0.021), 'full')

    def test_quality(self):
        st = [{'teacher': 0, 'safe': [1, 2]}, {'teacher': 1, 'safe': [1]}, {'teacher': 3, 'safe': []}]
        q = ol.quality(st, 'teacher')
        self.assertEqual((q['nonempty_safe_set'], q['oracle_fatal'], q['oracle_fatal_that_are_stays']), (2, 1, 1))

    def test_single_thread_guard(self):
        n = ol.thread_count()
        if n == 1:
            ol.assert_single_thread()
        else:
            with self.assertRaises(RuntimeError):
                ol.assert_single_thread()


if __name__ == '__main__':
    unittest.main()
