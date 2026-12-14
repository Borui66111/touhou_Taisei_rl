"""Pure-helper tests for research/rsi/oracle_lookahead.py (M13). No native library, no torch."""
import os
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'my_test'))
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


class _Cfg:
    max_frames = 10_000


class FakeEnv:
    """Minimal env: alive flag drops at frame `hit`, deaths counter rises at `counter` (1-based)."""
    def __init__(self, hit=None, counter=None):
        self.cfg, self.elapsed, self.t, self.hit, self.counter = _Cfg(), 0, 0, hit, counter

    def obs(self):
        alive = not (self.hit is not None and self.t >= self.hit)
        deaths = int(self.counter is not None and self.t >= self.counter)
        return {'player': [0.5, 0.8, 0, 0, 0, 3, 0, 0], 'boss': [0, 0, 0, 1, 0, 0], 'bullets': [], 'lasers': [],
                'skill_state': [float(alive)] + [0.0] * 10, 'deaths': deaths, 'gameplay_digest': self.t}

    def step(self, action):
        from native_rl.taisei_ffi import STATUS_RUNNING
        self.t += 1
        self.elapsed += 1
        return self.obs(), 0.0, False, False, {'status': STATUS_RUNNING}


class HitDetection(unittest.TestCase):
    """M16 regression (brief 2026-11-29-g, SV-1): hits count at the alive-flag drop."""
    def test_late_hit_counter_after_horizon(self):
        env = FakeEnv(hit=55, counter=67)
        out = ol.continuation(env, env.obs(), 3, 0, 'alive_drop')
        self.assertEqual((out['alive'], out['death_frame']), (False, 55))

    def test_early_hit(self):
        env = FakeEnv(hit=10, counter=22)
        out = ol.continuation(env, env.obs(), 3, 0, 'alive_drop')
        self.assertEqual((out['alive'], out['death_frame']), (False, 10))

    def test_m13_counter_rule_documented(self):
        env = FakeEnv(hit=55, counter=67)
        self.assertTrue(ol.continuation(env, env.obs(), 3, 0, 'counter')['alive'])
        env = FakeEnv(hit=10, counter=22)
        self.assertEqual(ol.continuation(env, env.obs(), 3, 0, 'counter')['death_frame'], 22)

    def test_no_hit(self):
        env = FakeEnv()
        out = ol.continuation(env, env.obs(), 0, 0, 'alive_drop')
        self.assertEqual((out['alive'], out['death_frame'], out['frames']), (True, None, 60))

    def test_hit_anchor(self):
        steps = [{'i': i, 'alive': i < 100 or i >= 160, 'pre_deaths': int(i > 111), 'post_deaths': int(i >= 111)}
                 for i in range(300)]
        self.assertEqual(ol.hit_decisions(steps, 'hit'), [99])
        self.assertEqual(ol.hit_decisions(steps, 'counter'), [111])
        ph = ol.pre_hit_indices(steps, anchor='hit')
        self.assertEqual((min(ph), max(ph)), (0, 99))

    def test_configs(self):
        self.assertEqual(ol.M13_CONFIG['hit_rule'], 'counter')
        self.assertEqual(ol.M16_CONFIG['hit_rule'], 'alive_drop')
        self.assertEqual(ol.M16_CONFIG['anchor'], 'hit')

    def test_h16_verdict(self):
        base = {'m13_decision_rule': {'teacher_prehit_oracle_fatal_rate': 0.21}}
        self.assertEqual(ol.h16_verdict({**base, 'flips_safe_to_fatal': 0, 'mean_safe_set_size_change_on_overlap': -1}, 0.5), 'FALSIFIED')
        self.assertEqual(ol.h16_verdict({**base, 'flips_safe_to_fatal': 5, 'mean_safe_set_size_change_on_overlap': -0.1}, 0.22), 'SUPPORTED')
        self.assertEqual(ol.h16_verdict({**base, 'flips_safe_to_fatal': 5, 'mean_safe_set_size_change_on_overlap': -0.1}, 0.20), 'INDETERMINATE')


if __name__ == '__main__':
    unittest.main()
