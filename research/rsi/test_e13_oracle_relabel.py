#!/usr/bin/env python3
"""Tests for research/rsi/e13_oracle_relabel.py (M17 / E13): pure helpers + LoggingEnv equivalence."""
import json
import pathlib
import random
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))

import e13_oracle_relabel as e13  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


def ep(seed, alive, post_alive=None, deaths=None):
    rows = []
    for k, al in enumerate(alive):
        pa = post_alive[k] if post_alive else (alive[k + 1] if k + 1 < len(alive) else al)
        d = deaths[k] if deaths else (0, 0)
        rows.append({'ep': seed, 'k': k, 'move': 0, 'alive': al, 'invulnerable': False, 'pre_deaths': d[0],
                     'post_deaths': d[1], 'post_alive': pa, 'digest_after': k, 'teacher': 0})
    return rows


class PureHelpers(unittest.TestCase):
    def test_hit_and_window(self):
        alive = [True] * 200 + [False] * 10 + [True] * 50
        rows = ep(1, alive)
        self.assertEqual(e13.hit_steps(rows), [199])
        t = e13.relabel_targets(rows)
        self.assertEqual(sorted(t), list(range(80, 200)))
        self.assertTrue(all(v == 199 for v in t.values()))

    def test_window_skips_dead_states_and_prefers_later_hit(self):
        alive = [True] * 50 + [False] * 5 + [True] * 30 + [False] * 3
        rows = ep(1, alive)
        self.assertEqual(e13.hit_steps(rows), [49, 84])
        t = e13.relabel_targets(rows)
        self.assertNotIn(52, t)                        # dead state: not relabelled
        self.assertEqual(t[40], 84)                    # overlapping windows -> later hit
        self.assertEqual(len(t), 50 + 30)

    def test_counter_rise_counts_as_hit(self):
        rows = ep(1, [True] * 5, post_alive=[True] * 5, deaths=[(0, 0)] * 4 + [(0, 1)])
        self.assertEqual(e13.hit_steps(rows), [4])

    def test_plan_relabel_cap_keeps_most_recent(self):
        log = ep(7, [True] * 200 + [False] * 5 + [True] * 200 + [False] * 5)
        full, cost, n, dropped = e13.plan_relabel(log, 10 ** 9)
        self.assertEqual(n, 240)
        self.assertEqual(dropped, 0)
        self.assertEqual(cost, 240 * e13.PRUNED_WORST_FRAMES + 405)
        # cap admits only part of the latest hit's window
        cap = 410 + 50 * e13.PRUNED_WORST_FRAMES
        part, cost2, _, dropped2 = e13.plan_relabel(log, cap)
        self.assertLessEqual(cost2, cap)
        ks = part[7]
        self.assertTrue(all(k >= 285 for k in ks))     # only the second hit's window (k 285-404)
        self.assertEqual(len(ks) + dropped2, 240)

    def test_split_episodes_order(self):
        log = ep(5, [True] * 3) + ep(6, [True] * 2)
        e = e13.split_episodes(log)
        self.assertEqual([r['g'] for r in e[6]], [3, 4])
        with self.assertRaises(ValueError):
            e13.split_episodes(ep(5, [True] * 2) + ep(5, [True] * 2))

    def test_label_stats(self):
        rows = [{'teacher': 3, 'oracle': 3, 'danger': True, 'safe': [3], 'frames': 540,
                 'outcomes': {'3': {'alive': True, 'death_frame': None}}},
                {'teacher': 1, 'oracle': 2, 'danger': True, 'safe': [2], 'frames': 500,
                 'outcomes': {'1': {'alive': False, 'death_frame': 5}}},
                {'teacher': 1, 'oracle': 4, 'danger': True, 'safe': [4], 'frames': 500,
                 'outcomes': {'1': {'alive': False, 'death_frame': 30}}},
                {'teacher': 0, 'oracle': 0, 'danger': False, 'safe': None, 'frames': 0, 'outcomes': {}}]
        s = e13.label_stats(rows)
        self.assertEqual((s['relabelled_states'], s['danger_states'], s['label_changed']), (4, 3, 2))
        self.assertEqual((s['changed_teacher_death_within_hold'], s['changed_teacher_death_after_hold']), (1, 1))
        self.assertEqual(s['lookahead_frames'], 1540)

    def test_verdict(self):
        ok = dict(bombs_ok=True, mech_ok=True, complete=True)
        self.assertEqual(e13.verdict_h17({1: (100, 125), 2: (100, 115), 3: (100, 95)}, **ok)[0], "SUPPORTED")
        self.assertEqual(e13.verdict_h17({1: (100, 120), 2: (100, 115), 3: (100, 95)},
                                         bombs_ok=True, mech_ok=False, complete=True)[0], 'INDETERMINATE')
        self.assertEqual(e13.verdict_h17({1: (100, 130), 2: (100, 115), 3: (100, 89)}, **ok)[0], 'INDETERMINATE')
        self.assertEqual(e13.verdict_h17({1: (100, 100), 2: (100, 99), 3: (100, 101)}, **ok)[0], 'FALSIFIED')
        self.assertEqual(e13.verdict_h17({1: (100, 105), 2: (100, 105), 3: (100, 105)}, **ok)[0], 'INDETERMINATE')
        self.assertEqual(e13.verdict_h17({1: (100, 50), 2: (100, 50), 3: (100, 50)},
                                         bombs_ok=True, mech_ok=True, complete=False)[0], 'INDETERMINATE')

    def test_mechanism_pass(self):
        self.assertTrue(e13.mechanism_pass(0.15, 0.20))
        self.assertFalse(e13.mechanism_pass(0.16, 0.20))
        self.assertFalse(e13.mechanism_pass(0.0, 0.0))
        self.assertFalse(e13.mechanism_pass(None, 0.2))

    def test_card_sample_deterministic(self):
        logs = [ep(1, [True] * 300), ep(2, [True] * 300)]
        a, b = e13.card_sample(logs), e13.card_sample(logs)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 100)
        self.assertEqual(len(set(a)), 100)

    def test_budget_worst_case_fits(self):
        mech = 4 * e13.MAX_EPISODE_DECISIONS * 2 + 200 * 18 * 60
        card = 4 * 20_000 + 100 * 18 * 60
        worst = 80_000 + e13.LABEL_CAP + 16 * e13.MAX_EPISODE_DECISIONS + mech + card
        self.assertLessEqual(worst, e13.BUDGET)

    def test_seed_blocks(self):
        import e9_dagger_continue as e9
        self.assertEqual([e9.train_seed('ON', p) for p in e13.PARENTS], [53500, 54600, 55700])
        self.assertTrue(set(e13.EVAL_SEEDS).isdisjoint(range(53500, 56000)))


class FakeEnv:
    def __init__(self):
        self.t = 0

    def reset(self, seed):
        self.seed, self.t = seed, 0
        return self._obs(), {}

    def _obs(self):
        al = 1.0 if self.t % 37 not in (35, 36) else 0.0
        return {'skill_state': [al], 'player': [0] * 7 + [0.0], 'deaths': self.t // 37, 'x': self.t}

    def step(self, a):
        self.t += 1
        o = self._obs()
        term = self.t >= 90
        return o, 0.0, term, False, {'digest': self.seed * 1000 + self.t, 'status': 0, 'alive': o['skill_state'][0] > 0}


class LoggingEnvTest(unittest.TestCase):
    def test_passthrough_and_log(self):
        env = e13.LoggingEnv(FakeEnv())
        obs, _ = env.reset(seed=3)
        out = env.step(4)
        self.assertEqual(out[4]['digest'], 3001)
        self.assertEqual(env.log[0], {'ep': 3, 'k': 0, 'move': 4, 'alive': True, 'invulnerable': False,
                                      'pre_deaths': 0, 'post_alive': True, 'post_deaths': 0, 'digest_after': 3001})

    @unittest.skipUnless(HAVE_TORCH, 'torch not installed')
    def test_collect_identical_with_wrapper(self):
        import numpy as np
        import e7_dagger
        orig = (e7_dagger.skill_features, e7_dagger.risk_aware_action, e7_dagger.student_action)
        try:
            e7_dagger.skill_features = lambda o: np.full(546, o['x'], np.float32)
            e7_dagger.risk_aware_action = lambda o: o['x'] % 18
            e7_dagger.student_action = lambda m, x: int(x[0]) % 5
            r1, r2 = random.Random(9), random.Random(9)
            a = e7_dagger.collect(FakeEnv(), None, 0.0, 250, 100, r1)
            w = e13.LoggingEnv(FakeEnv())
            b = e7_dagger.collect(w, None, 0.0, 250, 100, r2)
        finally:
            e7_dagger.skill_features, e7_dagger.risk_aware_action, e7_dagger.student_action = orig
        self.assertTrue((a[0] == b[0]).all() and (a[1] == b[1]).all())
        self.assertEqual(json.dumps(a[2]), json.dumps(b[2]))
        self.assertEqual(a[3], b[3])
        self.assertEqual(r1.random(), r2.random())
        self.assertEqual(len(w.log), 250)
        self.assertEqual([r['ep'] for r in w.log][:91], [100] * 90 + [101])


EVIDENCE = HERE / 'evidence' / 'e13_oracle_relabel_20261129'


class CommittedEvidence(unittest.TestCase):
    @unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'E13 evidence not committed')
    def test_recompute(self):
        try:
            import numpy  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest('numpy not installed')
        self.assertEqual(e13.cmd_recompute(type('A', (), {'evidence_dir': str(EVIDENCE)})()), 0)
        res = json.loads((EVIDENCE / 'result.json').read_text())
        self.assertEqual(res['verdict']['H17'], 'INDETERMINATE')
        self.assertTrue(res['fidelity_check']['pass'])
        self.assertLessEqual(res['decisions']['max_per_candidate'], e13.BUDGET)


if __name__ == '__main__':
    unittest.main()
