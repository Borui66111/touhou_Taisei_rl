"""Tests for M122 (pure parts: sample, plan, T-state skip rule, classes, reading, budget)."""
import ast
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m122_s6_anatomy as m  # noqa: E402


def death(**kw):
    d = {'bomb_active_k': 0, 'killer': {'kind': 'projectile'}, 't_selected': True, 't_skip': None, 'safe_n': 3,
         't_played_j0': 4, 'overrides_j0k': 0}
    d.update(kw)
    return d


class Sample(unittest.TestCase):
    def test_sample_episodes(self):
        p = m.sample_episodes('primary')
        self.assertEqual(len(p), 24)
        self.assertIn('m119-cp1-20261212/cp1-48600/cp1/s6e/m119_f2_of_48600/bomb/139103', p)
        r = m.sample_episodes('report')
        self.assertEqual(len(r), 24)
        self.assertIn('m120-cp1-20261213/cp1-48700/cp1/s6e/m120_tele_of_48700/bomb/145107', r)
        self.assertFalse(set(p) & set(r))

    def test_smoke_outside_samples(self):
        s = m.smoke_episodes()
        self.assertEqual(len(s), 2)
        allp = set(m.sample_episodes('primary')) | set(m.sample_episodes('report'))
        self.assertFalse(set(s) & allp)
        self.assertTrue(all('/s5e/' in x for x in s))

    def test_no_dev_no_sealed(self):
        seeds = [s for v in m.SAMPLES.values() for s in v[3]] + [x[4] for x in m.SMOKE]
        self.assertFalse(any(42152 <= s <= 42167 or 43000 <= s <= 43099 for s in seeds))

    def test_half_seeded_and_stable(self):
        keys = [('e', k) for k in range(74)]
        h = m.half(keys)
        self.assertEqual(len(h), 37)
        self.assertEqual(h, m.half(list(reversed(keys))))
        self.assertEqual(h, sorted(h))
        self.assertEqual(len(m.half(keys[:5])), 3)


class Rules(unittest.TestCase):
    def test_constants_match_m57(self):
        src = (HERE / 'm57_death_anatomy.py').read_text()
        self.assertIn('VERDICT_K = 15', src)
        self.assertIn('K_HOLD, H, H_PREFIX = 8, 120, 60', src)
        self.assertEqual((m.VERDICT_K, m.K_HOLD, m.H, m.H_PREFIX), (15, 8, 120, 60))

    def test_life_losses(self):
        tr = [[0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 1, 0, 1]]
        self.assertEqual(m.life_losses(tr), [1, 3])

    def test_t_skip(self):
        self.assertEqual(m.t_skip(-1, 14, None, None), 'before_frame0')
        self.assertIsNone(m.t_skip(0, 15, None, None))
        self.assertEqual(m.t_skip(100, 115, 90, None), 'before_previous_respawn_end')
        self.assertEqual(m.t_skip(100, 115, 50, 101), 'before_previous_respawn_end')
        self.assertIsNone(m.t_skip(100, 115, 50, 100))

    def test_classes_precedence(self):
        self.assertEqual(m.classify(death(bomb_active_k=1, safe_n=0)), 'B')
        self.assertEqual(m.classify(death(killer={'kind': 'enemy'})), 'B')
        self.assertEqual(m.classify(death(killer={'kind': 'unidentified'})), 'B')
        self.assertEqual(m.classify(death(t_skip='before_previous_respawn_end', safe_n=None)), 'N')
        self.assertEqual(m.classify(death(safe_n=0, t_played_j0=None)), 'T')
        self.assertEqual(m.classify(death(t_played_j0=None)), 'U')
        self.assertEqual(m.classify(death(overrides_j0k=2)), 'E-sel')
        self.assertEqual(m.classify(death()), 'E-pass')
        self.assertIsNone(m.classify(death(t_selected=False, bomb_active_k=1)))

    def test_u_first(self):
        self.assertEqual(m.classify_u_first(death(safe_n=0, t_played_j0=None)), 'U')
        self.assertEqual(m.classify_u_first(death(safe_n=0)), 'T')
        self.assertIsNone(m.classify_u_first(death(t_selected=False)))

    def test_reading(self):
        self.assertEqual(m.reading({'T': 4, 'E-pass': 6})['reading'], 'S6 needs earlier positioning')
        self.assertEqual(m.reading({'T': 3, 'E-sel': 4, 'U': 3})['reading'], 'shield escape selection')
        r = m.reading({'T': 4, 'E-sel': 4, 'U': 2})
        self.assertEqual(r['triggered'], ['S6 needs earlier positioning', 'shield escape selection'])
        self.assertEqual(m.reading({'U': 3, 'E-pass': 7})['reading'], 'perception still blind')
        self.assertEqual(m.reading({'U': 2, 'T': 3, 'E-pass': 5})['reading'], 'mixed')
        self.assertEqual(m.reading({'B': 5, 'N': 5})['n'], 10)

    def test_predicts(self):
        self.assertTrue(m.predicts(8, 6))
        self.assertFalse(m.predicts(9, 6))
        self.assertFalse(m.predicts(None, 6))

    def test_state_worst(self):
        self.assertEqual(m.state_worst(1), 18 * 128 * 2)

    def test_budget(self):
        self.assertLessEqual(m.BUDGET, 1_500_000)
        self.assertEqual(m.HARD_STOP, 2_000_000)


class Source(unittest.TestCase):
    def test_no_bomb_in_continuations(self):
        """T runs through m25.fork_jobs / continuation_policy only (they step (move, 0)); this file never steps a
        Bomb outside the committed open-loop replay."""
        src = (HERE / 'm122_s6_anatomy.py').read_text()
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'step']
        args = [ast.unparse(c.args[0]) for c in calls]
        self.assertTrue(all(x in ("e['acts'][i]", 'action') for x in args), args)
        m25 = (HERE / 'm25_best_of_continuation.py').read_text()
        self.assertIn('env.step((int(move), 0))', m25)

    def test_cites_functions(self):
        src = (HERE / 'm122_s6_anatomy.py').read_text()
        self.assertIn('m57.best_of_safe(teach, stud)', src)
        self.assertIn('m25.fork_jobs', src)


if __name__ == '__main__':
    unittest.main()
