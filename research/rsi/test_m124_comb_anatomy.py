"""Tests for M124 (thin wrapper over the pinned M122 analysis; pure parts only, no native call)."""
import ast
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m124_comb_anatomy as m  # noqa: E402

m122 = m.m122


def death(**kw):
    d = {'bomb_active_k': 0, 'killer': {'kind': 'projectile'}, 't_selected': True, 't_skip': None, 'safe_n': 3,
         't_played_j0': 4, 'overrides_j0k': 0}
    d.update(kw)
    return d


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(m._sha(HERE / 'm122_s6_anatomy.py'), m.M122_SHA)
        self.assertEqual(m._sha(HERE / 'tti_fork_comb.py'), m.COMB_SHA)
        self.assertEqual(m._sha(HERE / 'm121_combined_fork.py'), m.M121_SHA)
        self.assertTrue(m.M122_SHA.startswith('bf6ebd05'))
        self.assertTrue(m.COMB_SHA.startswith('6711c4e3'))
        self.assertTrue(m.M121_SHA.startswith('4c46d14c'))


class Binding(unittest.TestCase):
    def test_rebound(self):
        self.assertIs(m122.Native, m.CombNative)
        self.assertTrue(issubclass(m.CombNative, m.m122.Native.__mro__[1]))
        self.assertEqual(m122.TASK_ID, 'M124')
        self.assertEqual(m122.OUT, m.OUT)
        self.assertEqual(pathlib.Path(m122.__file__).name, 'm124_comb_anatomy.py')
        self.assertIs(m122.compute, m.compute)
        self.assertIs(m122.cmd_declare, m.cmd_declare)

    def test_m122_source_unchanged_semantics(self):
        """The M122 functions this task relies on are the pinned ones (not redefined here)."""
        for name in ('classify', 'plan', 'worst_case', 'cmd_diag', 'cmd_smoke', 'cmd_run', 't_search', 'summarize'):
            self.assertEqual(getattr(m122, name).__module__, 'm122_s6_anatomy', name)


class Sample(unittest.TestCase):
    def test_sample_episodes(self):
        p = m122.sample_episodes('primary')
        self.assertEqual(len(p), 24)
        self.assertIn('m121-cp1-20261213/cp1-48600/cp1/s6e/m121_comb_of_48600/bomb/146103', p)
        self.assertEqual(m122.sample_episodes('report'), [])

    def test_smoke_outside_sample(self):
        s = m122.smoke_episodes()
        self.assertEqual(len(s), 2)
        self.assertFalse(set(s) & set(m122.sample_episodes('primary')))
        self.assertTrue(all('/s5e/' in x and x.endswith('/146005') for x in s))

    def test_no_dev_no_sealed_no_cp2(self):
        seeds = [s for v in m.SAMPLES.values() for s in v[3]] + [x[4] for x in m.SMOKE]
        self.assertFalse(any(42152 <= s <= 42167 or 43000 <= s <= 43099 for s in seeds))
        jobs = {v[0] for v in m.SAMPLES.values()} | {x[0] for x in m.SMOKE}
        self.assertEqual(jobs, {'m121-cp1-20261213'})


class Rules(unittest.TestCase):
    def test_reading_with_bomb_timing(self):
        self.assertEqual(m122.reading({'B': 3, 'E-pass': 7})['reading'], 'Bomb timing')
        self.assertEqual(m122.reading({'B': 2, 'E-pass': 8})['reading'], 'mixed')
        r = m122.reading({'U': 3, 'B': 3, 'E-pass': 4})
        self.assertEqual(r['reading'], 'perception still blind')
        self.assertEqual(r['triggered'], ['perception still blind', 'Bomb timing'])
        self.assertEqual(m122.reading({'T': 4, 'B': 4, 'E-pass': 2})['reading'], 'S6 needs earlier positioning')
        self.assertEqual([x[0] for x in m.READING], ['T', 'E-sel', 'U', 'B'])

    def test_classes_unchanged(self):
        self.assertEqual(m122.classify(death(bomb_active_k=1, safe_n=0)), 'B')
        self.assertEqual(m122.classify(death(safe_n=0, t_played_j0=None)), 'T')
        self.assertEqual(m122.classify(death(t_played_j0=None)), 'U')
        self.assertEqual(m122.classify(death(overrides_j0k=1)), 'E-sel')
        self.assertEqual(m122.classify(death()), 'E-pass')

    def test_extra(self):
        ds = [dict(death(), **{'class': 'B', 'stock_j': 0, 'bomb_active_j': 0, 'bomb_steps_j_k': [], 'bomb_active_k': 1,
                               'entity_type': 'laser', 'noclear': False, 'boss_active': 1, 'boss_phase': 9}),
              dict(death(), **{'class': 'U', 'stock_j': 2, 'bomb_steps_j_k': [5], 'killer': {'kind': 'enemy'},
                               'entity_type': 'enemy', 'noclear': False, 'boss_active': 0, 'boss_phase': 9})]
        x = m.summarize_extra(ds)
        self.assertEqual(x['stock_at_k15'], {'0': 1, '2': 1})
        self.assertEqual(x['with_committed_bomb_step_k15_k'], 1)
        self.assertEqual(x['b_split'], {'bomb_active_k': 1, 'enemy_or_unidentified_killer_not_bomb_active': 1})
        self.assertEqual(x['final_spell_phase9'], 1)

    def test_budget(self):
        self.assertLessEqual(m122.BUDGET, 1_500_000)
        self.assertEqual(m122.HARD_STOP, 2_000_000)


class Source(unittest.TestCase):
    def test_stack_uses_comb_and_no_bomb(self):
        src = (HERE / 'm124_comb_anatomy.py').read_text()
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'step']
        self.assertEqual(calls, [])
        self.assertIn('self.fc.first_hit(self.env.prev, self.hist, tele=True)', src)
        self.assertIn('self.fc.substitute_tti(x[0].tolist(), first)', src)
        self.assertNotIn('f2.first_hit', src)


if __name__ == '__main__':
    unittest.main()
