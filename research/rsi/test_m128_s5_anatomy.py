"""Tests for M128 (thin wrapper over the pinned M124 / M122 analysis; pure parts only, no native call)."""
import ast
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m128_s5_anatomy as m  # noqa: E402

m122 = m.m122


def death(**kw):
    d = {'bomb_active_k': 0, 'killer': {'kind': 'projectile'}, 't_selected': True, 't_skip': None, 'safe_n': 3,
         't_played_j0': 4, 'overrides_j0k': 0, 'entity_type': 'projectile/linear'}
    d.update(kw)
    return d


def laser(sub, cls, disp=None):
    ls = {'sub': sub}
    if disp is not None:
        ls['max_disp_px'] = disp
    return death(**{'class': cls, 'entity_type': 'laser', 'killer': {'kind': 'laser', 'id': 7, 'laser_sub': ls}})


def rec_frames(fk, fn):
    return {f: fn(f) for f in range(fk - 12, fk + 2)}


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(m._sha(HERE / 'm124_comb_anatomy.py'), m.M124_SHA)
        self.assertTrue(m.M124_SHA.startswith('0950addf'))
        self.assertTrue(m.m124.M122_SHA.startswith('bf6ebd05'))
        self.assertEqual(m.PINS['m124_comb_anatomy.py'], '0950addf')


class Binding(unittest.TestCase):
    def test_rebound(self):
        self.assertIs(m122.Native, m.m124.CombNative)
        self.assertEqual(m122.TASK_ID, 'M128')
        self.assertEqual(m122.OUT, m.OUT)
        self.assertEqual(pathlib.Path(m122.__file__).name, 'm128_s5_anatomy.py')
        self.assertIs(m122.compute, m.compute)
        self.assertIs(m122.cmd_declare, m.cmd_declare)
        self.assertIs(m.m118.extract, m.extract_rec)
        self.assertIs(m.m118.find_killer, m.find_killer_rec)

    def test_pinned_functions_used(self):
        for name in ('classify', 'plan', 'worst_case', 'cmd_diag', 'cmd_smoke', 'cmd_run', 't_search', 'summarize',
                     'cmd_recompute'):
            self.assertEqual(getattr(m122, name).__module__, 'm122_s6_anatomy', name)
        self.assertEqual(m._EXTRACT.__module__, 'm118_fork_fidelity')
        self.assertEqual(m._FIND_KILLER.__module__, 'm118_fork_fidelity')


class Sample(unittest.TestCase):
    def test_sample_episodes(self):
        p = m122.sample_episodes('primary')
        self.assertEqual(len(p), 24)
        self.assertIn('m121-cp1-20261213/cp1-48600/cp1/s5e/m121_comb_of_48600/bomb/146003', p)
        self.assertTrue(all('/s5e/' in x for x in p))
        self.assertEqual(m122.sample_episodes('report'), [])

    def test_smoke_outside_sample(self):
        s = m122.smoke_episodes()
        self.assertEqual(len(s), 2)
        self.assertFalse(set(s) & set(m122.sample_episodes('primary')))
        self.assertTrue(all('/s6e/' in x and x.endswith('/146100') for x in s))

    def test_no_dev_no_sealed_no_new_seed(self):
        seeds = [s for v in m.SAMPLES.values() for s in v[3]] + [x[4] for x in m.SMOKE]
        self.assertFalse(any(42152 <= s <= 42167 or 43000 <= s <= 43099 for s in seeds))
        self.assertTrue(all(146000 <= s <= 146107 for s in seeds))
        jobs = {v[0] for v in m.SAMPLES.values()} | {x[0] for x in m.SMOKE}
        self.assertEqual(jobs, {'m121-cp1-20261213'})


class LaserSub(unittest.TestCase):
    FK = 1000

    def test_telegraph_first(self):
        rec = rec_frames(self.FK, lambda f: {'active': {7: [(0, 0), (10, 0)]}, 'inactive': []} if f >= self.FK - 2
                         else {'active': {}, 'inactive': [7]})
        r = m.laser_sub(7, self.FK, rec)
        self.assertEqual(r['sub'], 'laser_telegraph')
        self.assertTrue(r['existed_k5'])

    def test_static_and_moving(self):
        st = rec_frames(self.FK, lambda f: {'active': {7: [(0, 0), (10, 0)]}, 'inactive': []})
        r = m.laser_sub(7, self.FK, st)
        self.assertEqual((r['sub'], r['max_disp_px'], r['active_frames']), ('laser_static', 0.0, 11))
        mv = rec_frames(self.FK, lambda f: {'active': {7: [(0, 0), (10, 0.2 * (f - self.FK))]}, 'inactive': []})
        r = m.laser_sub(7, self.FK, mv)
        self.assertEqual(r['sub'], 'laser_moving')
        self.assertAlmostEqual(r['max_disp_px'], 2.0)
        sl = rec_frames(self.FK, lambda f: {'active': {7: [(0, 0), (10, 0.19 * (f - self.FK))]}, 'inactive': []})
        self.assertEqual(m.laser_sub(7, self.FK, sl)['sub'], 'laser_static')

    def test_common_prefix_and_late_spawn(self):
        grow = rec_frames(self.FK, lambda f: {'active': {7: [(0, 0)] * (2 + max(0, f - self.FK + 10))},
                                              'inactive': []})
        r = m.laser_sub(7, self.FK, grow)
        self.assertEqual(r['sub'], 'laser_static')
        self.assertTrue(r['count_changed'])
        late = rec_frames(self.FK, lambda f: {'active': {7: [(f, 0)]} if f >= self.FK - 3 else {}, 'inactive': []})
        r = m.laser_sub(7, self.FK, late)
        self.assertEqual((r['sub'], r['existed_k5'], r['active_frames']), ('laser_moving', False, 4))

    def test_other_and_unresolved(self):
        rec = rec_frames(self.FK, lambda f: {'active': {7: [(0, 0)]} if f < self.FK else {}, 'inactive': []})
        self.assertEqual(m.laser_sub(7, self.FK, rec)['sub'], 'laser_other')
        rec.pop(self.FK - 10)
        self.assertEqual(m.laser_sub(7, self.FK, rec)['sub'], 'laser_unresolved')

    def test_record_and_wrappers(self):
        P = types.SimpleNamespace
        pts = [P(position=P(x=1.0, y=2.0)), P(position=P(x=3.0, y=4.0)), P(position=P(x=5.0, y=6.0))]
        arr = {'laser_points': pts, 'lasers': [P(spawn_id=3, collision_active=1, first_point=1, point_count=2),
                                               P(spawn_id=4, collision_active=0, first_point=0, point_count=1)]}
        self.assertEqual(m.laser_record(arr), {'active': {3: [(3.0, 4.0), (5.0, 6.0)]}, 'inactive': [4]})
        src = (HERE / 'm128_s5_anatomy.py').read_text()
        self.assertIn("LASER_REC[int(snap['frame'])] = laser_record(prev[1])", src)
        self.assertIn('kl = _FIND_KILLER(sk, sk1, a_k)', src)


class Readings(unittest.TestCase):
    def test_r1_to_r4(self):
        base = [death(**{'class': 'E-pass'}) for _ in range(6)]
        r1 = [laser('laser_moving', 'U'), laser('laser_moving', 'E-sel'), laser('laser_moving', 'E-pass')] + base[:5]
        self.assertEqual(m.m128_reading(r1)['reading'], 'R1')       # 2/8 = 25 %
        r1b = [laser('laser_moving', 'U'), laser('laser_moving', 'E-pass'), laser('laser_static', 'U')] + base[:5]
        self.assertEqual(m.m128_reading(r1b)['reading'], 'R4')
        r2 = [death(**{'class': 'U'}) for _ in range(3)] + base[:7]
        self.assertEqual(m.m128_reading(r2)['reading'], 'R2')
        r2b = [death(**{'class': 'U', 'entity_type': 'projectile/nonlinear'}) for _ in range(3)] + base[:7]
        self.assertEqual(m.m128_reading(r2b)['reading'], 'R4')
        r3 = [death(**{'class': 'T'}) for _ in range(2)] + base[:6] + [death(**{'class': 'U'}) for _ in range(2)]
        x = m.m128_reading(r3)
        self.assertEqual((x['reading'], x['triggered']), ('R3', ['R3']))
        both = [laser('laser_moving', 'U')] * 3 + [death(**{'class': 'U'})] * 3 + base[:4]
        x = m.m128_reading(both)
        self.assertEqual((x['reading'], x['triggered'], x['action'][:4]), ('R1', ['R1', 'R2'], 'M129'))
        self.assertEqual(m.m128_reading([])['reading'], 'R4')

    def test_unclassified_excluded(self):
        ds = [laser('laser_moving', 'U'), dict(death(), **{'class': None})] + [death(**{'class': 'E-pass'})] * 3
        self.assertEqual(m.m128_reading(ds)['n'], 4)

    def test_laser_table(self):
        t = m.laser_table([laser('laser_moving', 'U', 3.1), laser('laser_static', 'U', 0.0),
                           laser('laser_telegraph', 'B'), death(**{'class': 'U'})])
        self.assertEqual(t['by_sub'], {'laser_moving': 1, 'laser_static': 1, 'laser_telegraph': 1})
        self.assertEqual(t['by_class'], {'U': {'laser_moving': 1, 'laser_static': 1}, 'B': {'laser_telegraph': 1}})
        self.assertEqual(t['max_disp_px_sorted'], [0.0, 3.1])

    def test_classes_and_budget_unchanged(self):
        self.assertEqual(m122.classify(death(bomb_active_k=1, safe_n=0)), 'B')
        self.assertEqual(m122.classify(death(safe_n=0, t_played_j0=None)), 'T')
        self.assertEqual(m122.classify(death(t_played_j0=None)), 'U')
        self.assertEqual(m122.classify(death(overrides_j0k=1)), 'E-sel')
        self.assertEqual(m122.BUDGET, 1_500_000)
        self.assertEqual(m122.HARD_STOP, 2_000_000)
        self.assertEqual([r[0] for r in m.READINGS], ['R1', 'R2', 'R3'])
        self.assertEqual([r[2] for r in m.READINGS], [0.25, 0.30, 0.20])


class Source(unittest.TestCase):
    def test_no_env_step_no_fork_change(self):
        src = (HERE / 'm128_s5_anatomy.py').read_text()
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'step']
        self.assertEqual(calls, [])
        self.assertNotIn('class CombNative', src)
        self.assertNotIn('.first_hit(self', src)


if __name__ == '__main__':
    unittest.main()
