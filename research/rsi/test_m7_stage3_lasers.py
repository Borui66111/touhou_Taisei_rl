#!/usr/bin/env python3
"""Source tests for m7_stage3_lasers.py (pure helpers; no simulator, no torch)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import m7_stage3_lasers as m7  # noqa: E402


def row(i, *, alive=True, post_alive=True, inv=False, d0=0, d1=0, laser=None, bullet=None, lc=0):
    pre = {'player_x': 0.5, 'player_y': 0.7, 'alive': alive, 'deaths': d0, 'invulnerable': inv,
           'laser_count': lc, 'nearest_laser_point': laser, 'nearest_projectile': bullet}
    post = {'player_x': 0.5, 'player_y': 0.7, 'alive': post_alive, 'deaths': d1}
    return {'seed': 42152, 'action_index': i, 'movement_action': 0, 'skill_action': 0, 'pre': pre, 'post': post}


NEAR_BULLET = {'current_separation_px': 10.0, 'predicted_closest_separation_px': 2.0,
               'time_to_closest_frames': 3.0, 'collision_width_px': 4.0, 'collision_height_px': 4.0}
FAR_BULLET = dict(NEAR_BULLET, predicted_closest_separation_px=200.0)


def laser(sep, hw):
    return {'current_separation_px': sep, 'half_width_px': hw, 'dx_px': sep, 'dy_px': 0.0}


class ClassifyFatal(unittest.TestCase):
    def test_classes_and_share(self):
        rows = [row(0, post_alive=False, laser=laser(20.0, 4.0), bullet=FAR_BULLET, lc=1),   # clearance 16 -> laser
                row(1, post_alive=False, laser=laser(20.0, 4.0), bullet=NEAR_BULLET, lc=1),  # both
                row(2, post_alive=False, laser=laser(40.0, 4.0), bullet=NEAR_BULLET, lc=1),  # clearance 36: bullet only
                row(3, post_alive=False, laser=laser(27.0, 4.0), bullet=FAR_BULLET, lc=1),   # clearance 23 -> laser
                row(4, post_alive=False, laser=laser(28.0, 4.0), bullet=None, lc=1),         # clearance 24: neither
                row(5, post_alive=False, bullet=None, lc=2)]                                 # unmeasured lasers
        c = m7.classify_fatal(rows)
        self.assertEqual(c['fatal_transitions'], 6)
        self.assertEqual((c['laser_proximate'], c['both'], c['bullet_only'], c['neither']), (2, 1, 1, 2))
        self.assertEqual(c['lasers_present_unmeasured'], 1)
        self.assertAlmostEqual(c['laser_proximate_share'], 2 / 6)

    def test_only_vulnerable_hit_transitions(self):
        rows = [row(0, alive=False, post_alive=False, d0=0, d1=1, laser=laser(1, 1)),  # counter increment, not alive
                row(1, inv=True, post_alive=False, laser=laser(1, 1)),               # invulnerable
                row(2, inv=None, post_alive=False, laser=laser(1, 1)),               # unknown vulnerability
                row(3, laser=laser(1, 1))]                                           # survived
        c = m7.classify_fatal(rows)
        self.assertEqual(c['fatal_transitions'], 0)
        self.assertEqual(c['laser_proximate_share'], 0.0)

    def test_same_set_as_audit_v2(self):
        rows = [row(i, post_alive=(i % 3 != 0), laser=laser(10.0, 2.0) if i % 2 else None,
                    bullet=NEAR_BULLET if i % 5 == 0 else None, lc=1 if i % 2 else 0) for i in range(30)]
        audit = m7.survival_dodge_audit.analyze(rows)
        self.assertEqual(m7.classify_fatal(rows)['fatal_transitions'],
                         audit['metrics']['pre_vulnerable_death_transitions'])


def arms(t, a, b, nt=10, na=10, nb=10):
    mk = lambda k, n: {'fatal_transitions': n, 'laser_proximate': k, 'laser_proximate_share': k / n if n else 0.0}
    return {'teacher': mk(t, nt), 'heuristic': mk(0, 1), 'e8_child_48600': mk(a, na), 'e8_child_48700': mk(b, nb)}


class VerdictH7(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(m7.verdict_h7(arms(1, 3, 3), True)[0], 'SUPPORTED')      # 0.3 >= 0.1 + 0.15
        self.assertEqual(m7.verdict_h7(arms(1, 3, 2), True)[0], 'INDETERMINATE')  # 0.2 < 0.25
        self.assertEqual(m7.verdict_h7(arms(3, 3, 1), True)[0], 'FALSIFIED')      # both <= 0.3
        self.assertEqual(m7.verdict_h7(arms(3, 7, 1), True)[0], 'INDETERMINATE')  # split
        self.assertEqual(m7.verdict_h7(arms(1, 9, 9), False)[0], 'INDETERMINATE')  # incomplete

    def test_exact_margin_counts(self):
        self.assertEqual(m7.verdict_h7(arms(2, 7, 7, nt=20, na=20, nb=20), True)[0], 'SUPPORTED')  # 0.35 vs 0.10+0.15

    def test_teacher_zero_deaths(self):
        self.assertEqual(m7.verdict_h7(arms(0, 0, 0, nt=0), True)[0], 'FALSIFIED')
        self.assertEqual(m7.verdict_h7(arms(0, 2, 3, nt=0), True)[0], 'SUPPORTED')
        self.assertEqual(m7.verdict_h7(arms(0, 1, 1, nt=0, na=10, nb=10), True)[0], 'INDETERMINATE')  # share 0.1
        self.assertEqual(m7.verdict_h7(arms(0, 2, 0, nt=0), True)[0], 'INDETERMINATE')


class Plan(unittest.TestCase):
    def test_seeds_and_budget(self):
        self.assertEqual(m7.EVAL_SEEDS, list(range(42152, 42160)))
        self.assertFalse(set(m7.EVAL_SEEDS) & m7.SEALED)
        self.assertEqual([s[3] for s in m7.SURVEY], [42152, 42153])
        self.assertTrue(all(s[1:3] == (3, 1) for s in m7.SURVEY))
        self.assertEqual(m7.FALLBACK, [('N1', 3, 2, 42152)])
        self.assertEqual(m7.CAPS, {'teacher': 100_000, 'heuristic': 80_000,
                                   'e8_child_48600': 80_000, 'e8_child_48700': 80_000})
        # teacher: 2 survey + 6 eval episodes; others 8 eval episodes, all within caps at the per-episode maximum
        self.assertLessEqual(8 * m7.MAX_EPISODE_DECISIONS, m7.CAPS['teacher'])
        self.assertLessEqual(8 * m7.MAX_EPISODE_DECISIONS, m7.CAPS['heuristic'])
        self.assertEqual(m7.MAX_EPISODE_DECISIONS, 10_000)
        self.assertEqual(m7.LASER_CLEARANCE_PX, 24.0)
        self.assertEqual(m7.PREREGISTRATION, 'T-20261128-78')

    def test_active_segments(self):
        rows = [{'logical_frame': f, 'laser_count': 1 if 5 <= f <= 9 else 0,
                 'lasers': [{'collision_active': f >= 7}] if 5 <= f <= 9 else []} for f in range(12)]
        self.assertEqual(m7.active_segments(rows), [(7, 9, 1)])


if __name__ == '__main__':
    unittest.main()
