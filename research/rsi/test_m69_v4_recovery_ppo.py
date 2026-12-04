"""Pure tests for research/rsi/m69_v4_recovery_ppo.py (no simulator)."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m69_v4_recovery_ppo as m  # noqa: E402


def row(ep, k, alive=True, post_alive=True, stage=3):
    return {'ep': ep, 'k': k, 'alive': alive, 'post_alive': post_alive, 'stage': stage}


def view(f, x=0.0, y=0.0, alive=True, deaths=0):
    return {'logical_frame': f, 'player_x': x, 'player_y': y, 'alive': alive, 'deaths': deaths}


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertTrue(m.m68_file_ok())
        self.assertTrue(m.m68.m67_file_ok())
        self.assertTrue(m.m67.m61_file_ok())
        self.assertTrue(m.m67.m65_file_ok())

    def test_constants_from_brief(self):
        self.assertEqual((m.K_BACK, m.SEG_LEN, m.MAX_HITS, m.RELABEL_WEIGHT), (60, 180, 12, 5.0))
        self.assertEqual(m.S3_HIT_WINDOW, 10_000)
        self.assertEqual(m.RELABEL_PHASES, (0, 1, 2, 3, 4))
        self.assertEqual(m.CP1_MIN_ACCEPT, Fraction(7, 10))
        self.assertEqual((m.CARD_N, m.CARD_FATAL_MAX), (100, 8))
        self.assertEqual((m.CP2_SCORE_FACTOR, m.CP2_NORMAL_CLEARS_MIN, m.COLLAPSE), (Fraction(103, 100), 11, Fraction(8, 10)))
        self.assertEqual(m.TOTAL_BUDGET, 5_000_000)
        self.assertEqual(m.SEG_PHASE, {3: 's3e', 1: 's1n'})
        self.assertEqual(m.m65.PHASES['s3e']['difficulty'], 1)
        self.assertEqual(m.m65.PHASES['s1n']['difficulty'], 2)

    def test_m68_reference(self):
        ref = m.m68_ctrl_reference()
        self.assertEqual(ref['ctrl_val_score'], {48500: 10178.75, 48600: 9198.25, 48700: 12309.5})
        self.assertAlmostEqual(float(ref['ctrl_mean']), 10562.1667, places=3)
        self.assertAlmostEqual(float(m.CP2_SCORE_FACTOR * ref['ctrl_mean']), 10879.03, places=2)
        self.assertEqual(ref['parent_val_s3'], {48500: 7647.0, 48600: 7497.25, 48700: 6237.0})
        self.assertEqual(ref['ctrl_model_sha256'][48500][:8], '478200d4')
        self.assertEqual(ref['ctrl_model_sha256'][48600][:8], 'e907fad6')
        self.assertEqual(ref['ctrl_model_sha256'][48700][:8], 'd139dfc3')


class Hits(unittest.TestCase):
    def test_hit_rule(self):
        self.assertTrue(m.is_hit(row(1, 5, True, False)))
        self.assertFalse(m.is_hit(row(1, 5, False, False)))
        self.assertFalse(m.is_hit(row(1, 5, True, True)))

    def test_select_stage3_window_and_cap(self):
        rows = [row(1, k, True, k not in (10, 9_999, 10_000, 10_500)) for k in range(10_600)]
        h = m.select_hits(rows, 3)
        self.assertEqual([x['k'] for x in h], [10, 9_999])
        self.assertEqual(h[0]['s0'], 0)
        self.assertEqual(h[1]['s0'], 9_939)
        h1 = m.select_hits([dict(r, stage=1) for r in rows], 1)
        self.assertEqual([x['k'] for x in h1], [10, 9_999, 10_000, 10_500])

    def test_select_earliest_twelve(self):
        rows = [row(1, k, True, k % 100 != 50) for k in range(2_000)]
        h = m.select_hits(rows, 3)
        self.assertEqual(len(h), 12)
        self.assertEqual([x['k'] for x in h], [50 + 100 * i for i in range(12)])
        self.assertEqual([x['g'] for x in h], [50 + 100 * i for i in range(12)])

    def test_episode_rows(self):
        rows = [row(7, 0), row(7, 1), row(8, 0)]
        self.assertEqual({k: len(v) for k, v in m.episode_rows(rows).items()}, {7: 2, 8: 1})
        with self.assertRaises(ValueError):
            m.episode_rows([row(7, 0), row(8, 0), row(7, 1)])
        with self.assertRaises(ValueError):
            m.episode_rows([row(7, 1)])


class Buffer(unittest.TestCase):
    def test_weights_for_plan(self):
        plan = [(0, 5, 10), (1, 0, 4)]
        w = m.weights_for_plan(plan, [None, [1, 1, 5, 5]])
        self.assertEqual(w, [1.0] * 5 + [1.0, 1.0, 5.0, 5.0])

    def test_plan_matches_m61(self):
        sizes = [25_000] * 6 + [50_176 + 2_160, 25_088 + 900]
        plan = m.m61.buffer_plan(sizes)
        self.assertEqual(sum(b - a for _, a, b in plan), 200_000)
        self.assertEqual(plan[-1], (7, 0, 25_988))

    def test_normalised(self):
        self.assertEqual(m.normalised([1.0, 5.0]), [1 / 3, 5 / 3])
        self.assertAlmostEqual(sum(m.normalised([1.0, 1.0, 5.0])) / 3, 1.0)


class Segments(unittest.TestCase):
    def test_accept(self):
        v = [view(i) for i in range(180)]
        self.assertEqual(m.accept_segment(v, v, True, 180, False), (True, None))
        self.assertEqual(m.accept_segment(v, v[:-1], True, 180, False), (False, 'length_mismatch'))
        w = list(v)
        w[3] = view(3, x=1.0)
        self.assertEqual(m.accept_segment(v, w, True, 180, False), (False, 'resim_mismatch'))
        h = list(v)
        h[50] = view(50, alive=False)
        self.assertEqual(m.accept_segment(h, h, True, 180, False), (False, 'hit_in_segment'))
        self.assertEqual(m.accept_segment(v[:100], v[:100], True, 180, False), (False, 'short_segment'))
        self.assertEqual(m.accept_segment(v[:100], v[:100], True, 180, True), (True, None))

    def test_dead_at_start_not_a_hit(self):
        v = [view(0, alive=False), view(1, alive=False), view(2, alive=True)]
        self.assertEqual(m.accept_segment(v, v, False, 3, False), (True, None))
        self.assertEqual(m.accept_segment(v, v, True, 3, False), (False, 'hit_in_segment'))

    def test_card_pick(self):
        segs = [{'id': f's{i}', 'eligible': list(range(0, 180, 1 + i))} for i in range(15)]
        p = m.card_pick(segs, 6972)
        self.assertEqual(len(p), 100)
        self.assertEqual(len(set(p)), 100)
        self.assertEqual(p, m.card_pick(list(reversed(segs)), 6972))
        per = {}
        for sid, k in p:
            per[sid] = per.get(sid, 0) + 1
            self.assertIn(k, segs[int(sid[1:])]['eligible'])
        self.assertTrue(all(v <= 10 for v in per.values()))
        self.assertEqual(len(m.card_pick(segs[:3], 1)), 30)


class Gates(unittest.TestCase):
    def test_cp1(self):
        idn = {48500: True, 48600: True, 48700: True}
        r = m.cp1_pass(idn, 36, 26, (8, 100, 100))
        self.assertTrue(r['pass'])
        self.assertFalse(m.cp1_pass(idn, 36, 25, (8, 100, 100))['pass'])        # 25/36 < 70%
        self.assertFalse(m.cp1_pass(idn, 36, 26, (9, 100, 100))['pass'])
        self.assertFalse(m.cp1_pass(idn, 36, 26, (0, 99, 99))['pass'])          # all 100 must be labelled
        self.assertFalse(m.cp1_pass({**idn, 48600: False}, 36, 36, (0, 100, 100))['pass'])
        self.assertFalse(m.cp1_pass(idn, 0, 0, (0, 100, 100))['pass'])
        self.assertTrue(m.cp1_pass(idn, 10, 7, (0, 98, 100))['pass'])

    def test_cp2(self):
        ref = m.m68_ctrl_reference()
        par = {p: Fraction(str(v)) for p, v in ref['parent_val_s3'].items()}
        s3 = {48500: 7000, 48600: 7000, 48700: 7000}
        ok = m.cp2_pass({48500: 10880, 48600: 10880, 48700: 10880}, {48500: 3, 48600: 3, 48700: 3}, s3, par,
                        ref['ctrl_mean'])
        self.assertTrue(ok['pass'])
        low = m.cp2_pass({48500: 10879, 48600: 10879, 48700: 10879}, {48500: 3, 48600: 3, 48700: 3}, s3, par,
                         ref['ctrl_mean'])
        self.assertFalse(low['pass'])
        clr = m.cp2_pass({48500: 1, 48600: 1, 48700: 1}, {48500: 4, 48600: 3, 48700: 4}, s3, par, ref['ctrl_mean'])
        self.assertTrue(clr['pass'])
        col = m.cp2_pass({48500: 20000, 48600: 20000, 48700: 20000}, {48500: 4, 48600: 4, 48700: 4},
                         {**s3, 48500: 6117}, par, ref['ctrl_mean'])
        self.assertEqual(col['collapsed'], ['48500'])
        self.assertFalse(col['pass'])
        edge = m.cp2_pass({48500: 20000, 48600: 20000, 48700: 20000}, {48500: 4, 48600: 4, 48700: 4},
                          {**s3, 48500: 6117.6}, par, ref['ctrl_mean'])
        self.assertTrue(edge['pass'])

    def test_card_ok(self):
        self.assertTrue(m.card_ok((8, 97, 100)))
        self.assertFalse(m.card_ok((9, 100, 100)))
        self.assertFalse(m.card_ok(None))


class Prereg(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(m.PREREGISTRATION, 'T-20261128-211')
        self.assertEqual(m.TASK_ID, 'M69')
        self.assertTrue(json.dumps(m.PREREG_MARK))


if __name__ == '__main__':
    unittest.main()
