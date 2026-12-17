"""Tests for VID-8 (vid8_whole_game_video.py): names and gate over M161's module, which game is filmed, the windows, the swap sink, the frame-exact check. No native library."""
import argparse
import io
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import vid8_whole_game_video as v  # noqa: E402


def setUpModule():
    v.rebind()                                                                # another driver may have put its names over M161's module in this process


def ns(stage, diff, seed, cand=v.CAND, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, arm=arm, dev=False, identity=False, check=False)


def row(f, boss=0, **kw):
    b = {k: 0 for k in v.m46.BOSS_KEYS}
    if boss:
        b.update(active=1, phase_index=0, max_hp=100.0, hp=50.0)
    return {'logical_frame': f, 'player': [10.0 + f, 20.0], 'projectile_count': f, 'laser_count': 0, 'alive': True, 'stage_clear': 0, 'episode_status': 1, 'deaths': 0, 'boss': b, **kw}


def swap(i, f):
    return {'swap': i, 'frames': f, 'x': 10.0 + f, 'y': 20.0, 'lasers': 0, 'projectiles': f, 'lives': 2}


class Names(unittest.TestCase):
    def test_m161s_stack_exactly(self):
        self.assertIs(v.g61.full, v.full)
        self.assertEqual(v.g61.switches(5), dict(db=True, hold1=True, life5=True, contact='body'))
        import ast
        src = (HERE / 'm161_one_credit.py').read_text()
        self.assertIn('return dict(db=True, hold1=bool(int(stage) != 5 or HOLD1_STAGE5), life5=True, contact=CONTACT)', src)
        self.assertIn('CONTACT, HOLD1_STAGE5 = m155.BODY, True', src)
        self.assertTrue(ast.parse(src))

    def test_gate(self):
        for x, k in ((42152, 1), (42157, 6), (42158, 1), (42163, 6), (178805, 6)):
            self.assertTrue(v.seed_allowed(ns(k, 2, x)))
        for x, k, d in ((42153, 1, 2), (42164, 1, 2), (42152, 1, 1), (43000, 1, 2), (178806, 1, 2)):
            self.assertFalse(v.seed_allowed(ns(k, d, x)))
        self.assertFalse(v.seed_allowed(ns(1, 2, 42152, cand='vid8_game_short143_of_48500')))


class Rules(unittest.TestCase):
    def test_pick(self):
        self.assertEqual(v.pick([(42152, True, 6)]), 42152)
        self.assertIsNone(v.pick([(42152, False, 5)]))
        self.assertEqual(v.pick([(42152, False, 5), (42158, True, 6)]), 42158)
        self.assertEqual(v.pick([(42152, False, 4), (42158, False, 4)]), 42152)
        self.assertEqual(v.pick([(42152, False, 3), (42158, False, 4)]), 42158)
        with self.assertRaises(ValueError):
            v.pick([(42158, True, 6)])

    def test_highlight_is_90_seconds_and_holds_the_defeat(self):
        a, b = v.highlight_window({'D': 29_000, 'last_observed_frame': 29_300})
        self.assertEqual((b - a + 1, b), (5400, 29_060))
        self.assertEqual(v.highlight_window({'D': 29_000, 'last_observed_frame': 29_010})[1], 29_010)

    def test_bit_rate_fits(self):
        n = 107_000
        self.assertLess(v.bit_rate(n) / 8 * n / 60, v.FULL_MAX_BYTES)

    def test_labels(self):
        self.assertEqual(v.labels_of({'events': {'B': 100, 'D': 900}}, [500, 700]), {160: 'boss', 890: 'before_defeat', 900: 'defeat', 499: 'first_life_lost'})
        self.assertEqual(v.labels_of({'events': {'B': None, 'D': None}}, []), {})


class Split(unittest.TestCase):
    def test_stages_are_copied_unchanged(self):
        import human_demo_convert as hdc
        try:
            hdc._zstd()
        except ImportError:
            self.skipTest('no zstd module')
        d = (HERE / 'fanout/results/m161-cp1-20261217/cp1-s13/cp1/games/48600_178800.tsr').read_bytes()
        a = hdc.parse_tsr(d)
        for k in (1, 3, 6):
            b = hdc.parse_tsr(v.split_tsr(d, k))
            self.assertEqual((len(b['stages']), b['stages'][0], b['flags'], b['playername'], b['version']), (1, a['stages'][k - 1], a['flags'], a['playername'], a['version']))


class SinkTest(unittest.TestCase):
    def test_order_every_second_swap_and_stop_at_the_next_stage(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            frames = [(1, 0, 0), (2, 1, 1), (3, 2, 1), (4, 3, 1), (5, 3, 1), (6, 1, 1), (7, 2, 1)]             # swap, frames, stage active
            for s, f, _ in frames:
                (d / f'swap_{s:07d}.ppm').write_bytes(f'<{s}>'.encode())
            (d / 'probe.jsonl').write_text(''.join(json.dumps({'swap_capture': s, 'frames': f, 'stage': g}) + '\n' for s, f, g in frames) + '{"swap_cap')
            a, b = NS(stdin=io.BytesIO()), NS(stdin=io.BytesIO())
            k = v.Sink(d, [(lambda i, f: i % 2 == 0, a), (lambda i, f: f >= 3, b)], {2})
            self.assertEqual(k.poll(), 7)
            self.assertEqual((a.stdin.getvalue(), b.stdin.getvalue()), (b'<2><4>', b'<4><5>'))
            self.assertEqual((k.fed, k.last, k.over, k.skipped), (4, 3, True, 3))
            self.assertEqual(k.kept[2].read_bytes(), b'<3>')
            self.assertEqual(list(d.glob('swap_*')), [])


class Frames(unittest.TestCase):
    def setUp(self):
        self.rows = [row(f, boss=50 <= f < 150) for f in range(1, 201)]
        self.log = [swap(f, f) for f in range(1, 231)] + [swap(231, 1), swap(232, 2)]

    def test_exact(self):
        r = v.check_stage(self.rows, self.log, 230)
        self.assertTrue(r['pass'], r)
        self.assertEqual((r['offset'], r['swaps_shown'], r['swaps_after_the_last_observed_frame'], r['sim_frames_not_shown']), (0, 230, 30, 0))

    def test_the_last_stage_may_fade_out_after_the_defeat_only(self):
        end = [swap(f, f) for f in range(1, 186)] + [swap(185 + i, 185) for i in range(1, 15)]
        r = v.check_stage(self.rows, end, 199)
        self.assertTrue(r['pass'], r)
        self.assertEqual((r['sim_frames_not_shown'], r['first_not_shown']), (15, [186, 187, 188]))
        self.assertFalse(v.check_stage(self.rows, [swap(f, f) for f in range(1, 176)], 175)['pass'])             # 25 frames
        late = [row(f, boss=50 <= f < 190) for f in range(1, 201)]
        self.assertFalse(v.check_stage(late, end, 199)['pass'])                                                  # the defeat is not shown

    def test_a_moved_player_a_missing_frame_or_a_lost_swap_fails(self):
        bad = [dict(g) for g in self.log]
        bad[120]['x'] += 1
        self.assertFalse(v.check_stage(self.rows, bad, 230)['pass'])
        self.assertFalse(v.check_stage(self.rows, self.log[:60] + self.log[63:], 227)['pass'])
        self.assertFalse(v.check_stage(self.rows, self.log, 229)['pass'])


if __name__ == '__main__':
    unittest.main()
