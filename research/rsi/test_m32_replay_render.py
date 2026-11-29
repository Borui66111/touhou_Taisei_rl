"""Pure tests for research/rsi/m32_replay_render.py (no simulator, no torch, no PIL)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m32_replay_render as m  # noqa: E402

EVID = HERE / 'evidence' / 'm32_replay_render_20261130'


def row(i, pre_alive, post_alive, lf, move=0):
    return {'action_index': i, 'movement_action': move, 'pre': {'alive': pre_alive},
            'post': {'alive': post_alive, 'logical_frame': lf}}


class Pure(unittest.TestCase):
    def test_first_hit_and_alive(self):
        tr = [row(0, True, True, 2), row(1, True, False, 3), row(2, False, False, 4), row(3, False, True, 5)]
        self.assertEqual(m.first_hit(tr), (1, 3))
        self.assertEqual(m.alive_frames(tr), 2)
        self.assertIsNone(m.first_hit([row(0, True, True, 2)]))

    def test_compare(self):
        a = [row(0, True, True, 2, 1), row(1, True, False, 3, 4)]
        self.assertTrue(m.compare(a, [dict(r) for r in a])['pass'])
        b = [row(0, True, True, 2, 1), row(1, True, False, 3, 5)]
        r = m.compare(a, b)
        self.assertFalse(r['pass'])
        self.assertEqual(r['movement_action_mismatches'], 1)
        self.assertFalse(m.compare(a, a[:1])['pass'])

    def test_frames(self):
        self.assertEqual(m.still_frames(1000), [940, 960, 975, 990, 997, 1000, 1015])
        cf = m.clip_frames(1000)
        self.assertEqual((cf[0], cf[-1], len(cf)), (820, 1060, 241))
        self.assertTrue(set(m.still_frames(1000)) <= set(cf))

    def _rows(self, n=150):
        return [{'logical_frame': f, 'player': [240.0 + f * 0.1, 500.0], 'projectile_count': f % 7,
                 'laser_count': 0, 'alive': True} for f in range(1, n + 1)]

    def _log(self, rows, c=0, dx=0.0, proj=None):
        return [{'frames': r['logical_frame'] + c, 'x': r['player'][0] + dx, 'y': r['player'][1],
                 'projectiles': r['projectile_count'] if proj is None else proj, 'lasers': 0} for r in rows]

    def test_render_check_pass_offset0(self):
        rows = self._rows()
        r = m.render_check(rows, self._log(rows), 100)
        self.assertEqual(r['frame_offset_game_minus_sim'], 0)
        self.assertTrue(r['pass_'])
        self.assertEqual(r['position_mismatches'], 0)

    def test_render_check_nonzero_offset_fails(self):
        rows = self._rows()
        r = m.render_check(rows, self._log(rows, c=1), 100)
        self.assertEqual(r['frame_offset_game_minus_sim'], 1)
        self.assertFalse(r['pass_'])

    def test_render_check_position_mismatch_fails(self):
        rows = self._rows()
        r = m.render_check(rows, self._log(rows, dx=0.5), 100)
        self.assertIsNone(r['frame_offset_game_minus_sim'])
        self.assertFalse(r['pass_'])

    def test_render_check_laser_mismatch_fails(self):
        rows = self._rows()
        log = self._log(rows)
        log[10]['lasers'] = 1
        r = m.render_check(rows, log, 100)
        self.assertEqual(r['laser_count_mismatches'], 1)
        self.assertFalse(r['pass_'])

    def test_sealed_seed_refused(self):
        with self.assertRaises(SystemExit):
            m.main(['record', '--library', 'x', '--resource-path', 'y', '--agent', 'e17_aux_oracle_48700',
                    '--seed', '43000', '--out-prefix', '/nonexistent/z'])

    @unittest.skipUnless((EVID / 'result.json').exists(), 'M32 evidence not committed yet')
    def test_recompute_committed_evidence(self):
        self.assertTrue(m.recompute(EVID)['recompute_identical'])


if __name__ == '__main__':
    unittest.main()
