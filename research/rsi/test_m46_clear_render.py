"""Pure tests for research/rsi/m46_clear_render.py (no simulator, no torch, no PIL)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m46_clear_render as m  # noqa: E402

EVID = HERE / 'evidence' / 'm46_clear_render_20261130'


def boss(active, phase=-1, max_hp=0.0, attack=0):
    return {'active': active, 'phase_index': phase, 'phase_type': 0, 'hp': max_hp, 'max_hp': max_hp,
            'attack_id': attack, 'spell_id': 65535, 'phase_start_frame': 0, 'phase_end_frame': 0}


def frow(lf, b, clear=0, status=0, proj=3):
    return {'logical_frame': lf, 'player': [0.25 * lf, 2.0], 'projectile_count': proj, 'laser_count': 0, 'alive': True,
            'stage_clear': clear, 'episode_status': status, 'deaths': 0, 'boss': b}


def timeline():
    rows = [frow(f, boss(0)) for f in range(1, 1001)]
    for f in range(101, 201):            # midboss
        rows[f - 1] = frow(f, boss(1, 0 if f > 120 else -1, 500.0 if f > 120 else 0.0))
    for f in range(601, 901):            # stage boss: intro (no attack) 601-610, attacks from 611
        rows[f - 1] = frow(f, boss(1, -1 if f <= 610 else (0 if f < 800 else 1), 0.0 if f <= 610 else 900.0,
                                   0 if f < 800 else 1))
    rows[-1] = frow(1000, boss(0), clear=1, status=2)
    return rows


class Pure(unittest.TestCase):
    def test_boss_segments(self):
        self.assertEqual(m.boss_segments(timeline()), [(101, 200), (601, 900)])
        self.assertEqual(m.boss_segments([frow(1, boss(1)), frow(2, boss(1))]), [(1, 2)])
        self.assertEqual(m.boss_segments([frow(1, boss(0))]), [])

    def test_events(self):
        ev = m.events(timeline())
        self.assertEqual((ev['B'], ev['D'], ev['C']), (611, 901, 1000))
        self.assertEqual(ev['stage_boss_segment'], [601, 900])
        self.assertEqual(ev['stage_boss_attacks'], [0, 1])
        self.assertEqual(ev['C_source'], 'stage_clear_or_won')
        rows = [frow(f, boss(0)) for f in range(1, 50)]
        ev2 = m.events(rows)
        self.assertIsNone(ev2['B'])
        self.assertEqual((ev2['C'], ev2['C_source']), (49, 'last_observed_frame'))

    def test_capture_frames(self):
        cf = m.capture_frames(m.events(timeline()))
        self.assertEqual(cf['boss_start'], [581, 596, 611, 626, 641, 671])
        self.assertEqual(cf['defeat'], [871, 891, 901, 911, 931, 961])
        self.assertEqual(len(cf['clip']), 720)
        self.assertEqual((cf['clip'][0], cf['clip'][-1]), (421, 1140))
        self.assertLessEqual(len(cf['clip']) / 60, 20)
        self.assertEqual(cf['clear'][:3], [940, 970, 1000])
        self.assertEqual(cf['clear'][-1], 1600)
        self.assertLessEqual(len(cf['all']), 1024)
        self.assertEqual(cf['all'], sorted(set(cf['all'])))

    def test_compare(self):
        tr = [{'action_index': 0, 'movement_action': 1, 'pre': {'alive': True},
               'post': {'alive': True, 'logical_frame': 2}}]
        rep = {'frames': 1, 'won': True}
        self.assertTrue(m.compare(tr, [dict(tr[0])], rep, dict(rep))['pass'])
        self.assertFalse(m.compare(tr, [dict(tr[0])], rep, {'frames': 1, 'won': False})['pass'])
        bad = [dict(tr[0], movement_action=2)]
        self.assertFalse(m.compare(tr, bad, rep, dict(rep))['pass'])

    def test_mapping_check(self):
        rows = timeline()
        game = [{'frames': r['logical_frame'], 'x': r['player'][0], 'y': 2.0, 'projectiles': 3, 'lasers': 0} for r in rows]
        mc = m.mapping_check(rows, game, m.events(rows))
        self.assertTrue(mc['pass_'])
        self.assertEqual(mc['frame_offset_game_minus_sim'], 0)
        self.assertEqual(mc['frames_compared'], 1000)
        # a single position mismatch: every constant offset fails, so no unique offset -> FAIL
        game2 = [dict(g) for g in game]
        game2[500]['x'] = -5.0
        self.assertFalse(m.mapping_check(rows, game2, m.events(rows))['pass_'])
        # the clear frame not logged by the game -> FAIL
        mc3 = m.mapping_check(rows, game[:-1], m.events(rows))
        self.assertFalse(mc3['pass_'])
        self.assertFalse(mc3['events_logged_in_game']['C'])

    def test_captures_written(self):
        probe = [{'frames': f} for f in range(1, 11)] + [{'capture': 3}, {'capture': 4}]
        r = m.captures_written(probe, [3, 4, 5, 20])
        self.assertEqual((r['logged_by_game'], r['captured'], r['missing'], r['not_logged']), (3, 2, [5], [20]))


@unittest.skipUnless((EVID / 'result.json').exists(), 'M46 evidence not present')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        r = m.recompute(EVID)
        self.assertTrue(r['recompute_identical'], r)
        self.assertTrue(r['pipeline_pass'])


if __name__ == '__main__':
    unittest.main()
