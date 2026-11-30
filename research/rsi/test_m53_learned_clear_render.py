"""Pure tests for research/rsi/m53_learned_clear_render.py (no simulator, no torch, no PIL)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m53_learned_clear_render as m  # noqa: E402

EVID = HERE / 'evidence' / 'm53_learned_clear_render_20261201'


def row(lf, alive=True, deaths=0, active=0, phase=-1):
    return {'logical_frame': lf, 'player': [1.0, 2.0], 'projectile_count': 0, 'laser_count': 0, 'alive': alive,
            'stage_clear': 0, 'episode_status': 0, 'deaths': deaths,
            'boss': {'active': active, 'phase_index': phase, 'phase_type': 0, 'hp': 1.0, 'max_hp': 1.0,
                     'attack_id': 0, 'spell_id': 0, 'phase_start_frame': 0, 'phase_end_frame': 0}}


class Pure(unittest.TestCase):
    def test_choose_episode_rule(self):
        r = {'e23_48500': {42152: False, 42154: True, 42153: True},
             'e23_48600': {42152: True, 42153: True, 42155: False},
             'e23_48700': {42160: True},
             'e22c_48500': {42152: True, 42153: True, 42154: True}}
        # E23 tie at 2 clears -> lowest parent 48500; lowest cleared seed 42153
        self.assertEqual(m.choose_episode(r), ('e23_48500', 42153))
        r2 = {'e23_48500': {42152: False}, 'e22c_48600': {42155: True, 42152: True}, 'e22c_48500': {42152: False}}
        self.assertEqual(m.choose_episode(r2), ('e22c_48600', 42152))
        self.assertIsNone(m.choose_episode({'e23_48500': {42152: False}}))

    def test_committed_episode_is_the_brief_rule(self):
        self.assertEqual(m.choose_episode(m.committed_clears()), (m.MODEL, m.SEED))

    def test_hits(self):
        rows = [row(1), row(2), row(3, alive=False), row(4, alive=False, deaths=1), row(5, deaths=1),
                row(6, alive=False, deaths=1, active=1, phase=2)]
        h = m.hits(rows)
        self.assertEqual([x['frame'] for x in h], [3, 6])
        self.assertEqual(h[1]['boss_phase_index'], 2)
        self.assertEqual(h[1]['deaths_before'], 1)

    def test_frame_keyed_complete(self):
        ev = {'B': 1000, 'D': 2000, 'C': 2250}
        capf = m.m46.capture_frames(ev)
        probe = [{'frames': f, 'swap': f, 'x': 0, 'y': 0} for f in range(1, 2301)]
        probe += [{'capture': f} for f in capf['all'] if f <= 2300]
        r = m.frame_keyed_complete(probe, ev)
        self.assertTrue(r['pass_'], r)
        self.assertEqual(r['boss_start_stills'], 6)
        self.assertEqual(r['defeat_stills'], 6)
        self.assertEqual(r['clip_seconds'], 12.0)
        probe2 = [g for g in probe if g.get('capture') != 1500 + 0 and g.get('capture') != 1990]
        self.assertFalse(m.frame_keyed_complete(probe2, ev)['pass_'])

    def test_compare_requires_obs_identity(self):
        t = [{'movement_action': 1, 'post': {'alive': True}}]
        rep = {'won': True}
        ok = m.compare(t, t, rep, rep, [{'move': 1}], [{'move': 1}])
        self.assertTrue(ok['pass'])
        bad = m.compare(t, t, rep, rep, [{'move': 1}], [{'move': 2}])
        self.assertFalse(bad['pass'])

    def test_acceptance(self):
        ok = {'pass': True}
        v = {'returncode': 1, 'desync_lines': ['x']}
        p = {'pass_': True}
        self.assertTrue(m.acceptance(ok, ok, v, p, p, p)['pass'])
        a2 = m.acceptance(ok, ok, {'returncode': 0, 'desync_lines': []}, p, p, p)
        self.assertFalse(a2['pass'])
        self.assertFalse(m.acceptance(ok, ok, v, p, p, {'pass_': False})['pass'])

    def test_committed_inputs_listed_in_m51_manifest(self):
        for k in ('tsr', 'trace', 'report', 'obs'):
            self.assertEqual(m.m32.committed_sha(m.COMMITTED[k]), m.sha256(m.ROOT / m.COMMITTED[k]))
        rep = m.read_jsonl(m.ROOT / m.COMMITTED['report'])[0]
        self.assertTrue(rep['won'] and rep['cleared'])
        self.assertEqual(rep['bombs_used'], 0)


@unittest.skipUnless((EVID / 'result.json').exists(), 'M53 evidence not present')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        r = m.recompute(EVID)
        self.assertTrue(r['recompute_identical'], r)


if __name__ == '__main__':
    unittest.main()
