"""Tests for M177 (m177_alone_whole_game.py): the names put over M163's / M153's evaluation modules, seed gates, queue, waves and stops, the rule, the map and
the genuineness of a game on synthetic records. No native library."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m177_alone_whole_game as m  # noqa: E402

C = m.cand(48600)
PRE = {'event_id': 'T-2', 'kind': 'experiment_plan', 'intervention': 'M177 preregistration (lane A)'}


def setUpModule():
    m.bind()


class Names(unittest.TestCase):
    def test_bound(self):
        self.assertEqual((m.ev.TASK_ID, m.ev.PREREG_MARK, m.ev63.TASK_ID), ('M177', 'M177 preregistration', 'M177'))
        self.assertEqual(m.ev.SD['s6e'], (6, 1))
        self.assertEqual({g: m.ev63.CAPS[g] for g in m.ROWS}, {'s1e': 20000, 's2e': 20000, 's3e': 20000, 's4e': 20000, 's5e': 30000, 's6e': 40000})
        self.assertIs(m.ev.install_window_recorder, m.e169.install_recorders)
        self.assertIs(m.ev.seed_allowed, m.seed_allowed)
        self.assertEqual(m.ALL_CANDS, [f'm169_safe215_of_{p}' for p in (48500, 48600, 48700)])
        self.assertEqual(m.GAME_WORST, 150_090)

    def test_m169_names_restorable(self):
        self.assertEqual(m._ORIG63['TASK_ID'], 'M169')
        self.assertEqual(m._ORIG63['SD']['s5e'], m.SD['s5e'])
        self.assertEqual(m._ORIG63['CAPS']['s5e'], m.CAPS['s5e'])


class Seeds(unittest.TestCase):
    def test_counted(self):
        self.assertTrue(m.seed_allowed(C, 's3e', 173002, 'run', [PRE]))
        self.assertTrue(m.seed_allowed(C, 's6e', 173095, 'run', [PRE]))
        self.assertFalse(m.seed_allowed(C, 's3e', 173002, 'run', []))
        self.assertFalse(m.seed_allowed(C, 's3e', 173003, 'run', [PRE]))
        self.assertFalse(m.seed_allowed(m.e169.cand(48600, m.e169.OWN), 's3e', 173002, 'run', [PRE]))
        self.assertFalse(m.seed_allowed(C, 's3h', 173002, 'run', [PRE]))
        self.assertFalse(m.seed_allowed(C, 's1e', 43000, 'run', [PRE]))

    def test_pipeline_identity(self):
        self.assertTrue(m.seed_allowed(C, 's4e', 175473, 'pipeline', []))
        self.assertFalse(m.seed_allowed(m.cand(48500), 's4e', 175473, 'pipeline', []))
        self.assertFalse(m.seed_allowed(C, 's4e', 175474, 'pipeline', []))
        self.assertTrue(m.seed_allowed(m.cand(48500), 's5e', 182482, 'identity', []))
        self.assertFalse(m.seed_allowed(C, 's5e', 182482, 'identity', []))
        self.assertFalse(m.seed_allowed(m.cand(48500), 's5e', 182482, 'run', [PRE]))


class Queue(unittest.TestCase):
    def test_specs(self):
        s = m.run_specs()
        self.assertEqual(len(s), 48)
        self.assertEqual(len(set(s)), 48)
        self.assertEqual({x for _, x in s}, set(range(173000, 173096, 6)))
        self.assertEqual(len(m.shards()), 12)
        self.assertEqual(sum(len(x) for x in m.shards()), 48)
        self.assertEqual((m.wave_shards('w1'), m.wave_shards('w2')), (list(range(9)), [9, 10, 11]))

    def test_stops(self):
        self.assertEqual(m.shard_worst(0), 600_360)
        self.assertTrue(m.wave1_fits(400_000)['ok'])
        self.assertEqual(m.wave1_fits(400_000)['total_if_all_stop'], 400_000 + 9 * 600_360 + 150_090)
        self.assertFalse(m.launch_gate(400_000, {}, list(range(9)), [9])['ok'])
        fin = {i: 420_000 for i in range(9)}
        self.assertFalse(m.launch_gate(400_000, fin, [], [9, 10, 11])['ok'])
        self.assertTrue(m.launch_gate(400_000, fin, [], [9, 10])['ok'])
        self.assertFalse(m.launch_gate(400_000, fin, [9, 10], [11])['ok'])
        self.assertTrue(m.launch_gate(400_000, {**fin, 9: 420_000}, [10], [11])['ok'])
        with self.assertRaises(ValueError):
            m.launch_gate(0, {0: 1}, [2], [9])
        with self.assertRaises(ValueError):
            m.launch_gate(0, {i: 1 for i in range(9)}, [9], [9])


class Rule(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(m.rule(5, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.rule(4, True, True)['verdict'], 'NOT_SHOWN')
        self.assertEqual(m.rule(9, False, True)['verdict'], 'NOT_SHOWN')
        self.assertEqual(m.rule(9, True, False)['verdict'], 'NOT_SHOWN')


def stage(k, cleared, deaths0, deaths1, over=False):
    st = {'deaths': deaths0, 'bombs_used': 0, 'stage_id': k, 'logical_frame': 1, 'continues_used': 0, 'practice_mode': 0, 'difficulty': 1, 'score': 0, 'graze': 0,
          'lives': 2, 'point_item_value': 10000, 'game_over': 0, 'episode_status': 1}
    en = dict(st, deaths=deaths1, game_over=int(over), episode_status=2 if cleared else 3, bombs_used=1)
    return {'row': f's{k}e', 'stage': k, 'seed': 173000 + k - 1, 'cap': m.CAPS_K[k], 'decisions': 10, 'cleared': cleared, 'start': st, 'end': en,
            'account': {'steps': 10, 'unexplained': [], 'score_lives': 1, 'deaths': deaths1 - deaths0, 'items_at_end': {}}}


class Map(unittest.TestCase):
    def test_map(self):
        g = {'one_credit_clear': False, 'stages_cleared': 1, 'stages': [stage(1, True, 0, 1), stage(2, False, 1, 4, over=True)],
             'eps': [{'ep': {'killers': [[5, 'projectile']]}}, {'ep': {'killers': [[3, 'laser'], [9, 'body']]}}]}
        r = m.game_map([g])
        self.assertEqual(r['per_stage']['2']['lives_lost'], 3)
        self.assertEqual(r['per_stage']['1']['lives_gained_by_score'], 1)
        self.assertEqual(r['game_over_killers'], {'stage 2: body': 1})
        self.assertEqual(r['per_stage']['2']['hits_by_killer'], {'body': 1, 'laser': 1})
        self.assertEqual(r['stages_cleared_histogram']['1'], 1)


if __name__ == '__main__':
    unittest.main()
