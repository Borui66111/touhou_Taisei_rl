"""Pure tests for M180's training driver (m180_moving_labels.py); no simulator."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m180_moving_labels as d  # noqa: E402

try:
    import torch  # noqa: F401
except ImportError:
    torch = None


class Rules(unittest.TestCase):
    def test_blocks_and_budget(self):
        self.assertTrue(d.block_ok(d.BLOCK180, d.WIDTH180))
        self.assertEqual((min(d.BLOCK180.values()), max(d.BLOCK180.values()) + d.WIDTH180 - 1), (173288, 173887))
        self.assertFalse(d.block_ok({1: 173280}, 200))                                         # M178's block
        self.assertFalse(d.block_ok({1: 188456}, 200))                                         # lane B
        self.assertFalse(d.block_ok({1: 173288, 2: 173400}, 200))                              # overlap
        self.assertEqual(d.SEG_STOP, 128 + 8 * 25_088 + 18 * 25_088)
        self.assertEqual((d.SEG1_END - d.START0, d.HI - d.SEG1_END), (18, 18))

    def test_caps_are_m179s(self):
        self.assertEqual(d.CAPS180, {2: 10_000, 3: 10_000, 4: 20_000, 5: 30_000, 6: 40_000})
        s = {str(i): {'stage': 6, 'max_frames': 10_000} for i in range(209, 216)}
        self.assertTrue(d.window_caps_ok({**s, '216': {'stage': 3, 'max_frames': 10_000}}))
        self.assertTrue(d.window_caps_ok({**s, '220': {'stage': 6, 'max_frames': 40_000}}))
        self.assertFalse(d.window_caps_ok({**s, '220': {'stage': 6, 'max_frames': 10_000}}))   # this chain's phase at the old cap
        self.assertFalse(d.window_caps_ok({'215': {'stage': 6, 'max_frames': 40_000}}))        # SAFE-215's phase at the new cap
        self.assertFalse(d.window_caps_ok({}))

    def test_shield_mismatches(self):
        dec = lambda f: None if int(f) in (0, 60) else int(f)                                  # noqa: E731
        F = np.zeros((3, 18), int)
        F[0][4], F[1][2], F[1][5] = 12, 7, 0
        rows = [[4, 4, 0, 12, None], [2, 5, 1, 7, None], [3, 3, 0, None, None]]
        self.assertEqual(d.shield_mismatches(rows, F, dec), 0)
        self.assertEqual(d.shield_mismatches([[4, 4, 0, 11, None]] + rows[1:], F, dec), 1)
        self.assertEqual(d.shield_mismatches([rows[0], [2, 5, 1, 7, 9], rows[2]], F, dec), 1)

    def test_late_record(self):
        st = [{'k': k, 'ep': 1, 'alive': True, 'post_alive': k not in (1, 10_001)} for k in range(10_003)]
        r = d.late_record(st, ['laser', 'body'], [1, 10_001])
        self.assertEqual((r['early']['hits'], r['late']['hits'], r['late']['killers'], r['late']['rows']), (1, 1, {'body': 1}, 3))
        self.assertTrue(r['killers_match'])
        self.assertFalse(d.late_record(st, ['laser'], [1, 10_001])['killers_match'])
        self.assertEqual(r['episodes'], [[1, 10_003]])

    def test_announced_hit(self):
        k = 100
        mv, al = {j: 3 for j in range(200)}, {j: True for j in range(200)}
        none = {j: [0] * 18 for j in range(200)}
        r = d.announced_hit(k, none, mv, al)
        self.assertEqual((r['any'], r['timed'], r['n'], r['decisions'], r['first']), (False, False, 0, 30, 0))
        f = {j: list(v) for j, v in none.items()}
        f[90][3] = 11                                                                          # predicted for step 100: the hit itself
        self.assertEqual({q: d.announced_hit(k, f, mv, al)[q] for q in ('any', 'timed', 'first')}, {'any': True, 'timed': True, 'first': 11})
        f[90][3] = 30                                                                          # unsafe, but another time
        self.assertEqual([d.announced_hit(k, f, mv, al)[q] for q in ('any', 'timed')], [True, False])
        f[90][3] = 31                                                                          # free for the shield's 30 frames = in S
        self.assertFalse(d.announced_hit(k, f, mv, al)['any'])
        f[90][3], f[90][4] = 0, 11                                                             # another move's hit does not count
        self.assertFalse(d.announced_hit(k, f, mv, al)['any'])
        f[70][3] = 5                                                                           # outside the last 30 decisions
        self.assertFalse(d.announced_hit(k, f, mv, al)['any'])

    def test_gate(self):
        def h(o, n):
            z = {'any': False, 'timed': False}
            return {'old': dict(z, any=o), 'new': dict(z, any=n), 'moving_laser_only': dict(z)}
        self.assertTrue(d.announced_rule([h(0, 1), h(0, 0)])['pass'])                          # exactly half passes
        self.assertFalse(d.announced_rule([h(1, 1), h(1, 0), h(1, 0)])['pass'])
        self.assertFalse(d.announced_rule([])['pass'])

    def test_pick_games(self):
        g = {(48500, 1): {'decisions': [10] * 6, 'late': {5: [1, 2, 3], 6: [4]}}, (48500, 2): {'decisions': [10] * 6, 'late': {5: [1, 2, 3], 6: []}},
             (48600, 1): {'decisions': [10] * 6, 'late': {5: [], 6: [5]}}, (48600, 2): {'decisions': [9] * 6, 'late': {5: [], 6: [5]}},
             (48700, 1): {'decisions': [10] * 5, 'late': {5: [7]}}, (48700, 9): {'decisions': [10] * 5, 'late': {5: []}}}
        self.assertEqual(d.replay_cost(g[(48500, 1)]), 55)
        self.assertEqual(d.replay_cost(g[(48500, 2)]), 44)
        self.assertEqual(d.replay_cost(g[(48700, 9)]), 0)
        self.assertEqual(d.pick_games(g), [(48500, 1), (48600, 2), (48700, 1), (48500, 2)])

    def test_amendment(self):
        e = {'event_id': 'T', 'kind': 'experiment_plan', 'intervention': 'M180 preregistration (x)', 'metrics': {'continue': {'48500': {'k': 233, 'hard_stop': 652_416}}}}
        self.assertEqual(d.amendment([e], 48500, 233)['event_id'], 'T')
        self.assertIsNone(d.amendment([e], 48500, 230))
        self.assertIsNone(d.amendment([e], 48600, 233))
        self.assertIsNone(d.amendment([dict(e, intervention='M179 preregistration')], 48500, 233))
        a = dict(e, event_id='A', intervention='M180 Amendment A (wall stop)', metrics={'continue': {'48600': {'k': 226, 'hard_stop': 1}}})
        self.assertEqual(d.amendment([e, a], 48600, 226)['event_id'], 'A')
        w = dict(e, event_id='W', intervention='M180 Amendment W1 (wall stop)', metrics={'continue': {'48500': [{'k': 231, 'hard_stop': 5, 'from_job': 'one'},
                                                                                                             {'k': 233, 'hard_stop': 6, 'from_job': 'two'}]}})
        e = dict(e, metrics={'continue': {'48500': {'k': 233, 'hard_stop': 652_416, 'from_job': 'one'}}})
        got = [(d.amendment([e, w], 48500, k, j) or {}).get('event_id') for k, j in ((233, 'one'), (231, 'one'), (233, 'two'), (231, 'two'), (232, 'one'))]
        self.assertEqual(got, ['T', 'W', 'W', None, None])

    def test_segment_tag(self):
        got = []
        save = d.segment_tag(lambda w, c, j, t: got.append((j, t)), 251)
        save(None, None, 233, 'cp1')
        save(None, None, 240, 'resume')
        save(None, None, 251, 'cp1')
        self.assertEqual(got, [(233, 'resume'), (240, 'resume'), (251, 'cp1')])

    def test_names(self):
        self.assertEqual(d.m175.cand(48600), 'm180_safe_of_48600')
        self.assertEqual(d.m175.JOBS['train'], d.JOBS['train'])
        self.assertEqual(d.m175.BLOCK175, d.BLOCK180)
        self.assertIs(d.m175.rebind175, d.rebind180)
        self.assertEqual(d.m175.PIN['m174_second_round.py'][:8], '5002a6a7')


@unittest.skipIf(torch is None, 'torch missing')
class Wiring(unittest.TestCase):
    """One child process per switch: the names are module globals."""
    def _run(self, code):
        import subprocess
        r = subprocess.run([sys.executable, '-c', f'import sys; sys.path[:0] = [{str(HERE)!r}, {str(HERE.parents[1] / "my_test")!r}]\n' + code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_new(self):
        r = self._run('''
import json, m180_moving_labels as d
m = d.rebind180()
d.install_hits(m, 'new')
import tti_shield, tti_shield_ext, m169_safe_refit as rf
x = [0.0] * 630
x[552 + 3], x[612 + 4] = 0.9, 0.9            # move 3 unsafe in the old values, move 4 in the new ones
a = [tti_shield_ext.shield_action_ext(x, [0.0] * 18, k, 30, True)[1] for k in (3, 4)]
m75 = m.m143.bind().apply87()
print(json.dumps({"tti": [m.m168.TTI.start, rf.TTI.start, tti_shield.TTI_OFFSET], "over": a, "slow": 4 in m.m168.slow_safe_set(x, [True] * 18, True)[0],
 "caps": {str(k): m75.m61.TRAIN_CAP[k] for k in (2, 3, 4, 5, 6)}, "report_caps": m.m143.CAPS["safe"][6], "block": list(m75.m61.block_of(48700))}))''')
        self.assertEqual(r['tti'], [612, 552, 612])
        self.assertEqual(r['over'], [False, True])
        self.assertFalse(r['slow'])
        self.assertEqual(r['caps'], {'2': 10_000, '3': 10_000, '4': 20_000, '5': 30_000, '6': 40_000})
        self.assertEqual(r['report_caps'], 40_000)
        self.assertEqual(r['block'][0], 173688)

    def test_old_and_window(self):
        r = self._run('''
import json, m180_moving_labels as d
d._CAPS["on"] = False
m = d.rebind180(old_block=True)
d.install_hits(m, 'old')
import tti_shield
m75 = m.m143.bind().apply87()
print(json.dumps({"tti": [m.m168.TTI.start, tti_shield.TTI_OFFSET], "caps": [m75.m61.TRAIN_CAP[k] for k in (2, 3, 4, 5, 6)]}))''')
        self.assertEqual(r, {'tti': [552, 552], 'caps': [10_000] * 5})


if __name__ == '__main__':
    unittest.main()
