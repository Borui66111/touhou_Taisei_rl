"""Tests for research/rsi/m110_hn_bomb.py (M110 learned Bomb on Hard / Normal phases vs matched continuation from
ARM-B-89; pure rules, schedules, seeds, budget, gates, smoke label check)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m110_hn_bomb as m  # noqa: E402


def _split(n, i):
    return n // 3 + (1 if i < n % 3 else 0)


def _cp1(h_a, h_c, s3_a, s3_c, easy):
    v = {}
    for who, h, s3 in (('hn', h_a, s3_a), ('cont', h_c, s3_c)):
        v[who] = {p: {'h_values': [h] * 16, 's3_values': [s3] * 8, 'e_clears': _split(easy, i)}
                  for i, p in enumerate(m.PARENTS)}
    return v


def _cp2(h_a, h_c, s3_a, s3_c, normal, easy):
    v = {'hn': {}, 'cont': {}}
    for i, p in enumerate(m.PARENTS):
        v['hn'][p] = {'h_values': [h_a] * 32, 's3_values': [s3_a] * 16, 'n_clears': _split(normal, i),
                      'e_clears': _split(easy, i)}
        v['cont'][p] = {'h_values': [h_c] * 32, 's3_values': [s3_c] * 16}
    return v


class Design(unittest.TestCase):
    def test_indices_and_pins(self):
        self.assertEqual((m.START, m.LO, m.CP1_INDEX, m.HI), (89, 90, 98, 107))
        self.assertEqual(m.M106_SHA256[:8], '2e6ad936')
        self.assertEqual(m.M109_SHA256[:8], 'c3e08e47')
        self.assertEqual(len(m.M111_SHA256), 64)
        self.assertEqual(m.ARMS, ('cont', 'hn'))

    def test_schedules(self):
        base = lambda j: 3 if j % 2 == 0 else 1   # noqa: E731  (the recipe's m75.stage_of)
        for arm in m.ARMS:
            for j in range(0, 90):
                self.assertEqual(m.phase_sd(arm, j, base), (base(j), m.DEFAULT_STAGE_DIFF[base(j)]))
        cont = [m.phase_sd('cont', j) for j in range(90, 108)]
        hn = [m.phase_sd('hn', j) for j in range(90, 108)]
        self.assertEqual(cont, [(3, 1), (1, 2)] * 9)                        # M106 schedule continued
        self.assertEqual(hn[:4], [(3, 1), (3, 2), (3, 1), (1, 3)])          # 90 mod 4 = 2: S3E, S3N, S3E, S1H
        self.assertEqual([m.phase_sd('hn', j) for j in (92, 93, 94, 95)], [(3, 1), (1, 3), (3, 1), (3, 2)])
        self.assertEqual([m.phase_sd('hn', j) for j in (96, 97, 98, 99)], [(3, 1), (1, 3), (3, 1), (3, 2)])
        # S3 Easy share unchanged at 1/2 in both arms (indices 90..107: 9 of 18)
        self.assertEqual(cont.count((3, 1)), 9)
        self.assertEqual(hn.count((3, 1)), 9)
        self.assertEqual((hn.count((1, 3)), hn.count((3, 2))), (4, 5))
        with self.assertRaises(ValueError):
            m.phase_sd('late', 95)

    def test_seed_blocks_lane_a_disjoint_and_reserved(self):
        blocks = [(m.BLOCK110[p], m.BLOCK110[p] + m.BLOCK_WIDTH110 - 1) for p in m.PARENTS]
        self.assertEqual(blocks, [(137000, 137199), (137200, 137399), (137400, 137599)])
        for lo, hi in blocks:
            self.assertTrue(m.LANE_A110[0] <= lo <= hi < m.RESERVED[0])
        val = [s for v in m.VAL110.values() for s in v[2]] + m.PIPELINE_SEEDS
        self.assertTrue(all(m.RESERVED[0] <= s <= m.RESERVED[1] for s in val))
        self.assertEqual(len(set(val)), len(val))
        self.assertFalse(set(val) & set(m.DEV_SEEDS))
        self.assertFalse(any(s in m.SEALED for s in val))
        self.assertFalse(any(128000 <= s <= 129999 for s in val))          # lane B's blocks
        self.assertEqual({k: (v[0], v[1], v[2][0], v[2][-1]) for k, v in m.VAL110.items()},
                         {'s1h': (1, 3, 137800, 137807), 's3n': (3, 2, 137850, 137857),
                          's3e': (3, 1, 137900, 137907), 's1e': (1, 1, 137950, 137953)})

    def test_dev_design(self):
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertEqual({k: v[:2] for k, v in m.DEV110.items()},
                         {'s1h': (1, 3), 's3n': (3, 2), 's3e': (3, 1), 's1n': (1, 2), 's1e': (1, 1)})
        # criteria entries before report entries; every (arm, block) of the brief is present
        self.assertEqual(set(m.CP2_ENTRIES), {(w, b) for w in m.ARMS for b in m.DEV110})
        self.assertEqual(m.CP2_REPORT, [('cont', 's1n'), ('cont', 's1e')])
        self.assertEqual(len(m.cp2_entries()), 10 * 16)

    def test_budget_lines(self):
        self.assertEqual(m.WINDOW_DECISIONS, 200_704)
        self.assertEqual(m.TRAIN_JOB, 903_168)
        self.assertEqual(m.VAL_JOB_WORST, 56 * 20_015)
        self.assertGreaterEqual(m.JOB_HARD_STOP, m.WINDOW_DECISIONS + m.TRAIN_JOB + m.VAL_JOB_WORST)
        self.assertGreaterEqual(m.CP2_JOB_HARD_STOP, 128 * 14_000)        # primary entries at a high realistic mean
        self.assertLessEqual(m.CHECKS_HARD_STOP + 3 * m.JOB_HARD_STOP + 3 * m.CP2_JOB_HARD_STOP, 13_400_000)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (11_000_000, 13_000_000))

    def test_value20(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 13_000}), 20_000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 9_123}), 9_123)


class Rules(unittest.TestCase):
    def test_cp1_unambiguous(self):
        r = m.cp1_rule(_cp1(11_200, 10_000, 9_800, 10_000, 12))
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(r['unambiguous_pass'])
        self.assertEqual(r['hn_ratio'], Fraction(112, 100))

    def test_cp1_pass_but_stop(self):
        self.assertEqual(m.cp1_rule(_cp1(11_100, 10_000, 10_000, 10_000, 12))['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(_cp1(11_500, 10_000, 9_700, 10_000, 12))['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(_cp1(11_500, 10_000, 10_000, 10_000, 11))['verdict'], 'PASS_STOP')

    def test_cp1_boundaries(self):
        self.assertTrue(m.cp1_rule(_cp1(10_800, 10_000, 9_500, 10_000, 11))['pass'])
        self.assertFalse(m.cp1_rule(_cp1(10_799, 10_000, 9_500, 10_000, 11))['pass'])
        self.assertFalse(m.cp1_rule(_cp1(10_800, 10_000, 9_499, 10_000, 11))['pass'])
        self.assertFalse(m.cp1_rule(_cp1(10_800, 10_000, 9_500, 10_000, 10))['pass'])

    def test_cp1_miss(self):
        self.assertEqual(m.cp1_rule(_cp1(10_299, 10_000, 10_000, 10_000, 12))['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp1_rule(_cp1(10_300, 10_000, 10_000, 10_000, 12))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp1_rule(_cp1(11_000, 10_000, 9_000, 10_000, 12))['verdict'], 'INDETERMINATE')

    def test_cp2(self):
        self.assertEqual(m.cp2_rule(_cp2(11_500, 10_000, 9_500, 10_000, 42, 46))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(_cp2(11_499, 10_000, 9_500, 10_000, 42, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(11_500, 10_000, 9_500, 10_000, 41, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(11_500, 10_000, 9_500, 10_000, 42, 45))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(11_500, 10_000, 9_499, 10_000, 42, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(10_299, 10_000, 9_500, 10_000, 48, 48))['verdict'], 'FALSIFIED')

    def test_scale(self):
        self.assertEqual(m.SCALE_RATIO * m.ARMB89_DEV_S3E, Fraction(1425480, 100))
        self.assertEqual(m.scale_rule([Fraction(1425480, 100)] * 48, 14)['verdict'], 'SUPPORTED')
        self.assertEqual(m.scale_rule([Fraction(1425480, 100)] * 48, 13)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.scale_rule([14_254] * 48, 30)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.scale_rule([13_576] * 48, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.scale_rule([13_575] * 48, 48)['verdict'], 'FALSIFIED')

    def test_cp2_gate(self):
        ev = [{'event_id': 'T-1', 'kind': 'measurement', 'intervention': 'M110 CP1 (val)', 'status': 'failed',
               'metrics': {'cp1_unambiguous': False}}]
        self.assertIsNone(m.cp2_gate(ev))
        ev.append({'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M111 CP1', 'status': 'succeeded',
                   'metrics': {'cp1_unambiguous': True}})
        self.assertIsNone(m.cp2_gate(ev))
        ev.append({'event_id': 'T-3', 'kind': 'measurement', 'intervention': 'M110 CP1 (val)', 'status': 'succeeded',
                   'metrics': {'cp1_unambiguous': True}})
        self.assertEqual(m.cp2_gate(ev), 'T-3')

    def test_smoke_label_check(self):
        rec = {'bombs': [{'step': 3, 'bombs_used_delta': 1, 'alive': [True]},
                         {'step': 9, 'bombs_used_delta': 0, 'alive': [False]}]}
        lab = [0] * 12
        lab[3] = 1
        self.assertTrue(m.smoke_label_check(lab, rec)['ok'])
        lab[9] = 1
        self.assertFalse(m.smoke_label_check(lab, rec)['ok'])
        self.assertTrue(m.smoke_label_check([0] * 5, {})['ok'])

    def test_genuine_learned(self):
        rep = {'cleared': True, 'frames': 12_527, 'bombs_used': 4}
        obs = {'config_stock': True, 'final': {'episode_status': 2, 'stage_clear': 1, 'game_over': 0,
                                               'practice_mode': 0, 'continues_used': 0, 'bombs_used': 4,
                                               'difficulty': 3}}
        self.assertEqual(m.genuine_learned(rep, obs, 3), (True, []))
        self.assertEqual(m.genuine_learned(rep, obs, 2), (False, ['difficulty']))
        bad = {'config_stock': True, 'final': dict(obs['final'], episode_status=1, bombs_used=3)}
        self.assertEqual(m.genuine_learned(rep, bad, 3)[1], ['bombs_native_equal_report', 'status_won'])
        self.assertFalse(m.genuine_learned(dict(rep, frames=20_000), obs, 3)[0])
        self.assertFalse(m.genuine_learned(rep, {'final': obs['final']}, 3)[0])

    def test_lowest_clear(self):
        per = {48500: {'hn': {'s1h': {42155: {'cleared': True}, 42152: {'cleared': False}}}},
               48600: {'hn': {'s1h': {42155: {'cleared': True}}}},
               48700: {'hn': {'s1h': {42153: {'cleared': True}}, 's3n': {}}}}
        self.assertEqual(m.lowest_clear(per, 'hn', 's1h'), (42153, 48700))
        self.assertIsNone(m.lowest_clear(per, 'hn', 's3n'))

    def test_plan_allowlist(self):
        txt = (HERE / 'fanout' / 'plan.py').read_text()
        self.assertIn("'research/rsi/m110_hn_bomb.py'", txt)
        self.assertIn("'m110-cp1'", txt)
        self.assertIn("'m110-cp2'", txt)


if __name__ == '__main__':
    unittest.main()
