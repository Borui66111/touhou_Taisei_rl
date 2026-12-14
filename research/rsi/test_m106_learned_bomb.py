"""Tests for research/rsi/m106_learned_bomb.py (M106 learned Bomb; pure rules, label / row logic, skill aux)."""
import importlib.util
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m106_learned_bomb as m  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None


def _v(bomb_s3, ctrl_s3, bombs, easy):
    return {'bomb': {p: {'s3_values': list(bomb_s3), 's3_bombs': list(bombs), 'e_clears': easy} for p in m.PARENTS},
            'ctrl': {p: {'s3_values': list(ctrl_s3)} for p in m.PARENTS}}


class Constants(unittest.TestCase):
    def test_pins_and_design(self):
        self.assertEqual((m.START, m.LO, m.CP1_INDEX, m.HI), (71, 72, 80, 89))
        self.assertEqual(m.ARMS, ('ctrl', 'bomb'))
        self.assertEqual(m.TSB_SHA256[:8], 'c3c14a5b')
        self.assertEqual(m.M98_SHA256[:8], 'f40ef906')
        self.assertEqual(m.M87_ARM71_DEV, Fraction(141781, 16))

    def test_seed_blocks_lane_a_and_disjoint(self):
        blocks = [(m.BLOCK106[p], m.BLOCK106[p] + m.BLOCK_WIDTH106 - 1) for p in m.PARENTS]
        for lo, hi in blocks:
            self.assertTrue(136000 <= lo <= hi < m.RESERVED[0])
        for i, (a, b) in enumerate(blocks):
            for c, d in blocks[i + 1:]:
                self.assertTrue(b < c or d < a)
        val = [s for v in m.VAL106.values() for s in v[2]] + m.PIPELINE_SEEDS
        self.assertTrue(all(m.RESERVED[0] <= s <= m.RESERVED[1] for s in val))
        self.assertFalse(set(val) & set(m.DEV_SEEDS))
        self.assertFalse(any(s in m.SEALED for s in val))

    def test_val_and_dev_design(self):
        self.assertEqual({k: (v[0], v[1], len(v[2])) for k, v in m.VAL106.items()},
                         {'s3e': (3, 1, 8), 's1h': (1, 3, 8), 's1e': (1, 1, 4)})
        self.assertEqual({k: (v[0], v[1]) for k, v in m.DEV106.items()},
                         {'s3e': (3, 1), 's1h': (1, 3), 's1n': (1, 2), 's1e': (1, 1)})
        self.assertIn(('bomb', 'unforced', 'primary'), m.VAL_MODELS)
        self.assertIn(('ctrl', 'forced', 'primary'), m.VAL_MODELS)

    def test_budget_lines(self):
        self.assertGreaterEqual(m.JOB_HARD_STOP, m.WINDOW_DECISIONS + m.TRAIN_JOB + m.VAL_JOB_WORST)
        self.assertGreaterEqual(m.CP2_JOB_HARD_STOP, 4 * 16 * m.EP_WORST)
        self.assertLessEqual(m.CP1_HARD_STOP + 3 * m.CP2_JOB_HARD_STOP + m.CHECKS_HARD_STOP, m.TOTAL_HARD_STOP)


class Rules(unittest.TestCase):
    def test_skill_label(self):
        self.assertEqual(m.skill_label('bomb', 1, 1), 1)
        self.assertEqual(m.skill_label('bomb', 1, 0), 0)
        self.assertEqual(m.skill_label('bomb', 0, 1), 0)
        self.assertEqual(m.skill_label('ctrl', 1, 1), 0)

    def test_cp1_pass_unambiguous(self):
        r = m.cp1_rule(_v([12000] * 8, [10000] * 8, [1] * 8, 4))
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])
        self.assertEqual(r['bombs_per_s3_episode'], 1)

    def test_cp1_ratio_threshold(self):
        self.assertTrue(m.cp1_rule(_v([10500] * 8, [10000] * 8, [1] * 8, 4))['pass'])
        r = m.cp1_rule(_v([10500] * 8, [10000] * 8, [1] * 8, 4))
        self.assertFalse(r['unambiguous_pass'])                  # exactly at 1.05: borderline
        self.assertFalse(m.cp1_rule(_v([10499] * 8, [10000] * 8, [1] * 8, 4))['pass'])

    def test_cp1_bombs_band(self):
        self.assertFalse(m.cp1_rule(_v([12000] * 8, [10000] * 8, [0] * 8, 4))['pass'])
        self.assertFalse(m.cp1_rule(_v([12000] * 8, [10000] * 8, [5] * 8, 4))['pass'])
        self.assertTrue(m.cp1_rule(_v([12000] * 8, [10000] * 8, [4] * 8, 4))['pass'])
        self.assertFalse(m.cp1_rule(_v([12000] * 8, [10000] * 8, [4] * 8, 4))['unambiguous_pass'])
        lo = [1, 0, 0, 0, 0, 0, 0, 0]                            # 3 / 24 = 0.125 < 0.3
        self.assertFalse(m.cp1_rule(_v([12000] * 8, [10000] * 8, lo, 4))['pass'])

    def test_cp1_easy(self):
        v = _v([12000] * 8, [10000] * 8, [1] * 8, 4)
        v['bomb'][48500]['e_clears'] = 1                          # 1 + 4 + 4 = 9 < 10
        self.assertFalse(m.cp1_rule(v)['pass'])
        v['bomb'][48500]['e_clears'] = 2                          # 10: pass, not unambiguous
        r = m.cp1_rule(v)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])

    def test_cp2(self):
        def v(b, c, n, e):
            return {'bomb': {p: {'s3_values': [b] * 16, 'n_clears': n, 'e_clears': e} for p in m.PARENTS},
                    'ctrl': {p: {'s3_values': [c] * 16} for p in m.PARENTS}}
        self.assertEqual(m.cp2_rule(v(11000, 10000, 14, 16))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(v(10900, 10000, 14, 16))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(v(10100, 10000, 14, 16))['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(v(8800, 8000, 14, 16))['verdict'], 'INDETERMINATE')   # < 8,861.31
        self.assertEqual(m.cp2_rule(v(11000, 10000, 13, 16))['verdict'], 'INDETERMINATE')  # Normal 39 < 42
        self.assertEqual(m.cp2_rule(v(11000, 10000, 14, 15))['verdict'], 'INDETERMINATE')  # Easy 45 < 46

    def test_value20(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 5}), 20000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 1234}), 1234)

    def test_bomb_precision(self):
        rows = [[i, 0, 0, 0] for i in range(100)]
        rows[10][2] = 1
        rows[30][3] = 3                      # fallback 20 decisions after the Bomb -> within 30
        rows[50][2] = 1                      # no fallback within 30 after
        r = m.bomb_precision(rows)
        self.assertEqual((r['bomb_decisions'], r['within_window_of_fallback']), (2, 1))

    def test_cp2_gate(self):
        ev = [{'event_id': 'T-1', 'kind': 'measurement', 'intervention': 'M106 CP1 index 80', 'status': 'succeeded',
               'metrics': {'cp1_unambiguous': False, 'cp1_pass': True}}]
        self.assertIsNone(m.cp2_gate(ev))
        ev[0]['metrics']['cp1_unambiguous'] = True
        self.assertEqual(m.cp2_gate(ev), 'T-1')
        ev[0]['status'] = 'failed'
        self.assertIsNone(m.cp2_gate(ev))


class Stamp(unittest.TestCase):
    def test_stamp_report_hard(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            pre = pathlib.Path(d) / 's1_1'
            pathlib.Path(f'{pre}.m56meta.json').write_text(json.dumps({'reported_difficulty_values': [3], 'stage_id': 1}))
            m.stamp_report(pre, 3)
            out = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
            self.assertEqual((out['difficulty_name'], out['reported_difficulty_values']), ('Hard', [3]))
            with self.assertRaises(RuntimeError):
                m.stamp_report(pre, 2)
            self.assertFalse(m._recoverable(pre))                 # stamp now present

    def test_recoverable(self):
        with tempfile.TemporaryDirectory() as d:
            pre = pathlib.Path(d) / 's1_2'
            for suf in ('report.jsonl.gz', 'fatal.json', 'skill.json', 'm56meta.json'):
                pathlib.Path(f'{pre}.{suf}').write_text('x')
            self.assertTrue(m._recoverable(pre))
            pathlib.Path(f'{pre}.skill.json').unlink()
            self.assertFalse(m._recoverable(pre))


class Rows(unittest.TestCase):
    @staticmethod
    def _row(move, req=0, valid=1, stored=None, arm='bomb'):
        s = m.skill_label(arm, req, valid) if stored is None else stored
        return [move, move, 0, None, None, int(req), int(req), 0, s, 1, int(valid), 0]

    def test_consistent_bomb_phase(self):
        rows = [self._row(1), self._row(2, req=1), self._row(3, req=1, valid=0)]
        steps = [{'move': r[1], 'skill': r[8]} for r in rows]
        chk = m.check_phase_rows(steps, rows, {'bomb_steps': [1, 2], 'confirmed': 1}, 'bomb')
        self.assertTrue(chk['ok'])
        self.assertEqual((chk['requests'], chk['rule_bomb_labels'], chk['requests_bomb_masked']), (2, 1, 1))

    def test_fail_closed(self):
        rows = [self._row(1), self._row(2, req=1)]
        steps = [{'move': 1, 'skill': 0}, {'move': 2, 'skill': 1}]
        self.assertFalse(m.check_phase_rows(steps, rows, {'bomb_steps': []}, 'bomb')['ok'])      # env != requests
        self.assertFalse(m.check_phase_rows(steps[:1], rows, {'bomb_steps': [1]}, 'bomb')['ok'])  # length
        bad = [self._row(1), self._row(2, req=1, stored=0)]
        self.assertFalse(m.check_phase_rows(steps, bad, {'bomb_steps': [1]}, 'bomb')['ok'])
        self.assertFalse(m.check_phase_rows([{'move': 1, 'skill': 0}, {'move': 2, 'skill': 0}],
                                            [self._row(1, arm='ctrl'), self._row(2, req=1, arm='ctrl')],
                                            {'bomb_steps': [1]}, 'ctrl')['ok'])               # CONTROL: no request


@unittest.skipUnless(HAS_TORCH, 'needs torch + numpy')
class SkillAux(unittest.TestCase):
    def _work(self, d, parts):
        import numpy as np
        for i, (n, pos) in parts.items():
            X = np.random.default_rng(i).standard_normal((n, 612)).astype(np.float32)
            S = np.zeros(n, np.int8)
            S[pos] = 1
            K = np.ones((n, 3), bool)
            K[:, 2] = False
            np.save(pathlib.Path(d) / f'phase{i}.X.npy', X)
            np.save(pathlib.Path(d) / f'phase{i}.S.npy', S)
            np.save(pathlib.Path(d) / f'phase{i}.K.npy', K)

    def test_buffer_fifo_and_rows(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            self._work(d, {72: (50, [3]), 73: (40, []), 74: (30, [0, 5])})
            old = m.SKILL_BUFFER_CAP
            m.SKILL_BUFFER_CAP = 60
            try:
                buf = m.SkillBuffer(d, 75)
            finally:
                m.SKILL_BUFFER_CAP = old
            self.assertEqual(buf.parts, [(73, 10, 40), (74, 0, 30)])
            self.assertEqual(len(buf), 60)
            self.assertEqual(buf.pos.tolist(), [30, 35])
            x73 = np.load(pathlib.Path(d) / 'phase73.X.npy')
            x74 = np.load(pathlib.Path(d) / 'phase74.X.npy')
            self.assertTrue(np.array_equal(buf.rows(np.array([30, 35, 0, 29])), np.concatenate([x74[[0, 5]], x73[[10, 39]]])))
            self.assertEqual(m.SkillBuffer(d, 72).parts, [])

    def test_skill_aux_loss(self):
        import numpy as np
        import torch
        from native_rl import torch_ppo
        with tempfile.TemporaryDirectory() as d:
            self._work(d, {72: (40, [7])})
            buf = m.SkillBuffer(d, 73)
            model = torch_ppo.SkillActorCritic(612)
            fn = m.skill_aux_factory(buf, np.random.default_rng([1, 2, 106]))
            state = torch.get_rng_state()
            loss, st = fn(model)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))   # no global torch RNG use
            self.assertEqual(st['skill_n'], m.SKILL_BATCH + m.SKILL_POS)
            self.assertGreaterEqual(st['skill_pos_drawn'], m.SKILL_POS)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(model.skill_actor.weight.grad)
            empty = m.skill_aux_factory(m.SkillBuffer(d, 72), np.random.default_rng(0))
            self.assertIsNone(empty(model)[0])

    def test_combine_aux(self):
        import torch
        f = m.combine_aux(lambda mod: (torch.tensor(1.0), {'n': 3}), lambda mod: (torch.tensor(2.0), {'skill_n': 72}))
        loss, st = f(None)
        self.assertEqual(float(loss), 3.0)
        self.assertEqual(st, {'n': 3, 'skill_n': 72})
        g = m.combine_aux(lambda mod: (None, {'n': 0}), lambda mod: (None, {'skill_n': 0}))
        self.assertIsNone(g(None)[0])


if __name__ == '__main__':
    unittest.main()
