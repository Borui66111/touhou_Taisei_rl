"""Tests for research/rsi/m88_long_horizon.py (pure parts; no simulator, no torch).

M88 step 0 (brief 2026-12-10 rank 3, fail closed): the Stage 3 training rollout cap of the committed M61 / M68 / M75
code and how Stage 3 training episode segments end (game over / phase boundary / the 10k cap)."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m88_long_horizon as m  # noqa: E402

STEP0 = m.OUT_DIR / 'checks' / 'step0.json'


def _rows(segs):
    out = []
    for ep, n in segs:
        out += [{'ep': ep, 'k': k, 'stage': 3} for k in range(n)]
    return out


class SegmentEnds(unittest.TestCase):
    def test_cap_game_over_phase_end(self):
        r = m.segment_ends(_rows([(1, 6000), (2, 10_000), (3, 9088)]))
        self.assertEqual(r, [(5999, 'game_over'), (9999, 'cap'), (9087, 'phase_end')])

    def test_last_segment_at_cap_counts_as_cap(self):
        self.assertEqual(m.segment_ends(_rows([(7, 10_000)])), [(9999, 'cap')])


class Constants(unittest.TestCase):
    def test_blocks_in_lane_a_and_disjoint(self):
        blocks = [m.block_of(p) for p in m.PARENTS]
        for lo, hi in blocks:
            self.assertTrue(m.LANE_A[0] <= lo and hi <= m.LANE_A[1])
            self.assertTrue(hi < 109800)
        for i, a in enumerate(blocks):
            for b in blocks[i + 1:]:
                self.assertTrue(a[1] < b[0] or b[1] < a[0])
        for _, _, seeds in m.VAL88.values():
            self.assertTrue(all(109800 <= s <= 109999 for s in seeds))

    def test_arm_caps(self):
        self.assertEqual(m.S3_CAP_ARM, {'ctrl': 10_000, 'long': 20_000})
        self.assertEqual((m.LO, m.HI), (108, 131))


class CP1Rule(unittest.TestCase):
    def _v(self, ctrl, long, n=(6, 6), e=4, bombs=0):
        return {p: {'ctrl': {'s3_values': [ctrl] * 8, 'n_clears': n[0], 'e_clears': 4, 'bombs': 0},
                    'long': {'s3_values': [long] * 8, 'n_clears': n[1], 'e_clears': e, 'bombs': bombs}}
                for p in m.PARENTS}

    def test_pass_unambiguous(self):
        r = m.cp1_rule(self._v(10000, 11000))
        self.assertTrue(r['pass'] and r['unambiguous_pass'])

    def test_fail(self):
        self.assertFalse(m.cp1_rule(self._v(10000, 10400))['pass'])
        self.assertFalse(m.cp1_rule(self._v(10000, 11000, n=(6, 3)))['conditions']['normal'])
        self.assertFalse(m.cp1_rule(self._v(10000, 11000, e=3))['conditions']['easy_guard'])
        self.assertFalse(m.cp1_rule(self._v(10000, 11000, bombs=1))['pass'])
        self.assertEqual(m.cp1_rule(self._v(10000, 11000))['arm_ratio'], Fraction(11, 10))


class Step0(unittest.TestCase):
    def test_committed_step0(self):
        if not STEP0.exists():
            self.skipTest('step0.json not committed yet')
        d = json.loads(STEP0.read_text())
        self.assertTrue(d['premise_true'])
        self.assertEqual(d['m61_TRAIN_CAP']['3'], 10_000)
        sc = d['scan']
        for p in m.PARENTS:
            r = sc[str(p)]
            self.assertEqual(r['stage3_decisions_k_ge_10000'], 0)
            self.assertEqual(r['max_k']['3'], 9_999)
            self.assertEqual(sum(r['stage3_segment_ends'].values()), r['stage3_segments'])
        caps = sum(sc[str(p)]['stage3_segment_ends'].get('cap', 0) for p in m.PARENTS)
        self.assertEqual(sc['arm_effect_projection']['stage3_segments_reaching_cap'], caps)


if __name__ == '__main__':
    unittest.main()
