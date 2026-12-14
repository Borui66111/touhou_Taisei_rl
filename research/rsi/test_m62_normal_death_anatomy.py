"""Pure tests for research/rsi/m62_normal_death_anatomy.py (no simulator, no torch)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m62_normal_death_anatomy as m  # noqa: E402

EVID = HERE / 'evidence' / 'm62_normal_death_anatomy_20261203'


def h(seg, n1, n15, n60, av15=False, hit_n=0, hit=100, bomb=None):
    return {'seed': 42152, 'hit': hit, 'hit_n': hit_n, 'segment': seg, 'safe_n': {'1': n1, '15': n15, '60': n60},
            'avoidable': {'1': False, '15': av15, '60': False}, 'bomb': bomb or {}}


class Pure(unittest.TestCase):
    def test_verdict_thresholds(self):
        self.assertEqual(m.verdict(0.10), 'DODGE-LIMITED (H62 FALSIFIED)')
        self.assertEqual(m.verdict(0.0), 'DODGE-LIMITED (H62 FALSIFIED)')
        self.assertEqual(m.verdict(0.30), 'SKILL-NEEDED (H62 SUPPORTED)')
        self.assertEqual(m.verdict(0.2), 'MIXED')
        self.assertEqual(m.verdict(0.1001), 'MIXED')
        self.assertEqual(m.verdict(None), 'INDETERMINATE')

    def test_segments(self):
        obs = [[0, 0, 0, 5, 2]] * 3 + [[1, 1, 7, 9, 2]] * 2 + [[0, 0, 0, 1, 2]] * 2 + [[1, 3, 8, 4, 2]] * 2
        lab = m.segments(obs)
        self.assertEqual(lab[0], 'opening')
        self.assertEqual(lab[3], 'midboss_a1')
        self.assertEqual(lab[5], 'post_midboss')
        self.assertEqual(lab[7], 'boss_a3')

    def test_aggregate(self):
        b = {'1': {'rescued': True, 'confirmed': True, 'bombs_before': 2, 'death_frame': None},
             '15': {'rescued': False, 'confirmed': False, 'bombs_before': 0, 'death_frame': 5}}
        per = [h('midboss_a1', 0, 0, 3, bomb=b), h('boss_a1', 0, 4, 9, True, hit_n=1, hit=200),
               h('post_midboss', 2, 5, None, hit=300)]
        a = m.aggregate(per)
        self.assertAlmostEqual(a['p_trap'], 0.3333)
        self.assertEqual(a['verdict'], 'SKILL-NEEDED (H62 SUPPORTED)')
        self.assertEqual(a['offsets']['60']['skipped'], 1)
        self.assertEqual(a['by_segment']['midboss']['x'], 1)
        self.assertEqual(a['by_hit_number']['1']['n'], 1)
        self.assertEqual(a['late_recoverability']['x'], 1)
        self.assertEqual(a['distinct_hit_decisions'], 3)
        self.assertEqual(a['bomb_rescue_report_only']['1']['trapped'], 2)
        self.assertEqual(a['bomb_rescue_report_only']['1']['attempted'], 1)
        self.assertEqual(a['bomb_rescue_report_only']['1']['rescued']['x'], 1)
        self.assertEqual(a['bomb_rescue_report_only']['15']['confirmed'], 0)
        self.assertEqual(m.aggregate(per, complete=False)['verdict'], 'INDETERMINATE')

    def test_committed_m56_plan(self):
        eps = m.planned_episodes()
        self.assertEqual(len(eps), 16)
        n_hits = sum(len(m.hits(m.read_gz(m.trace_path(e['seed'])))) for e in eps)
        self.assertEqual(n_hits, 46)                      # M56: 46 teacher deaths
        self.assertEqual(sum(e['states'] for e in eps), 138)
        self.assertLessEqual(m.worst_case(eps), m.HARD_STOP)
        for e in eps:
            obs = m.read_gz(m.obs_path(e['seed']))
            self.assertTrue(all(r[4] == m.NORMAL for r in obs))

    def test_seed_guards(self):
        self.assertFalse(set(m.SEEDS) & m.SEALED)
        self.assertEqual(m.SEEDS, list(range(42152, 42168)))
        with self.assertRaises(SystemExit):
            m.check_seed(43000)
        with self.assertRaises(SystemExit):
            m.check_seed(47000)


@unittest.skipUnless((EVID / 'result.json').exists(), 'M62 evidence not present')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        r, card = m.finalize(EVID, write=False)
        self.assertEqual(r, json.loads((EVID / 'result.json').read_text()))
        self.assertEqual(card, json.loads((EVID / 'DATASET_CARD.json').read_text()))


if __name__ == '__main__':
    unittest.main()
