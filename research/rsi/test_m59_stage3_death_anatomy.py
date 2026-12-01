"""Pure tests for research/rsi/m59_stage3_death_anatomy.py (no simulator, no torch)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m59_stage3_death_anatomy as m  # noqa: E402

EVID = HERE / 'evidence' / 'm59_stage3_death_anatomy_20261201'


def h(cand, seg, n1, n15, n60, av15=False, lp=False, l48=False, nm48=False):
    return {'cand': cand, 'segment': seg, 'safe_n': {'1': n1, '15': n15, '60': n60},
            'avoidable': {'1': False, '15': av15, '60': False}, 'laser_proximate_m54': lp,
            'laser_within_48': l48, 'nomove_within_48': nm48}


class Pure(unittest.TestCase):
    def test_verdict_thresholds(self):
        self.assertEqual(m.verdict(0.10), 'DODGE-LIMITED (H59 SUPPORTED)')
        self.assertEqual(m.verdict(0.0), 'DODGE-LIMITED (H59 SUPPORTED)')
        self.assertEqual(m.verdict(0.30), 'SKILL-NEEDED (H59 FALSIFIED)')
        self.assertEqual(m.verdict(0.2), 'MIXED')
        self.assertEqual(m.verdict(0.1001), 'MIXED')
        self.assertEqual(m.verdict(None), 'INDETERMINATE')

    def test_segments(self):
        boss = [[0, 0, 0]] * 4 + [[1, 0, 1]] * 2 + [[0, 0, 0]] * 2 + [[1, 2, 3]] * 2
        frames = [1000, 1178, 1179, 1500, 2000, 2001, 2500, 2600, 3000, 3001]
        lab = m.stage3_segments(boss, frames)
        self.assertEqual(lab[:4], ['opening', 'opening', 'pre_midboss', 'pre_midboss'])
        self.assertEqual(lab[4], 'midboss_a0')
        self.assertEqual(lab[6], 'post_midboss')
        self.assertEqual(lab[8], 'boss_a2')
        self.assertEqual([m.seg_rollup(x) for x in lab][8], 'boss')

    def test_aggregate(self):
        per = [h('a', 'opening', 0, 0, 3, lp=True), h('a', 'boss_a1', 0, 4, 9, True, nm48=True),
               h('b', 'post_midboss', 2, 5, None, l48=True)]
        a = m.aggregate(per)
        self.assertAlmostEqual(a['p_trap'], 0.3333)
        self.assertEqual(a['verdict'], 'SKILL-NEEDED (H59 FALSIFIED)')
        self.assertEqual(a['offsets']['60']['skipped'], 1)
        self.assertEqual(a['by_segment']['boss']['n'], 1)
        self.assertEqual(a['by_laser_proximate_m54']['True']['x'], 1)
        self.assertEqual(a['hits_nomove_within_48'], 1)
        self.assertEqual(a['late_recoverability']['x'], 1)
        self.assertEqual(a['by_candidate']['a']['n'], 2)
        self.assertEqual(m.aggregate(per, complete=False)['verdict'], 'INDETERMINATE')

    def test_seg_dist(self):
        self.assertAlmostEqual(m._seg_dist(0, 5, -10, 0, 10, 0), 5.0)
        self.assertAlmostEqual(m._seg_dist(13, 4, -10, 0, 10, 0), 5.0)
        self.assertAlmostEqual(m._seg_dist(3, 4, 0, 0, 0, 0), 5.0)

    def test_committed_m54_plan(self):
        eps = m.planned_episodes()
        stud = [e for e in eps if e['cand'] != m.TEACHER]
        self.assertEqual(len(stud), 24)
        n_hits = sum(len(m.hits(m.read_gz(m.trace_path(e['cand'], e['seed'])))) for e in stud)
        self.assertEqual(n_hits, 72)
        self.assertLessEqual(m.worst_case(eps), m.HARD_STOP)
        le = m.laser_episode()
        self.assertEqual(le[:2], ('e24_s3cur_of_48500', 42154))

    def test_seed_guards(self):
        self.assertFalse(set(m.SEEDS) & m.SEALED)
        self.assertEqual(m.SEEDS, list(range(42152, 42160)))


@unittest.skipUnless((EVID / 'result.json').exists(), 'M59 evidence not present')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        r = m.finalize(EVID, write=False)
        self.assertEqual(r, json.loads((EVID / 'result.json').read_text()))


if __name__ == '__main__':
    unittest.main()
