"""Pure tests for the M149 CP2 driver (m149_cp2_eval.py); no simulator."""
import argparse
import pathlib
import sys
import unittest
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m149_cp2_eval as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M149 preregistration (lane A)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M149 CP1 (lane A)', 'status': 'review_required',
       'metrics': {'task': 'M149', 'checkpoint': 'CP1', 'verdict': 'PASS'}}
OPEN = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M149 Amendment A (supervisor): CP2 opened', 'parent_ids': ['T-2']}
ARM5, REF5 = 'm149_scale215stack_of_48500', 'm149_short143stack_of_48500'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Cp2(unittest.TestCase):
    def test_queue_is_the_preregistered_design(self):
        q = m.run_specs()
        self.assertEqual((len(q), len({(x[0], x[1], x[4]) for x in q})), (864, 864))
        self.assertEqual(Counter(m.who_of_arm(x[1]) for x in q), {m.ARM: 432, m.REF: 432})
        self.assertEqual({g: (*x[:3], x[3][0], x[3][-1]) for g, x in m.STAGES.items()},
                         {g: (*m.c1.CP2_SD[g], m.c1.CP2_SEEDS[g][0], m.c1.CP2_SEEDS[g][-1]) for g in m.c1.CP2_ROWS})
        sh = [m.fec.shard_of(q, i, m.SHARDS) for i in range(m.SHARDS)]
        self.assertEqual({len(x) for x in sh}, {36})
        self.assertEqual({sum(1 for s in x if s[-1] == 30_015) for x in sh}, {12})

    def test_stops(self):
        r = m.shard_stops(11_200_000)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 29_000_000 and r['stops'][0] > 700_000)
        self.assertFalse(m.shard_stops(28_900_000)['ok'])

    def test_gate(self):
        self.assertFalse(m.cp2_open([PRE, CP1]))                                # a PASS does not open CP2 by itself
        self.assertTrue(m.cp2_open([PRE, CP1, OPEN]))
        self.assertFalse(m.cp2_open([PRE, dict(CP1, metrics=dict(CP1['metrics'], verdict='BORDERLINE')), OPEN]))
        self.assertFalse(m.cp2_open([PRE, OPEN, CP1]))

    def test_seeds(self):
        evs = [PRE, CP1, OPEN]
        for c in (ARM5, REF5):
            self.assertTrue(m.seed_allowed(ns(c, 3, 3, 179000), evs))
            self.assertTrue(m.seed_allowed(ns(c, 6, 1, 179815), evs))
            self.assertFalse(m.seed_allowed(ns(c, 3, 3, 179000), [PRE, CP1]))
        self.assertFalse(m.seed_allowed(ns(ARM5, 3, 3, 179100), evs))           # another row's seed
        self.assertFalse(m.seed_allowed(ns(ARM5, 3, 3, 179016), evs))
        for x in (42152, 43000, 43048, 43099, 169200):
            self.assertFalse(m.seed_allowed(ns(ARM5, 3, 3, x), evs))
        self.assertFalse(m.seed_allowed(ns(ARM5, 3, 3, 179000, check=True), evs))

    def test_models(self):
        self.assertEqual({m.committed_model_sha(m.cand(p, m.REF)) for p in m.PARENTS}, set(m.tr.SHORT_SHA.values()))
        self.assertEqual(m.model_path(ARM5), m.tr.model_file(48500, 2))
        self.assertEqual(m.model_path(ARM5).name, 'cp1_model_phase215.pt')

    def test_binding(self):
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME), ('M149', m.ME))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)


if __name__ == '__main__':
    unittest.main()
