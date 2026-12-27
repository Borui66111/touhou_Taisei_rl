"""Pure tests for M191 CP1 (m191_cp1_eval.py); no simulator, no game, no torch. Must run in its own process, not together with test_m191_move2_refit.py:
both rebind the pinned M174 driver at import (CI runs them per file)."""
import json
import pathlib
import re
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m191_cp1_eval as c  # noqa: E402

c.rebind()


class Names(unittest.TestCase):
    def test_cand_parse(self):
        for p in c.PARENTS:
            for w in c.WHO:
                self.assertEqual(c.parse(c.cand(p, w)), (w, p))
        self.assertEqual(c.parse('m182_move_of_48600'), ('ident_move', 48600))
        self.assertEqual(c.model_path(c.cand(48500, 'move')), c.r.move_path(48500))
        self.assertEqual(c.model_path(c.cand(48500, 'move2')).name, 'm191_move2_of_48500.pt')
        self.assertEqual(tuple(c.ev63.SWEPT), ('move', 'move2', 'ident_move'))

    def test_seeds_specs(self):
        seeds = sorted(s for g in c.ROWS for s in c.SEEDS[g])
        self.assertEqual(seeds, list(range(200710, 200774)))
        sp = c._SPECS()
        self.assertEqual(len(sp), 384)
        self.assertEqual(len({(x[0], x[1], x[4]) for x in sp}), 384)
        shards = [c._SHARD('cp2', i) for i in range(12)]
        self.assertEqual(sorted(map(tuple, (x for s in shards for x in s))), sorted(map(tuple, sp)))
        for s in shards:
            pairs = {(x[0], x[1].split('_')[-1], x[4]) for x in s}
            self.assertEqual(len(pairs) * 2, len(s))                                  # both arms of a pair in the same shard
        self.assertEqual(sum(x[-1] for x in sp), 96 * 120_000 + 384 * 15)

    def test_seed_allowed(self):
        ok = [{'kind': 'experiment_plan', 'intervention': 'M191 preregistration (lane B)', 'metrics': {'base': 'MOVE'}},
              {'kind': 'measurement', 'intervention': 'M191 G0 (lane B)', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}},
              {'kind': 'measurement', 'intervention': 'M191 G1 (lane B)', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}}]
        self.assertTrue(c.seed_allowed(c.cand(48600, 'move2'), 's5n', 200730, 'run', ok))
        self.assertTrue(c.seed_allowed(c.cand(48600, 'move'), 's5n', 200730, 'run', ok))
        self.assertFalse(c.seed_allowed(c.cand(48600, 'move2'), 's5n', 200745, 'run', ok))       # S5H's seed
        self.assertFalse(c.seed_allowed(c.cand(48600, 'move2'), 's5n', 200730, 'run', ok[:2]))   # no G1
        miss = ok[:2] + [dict(ok[2], metrics={'verdict': 'FALSIFIED'})]
        self.assertFalse(c.seed_allowed(c.cand(48600, 'move2'), 's5n', 200730, 'run', miss))
        self.assertTrue(c.seed_allowed(c.cand(48600, 'move2'), 's5h', 187741, 'pipeline', ok))
        self.assertFalse(c.seed_allowed(c.cand(48600, 'move'), 's5h', 187741, 'pipeline', ok))
        self.assertTrue(c.seed_allowed('m182_move_of_48600', 's5h', 182712, 'identity', ok))
        self.assertFalse(c.seed_allowed(c.cand(48600, 'move2'), 's5h', 43010, 'run', ok))


class Rules(unittest.TestCase):
    def m(self, d, r, lin=(0, 0, 0)):
        return {'D': d, 'R': r, 'D_by_lineage': dict(zip(c.PARENTS, lin))}

    def test_rule(self):
        self.assertEqual(c.rule(self.m(15, Fraction(104, 100)), True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(c.rule(self.m(14, Fraction(110, 100)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(c.rule(self.m(20, Fraction(103, 100)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(c.rule(self.m(20, Fraction(110, 100), (10, 14, -4)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(c.rule(self.m(20, Fraction(110, 100)), False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(c.rule(self.m(20, Fraction(110, 100)), True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(c.rule(self.m(2, Fraction(110, 100)), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(c.rule(self.m(3, Fraction(100, 100)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(c.rule(self.m(30, Fraction(99, 100)), True, True)['verdict'], 'FALSIFIED')

    def test_mechanism_on_m182_games(self):
        """The report's definitions reproduce M182's committed post-hoc bomb_split (base -> 'move', MOVE -> 'move2' here)."""
        root = HERE / 'evidence' / 'm182_late_refit_20261221' / 'cp1'
        if not (root / 'cp2').exists():
            self.skipTest('M182 CP1 games not in this checkout')
        per = {}
        for f in sorted((root / 'cp2').glob('*/*/learned/*.json')):
            if not re.fullmatch(r'\d+', f.stem):
                continue
            e = json.loads(f.read_text())
            arm = {'base': 'move', 'move': 'move2'}[e['cand'].split('_')[1]]
            per[(e['row'], arm, int(e['cand'].split('_')[-1]), e['seed'])] = c.mechanism_counts(e, json.loads(f.with_suffix('.win.json').read_text()))
        m, ref = c.mechanism(per), json.loads((root / 'report' / 'bomb_split.json').read_text())['split']
        for p in ('48500', '48600', '48700', 'all'):
            for a, b in (('move', 'base'), ('move2', 'move')):
                for k in ('hits', 'bombs', 'death_bombs', 'lives_lost', 'alive'):
                    self.assertEqual(m['by'][p][a][k], ref[p][b][k])
                self.assertEqual(m['by'][p][a]['pre_hit_bombs'], ref[p][b]['proactive_bombs'])
                self.assertAlmostEqual(m['by'][p][a]['per_1000_alive']['hits_plus_pre_hit_bombs'], ref[p][b]['per_1000_alive']['hits_plus_proactive'], places=4)
        self.assertFalse(m['dodging']['better_dodging_shown'])


if __name__ == '__main__':
    unittest.main()
