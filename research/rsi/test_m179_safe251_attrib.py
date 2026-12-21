"""Pure tests for M179's attribution driver (m179_safe251_attrib.py); no simulator, no game. Runs its wiring in a child process (it rebinds shared modules)."""
import json
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")

CHILD = r'''
import json, sys
sys.path[:0] = [%r, %r]
import m179_safe251_attrib as a
d, c74 = a.d, a.c74
a.rebind()
PRE = {'kind': 'experiment_plan', 'intervention': 'M179 preregistration ...', 'event_id': 'T-1', 'status': 'running'}
CP1 = {'kind': 'measurement', 'intervention': 'M179 CP1 ...', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True, 'verdict': 'SUPPORTED'}}
c = d.cand(48600, 'safe251')
sa = lambda c, s, evs, mode='run': c74.seed_allowed(c, 's6e', s, mode, events=evs)
specs = c74.run_specs()
out = {'games': len(specs), 'cands': sorted({x[1] for x in specs}), 'seeds': sorted({x[4] for x in specs}) == list(range(182632, 182680)), 'caps': sorted({x[-1] for x in specs}),
       'stops': c74.shard_stops(9_000_000), 'worst': [c74.shard_worst('cp2', i) for i in range(6)],
       'open': sa(c, 182664, [PRE, CP1]), 'closed': [sa(c, 182664, [PRE]), sa(c, 182664, [PRE, dict(CP1, status='failed')]), sa(c, 182664, [CP1]),
           sa(c, 182664, [PRE, dict(CP1, metrics=dict(CP1['metrics'], verdict='INDETERMINATE'))]), sa(c, 182680, [PRE, CP1]), sa(c, 43010, [PRE, CP1]),
           sa(d.cand(48600, 'safe215'), 182664, [PRE, CP1]), sa(c, 182664, [PRE, CP1], 'pipeline'), sa(c, 182664, [PRE, CP1], 'identity')],
       'sha': {str(p): c74.committed_model_sha(d.cand(p, 'safe251')) == a.SAFE251_SHA[p] for p in d.PARENTS}, 'jobs': c74.JOBS, 'out': str(c74.OUT_DIR.name)}
eps = {(g, w, p, s): {'cleared': v, 'genuine': v, 'value': 200 if v else 100} for g in d.ROWS for w in ('late251', 'safe251', 'safe215') for p in d.PARENTS for s in d.SEEDS[g]
       for v in [w == 'late251' and g == 's6e' and p != 48500]}
x, y = a.contrast(eps, 'late251', 'safe251', d.PARENTS), a.contrast(eps, 'safe251', 'safe215', d.CLEAN)
out['contrast'] = [x['D'], str(x['R']), x['only_first'], x['only_second'], x['D_by_lineage'], y['D'], str(y['R']), y['pairs']]
d.rebind()
out['back'] = [c74.OUT_DIR.name, c74.PLAYED['s4h'] == d.WHO, c74.model_path is d.model_path]
print(json.dumps(out))
''' % (str(HERE), str(HERE.parents[1] / 'my_test'))


class Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = subprocess.run([sys.executable, '-c', CHILD], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stderr[-3000:])
        cls.r = json.loads(r.stdout.splitlines()[-1])

    def test_design(self):
        r = self.r
        self.assertEqual((r['games'], r['cands'], r['seeds'], r['caps']), (144, [f'm179_safe251_of_{p}' for p in (48500, 48600, 48700)], True, [20_015, 30_015, 40_015]))
        self.assertTrue(r['stops']['ok'])
        self.assertLessEqual(r['stops']['total_if_all_stop'], 18_000_000)
        self.assertEqual(sum(r['worst']), 48 * 90_045)
        self.assertEqual((r['jobs']['cp2'], r['out']), ('m179-s251-20261221', 'attribution_safe251'))

    def test_gate(self):
        self.assertTrue(self.r['open'])
        self.assertEqual(self.r['closed'], [False] * 9)

    def test_models(self):
        self.assertEqual(self.r['sha'], {'48500': True, '48600': True, '48700': True})

    def test_contrast(self):
        self.assertEqual(self.r['contrast'], [32, '11/9', 32, 0, {'48500': 0, '48600': 16, '48700': 16}, 0, '1', 96])

    def test_cp1_names_come_back(self):
        self.assertEqual(self.r['back'], ['cp1', True, True])


if __name__ == '__main__':
    unittest.main()
