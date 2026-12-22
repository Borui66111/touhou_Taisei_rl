"""Pure tests for M187 (m187_fresh_hybrid.py and its raw recount); no simulator, no game, no torch."""
import contextlib
import io
import json
import pathlib
import random
import runpy
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m187_fresh_hybrid as s  # noqa: E402

s.rebind()
m85 = s.m85
RECOUNT = s.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M187 preregistration ...', 'event_id': 'T-1'}


def recount(*argv):
    keep, buf = sys.argv, io.StringIO()
    sys.argv = [str(RECOUNT), *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(RECOUNT), run_name='__main__')
    finally:
        sys.argv = keep
    return json.loads(buf.getvalue())


def fake_sha(c):
    r = m85.roles(c)
    return f"{r['movement']}-{r['lineage']}"


def fake_skill_sha(c):
    r = m85.roles(c)
    return f"{r['skill']}-{r['lineage']}"


def record(rng, c, g, seed, sha, p_clear, genuine_p=1.0):
    cleared = rng.random() < p_clear
    genuine = cleared and rng.random() < genuine_p
    hits = [] if cleared and rng.random() < 0.5 else [[rng.randrange(20000), rng.choice(['laser', 'projectile', 'body'])] for _ in range(rng.randrange(1, 5))]
    an = [{'saved': rng.random() < 0.3, 'stock': rng.randrange(0, 3), 'decision': h[0]} for h in hits]
    alive = s.CAPS[g] if cleared else rng.randrange(3000, s.CAPS[g])
    return {'task': 'M187', 'cand': c, 'row': g, 'seed': seed, 'cap': s.CAPS[g], 'model_sha256': sha, 'cleared': cleared, 'genuine': genuine, 'decisions': alive + 100,
            'value': s.CAPS[g] if cleared else alive, 'killers': hits, 'window_anatomy': an, 'swept_inputs': {'calls': 1},
            'report': {'alive_frames': alive, 'deaths': len(hits) - sum(a['saved'] for a in an), 'bombs_used': sum(a['saved'] for a in an) + rng.randrange(0, 6)}}


def write_world(root, seed=11, pc=None, genuine_p=1.0):
    rng = random.Random(seed)
    pc = pc or {s.HYBM: 0.55, s.MOVE: 0.42, s.LATE: 0.33}
    for g in s.ROWS:
        for p in s.PARENTS:
            for sd in s.SEEDS[g]:
                for w in s.WHO:
                    c = s.cand(p, w)
                    f = root / ('rest' if sd == s.SEEDS[g][-1] and p == 48700 else 'cp2') / g / c / 'learned' / f'{sd}.json'
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(record(rng, c, g, sd, f'{s.ROLES[w][0]}-{p}', pc[w], genuine_p)))
                    pathlib.Path(str(f)[:-5] + '.m185.json').write_text(json.dumps({'cand': c, 'movement': s.ROLES[w][0], 'skill': s.ROLES[w][1], 'hybrid_loads': 1,
                                                                                   'movement_model_sha256': f'{s.ROLES[w][0]}-{p}',
                                                                                   'skill_model_sha256': f'{s.ROLES[w][1]}-{p}'}))
    return root


def M(d, r, lin=(0, 0, 0)):
    return {'D': d, 'R': Fraction(r), 'D_by_lineage': dict(zip(('48500', '48600', '48700'), lin))}


class Design(unittest.TestCase):
    def test_arms_roles_and_names(self):
        self.assertEqual((m85.MOVE, m85.LATE), ('move', 'base'))                   # M182's network names stay M185's
        self.assertEqual(s.ROLES, {'hybm': ('move', 'base'), 'move': ('move', 'move'), 'late': ('base', 'base')})
        self.assertEqual(m85.ROLES, s.ROLES)
        self.assertEqual(m85.TASK_ID, 'M187')
        for w in s.WHO:
            for p in s.PARENTS:
                self.assertEqual(m85.parse(s.cand(p, w)), (w, p))
                self.assertEqual(s.c74.parse(s.cand(p, w)), (w, p))
        with self.assertRaises(ValueError):
            m85.parse('m185_hybm_of_48500')
        self.assertEqual(s.SEEDS, {'s4l': list(range(190620, 190636)), 's5n': list(range(190636, 190652)), 's5h': list(range(190652, 190668)),
                                   's6e': list(range(190668, 190684))})
        self.assertEqual([s.CAPS[g] for g in s.ROWS], [20000, 30000, 30000, 40000])
        self.assertEqual((s.CHECKS_LIMIT, s.SOFT_STOP, s.TOTAL_HARD_STOP), (100_000, 10_500_000, 11_500_000))
        self.assertEqual(s.PIPE, ('hybm', 48600, 's4l', 190684))

    def test_units_and_shards(self):
        u = s.units()
        self.assertEqual(len(u), 192)
        sp = s.run_specs()
        self.assertEqual(len(sp), 576)
        self.assertEqual(len({(x[0], x[1], x[4]) for x in sp}), 576)
        for x in u:
            self.assertEqual(len({(y[0], y[4], m85.parse(y[1])[1]) for y in x}), 1)
            self.assertEqual({m85.parse(y[1])[0] for y in x}, set(s.WHO))
        firsts = [m85.parse(x[0][1])[0] for x in u]
        self.assertEqual({w: firsts.count(w) for w in s.WHO}, {w: 64 for w in s.WHO})
        got = [x for i in range(24) for x in s.shard_specs('cp2', i)]
        self.assertEqual(sorted(got), sorted(sp))
        for i in range(24):
            sh = s.shard_specs('cp2', i)
            self.assertEqual(len(sh), 24)
            self.assertEqual({g: sum(1 for x in sh if x[0] == g) for g in s.ROWS}, {g: 6 for g in s.ROWS})
            for j in range(0, 24, 3):
                self.assertEqual(len({(y[0], y[4], m85.parse(y[1])[1]) for y in sh[j:j + 3]}), 1)
        self.assertEqual(s.c74.shard_specs, s.shard_specs)
        self.assertEqual(m85._SHARD, s.shard_specs)
        self.assertEqual(s.REPLAYS, 20015 + 30015 + 30015 + 40015)

    def test_shard_stops(self):
        r = s.shard_stops(70_000)
        self.assertTrue(r['ok'])
        self.assertEqual(set(r['stops'].values()), {(11_500_000 - 70_000 - s.REPLAYS) // 24})
        self.assertLessEqual(r['total_if_all_stop'], 11_500_000)
        self.assertFalse(s.shard_stops(11_500_000)['ok'])

    def test_seed_gate(self):
        c = s.cand(48500, s.HYBM)
        self.assertFalse(m85.seed_allowed(c, 's4l', 190620, 'run', events=[]))
        self.assertTrue(m85.seed_allowed(c, 's4l', 190620, 'run', events=[PRE]))
        self.assertTrue(m85.seed_allowed(s.cand(48700, s.LATE), 's6e', 190683, 'run', events=[PRE]))
        self.assertFalse(m85.seed_allowed(c, 's4l', 190636, 'run', events=[PRE]))
        self.assertFalse(m85.seed_allowed(c, 's4l', 182680, 'run', events=[PRE]))
        self.assertFalse(m85.seed_allowed(c, 's4l', 43000, 'run', events=[PRE]))
        self.assertFalse(m85.seed_allowed(c, 's4l', 190684, 'run', events=[PRE]))
        self.assertTrue(m85.seed_allowed(s.cand(48700, s.HYBM), 's4l', 182685, 'identity'))
        self.assertFalse(m85.seed_allowed(s.cand(48600, s.HYBM), 's4l', 182685, 'identity'))
        self.assertTrue(m85.seed_allowed(s.cand(48600, s.MOVE), 's5h', 182712, 'identity'))
        self.assertTrue(m85.seed_allowed(s.cand(48600, s.LATE), 's5h', 182712, 'identity'))
        self.assertTrue(m85.seed_allowed(s.cand(48600, s.HYBM), 's4l', 190684, 'pipeline'))
        self.assertFalse(m85.seed_allowed(s.cand(48600, s.MOVE), 's4l', 190684, 'pipeline'))
        self.assertEqual(m85.prereg_id([PRE]), 'T-1')
        self.assertIsNone(m85.prereg_id([{'kind': 'experiment_plan', 'intervention': 'M185 preregistration', 'event_id': 'T-0'}]))

    def test_identity_references_are_committed_games_of_the_same_roles(self):
        for w, (c, g, sd, root, ref) in s.IDENT.items():
            self.assertEqual(m85.parse(c)[0], w)
            f = root / g / ref / 'learned' / f'{sd}.json'
            self.assertTrue(f.exists(), f)
            e = json.loads(f.read_text())
            self.assertEqual((e['row'], e['seed']), (g, sd))
            self.assertIn('ntel', json.loads((root.parent / 'runner_job.json').read_text())['cpu']['model_name'].lower().replace('intel', 'ntel'))
            if w == s.HYBM:
                r = json.loads(pathlib.Path(str(f)[:-5] + '.m185.json').read_text())
                self.assertEqual((r['movement'], r['skill']), s.ROLES[w])
            else:
                self.assertEqual(ref, m85.net_cand(m85.parse(c)[1], s.ROLES[w][0]))

    def test_wiring(self):
        self.assertEqual((s.ev63.TASK_ID, s.ev63.ARM, s.ev63.REF, s.ev63.ME), ('M187', 'hybm', 'move', s.ME))
        self.assertIs(s.c74.cmd_step0, m85.cmd_step0)
        self.assertIs(s.c74.compute, s.compute)
        self.assertIs(m85.seed_scan, s.seed_scan)


class Rule(unittest.TestCase):
    def test_supported_boundary(self):
        self.assertEqual(s.rule(M(18, Fraction(104, 100), (-3, 10, 11)), True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(s.rule(M(17, 2), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(18, Fraction(103, 100)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, 2, (-4, 20, 14)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, 2), False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, 2), True, False)['verdict'], 'INDETERMINATE')

    def test_falsified_boundary(self):
        self.assertEqual(s.rule(M(2, 2), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(s.rule(M(3, 2), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(40, Fraction(99, 100)), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(s.rule(M(3, 1), True, True)['verdict'], 'INDETERMINATE')


class WholePath(unittest.TestCase):
    def run_world(self, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = write_world(pathlib.Path(tmp.name), **kw)
        with mock.patch.object(m85, 'committed_model_sha', fake_sha), mock.patch.object(m85, 'skill_model_sha', fake_skill_sha):
            r, eps = s.compute(replays=None, out_dir=root)
            need = s.lowest_clears(eps)
            r2, _ = s.compute(replays={g: {'pass': True} for g in need}, out_dir=root)
        return root, r, r2, eps

    def test_compute_equals_the_raw_recount(self):
        root, r, r2, eps = self.run_world()
        self.assertEqual(len(eps), 576)
        x = recount('--evidence', root)
        self.assertEqual(x['games'], {w: 192 for w in s.WHO})
        self.assertEqual(x['clears'], r['clears'])
        p = r2['primary']
        self.assertEqual((x['primary_hybm_v_move']['D'], x['primary_hybm_v_move']['D_by_lineage']), (p['D'], p['D_by_lineage']))
        self.assertAlmostEqual(x['primary_hybm_v_move']['R'], float(p['R']), places=12)
        self.assertEqual(x['report_move_v_late']['D'], r['report_move_v_late']['D'])
        self.assertAlmostEqual(x['report_move_v_late']['R'], float(r['report_move_v_late']['R']), places=12)
        self.assertEqual(x['s6e_clears'], {w: r['s6e_clears'][w] for w in s.WHO})
        for w in s.WHO:
            self.assertAlmostEqual(x['rate'][w], float(r['rate'][w]), places=12)
        self.assertFalse(r['primary']['conditions']['lowest_clear_replays'])
        self.assertTrue(r2['primary']['conditions']['lowest_clear_replays'])
        self.assertEqual(x['verdict'].split()[0], r2['verdict'])
        self.assertEqual(sum(v['D'] for v in p['by_row'].values()), p['D'])

    def test_not_genuine_blocks_support(self):
        root, r, r2, _ = self.run_world(genuine_p=0.9)
        self.assertTrue(r2['not_genuine'])
        self.assertFalse(r2['primary']['conditions']['all_clears_genuine'])
        self.assertNotEqual(r2['verdict'], 'SUPPORTED')
        self.assertNotEqual(recount('--evidence', root)['verdict'].split()[0], 'SUPPORTED')

    def test_loader_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = write_world(pathlib.Path(tmp))
            g = next((root / 'cp2' / 's5n').glob('m187_move_*/learned/*.m185.json'))
            g.write_text(g.read_text().replace('"skill": "move"', '"skill": "base"'))
            with mock.patch.object(m85, 'committed_model_sha', fake_sha), mock.patch.object(m85, 'skill_model_sha', fake_skill_sha), self.assertRaises(SystemExit):
                s.load(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = write_world(pathlib.Path(tmp))
            f = next((root / 'cp2' / 's4l').glob('m187_hybm_*/learned/*.json'))
            if f.name.endswith('.m185.json'):
                f = pathlib.Path(str(f).replace('.m185.json', '.json'))
            e = json.loads(f.read_text())
            e['seed'] += 1
            f.write_text(json.dumps(e))
            with mock.patch.object(m85, 'committed_model_sha', fake_sha), mock.patch.object(m85, 'skill_model_sha', fake_skill_sha), self.assertRaises(SystemExit):
                s.load(root)
            with self.assertRaises(SystemExit):
                recount('--evidence', root)


if __name__ == '__main__':
    unittest.main()
