"""Pure tests for M188 CP1 (m188_cp1_eval.py and its raw recount); no simulator, no game, no torch. Run in its own process (it rebinds M185's module)."""
import contextlib
import hashlib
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
import m188_cp1_eval as s  # noqa: E402

s.rebind()
m85, m87 = s.m85, s.m87
RECOUNT = s.fit.OUT_DIR / 'recount' / 'cp1_raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M188 preregistration ...', 'event_id': 'T-1'}
G0 = {'kind': 'measurement', 'intervention': 'M188 G0', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}, 'event_id': 'T-2'}
G0_MISS = {**G0, 'metrics': {'verdict': 'MISS'}}
R187 = {'kind': 'measurement', 'intervention': 'M187 result ...', 'event_id': 'T-3'}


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


SHAS = {(p, n): f'{n}-{p}' for p in s.PARENTS for n in ('move', 'base', 'movek')}


def record(rng, task, c, g, seed, sha, p_clear, genuine_p=1.0):
    cleared = rng.random() < p_clear
    genuine = cleared and rng.random() < genuine_p
    hits = [] if cleared and rng.random() < 0.5 else [[rng.randrange(20000), rng.choice(['laser', 'projectile', 'body'])] for _ in range(rng.randrange(1, 5))]
    an = [{'saved': rng.random() < 0.3, 'stock': rng.randrange(0, 3), 'decision': h[0]} for h in hits]
    alive = s.CAPS[g] if cleared else rng.randrange(3000, s.CAPS[g])
    return {'task': task, 'cand': c, 'row': g, 'seed': seed, 'cap': s.CAPS[g], 'model_sha256': sha, 'cleared': cleared, 'genuine': genuine, 'decisions': alive + 100,
            'value': s.CAPS[g] if cleared else alive, 'killers': hits, 'window_anatomy': an, 'swept_inputs': {'calls': 1},
            'report': {'alive_frames': alive, 'deaths': len(hits) - sum(a['saved'] for a in an), 'bombs_used': sum(a['saved'] for a in an) + rng.randrange(0, 6)}}


def write_games(root, task, arms, roles, cand, pc, rng, genuine_p=1.0):
    for g in s.ROWS:
        for p in s.PARENTS:
            for sd in s.SEEDS[g]:
                for w in arms:
                    c = cand(p, w)
                    f = root / ('rest' if sd == s.SEEDS[g][-1] and p == 48700 else 'cp2') / g / c / 'learned' / f'{sd}.json'
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(record(rng, task, c, g, sd, f'{roles[w][0]}-{p}', pc[w], genuine_p)))
                    pathlib.Path(str(f)[:-5] + '.m185.json').write_text(json.dumps({'cand': c, 'movement': roles[w][0], 'skill': roles[w][1], 'hybrid_loads': 1,
                                                                                   'movement_model_sha256': f'{roles[w][0]}-{p}', 'skill_model_sha256': f'{roles[w][1]}-{p}'}))


def manifest(root):
    lines = [f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root)}' for f in sorted(root.rglob('*.json'))]
    (root / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


def write_world(tmp, seed=11, pk=0.62, genuine_p=1.0):
    rng = random.Random(seed)
    r187, r188 = tmp / 'evidence' / 'm187_fresh_hybrid_20261222', tmp / 'evidence' / 'm188_skill_kl_20261222' / 'cp1'
    write_games(r187, 'M187', s.M187_ARMS, s.M187_ROLES, m87.cand, {m87.MOVE: 0.42, m87.HYBM: 0.60}, rng)
    manifest(r187)
    write_games(r188, 'M188', s.WHO, s.ROLES, s.cand, {s.MOVEK: pk}, rng, genuine_p)
    return r187, r188


def M(d, r, lin=(0, 0, 0)):
    return {'D': d, 'R': Fraction(r), 'D_by_lineage': dict(zip(('48500', '48600', '48700'), lin))}


class Design(unittest.TestCase):
    def test_arms_roles_and_names(self):
        self.assertEqual((m85.MOVE, m85.LATE), ('move', 'base'))
        self.assertEqual(s.ROLES, {'movek': ('movek', 'movek'), 'idm': ('move', 'move')})
        self.assertEqual(m85.ROLES, s.ROLES)
        self.assertEqual((m85.TASK_ID, s.c74.TASK_ID, s.ev63.TASK_ID), ('M188', 'M188', 'M188'))
        self.assertEqual(s.M187_ROLES, {'move': ('move', 'move'), 'hybm': ('move', 'base')})
        for w in s.ROLES:
            for p in s.PARENTS:
                self.assertEqual(m85.parse(s.cand(p, w)), (w, p))
                self.assertEqual(s.c74.parse(s.cand(p, w)), (w, p))
        with self.assertRaises(ValueError):
            m85.parse('m187_move_of_48500')
        self.assertEqual(s.SEEDS, {'s4l': list(range(190620, 190636)), 's5n': list(range(190636, 190652)), 's5h': list(range(190652, 190668)),
                                   's6e': list(range(190668, 190684))})
        self.assertEqual([s.CAPS[g] for g in s.ROWS], [20000, 30000, 30000, 40000])
        self.assertEqual((s.CHECKS_LIMIT, s.TOTAL_HARD_STOP), (100_000, 8_000_000))
        self.assertEqual(s.PIPE, ('movek', 48600, 's4l', 200600))
        self.assertEqual(s.IDENT['idm'][:3], ('m188_idm_of_48600', 's5h', 182712))
        self.assertEqual(s.c74.cp1_passed, s.cp1_open)
        self.assertIs(m85.model_path, s.model_path)
        self.assertIs(m85.skill_model_sha, s.skill_model_sha)

    def test_network_paths(self):
        p = 48600
        self.assertEqual(s.model_path(s.cand(p, s.MOVEK)), s.movek_path(p))
        self.assertEqual(s.skill_model_path(s.cand(p, s.MOVEK)), s.movek_path(p))
        self.assertEqual(s.model_path(s.cand(p, s.IDM)), s.m82.model_path(s.m82.cand(p, 'move')))
        self.assertEqual(s.skill_model_path(s.cand(p, s.IDM)), s.m82.model_path(s.m82.cand(p, 'move')))
        self.assertEqual(s.movek_path(p).parts[-4:], ('m188-fit-20261222', 'fit-48600', 'fit', 'm188_movek_of_48600.pt'))

    def test_movek_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = pathlib.Path(tmp)
            p = 48500
            f = s.movek_path(p, res)
            f.parent.mkdir(parents=True)
            f.write_bytes(b'weights')
            h = hashlib.sha256(b'weights').hexdigest()
            pathlib.Path(f'{f}.json').write_text(json.dumps({'model_sha256': h}))
            (f.parent.parent / 'SHA256SUMS').write_text(f'{h}  fit/m188_movek_of_{p}.pt\n')
            g0 = res / 'g0.json'
            g0.write_text(json.dumps({'verdict': 'PASS', 'fits': {str(p): {'model_sha256': h}}}))
            self.assertEqual(s.movek_sha(p, res, g0), h)
            g0.write_text(json.dumps({'verdict': 'MISS', 'fits': {str(p): {'model_sha256': h}}}))
            self.assertIsNone(s.movek_sha(p, res, g0))
            g0.write_text(json.dumps({'verdict': 'PASS', 'fits': {str(p): {'model_sha256': 'x'}}}))
            self.assertIsNone(s.movek_sha(p, res, g0))
            g0.write_text(json.dumps({'verdict': 'PASS', 'fits': {str(p): {'model_sha256': h}}}))
            (f.parent.parent / 'SHA256SUMS').write_text('')
            self.assertIsNone(s.movek_sha(p, res, g0))
            self.assertIsNone(s.movek_sha(48600, res, g0))

    def test_specs_and_shards(self):
        sp = s.run_specs()
        self.assertEqual(len(sp), 192)
        self.assertEqual(len({(x[0], x[1], x[4]) for x in sp}), 192)
        self.assertEqual({m85.parse(x[1])[0] for x in sp}, {s.MOVEK})
        self.assertEqual({(x[0], x[4]) for x in sp}, {(g, sd) for g in s.ROWS for sd in s.SEEDS[g]})
        self.assertTrue(all(x[2:4] == s.SD[x[0]] and x[-1] == s.CAPS[x[0]] + 15 and x[5] is False for x in sp))
        got = [x for i in range(8) for x in s.shard_specs('cp2', i)]
        self.assertEqual(sorted(got), sorted(sp))
        for i in range(8):
            sh = s.shard_specs('cp2', i)
            self.assertEqual({g: sum(1 for x in sh if x[0] == g) for g in s.ROWS}, {g: 6 for g in s.ROWS})
        self.assertIs(s.c74.shard_specs, s.shard_specs)
        self.assertIs(s.c74.run_specs, s.run_specs)
        self.assertEqual(s.REPLAYS, 20015 + 30015 + 30015 + 40015)

    def test_shard_stops(self):
        r = s.shard_stops(1_760_000)
        self.assertTrue(r['ok'])
        self.assertEqual(set(r['stops'].values()), {6 * s.REPLAYS})                  # the own worst case is below the equal share here
        self.assertLessEqual(r['total_if_all_stop'], 8_000_000)
        r = s.shard_stops(3_000_000)
        self.assertEqual(set(r['stops'].values()), {(8_000_000 - 3_000_000 - s.REPLAYS) // 8})
        self.assertFalse(s.shard_stops(8_000_000)['ok'])

    def test_seed_gate(self):
        c = s.cand(48500, s.MOVEK)
        with mock.patch.object(s, 'm187_committed', lambda evs: R187 in evs):
            self.assertFalse(s.seed_allowed(c, 's4l', 190620, 'run', events=[]))
            self.assertFalse(s.seed_allowed(c, 's4l', 190620, 'run', events=[PRE]))
            self.assertFalse(s.seed_allowed(c, 's4l', 190620, 'run', events=[PRE, G0]))
            self.assertFalse(s.seed_allowed(c, 's4l', 190620, 'run', events=[PRE, G0_MISS, R187]))
            self.assertFalse(s.seed_allowed(c, 's4l', 190620, 'run', events=[PRE, G0_MISS, G0, R187]))         # only the first G0 event counts
            self.assertTrue(s.seed_allowed(c, 's4l', 190620, 'run', events=[PRE, G0, R187]))
            self.assertTrue(s.seed_allowed(s.cand(48700, s.MOVEK), 's6e', 190683, 'run', events=[PRE, G0, R187]))
            for bad in (190636, 182680, 43000, 200600, 190684):
                self.assertFalse(s.seed_allowed(c, 's4l', bad, 'run', events=[PRE, G0, R187]))
            self.assertFalse(s.seed_allowed(s.cand(48500, s.IDM), 's4l', 190620, 'run', events=[PRE, G0, R187]))
        self.assertTrue(s.seed_allowed(s.cand(48600, s.IDM), 's5h', 182712, 'identity', events=[]))
        self.assertFalse(s.seed_allowed(s.cand(48500, s.IDM), 's5h', 182712, 'identity', events=[]))
        self.assertTrue(s.seed_allowed(s.cand(48600, s.MOVEK), 's4l', 200600, 'pipeline', events=[]))
        self.assertFalse(s.seed_allowed(s.cand(48600, s.MOVEK), 's4l', 200601, 'pipeline', events=[]))
        self.assertIs(s.c74.seed_allowed, s.seed_allowed)
        self.assertIs(s.ev63.seed_allowed, s.seed_allowed)

    def test_m187_committed(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(s, 'M187_OUT', pathlib.Path(tmp)):
            self.assertFalse(s.m187_committed([R187]))
            (pathlib.Path(tmp) / 'result.json').write_text('{}')
            (pathlib.Path(tmp) / 'SHA256SUMS').write_text('')
            self.assertTrue(s.m187_committed([R187]))
            self.assertFalse(s.m187_committed([PRE]))


class Rules(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(s.rule(M(18, '1.04'), True, True)['verdict'], 'SUPPORTED')               # bars inclusive
        self.assertEqual(s.rule(M(17, '1.10'), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, '1.039'), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, '1.10', (10, 24, -3)), True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(s.rule(M(30, '1.10', (10, 24, -4)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, '1.10'), False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(30, '1.10'), True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.rule(M(2, '1.10'), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(s.rule(M(30, '0.999'), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(s.rule(M(3, '1.00'), True, True)['verdict'], 'INDETERMINATE')

    def test_matches(self):
        self.assertTrue(s.matches({'D': -6})['matches_hybm'])
        self.assertFalse(s.matches({'D': -7})['matches_hybm'])


class World(unittest.TestCase):
    def run_world(self, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        r187, r188 = write_world(pathlib.Path(tmp.name), **kw)
        with mock.patch.object(m85, 'committed_model_sha', fake_sha), mock.patch.object(m85, 'skill_model_sha', fake_skill_sha):
            ref = s.load_m187(r187, shas=SHAS)
            r, eps = s.compute(out_dir=r188, ref=ref)
            reps = {g: {'pass': True} for g in s.lowest_clears(eps)}
            r2, _ = s.compute(reps, out_dir=r188, ref=ref)
        return r187, r188, r, r2

    def test_compute_equals_recount(self):
        r187, r188, r, r2 = self.run_world()
        self.assertEqual(r['episodes'], {'movek': 192, 'move': 192, 'hybm': 192})
        self.assertFalse(r['primary']['conditions']['lowest_clear_replays'])
        self.assertTrue(r2['primary']['conditions']['lowest_clear_replays'])
        rc = recount('--evidence', r188, '--m187', r187)
        self.assertEqual(rc['clears'], r2['clears'])
        self.assertEqual(rc['primary_movek_v_move']['D'], r2['primary']['D'])
        self.assertAlmostEqual(rc['primary_movek_v_move']['R'], float(r2['primary']['R']))
        self.assertEqual(rc['primary_movek_v_move']['D_by_lineage'], r2['primary']['D_by_lineage'])
        self.assertEqual(rc['report_movek_v_hybm']['D'], r2['report_movek_v_hybm']['D'])
        self.assertEqual(rc['matches_hybm'], r2['matches_hybm'])
        self.assertEqual(rc['s6e_clears'], r2['s6e_clears'])
        self.assertEqual(rc['verdict'].split()[0], r2['verdict'])
        for w in ('movek', 'move', 'hybm'):
            self.assertAlmostEqual(rc['rate'][w], float(r2['rate'][w]))

    def test_not_genuine_blocks_support(self):
        r187, r188, r, r2 = self.run_world(genuine_p=0.9)
        self.assertTrue(r2['not_genuine'])
        self.assertFalse(r2['primary']['conditions']['all_clears_genuine'])
        self.assertNotEqual(r2['verdict'], 'SUPPORTED')
        self.assertNotEqual(recount('--evidence', r188, '--m187', r187)['verdict'].split()[0], 'SUPPORTED')

    def test_m187_loader_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            r187, _ = write_world(pathlib.Path(tmp))
            f = next((r187 / 'cp2' / 's5n').glob('m187_move_*/learned/*.m185.json'))
            f.write_text(f.read_text().replace('"skill": "move"', '"skill": "base"'))
            with self.assertRaises(SystemExit):
                s.load_m187(r187, shas=SHAS)                                        # manifest
            manifest(r187)
            with self.assertRaises(SystemExit):
                s.load_m187(r187, shas=SHAS)                                        # roles
        with tempfile.TemporaryDirectory() as tmp:
            r187, _ = write_world(pathlib.Path(tmp))
            with self.assertRaises(SystemExit):
                s.load_m187(r187, shas={**SHAS, (48600, 'move'): 'other'})
            next((r187 / 'cp2' / 's4l').glob('m187_hybm_*/learned/*.m185.json')).unlink()
            with self.assertRaises((SystemExit, FileNotFoundError)):
                s.load_m187(r187, shas=SHAS)


if __name__ == '__main__':
    unittest.main()
