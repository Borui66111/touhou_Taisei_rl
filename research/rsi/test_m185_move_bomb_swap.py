"""Pure tests for M185 (m185_move_bomb_swap.py and its raw recount); no simulator, no game, no torch."""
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
import m185_move_bomb_swap as s  # noqa: E402

RECOUNT = s.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M185 preregistration ...', 'event_id': 'T-1'}


def recount(*argv):
    keep, buf = sys.argv, io.StringIO()
    sys.argv = [str(RECOUNT), *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(RECOUNT), run_name='__main__')
    finally:
        sys.argv = keep
    return json.loads(buf.getvalue())


def record(rng, task, c, g, seed, sha, p_clear):
    cleared = rng.random() < p_clear
    genuine = cleared and rng.random() < 0.97
    hits = [] if cleared and rng.random() < 0.5 else [[rng.randrange(20000), rng.choice(['laser', 'projectile', 'body'])] for _ in range(rng.randrange(1, 5))]
    an = [{'saved': rng.random() < 0.3, 'stock': rng.randrange(0, 3), 'decision': h[0]} for h in hits]
    bombs = sum(a['saved'] for a in an) + rng.randrange(0, 6)
    alive = rng.randrange(3000, s.CAPS[g])
    return {'task': task, 'cand': c, 'row': g, 'seed': seed, 'cap': s.CAPS[g], 'model_sha256': sha, 'cleared': cleared, 'genuine': genuine, 'decisions': alive + 100,
            'value': s.CAPS[g] if cleared else alive, 'killers': hits, 'window_anatomy': an, 'swept_inputs': {'calls': 1},
            'report': {'alive_frames': alive, 'deaths': len(hits) - sum(a['saved'] for a in an), 'bombs_used': bombs}}


def write_world(root, seed=7):
    """Synthetic M182 corners (with a manifest) and M185 hybrids; returns (m182_cp1_dir, manifest, m185_dir)."""
    rng = random.Random(seed)
    m182 = root / 'm182' / 'cp1'
    lines = []
    pc = {s.MOVE: 0.45, s.LATE: 0.32, s.HYBM: 0.40, s.HYBL: 0.33}
    for g in s.ROWS:
        for p in s.PARENTS:
            for sd in s.SEEDS[g]:
                for w in (s.MOVE, s.LATE):
                    c = f'm182_{w}_of_{p}'
                    f = m182 / 'cp2' / g / c / 'learned' / f'{sd}.json'
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(record(rng, 'M182', c, g, sd, 'x' * 64, pc[w])))
                    lines.append(f'{s.fec.sha256(f)}  ./{f.relative_to(m182.parent)}')
                for w in s.WHO:
                    c = s.cand(p, w)
                    f = root / 'm185' / ('rest' if sd == s.SEEDS[g][-1] and p == 48700 else 'cp2') / g / c / 'learned' / f'{sd}.json'
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(record(rng, 'M185', c, g, sd, f'{s.ROLES[w][0]}-{p}', pc[w])))
                    pathlib.Path(str(f)[:-5] + '.m185.json').write_text(json.dumps({'cand': c, 'movement': s.ROLES[w][0], 'skill': s.ROLES[w][1], 'hybrid_loads': 1,
                                                                                   'movement_model_sha256': f'{s.ROLES[w][0]}-{p}', 'skill_model_sha256': f'{s.ROLES[w][1]}-{p}'}))
    man = m182.parent / 'SHA256SUMS'
    man.write_text('\n'.join(lines) + '\n')
    return m182, man, root / 'm185'


def fake_sha(c):
    r = s.roles(c)
    return f"{r['movement']}-{r['lineage']}"


def fake_skill_sha(c):
    r = s.roles(c)
    return f"{r['skill']}-{r['lineage']}"


class Design(unittest.TestCase):
    def test_cells_roles_and_names(self):
        self.assertEqual(s.ROLES[s.HYBM], ('move', 'base'))
        self.assertEqual(s.ROLES[s.HYBL], ('base', 'move'))
        self.assertEqual((s.MOVE, s.LATE), ('move', 'base'))
        for w in s.ROLES:
            for p in s.PARENTS:
                self.assertEqual(s.parse(s.cand(p, w)), (w, p))
        with self.assertRaises(ValueError):
            s.parse('m182_move_of_48500')
        self.assertEqual(s.net_cand(48600, s.MOVE), 'm182_move_of_48600')
        self.assertEqual(s.SEEDS, {'s4l': list(range(182680, 182696)), 's5n': list(range(182696, 182712)), 's5h': list(range(182712, 182728)),
                                   's6e': list(range(182728, 182744))})
        self.assertEqual(s.CAPS['s4l'], 20000)
        self.assertEqual(s.CAPS['s6e'], 40000)

    def test_specs_and_shards(self):
        sp = s._SPECS()
        self.assertEqual(len(sp), 384)
        keys = {(x[0], x[1], x[4]) for x in sp}
        self.assertEqual(len(keys), 384)
        for i in range(0, 384, 2):
            a, b = sp[i], sp[i + 1]
            self.assertEqual((a[0], a[4], s.parse(a[1])[1]), (b[0], b[4], s.parse(b[1])[1]))
            self.assertEqual({s.parse(a[1])[0], s.parse(b[1])[0]}, set(s.WHO))
        got = [x for i in range(16) for x in s._SHARD('cp2', i)]
        self.assertEqual(sorted(got), sorted(sp))
        self.assertTrue(all(len(s._SHARD('cp2', i)) == 24 for i in range(16)))
        self.assertEqual(s.REPLAYS, 20015 + 30015 + 30015 + 40015)

    def test_seed_gate(self):
        c = s.cand(48500, s.HYBM)
        self.assertFalse(s.seed_allowed(c, 's4l', 182680, 'run', events=[]))
        self.assertTrue(s.seed_allowed(c, 's4l', 182680, 'run', events=[PRE]))
        self.assertFalse(s.seed_allowed(c, 's4l', 182696, 'run', events=[PRE]))
        self.assertFalse(s.seed_allowed(c, 's4l', 43000, 'run', events=[PRE]))
        self.assertFalse(s.seed_allowed(s.cand(48500, s.IDM), 's4l', 182680, 'run', events=[PRE]))
        self.assertTrue(s.seed_allowed(s.cand(48700, s.IDM), 's6e', 182729, 'identity'))
        self.assertFalse(s.seed_allowed(s.cand(48600, s.IDM), 's6e', 182729, 'identity'))
        self.assertTrue(s.seed_allowed(s.cand(48600, s.IDL), 's5h', 182712, 'identity'))
        self.assertTrue(s.seed_allowed(s.cand(48600, s.HYBM), 's5h', 187720, 'pipeline'))
        self.assertFalse(s.seed_allowed(s.cand(48600, s.HYBL), 's5h', 187720, 'pipeline'))
        self.assertEqual(s.prereg_id([PRE]), 'T-1')

    def test_identity_references_are_m182_games_of_the_same_network(self):
        for w, (c, g, sd, root, ref) in s.IDENT.items():
            r = s.roles(c)
            self.assertEqual(r['movement'], r['skill'])
            self.assertEqual(ref, s.net_cand(r['lineage'], r['movement']))
            self.assertIn(sd, s.SEEDS[g])
            self.assertTrue((root / g / ref / 'learned' / f'{sd}.json').exists())


class Hybrid(unittest.TestCase):
    def test_attach_skill_takes_moves_and_value_from_one_and_skill_from_the_other(self):
        seen = []

        class Net:
            def __init__(self, tag):
                self.tag = tag

            def forward(self, x):
                seen.append((self.tag, x))
                return (f'{self.tag}-moves', f'{self.tag}-skill', f'{self.tag}-value')

            def __call__(self, x):
                return self.forward(x)
        m, k = Net('M'), Net('L')
        s.attach_skill(m, k)
        self.assertEqual(m('x0'), ('M-moves', 'L-skill', 'M-value'))
        self.assertEqual(seen, [('M', 'x0'), ('L', 'x0')])
        self.assertIs(m._m185_skill, k)


class Rule(unittest.TestCase):
    def rates(self, hybm):
        return {s.MOVE: Fraction(6), s.LATE: Fraction(10), s.HYBM: Fraction(hybm), s.HYBL: Fraction(10)}

    def test_moves(self):
        r = s.rule({s.MOVE: 85, s.LATE: 61, s.HYBM: 73, s.HYBL: 61}, self.rates(9), True, True)
        self.assertEqual((r['reading'], r['verdict'], r['D_M'], r['D_B'], r['interaction']), ('MOVES', 'SUPPORTED', 12, 0, 12))
        for args in (({s.MOVE: 85, s.LATE: 61, s.HYBM: 72, s.HYBL: 61}, self.rates(9), True, True),
                     ({s.MOVE: 85, s.LATE: 61, s.HYBM: 73, s.HYBL: 61}, self.rates(Fraction(901, 100)), True, True),
                     ({s.MOVE: 85, s.LATE: 61, s.HYBM: 73, s.HYBL: 61}, self.rates(9), False, True),
                     ({s.MOVE: 85, s.LATE: 61, s.HYBM: 73, s.HYBL: 61}, self.rates(9), True, False)):
            self.assertEqual(s.rule(*args)['reading'], 'MIXED')

    def test_bombs_and_mixed(self):
        r = s.rule({s.MOVE: 85, s.LATE: 61, s.HYBM: 66, s.HYBL: 73}, self.rates(12), True, True)
        self.assertEqual((r['reading'], r['verdict']), ('BOMBS', 'FALSIFIED'))
        self.assertEqual(s.rule({s.MOVE: 85, s.LATE: 61, s.HYBM: 67, s.HYBL: 80}, self.rates(12), True, True)['reading'], 'MIXED')
        self.assertEqual(s.rule({s.MOVE: 85, s.LATE: 61, s.HYBM: 66, s.HYBL: 72}, self.rates(12), True, True)['reading'], 'MIXED')
        self.assertEqual(s.rule({s.MOVE: 85, s.LATE: 61, s.HYBM: 80, s.HYBL: 61}, self.rates(12), True, True)['verdict'], 'INDETERMINATE')

    def test_tally(self):
        e = {'cleared': True, 'genuine': True, 'killers': [[5, 'laser'], [9, 'body']], 'window_anatomy': [{'saved': True, 'stock': 1}, {'saved': False, 'stock': 0}],
             'report': {'alive_frames': 2000, 'deaths': 1, 'bombs_used': 4}}
        t = s.tally([e, dict(e, genuine=False)])
        self.assertEqual((t['clears'], t['hits'], t['death_bombs'], t['bombs_before_a_hit'], t['hits_no_bomb_left']), (1, 4, 2, 6, 2))
        self.assertEqual(t['rate'], Fraction(1000 * (4 + 6), 4000))
        self.assertEqual(t['by_killer'], {'body': 2, 'laser': 2})


class WholePath(unittest.TestCase):
    def test_compute_equals_the_raw_recount(self):
        with tempfile.TemporaryDirectory() as tmp:
            m182, man, m185 = write_world(pathlib.Path(tmp))
            corners = s.load_corners(m182, man)
            with mock.patch.object(s, 'committed_model_sha', fake_sha), mock.patch.object(s, 'skill_model_sha', fake_skill_sha):
                r, eps = s.compute(replays=None, out_dir=m185, corners=corners)
                self.assertEqual(len(eps), 768)
                need = s.lowest_clears(eps)
                r2, _ = s.compute(replays={g: {'pass': True} for g in need}, out_dir=m185, corners=corners)
            x = recount('--m182', m182, '--evidence', m185)
            self.assertEqual(x['games'], {w: 192 for w in s.CELLS})
            self.assertEqual(x['clears'], r['clears'])
            self.assertEqual((x['D_M'], x['D_B'], x['interaction']), (r['D_M'], r['D_B'], r['interaction']))
            for w in s.CELLS:
                self.assertAlmostEqual(x['rate'][w], float(r['rate'][w]), places=12)
            self.assertFalse(r['conditions_moves']['lowest_clear_replays'])
            self.assertTrue(r2['conditions_moves']['lowest_clear_replays'])
            self.assertEqual(x['reading'].split()[0], r2['reading'])
            self.assertEqual(sum(v['clears'][s.HYBM] for v in r['by_row'].values()), r['clears'][s.HYBM])

    def test_loaders_refuse_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            m182, man, m185 = write_world(pathlib.Path(tmp))
            f = next((m182 / 'cp2' / 's4l').glob('*/learned/*.json'))
            f.write_text(f.read_text().replace('"cleared": false', '"cleared": true'))
            with self.assertRaises(SystemExit):
                s.load_corners(m182, man)
            m182, man, m185 = write_world(pathlib.Path(tmp) / 'b')
            g = next((m185 / 'cp2' / 's5n').glob('m185_hybl_*/learned/*.m185.json'))
            g.write_text(g.read_text().replace('"skill": "move"', '"skill": "base"'))
            with mock.patch.object(s, 'committed_model_sha', fake_sha), mock.patch.object(s, 'skill_model_sha', fake_skill_sha), self.assertRaises(SystemExit):
                s.load_hybrids(m185)

    def test_raw_recount_reads_the_committed_corners(self):
        """M182's committed CP1 games: 85 v 61 clears and LATE-251's rate 0.5917 (M182's bomb_split.json)."""
        g = runpy.run_path(str(RECOUNT))
        for w, n, rate in (('move', 85, 0.5993), ('base', 61, 0.5917)):
            v = [g['one'](s.M182_CP1, 'm182', w, r, p, sd) for r, (first, _) in g['ROWS'].items() for p in g['P'] for sd in range(first, first + 16)]
            self.assertEqual((len(v), sum(e['clear'] for e in v)), (192, n))
            self.assertAlmostEqual(1000 * sum(e['hits'] + e['before'] for e in v) / sum(e['alive'] for e in v), rate, places=4)


if __name__ == '__main__':
    unittest.main()
