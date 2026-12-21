"""Tests for M183's training driver and checkpoint report (m183_long_round.py, m183_report.py); no simulator. The wiring of both bases is checked in own processes."""
import json
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m183_long_round as t  # noqa: E402

LATE = {48500: '90c42d53da18b2c448f15aac9b8fd1ccdc5885c8eb96afd59c40760f747f30cd', 48600: 'badab42d1d48579aab3daf7f375078bb38a96cc41494eae84e1ef9612b8fb82b',
        48700: '00c0880d50e118e4ceb597a8174687129544a79fbc886ee85cdf2015bcf7cdfc'}
M179 = t.RESULTS / 'm179-train-20261221'
WIRE = '''
import json, sys
sys.path.insert(0, {here!r})
import m183_long_round as t
t.configure({base!r}, {sha!r}); t._CFG['round'] = {rnd!r}
if {base!r} == 'safem251': t.m175()
d = t.rebind183(old_block={old!r}); d = t.rebind183(old_block={old!r})
m75 = t.m143.bind().apply87(); m75 = t.m143.bind().apply87()
print(json.dumps(dict(idx=[t.m143.START, t.m143.LO, t.m143.HI], n=m75.m61.N_PHASES, cap={{str(k): v for k, v in m75.m61.TRAIN_CAP.items()}}, blocks=[list(m75.m61.block_of(p)) for p in t.PARENTS],
    audit=t.m157.AUDIT[48600], start157=t.m157.START, stages=m75.m61.STAGE_OF_PHASE[-36:], me=t.m143.ME[2:],
    src=[str(d.labels_source174(48600, i)).split('results/')[-1].split('/')[0] for i in ((150, 200, 230) if {rnd!r} == 'm183' else (150, 200))])))
'''


def wire(base, rnd, old):
    sha = LATE if base == 'late251' else {p: 'x' for p in t.PARENTS}
    r = subprocess.run([sys.executable, '-c', WIRE.format(here=str(HERE), base=base, sha=sha, rnd=rnd, old=old)], capture_output=True, text=True, cwd=HERE)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.splitlines()[-1])


class Rules(unittest.TestCase):
    def test_base_rule(self):
        self.assertEqual([t.base_rule(*x) for x in (('SUPPORTED', 0, True), ('SUPPORTED', 5, False), ('SUPPORTED', -1, True), ('INDETERMINATE', 9, True), ('FALSIFIED', 9, True),
                                                    ('SUPPORTED', -1, False), ('INDETERMINATE', 0, False))],
                         ['safem251', 'safem251', 'late251', 'late251', 'late251', None, None])

    def test_blocks_and_budget(self):
        self.assertTrue(t.block_ok(t.BLOCK183, t.WIDTH183))
        self.assertEqual((min(t.BLOCK183.values()), max(t.BLOCK183.values()) + t.WIDTH183 - 1), (190000, 190599))
        for bad in ({1: 189900}, {1: 190500}, {1: 200000}, {1: 190000, 2: 190100}):
            self.assertFalse(t.block_ok(bad, 200), bad)
        self.assertEqual((t.HI - t.LO + 1, (t.LO - 1) % 12, t.AUDIT), (36, 11, {48500: 255, 48600: 259, 48700: 260}))
        self.assertEqual(sum(t.CHECKS_STOP.values()), 476_672)
        self.assertEqual((t.seg_stop(end=287), t.seg_stop(end=269), t.seg_stop(269, 287)), (1_104_000, 652_416, 652_416))

    def test_window_caps(self):
        w = {str(i): {'stage': 6, 'max_frames': 40_000} for i in range(244, 252)}
        self.assertTrue(t.window_caps_ok(w))
        self.assertTrue(t.window_caps_ok({'215': {'stage': 6, 'max_frames': 10_000}, '216': {'stage': 3, 'max_frames': 10_000}}))
        self.assertFalse(t.window_caps_ok({**w, '244': {'stage': 6, 'max_frames': 10_000}}))
        self.assertFalse(t.window_caps_ok({}))

    def test_weights_only_in_the_last_cycle(self):
        self.assertEqual([j for j in range(252, 288) if t.saves_weights(j, False)], list(range(276, 288)))
        self.assertTrue(t.saves_weights(252, True))

    def test_amendment(self):
        e = {'event_id': 'T', 'kind': 'experiment_plan', 'intervention': 'M183 preregistration (x)', 'metrics': {'continue': {'48500': {'k': 269, 'hard_stop': 652_416, 'from_job': 'one'}}}}
        w = dict(e, event_id='W', intervention='M183 Amendment W1', metrics={'continue': {'48600': [{'k': 280, 'hard_stop': 5, 'from_job': 'one'}]}})
        got = [(t.amendment([e, w], p, k, j) or {}).get('event_id') for p, k, j in ((48500, 269, 'one'), (48500, 269, 'two'), (48500, 268, 'one'), (48600, 280, 'one'), (48700, 280, 'one'))]
        self.assertEqual(got, ['T', None, None, 'W', None])
        self.assertIsNone(t.amendment([dict(e, intervention='M180 Amendment')], 48500, 269, 'one'))

    def test_part_ok(self):
        s = {'records_ok': True, 'weights_are_the_model': True, 'longest_episode': 20_000}
        r = {'part': 'round', 'window_ok': True, 'window_caps': True, 'start_ok': True, 'smoke': {'s3h': dict(s, longest_episode=9), 's6e': s}}
        self.assertTrue(t.part_ok(r))
        i = dict(r, part='identity', smoke={'s6e': s}, equal_to_x={'a': True})
        self.assertTrue(t.part_ok(i))
        for bad in (dict(r, window_caps=False), dict(r, start_ok=False), dict(r, smoke={'s6e': s}), dict(r, smoke={'s3h': s, 's6e': dict(s, longest_episode=10_000)}),
                    dict(i, equal_to_x={'a': False}), dict(i, equal_to_x={}), dict(i, smoke={'s6e': dict(s, weights_are_the_model=False)})):
            self.assertFalse(t.part_ok(bad), bad)

    def test_seed_scan_excuses_only_counters(self):
        import tempfile
        self.assertTrue(t.only_scan_counters({'a': [{'seed_integers_scanned': 7}]}, 7))
        for o in ({'seed_integers_scanned': 7, 'seed': 7}, {'seeds': [7]}, {'seed_integers_scanned': 8}):
            self.assertFalse(t.only_scan_counters(o, 7), o)
        x = {'n_block_value_hits': 1, 'block_value_hits': [['f.json', 7]], 'ledger_seed_key_hits': [], 'ledger_text_hits': [], 'used_overlaps': [], 'in_lane_block': True, 'free': False}
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / 'f.json'
            f.write_text(json.dumps({'seed_integers_scanned': 7}))
            r = t.excuse_counters(x, pathlib.Path(d))
            self.assertEqual((r['free'], r['free_strict'], r['excused_scan_counters']), (True, False, [['f.json', 7]]))
            for bad in ({'n_block_value_hits': 2}, {'ledger_text_hits': [['T', 7]]}, {'used_overlaps': [[1, 9]]}, {'in_lane_block': False}):
                self.assertFalse(t.excuse_counters(dict(x, **bad), pathlib.Path(d))['free'], bad)
            f.write_text(json.dumps({'seed': 7}))
            self.assertFalse(t.excuse_counters(x, pathlib.Path(d))['free'])

    def test_continuation_module(self):
        """Window of a wall stop: X's indices up to 251, this chain's after; the planned second segment's window is all this chain's."""
        r = subprocess.run([sys.executable, '-c', f'import sys, json; sys.path.insert(0, {str(HERE)!r})\nimport m183_long_round as t\nmc = t.continuation()\n'
                                                  'print(json.dumps([mc.window_sources(254), mc.window_sources(269), mc.needed(269), mc.m175().cand(48600)]))'],
                           capture_output=True, text=True, cwd=HERE)
        a, b, n, c = json.loads(r.stdout.splitlines()[-1])
        self.assertEqual(a, [[i, 'safe215' if i <= 251 else 'chain'] for i in range(247, 255)])
        self.assertEqual({x[1] for x in b}, {'chain'})
        self.assertEqual((n, c), (200_704 + 18 * 25_088, 'm183_safe_of_48600'))


class Wiring(unittest.TestCase):
    CAPS = {'1': 20_000, '2': 10_000, '3': 10_000, '4': 20_000, '5': 30_000, '6': 40_000}

    def test_round(self):
        new = [[190000, 190199], [190200, 190399], [190400, 190599]]
        for base, blk in (('late251', 189356), ('safem251', 173288)):
            a, b = wire(base, 'm183', False), wire(base, 'm183', True)
            self.assertEqual((a['idx'], a['n'], a['cap'], a['blocks'], a['audit'], a['start157'], a['me']), ([251, 252, 287], 288, self.CAPS, new, 259, 251, []))
            self.assertEqual((b['idx'], b['cap'], b['blocks']), ([251, 252, 287], self.CAPS, [[blk + 200 * i, blk + 200 * i + 199] for i in range(3)]))
            self.assertEqual(a['stages'], [3, 5, 4, 3, 6, 2, 3, 5, 4, 2, 6, 4] * 3)
            self.assertEqual(a['src'][-1], t.BASES[base]['jobs'][0])

    def test_round_x_is_the_bases_own(self):
        for base in t.BASES:
            a, b = wire(base, 'x', False), wire(base, 'x', True)
            self.assertEqual((a['idx'], a['n'], a['cap'], a['audit'], a['me']), ([215, 216, 251], 252, self.CAPS, 223, ['--round', 'x']))
            self.assertEqual((b['cap'], b['blocks']), ({**{k: 10_000 for k in '23456'}, '1': 20_000}, [[176000, 176799], [176800, 177599], [177600, 178399]]))
            self.assertEqual(a['src'], ['m153-train-20261216', 'm169-train-20261218'])


REPORT = '''
import json, sys
sys.path.insert(0, {here!r})
import m183_long_round as t
import m183_report as r
t.configure('late251', {sha!r}); t._CFG['round'] = 'x'
d = t.rebind183()
t.LO, t.START, t.HI = 216, 215, 251                              # M179's own chain read as if it were this round's
t.BLOCK183, t.cand = dict(t.X()['block']), (lambda p, arm='safe': f'm179_safe_of_{{p}}')
out = {{}}
for p in (48500, 48600):
    x, st = r.lineage(d, p, 251, jobs=['m179-train-20261221'])
    out[p] = dict(c=x['conditions'], failed=x['failed_phases'], strict=x['strict_labels_ok'], held=x['held_key']['held_key_labels'], n=len(st), late=st[244]['late'])
print(json.dumps(out))
'''


class Report(unittest.TestCase):
    def test_pure(self):
        import m183_report as r
        x = {252: {'labels': False, 'cap': True}, 253: {'labels': True, 'cap': False}}
        self.assertEqual(r.held_labels_ok(x, {'ok': True}), {252: {'labels': True, 'cap': True}, 253: {'labels': True, 'cap': False}})
        self.assertEqual(r.held_labels_ok(x, {'ok': False}), x)

    @unittest.skipUnless((M179 / 'train-safe-48500').exists(), 'needs the committed M179 chains')
    def test_lineage_on_m179(self):
        """M179's two committed chains: every phase holds; 48500 fails the strict label check and passes by the held-key rule; only this task's own additions are missing."""
        q = subprocess.run([sys.executable, '-c', REPORT.format(here=str(HERE), sha=LATE)], capture_output=True, text=True, cwd=HERE)
        self.assertEqual(q.returncode, 0, q.stderr[-2000:])
        o = json.loads(q.stdout.splitlines()[-1])
        for p, strict, held in (('48500', False, 6), ('48600', True, 0)):
            self.assertEqual((o[p]['strict'], o[p]['held'], o[p]['n'], o[p]['failed']), (strict, held, 36, {}))
            self.assertEqual(sorted(k for k, v in o[p]['c'].items() if not v), ['first_parent', 'saved_weights', 'window_caps'])      # parent there = SAFE-215


if __name__ == '__main__':
    unittest.main()
