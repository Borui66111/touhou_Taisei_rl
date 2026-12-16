"""Pure tests for M149 (m149_long_scale.py training driver, m149_scale_eval.py evaluation driver); no simulator."""
import argparse
import json
import pathlib
import subprocess
import sys
import unittest
from collections import Counter
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m149_long_scale as tr  # noqa: E402
import m149_scale_eval as ev  # noqa: E402

m143 = tr.m143


def wired(seg, code):
    """Run `code` in a fresh process with segment `seg` wired (the wiring is per process and must not leak into other tests)."""
    r = subprocess.run([sys.executable, '-c', f'import sys, json; sys.path.insert(0, {str(HERE)!r}); import m149_long_scale as tr; '
                        f'm143 = tr.wire({seg}); ' + code], capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


class Training(unittest.TestCase):
    def test_schedule_is_the_brief(self):
        sd = [tr.scale_sd(j) for j in range(144, 216)]
        self.assertEqual(sd[:12], [(3, 3), (5, 1), (4, 3), (3, 4), (6, 1), (2, 3), (3, 3), (5, 2), (4, 4), (2, 4), (6, 1), (4, 3)])
        self.assertEqual(sd, sd[:12] * 6)
        self.assertEqual(Counter(sd[:36]), {(3, 3): 6, (4, 3): 6, (6, 1): 6, (5, 1): 3, (3, 4): 3, (2, 3): 3, (5, 2): 3, (4, 4): 3, (2, 4): 3})
        for j in (143, 216):
            self.assertRaises(ValueError, tr.scale_sd, j)

    def test_segments_and_windows(self):
        self.assertEqual([tr.segment_of(j) for j in (144, 179, 180, 215)], [1, 1, 2, 2])
        self.assertEqual([tr.segment_of_window(j) for j in (136, 143, 172, 179)], [1, 1, 2, 2])
        for j in (135, 144, 171, 180):
            self.assertRaises(ValueError, tr.segment_of_window, j)

    def test_chain_schedule_matches_the_committed_short_phases(self):
        for p in tr.PARENTS:
            for j in range(126, 144):
                s = json.loads((tr.short_dir(p) / 'skill' / f'phase{j}.json').read_text())
                self.assertEqual((s['stage'], s['difficulty'], s['max_frames']), (*tr.chain_sd(j), 10_000))

    def test_every_trained_pair_was_trained_before(self):
        seen = {tr.chain_sd(j) for j in range(126, 144)} | {(3, 4), (5, 2), (2, 4), (4, 4), (2, 3)}       # M143 SHORT, M146
        self.assertEqual(set(tr.SCHEDULE.values()) - seen, set())

    def test_import_does_not_rebind_m143(self):
        self.assertEqual((m143.TASK_ID, m143.START, m143.LO, m143.HI, m143.ARMS), ('M143', 125, 126, 143, ('short', 'long')))
        self.assertEqual(m143.JOBS['train'], 'm143-train-20261215')

    def test_wiring(self):
        for seg, (a, b, c) in tr.SEGMENTS.items():
            r = wired(seg, 'print(json.dumps([m143.TASK_ID, m143.PREREG_MARK, m143.START, m143.LO, m143.HI, m143.N_PHASES143, m143.ARMS, '
                           'm143.JOBS["train"], list(m143.m139.CAP10_STAGES), m143.BLOCK_WIDTH143, m143.BLOCK143["48500"] if "48500" '
                           'in m143.BLOCK143 else m143.BLOCK143[48500], m143.m143_sd(m143.LO)]))')
            self.assertEqual(r, ['M149', 'M149 preregistration', a, b, c, 216, ['scale'], tr.JOBS[seg], [2, 4, 5, 6], 800, 176000, [3, 3]])

    def test_blocks(self):
        bl = [(lo, lo + tr.BLOCK_WIDTH149 - 1) for lo in tr.BLOCK149.values()]
        self.assertEqual(bl, [(176000, 176799), (176800, 177599), (177600, 178399)])
        self.assertTrue(all(hi < lo or b > hi2 for lo, hi2 in tr.RESERVED for b, hi in bl))

    def test_parent_is_short_143(self):
        for p in tr.PARENTS:
            self.assertEqual(tr.parent_model(p, 1)[1], tr.SHORT_SHA[p])
        self.assertEqual(tr.model_file(48500, 1).name, 'cp1_model_phase179.pt')
        self.assertEqual(tr.model_file(48500, 2).name, 'cp1_model_phase215.pt')
        self.assertIn('m149-seg1-20261216/train-scale-48500/m149_scale_of_48500', str(tr.model_file(48500, 1)))

    def test_label_sources(self):
        for i in (72, 90, 108, 126, 143):
            self.assertTrue((tr.labels_source(48500, i) / 'labels' / f'phase{i}.npz').exists())
        self.assertIn('m143_short_of_48500', str(tr.labels_source(48500, 126)))
        self.assertIn('m149_scale_of_48500', str(tr.labels_source(48500, 144)))

    def good(self):
        it = {'126': {k: True for k in m143.IDENT_KEYS + ('update_stats_identical',)}}
        return {'identity': {'window': {'ok': True}, 'identity_train': it, 'same_vendor': True},
                'window': {'window': {'ok': True}, 'n_phases': 216, 'smoke': {'pass': True}}}

    def test_train_part_rule(self):
        self.assertTrue(tr.train_part_ok(self.good()))
        for f in (lambda r: r['identity']['identity_train']['126'].update(steps_identical=False),
                  lambda r: r['identity']['identity_train']['126'].update(update_stats_identical=False),
                  lambda r: r['identity'].update(same_vendor=False), lambda r: r['identity'].pop('window'),
                  lambda r: r['window'].update(n_phases=144), lambda r: r['window'].update(window={'ok': False}),
                  lambda r: r['window'].update(smoke={'pass': False}), lambda r: r['identity'].update(identity_train={})):
            r = self.good()
            f(r)
            self.assertFalse(tr.train_part_ok(r))
        self.assertFalse(tr.checks_passed('/nonexistent'))
        self.assertFalse(tr.segment1_passed('/nonexistent'))

    def test_identity_is_like_for_like(self):
        for v, p in tr.IDENTITY_BY_VENDOR.items():
            d = tr.short_dir(p)
            self.assertEqual(tr.vendor_of(json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name']), v)
            self.assertEqual(len(tr.update_stats(d / 'train.jsonl', tr.IDENTITY_INDEX)), 49)

    def test_budgets(self):
        self.assertGreaterEqual(tr.TRAIN_JOB_STOP, 8 * 25_088 + 36 * 25_088)
        self.assertLessEqual(sum(tr.CHECKS_STOP.values()) + ev.CHECKS_LIMIT, 600_000)


PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M149 preregistration (lane A)'}
ARM5, REF6 = 'm149_scale179stack_of_48500', 'm145_short143stack_of_48600'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def data(d, ratio, rows):
    v = {g: {ev.REF: [10_000] * 96, ev.ARM: [int(10_000 * Fraction(ratio))] * 96} for g in rows}
    c = {g: {ev.REF: 20, ev.ARM: 20} for g in rows}
    c['s3h'][ev.ARM] += d
    return v, c


class Evaluation(unittest.TestCase):
    def test_cp1(self):
        def f(d, r, gen=True, integ=True):
            return ev.cp1_rule(*data(d, r, ev.ROWS), gen, integ)['verdict']
        self.assertEqual([f(8, '1.02'), f(7, '1.2'), f(30, '1.0199'), f(-7, '0.97'), f(-8, '1.2'), f(30, '0.9699')],
                         ['PASS', 'BORDERLINE', 'BORDERLINE', 'BORDERLINE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual([f(8, '1.02', gen=False), f(8, '1.02', integ=False), f(-9, 1, integ=False)], ['INTEGRITY_STOP'] * 3)
        self.assertFalse(ev.cp1_rule(*data(30, '1.2', ev.ROWS), True)['opens_cp2'])

    def test_cp2(self):
        def f(d, r, gen=True, rep=True):
            return ev.cp2_rule(*data(d, r, ev.CP2_ROWS), gen, rep)['verdict']
        self.assertEqual([f(18, '1.03'), f(17, '1.2'), f(40, '1.0299'), f(0, '1.2'), f(40, '0.9999'), f(18, '1.03', False),
                          f(18, '1.03', True, False)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED', 'INDETERMINATE', 'INDETERMINATE'])
        v, c = data(0, 1, ev.CP2_ROWS)
        for n, o in ((2, 'NOT_SUPPORTED'), (3, 'SUPPORTED')):
            c['s6e'][ev.ARM] = n
            self.assertEqual(ev.cp2_rule(v, c, True, True)['s6e_first_capability']['verdict'], o)

    def test_cp2_design(self):
        s = [x for g in ev.CP2_ROWS for x in ev.CP2_SEEDS[g]]
        self.assertEqual((len(s), len(set(s)), min(s), max(s), 3 * len(s)), (144, 144, 179000, 179815, 432))
        self.assertNotIn(179331, s)

    def test_queue(self):
        q = ev.run_specs()
        self.assertEqual((len(q), len({(x[0], x[1], x[4]) for x in q})), (288, 288))
        sh = [ev.fec.shard_of(q, i, ev.SHARDS) for i in range(ev.SHARDS)]
        self.assertEqual({len(x) for x in sh}, {32})
        self.assertEqual({ev.shard_worst(i) for i in range(ev.SHARDS)}, {640_480})
        self.assertTrue(all(len({x[0] for x in y}) == 3 and len({x[1] for x in y}) == 3 for y in sh))
        self.assertTrue(ev.shard_stops(7_200_000)['ok'])
        self.assertFalse(ev.shard_stops(24_000_000)['ok'])

    def test_seeds(self):
        ok = ev.seed_allowed
        self.assertTrue(ok(ns(ARM5, 3, 3, 169200), [PRE]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 169200), []))
        self.assertFalse(ok(ns(REF6, 3, 3, 169200), [PRE]))                 # REF is committed (M145)
        self.assertFalse(ok(ns(ARM5, 3, 3, 180200), [PRE]))                 # wrong row
        self.assertFalse(ok(ns(ARM5, 4, 2, 168000), [PRE]))                 # S4N is not a CP1 row
        for x in (42152, 43000, 43048, 43099, 179000, 176000):
            self.assertFalse(ok(ns(ARM5, 3, 3, x), [PRE]))
        self.assertTrue(ok(ns(REF6, 3, 3, 169200, identity=True), []))
        self.assertTrue(ok(ns(REF6, 3, 4, 175910, check=True), []))
        self.assertFalse(ok(ns(ARM5, 3, 4, 175910, check=True), []))

    def test_binding_and_ref_gate(self):
        ev.e9.bind()
        self.assertEqual((ev.m112.TASK_ID, ev.m112.ME, ev.m112.OUT_DIR), ('M149', ev.ME, ev.OUT_DIR))
        self.assertIs(ev.m112.seed_allowed, ev.seed_allowed)
        self.assertEqual({ev.committed_model_sha(ev.cand(p, ev.REF)) for p in ev.PARENTS}, set(tr.SHORT_SHA.values()))


if __name__ == '__main__':
    unittest.main()
