"""Pure tests for M146 (m146_broad_exposure.py training driver, m146_broad_eval.py evaluation driver); no simulator."""
import argparse
import json
import pathlib
import sys
import unittest
from collections import Counter
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m146_broad_exposure as tr  # noqa: E402
import m146_broad_eval as ev  # noqa: E402

m143 = tr.m143


class Training(unittest.TestCase):
    def test_schedule_is_the_brief(self):
        sd = [tr.broad_sd(j) for j in range(126, 144)]
        self.assertEqual(sd[:6], [(3, 4), (5, 2), (2, 4), (4, 4), (2, 3), (3, 3)])
        self.assertEqual(Counter(sd), {x: 3 for x in sd[:6]})
        for j in (125, 144):
            self.assertRaises(ValueError, tr.broad_sd, j)

    def test_wiring_constants(self):
        self.assertEqual((m143.TASK_ID, m143.PREREG_MARK), ('M146', 'M146 preregistration'))
        self.assertEqual(m143.ARMS, ('broad',))
        self.assertEqual(m143.CAPS['broad'], {s: 10_000 for s in (2, 3, 4, 5, 6)})
        self.assertEqual(tr.m139.CAP10_STAGES, (2, 4, 5, 6))
        self.assertEqual(tr.M139_CAP10_STAGES, (4, 5, 6))
        self.assertEqual(m143.JOBS['train'], 'm146-train-20261216')
        self.assertTrue(str(m143.OUT_DIR).endswith('m146_broad_exposure_20261216'))
        self.assertEqual(m143.model_file(48500, 'broad').name, 'cp1_model_phase143.pt')
        self.assertIn('train-broad-48500/m146_broad_of_48500', str(m143.model_file(48500, 'broad')))
        self.assertRaises(ValueError, tr.cand, 48500, 'short')

    def test_blocks(self):
        bl = [(lo, lo + m143.BLOCK_WIDTH143 - 1) for lo in tr.BLOCK146.values()]
        self.assertEqual(bl, [(183000, 183199), (183200, 183399), (183400, 183599)])
        self.assertTrue(all(hi < tr.RESERVED[0] for _, hi in bl))
        self.assertTrue(all(tr.LANE_B146[0] <= lo and hi <= tr.LANE_B146[1] for lo, hi in bl))

    def test_parent_is_lateh_125(self):
        for p in tr.PARENTS:
            self.assertEqual(m143.lateh_model(p)[1], m143.LATEH_SHA[p])

    def test_prereg_gate_ignores_other_tasks(self):
        e = [{'kind': 'experiment_plan', 'intervention': 'M143 preregistration: x', 'event_id': 'a'}]
        self.assertIsNone(m143.prereg_id(e))
        e.append({'kind': 'experiment_plan', 'intervention': 'M146 preregistration: x', 'event_id': 'b'})
        self.assertEqual(m143.prereg_id(e), 'b')

    def good(self):
        it = {'108': {k: True for k in m143.IDENT_KEYS + ('update_stats_identical',)}}
        return {'identity': {'window_at_107': {'ok': True}, 'identity_train': it, 'same_vendor': True},
                'smoke': {'window': {'ok': True}, 'n_phases': 144,
                          'smoke': {tr.smoke_key(*x): {'pass': True} for x in tr.SMOKES}}}

    def test_train_part_rule(self):
        self.assertTrue(tr.train_part_ok(self.good()))
        for f in (lambda r: r['identity']['identity_train']['108'].update(steps_identical=False),
                  lambda r: r['identity']['identity_train']['108'].update(update_stats_identical=False),
                  lambda r: r['identity'].update(same_vendor=False),
                  lambda r: r['identity'].pop('window_at_107'), lambda r: r['smoke'].update(n_phases=126),
                  lambda r: r['smoke']['smoke'].pop('s2d4'), lambda r: r['smoke']['smoke']['s5d2'].update({'pass': False}),
                  lambda r: r['smoke'].update(window={'ok': False})):
            r = self.good()
            f(r)
            self.assertFalse(tr.train_part_ok(r))
        self.assertFalse(tr.checks_passed('/nonexistent'))

    def test_smokes_are_the_never_trained_pairs(self):
        self.assertEqual(set(tr.SMOKES), set(tr.SCHEDULE.values()) - {(3, 3)})
        src = {m143.m139.lateh_sd(j) for j in range(108, 126)} | {m143.m139.late_sd(j) for j in range(90, 108)}
        self.assertFalse(src & set(tr.SMOKES))

    def test_budgets(self):
        self.assertGreaterEqual(tr.CHECKS_STOP['identity'], 8 * 25_088 + 25_088)
        self.assertGreaterEqual(tr.CHECKS_STOP['smoke'], 8 * 25_088 + 5 * tr.SMOKE_STEPS)
        self.assertLess(sum(tr.CHECKS_STOP.values()), 800_000)

    def test_identity_is_like_for_like(self):
        self.assertEqual([tr.vendor_of(x) for x in ('AMD EPYC 7763 64-Core Processor', 'INTEL(R) XEON(R) PLATINUM 8573C',
                                                    'Intel(R) Xeon(R) 6975P-C', 'Neoverse-N1')], ['AMD', 'Intel', 'Intel', None])
        for v, p in tr.IDENTITY_BY_VENDOR.items():
            d = m143.lateh_dir(p)
            self.assertEqual(tr.vendor_of(json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name']), v)
            self.assertEqual(len(tr.update_stats(d / 'train.jsonl', tr.IDENTITY_INDEX)), 49)

    def test_amended_label_rule_is_m143s(self):
        steps = [{'alive': True, 'post_alive': True, 'pre_deaths': 0, 'post_deaths': 0},
                 {'alive': False, 'post_alive': True, 'pre_deaths': 0, 'post_deaths': 0}]
        rec = {'bombs': [{'step': 1, 'bombs_used_delta': 1, 'bombs_before': 3, 'bombs_after': 1, 'alive': [False, True]}]}
        self.assertTrue(m143.amended_label_check([0, 1], rec, steps, True)['ok'])
        self.assertFalse(m143.amended_label_check([1, 0], rec, steps, True)['ok'])



PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M146 preregistration (lane B)'}
ARM5, REF5, REF6 = 'm146_broad143stack_of_48500', 'm139_lateh125stack_of_48500', 'm139_lateh125stack_of_48600'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def data(d, ratio, guard=44, guard_ratio=1, rows=ev.ROWS):
    v = {g: {ev.REF: [10_000] * 96, ev.ARM: [int(10_000 * Fraction(ratio))] * 96} for g in rows}
    c = {g: {ev.REF: 20, ev.ARM: 20} for g in rows}
    c['s2l'][ev.ARM] += d
    if ev.GUARD in rows:
        v[ev.GUARD][ev.ARM] = [int(10_000 * Fraction(guard_ratio))] * 96
        c[ev.GUARD] = {ev.REF: 44, ev.ARM: guard}
    return v, c


class EvalRules(unittest.TestCase):
    def test_cp1(self):
        def f(d, r, guard=44, gr=1, gen=True, integ=True):
            return ev.cp1_rule(*data(d, r, guard, gr), gen, integ)['verdict']
        self.assertEqual([f(18, '1.04'), f(17, '1.2'), f(40, '1.0399'), f(1, 1), f(0, '1.5'), f(40, '0.9999')],
                         ['PASS', 'BORDERLINE', 'BORDERLINE', 'BORDERLINE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual([f(18, '1.04', 36), f(18, '1.04', 35), f(18, '1.04', 36, '0.92'), f(18, '1.04', 36, '0.9199')],
                         ['PASS', 'BORDERLINE', 'PASS', 'BORDERLINE'])
        self.assertEqual([f(18, '1.04', gen=False), f(18, '1.04', integ=False), f(0, 1, integ=False)], ['INTEGRITY_STOP'] * 3)

    def test_guard_is_not_in_d_or_r(self):
        r = ev.cp1_rule(*data(18, '1.04', 96, 2), True)
        self.assertEqual((r['D'], r['R']), (18, Fraction(104, 100)))

    def test_cp2(self):
        def f(d, r, gen=True, rep=True):
            return ev.cp2_rule(*data(d, r, rows=ev.TARGETS), gen, rep)['verdict']
        self.assertEqual([f(16, '1.03'), f(15, '1.2'), f(40, '1.0299'), f(0, '1.2'), f(40, '0.9999'), f(16, '1.03', False),
                          f(16, '1.03', True, False)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED', 'INDETERMINATE', 'INDETERMINATE'])

    def test_row_claims(self):
        c1 = {g: {'ref': x, 'arm': y} for g, x, y in (('s2l', 7, 18), ('s3l', 17, 27), ('s4l', 20, 30), ('s2h', 40, 49), ('s5n', 7, 12))}
        c2 = {g: {'ref': 5, 'arm': 6} for g in ev.TARGETS}
        c2['s3l']['arm'] = 5
        r = {g: x['claim'] for g, x in ev.row_claims(c1, c2).items()}
        self.assertEqual(r, {'s2l': 'BROAD_HOLDS', 's3l': 'NO_CHANGE', 's4l': 'BROAD_HOLDS', 's2h': 'NO_CHANGE', 's5n': 'BROAD_HOLDS'})
        c1['s2l']['arm'] = 17                                      # +10 over REF but only +9 over B89-COMBO's 8
        self.assertEqual(ev.row_claims(c1, c2)['s2l']['claim'], 'NO_CHANGE')


class EvalQueueAndGates(unittest.TestCase):
    def test_queue(self):
        for cp, n in (('cp1', 528), ('cp2', 720)):
            q = ev.run_specs(cp)
            self.assertEqual((len(q), len({(x[0], x[1], x[4]) for x in q})), (n, n))
            sh = [ev.fec.shard_of(q, i, ev.SHARDS[cp]) for i in range(ev.SHARDS[cp])]
            self.assertEqual(sum(len(x) for x in sh), n)
            self.assertEqual(len({ev.shard_worst(cp, i) for i in range(ev.SHARDS[cp])}), 1)
        self.assertEqual({ev.who_of_arm(x[1]) for x in ev.run_specs('cp1')}, {ev.ARM})
        self.assertEqual(Counter(ev.who_of_arm(x[1]) for x in ev.run_specs('cp2')), {ev.ARM: 360, ev.REF: 360})
        self.assertNotIn(ev.GUARD, {x[0] for x in ev.run_specs('cp2')})

    def test_stops(self):
        r = ev.shard_stops('cp1', 2_500_000)
        self.assertTrue(r['ok'] and r['stops'][0] == ev.shard_worst('cp1', 0))
        r = ev.shard_stops('cp2', 8_500_000, {20_000: 11_500, 30_000: 14_000})
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 20_000_000)
        self.assertFalse(ev.shard_stops('cp2', 12_000_000, {20_000: 11_500, 30_000: 14_000})['ok'])

    def test_seeds(self):
        ok = ev.seed_allowed
        cp1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M146 CP1', 'status': 'succeeded',
               'metrics': {'task': 'M146', 'checkpoint': 'CP1', 'cp1_unambiguous': True}}
        bad = dict(cp1, status='review_required', metrics=dict(cp1['metrics'], cp1_unambiguous=False))
        am = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M146 Amendment A', 'parent_ids': ['T-2']}
        self.assertTrue(ok(ns(ARM5, 2, 4, 180000), [PRE]))
        self.assertFalse(ok(ns(ARM5, 2, 4, 180000), []))
        self.assertFalse(ok(ns(REF5, 2, 4, 180000), [PRE]))                 # REF is committed at CP1
        self.assertTrue(ok(ns(ARM5, 3, 3, 169200), [PRE]))
        self.assertFalse(ok(ns(ARM5, 2, 4, 184000), [PRE]))
        self.assertFalse(ok(ns(ARM5, 2, 4, 184000), [PRE, bad]))
        for w in (ARM5, REF5):
            self.assertTrue(ok(ns(w, 2, 4, 184000), [PRE, cp1]))
            self.assertTrue(ok(ns(w, 5, 2, 184423), [PRE, bad, am]))
        self.assertFalse(ok(ns(ARM5, 2, 4, 184024), [PRE, cp1]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 184000), [PRE, cp1]))            # the guard has no CP2 seeds
        for x in (42152, 43000, 43099):
            self.assertFalse(ok(ns(ARM5, 2, 4, x), [PRE, cp1]))
        self.assertTrue(ok(ns(REF6, 2, 4, 180000, identity=True), []))
        self.assertTrue(ok(ns(REF6, 5, 2, 183991, check=True), []))
        self.assertFalse(ok(ns(REF6, 2, 4, 183991, check=True), []))

    def test_seed_design_matches_the_brief(self):
        self.assertEqual({g: (x[0], x[-1], len(x)) for g, x in ev.SEEDS2.items()},
                         {'s2l': (184000, 184023, 24), 's3l': (184100, 184123, 24), 's4l': (184200, 184223, 24),
                          's2h': (184300, 184323, 24), 's5n': (184400, 184423, 24)})
        self.assertEqual({g: ev.STAGES[g][:3] for g in ev.ROWS},
                         {'s2l': (2, 4, 20_000), 's3l': (3, 4, 20_000), 's4l': (4, 4, 20_000), 's2h': (2, 3, 20_000),
                          's5n': (5, 2, 30_000), 's3h': (3, 3, 20_000)})
        new = {x for s in ev.SEEDS2.values() for x in s} | set(ev.PIPE.values())
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in ev.USED))
        self.assertTrue(all(tr.RESERVED[0] <= x <= tr.RESERVED[1] for x in new))

    def test_binding(self):
        ev.e9.bind()
        self.assertEqual((ev.m112.TASK_ID, ev.m112.ME, ev.m112.OUT_DIR), ('M146', ev.ME, ev.OUT_DIR))
        self.assertIs(ev.m112.seed_allowed, ev.seed_allowed)
        self.assertEqual({ev.committed_model_sha(ev.cand(p, ev.REF)) for p in ev.PARENTS}, set(ev.m144.LATEH_SHA.values()))

if __name__ == '__main__':
    unittest.main()
