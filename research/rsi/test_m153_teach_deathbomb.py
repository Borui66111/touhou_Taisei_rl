"""Pure tests for M153 (m153_teach_deathbomb.py training driver, m153_learned_eval.py evaluation driver); no simulator."""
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
import m153_learned_eval as ev  # noqa: E402
import m153_teach_deathbomb as tr  # noqa: E402


def wired(code):
    """Fresh process: the wiring is per process and must not leak into other tests."""
    r = subprocess.run([sys.executable, '-c', f'import sys, json; sys.path.insert(0, {str(HERE)!r}); import m153_teach_deathbomb as tr; '
                        'm143 = tr.wire(); ' + code], capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def phase(n=40):
    """A phase with one saved hit at decision 10 (stock 3) and one hit without stock at 30."""
    steps = [{'post_alive': True, 'pre_deaths': 0, 'post_deaths': 0} for _ in range(n)]
    labels, masks = [0] * n, [[1, 1, 0]] * n
    labels[11] = 1
    bomb = {'life_losses': [{'step': 10, 'stock_before': 3}, {'step': 30, 'stock_before': 0}],
            'bombs': [{'step': 11, 'alive': [False, True], 'bombs_before': 3, 'bombs_after': 1, 'bombs_used_delta': 1}]}
    rec = {'enabled': True, 'decisions': n, 'requests': [11], 'logprob': [[11, -2.5, -2.50001, 1]], 'p_bomb': [[11, 0.1]],
           'window': [[11, 12, 3, 1, 0, 1]] + [[31 + k, 12 - k, 0, 0, 0, 0] for k in range(5)]}
    return rec, bomb, labels, masks, steps


class Training(unittest.TestCase):
    def test_rule_is_m150s(self):
        src = (HERE / 'm150_death_bomb.py').read_text()
        self.assertIn('return (not bool(alive)) and float(death_timer) > 0 and bool(bomb_allowed) and not bool(pending)', src)
        f = tr.db_rule
        self.assertTrue(f(0, 0.1, True, False))
        for x in ((1, 0.1, True, False), (0, 0.0, True, False), (0, 0.1, False, False), (0, 0.1, True, True)):
            self.assertFalse(f(*x))

    def test_wiring_is_m149_segment_1(self):
        r = wired('print(json.dumps([m143.TASK_ID, m143.PREREG_MARK, m143.START, m143.LO, m143.HI, m143.ARMS, m143.JOBS["train"], '
                  'm143.CAPS["dbt"][3], m143.BLOCK143[48500], m143.BLOCK_WIDTH143, [list(m143.m143_sd(j)) for j in range(144, 156)], '
                  'm143.cand(48500, "dbt"), m143.ME[-1][-23:], m143.TRAIN_DECISIONS, [tr.m149.parent_model(p, 1)[1] == tr.m149.SHORT_SHA[p] '
                  'for p in tr.PARENTS], str(tr.CTRL_DIR[48500])[-46:]]))')
        self.assertEqual(r[:10], ['M153', 'M153 preregistration', 143, 144, 179, ['dbt'], 'm153-train-20261216', 10_000, 176000, 800])
        self.assertEqual(r[10], [[3, 3], [5, 1], [4, 3], [3, 4], [6, 1], [2, 3], [3, 3], [5, 2], [4, 4], [2, 4], [6, 1], [4, 3]])
        self.assertEqual(r[11:], ['m153_dbt_of_48500', 'm153_teach_deathbomb.py', 903_168, [True] * 3,
                                  'm149-seg1-20261216/train-scale-48500/m149_scale_of_48500'[-46:]])

    def test_import_does_not_rebind(self):
        self.assertEqual((tr.m149.TASK_ID, tr.m149.SCALE, tr.m143.TASK_ID), ('M149', 'scale', 'M143'))

    def test_control_models(self):
        for p in tr.PARENTS:
            self.assertEqual(tr.m149._gated_sha(tr.CTRL_DIR[p] / 'cp1_model_phase179.pt', 179), tr.CTRL_SHA[p])

    def test_identity_is_like_for_like(self):
        for v, p in tr.IDENTITY_BY_VENDOR.items():
            m = json.loads((tr.CTRL_DIR[p].parent / 'runner_job.json').read_text())['cpu']['model_name']
            self.assertEqual(tr.m149.vendor_of(m), v)

    def test_db_phase_check(self):
        self.assertTrue(tr.db_phase_check(*phase(), True)['ok'])

        def bad(f, enabled=True):
            x = phase()
            f(x)
            return tr.db_phase_check(*x, enabled)['ok']
        self.assertFalse(bad(lambda x: x[1]['bombs'][0].update(bombs_used_delta=0)))                        # refused
        self.assertFalse(bad(lambda x: x[4][11].update(post_deaths=1)))                                      # a death was counted
        self.assertFalse(bad(lambda x: x[2].__setitem__(11, 0)))                                             # not labelled
        self.assertFalse(bad(lambda x: x[0].update(requests=[])))                                            # a window decision was skipped
        self.assertFalse(bad(lambda x: x[0].update(logprob=[[11, -2.5, -0.1, 1]])))                          # log-prob of another action
        self.assertFalse(bad(lambda x: x[0].update(logprob=[[11, -2.5, -2.5, 0]])))                          # executed skill not stored
        self.assertFalse(bad(lambda x: x[0].update(decisions=39)))
        off = phase()
        off[0].update(enabled=False, logprob=[[11, -0.1, -0.1, 0]])
        off[1]['bombs'].clear()
        off[2][11] = 0
        self.assertTrue(tr.db_phase_check(*off, False)['ok'])
        self.assertFalse(tr.db_phase_check(*off, True)['ok'])

    def test_hits_and_prefix(self):
        self.assertEqual(tr.hits_of(phase()[1]), [(10, 3, True), (30, 0, False)])
        a, b = list(range(10)), list(range(6)) + [9] * 4
        self.assertTrue(tr.common_prefix(a, b, 6))
        self.assertFalse(tr.common_prefix(a, b, 7))
        self.assertFalse(tr.common_prefix(a, b, None))
        self.assertTrue(tr.common_prefix(a, a, None))

    def test_train_part_rule(self):
        def good():
            return {'window': {'ok': True}, 'same_vendor': True, 'smoke': {'pass': True, 'db': {'accepted': 1}}, 'identity_train': {
                '144': {k: True for k in tr.m143.IDENT_KEYS + ('update_stats_identical', 'db_record_ok')}}}
        self.assertTrue(tr.train_part_ok(good()))
        for f in (lambda r: r['smoke']['db'].update(accepted=0), lambda r: r.update(same_vendor=False), lambda r: r.update(window={}),
                  lambda r: r['identity_train']['144'].update(update_stats_identical=False), lambda r: r.update(identity_train={})):
            r = good()
            f(r)
            self.assertFalse(tr.train_part_ok(r))
        self.assertFalse(tr.checks_passed('/nonexistent'))


PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M153 preregistration (lane B)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M153 CP1 (x)',
       'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}


def data(d, ratio, n=24):
    v = {g: {ev.REF: [10_000] * n, ev.ARM: [int(10_000 * Fraction(ratio))] * n} for g in ev.ROWS}
    c = {g: {ev.REF: 4, ev.ARM: 4} for g in ev.ROWS}
    c['s3e'][ev.ARM] += d
    return v, c


class Evaluation(unittest.TestCase):
    def test_design_is_the_brief(self):
        self.assertEqual(ev.SD, {'s1h': (1, 3), 's2h': (2, 3), 's3e': (3, 1), 's3n': (3, 2), 's3h': (3, 3)})
        self.assertEqual([(s[0], s[-1], len(s)) for s in ev.SEEDS['cp1'].values()],
                         [(b, b + 7, 8) for b in (187000, 187100, 187200, 187300, 187400)])
        self.assertEqual([(s[0], s[-1], len(s)) for s in ev.SEEDS['cp2'].values()],
                         [(b, b + 15, 16) for b in (187020, 187120, 187220, 187320, 187420)])
        self.assertEqual([len(ev.run_specs(c)) for c in ('cp1', 'cp2')], [240, 480])
        self.assertTrue(all(187990 <= s <= 187999 for s in ev.PIPE.values()))

    def test_specs_cover_every_pair_once(self):
        for cp in ('cp1', 'cp2'):
            s = [x for i in range(ev.SHARDS[cp]) for x in ev.fec.shard_of(ev.run_specs(cp), i, ev.SHARDS[cp])]
            self.assertEqual(Counter(x[:5] for x in s), Counter({(g, ev.cand(p, w), *ev.SD[g], k): 1 for g in ev.ROWS for w in ev.WHO
                                                                 for p in ev.PARENTS for k in ev.SEEDS[cp][g]}))
            self.assertLessEqual(max(ev.shard_worst(cp, i) for i in range(ev.SHARDS[cp])), 40 * 20_015)

    def test_cp1(self):
        def f(d, r, gen=True):
            return ev.cp1_rule(*data(d, r), gen)['verdict']
        self.assertEqual([f(12, '1.08'), f(11, '1.2'), f(12, '1.0799'), f(3, '1.02'), f(2, '1.5'), f(40, '1.0199'), f(12, '1.08', False)],
                         ['PASS', 'BORDERLINE', 'BORDERLINE', 'BORDERLINE', 'FALSIFIED', 'FALSIFIED', 'INTEGRITY_STOP'])

    def test_cp2(self):
        def f(d, r, gen=True, rep=True):
            return ev.cp2_rule(*data(d, r, 48), gen, rep)
        self.assertEqual([f(24, '1.08')['verdict'], f(23, '1.2')['verdict'], f(60, '1.0799')['verdict'], f(5, '1.5')['verdict'],
                          f(60, '1.0199')['verdict'], f(24, '1.08', False)['verdict'], f(24, '1.08', True, False)['verdict']],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED', 'INDETERMINATE', 'INDETERMINATE'])
        self.assertEqual(f(24, '1.08')['row_claims'], {'s1h': False, 's2h': False, 's3e': True, 's3n': False, 's3h': False})

    def test_gates(self):
        a, b, sh = ev.cand(48500, ev.ARM), ev.cand(48500, ev.REF), ev.cand(48600, 'short143')
        self.assertFalse(ev.seed_allowed(a, 's1h', 187000, 'run', []))
        self.assertTrue(ev.seed_allowed(a, 's1h', 187000, 'run', [PRE]))
        self.assertTrue(ev.seed_allowed(b, 's3h', 187407, 'run', [PRE]))
        self.assertFalse(ev.seed_allowed(a, 's1h', 187100, 'run', [PRE]))                                   # another row's seed
        self.assertFalse(ev.seed_allowed(a, 's1h', 187020, 'run', [PRE]))                                   # CP2 closed
        self.assertTrue(ev.seed_allowed(a, 's1h', 187020, 'run', [PRE, CP1]))
        self.assertFalse(ev.seed_allowed(a, 's1h', 43000, 'run', [PRE, CP1]))
        self.assertFalse(ev.seed_allowed(a, 's1h', 42152, 'run', [PRE, CP1]))
        self.assertFalse(ev.seed_allowed(sh, 's1h', 187000, 'run', [PRE]))
        self.assertTrue(ev.seed_allowed(sh, 's1h', 187990, 'pipeline', []))
        self.assertFalse(ev.seed_allowed(a, 's1h', 187990, 'pipeline', []))
        self.assertTrue(ev.seed_allowed(ev.IDENT_CAND, 's3e', 136800, 'identity', []))
        self.assertFalse(ev.seed_allowed(ev.IDENT_CAND, 's3e', 136801, 'identity', []))
        self.assertRaises(ValueError, ev.parse, 'm150_db_short143_of_48500')

    def test_cp2_gate(self):
        miss = dict(CP1, status='review_required', metrics={'checkpoint': 'CP1', 'cp1_unambiguous': False})
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M153 Amendment A (x)', 'parent_ids': ['T-2']}
        self.assertEqual([ev.cp2_open(x) for x in ([PRE], [PRE, CP1], [PRE, miss], [PRE, miss, amend], [PRE, miss, dict(amend, parent_ids=[])],
                                                   [PRE, miss, CP1])], [False, True, False, True, False, False])

    def test_recall(self):
        def b(step, d=1, alive=(False, True)):
            return {'step': step, 'before': 3, 'after': 1, 'delta': d, 'alive': list(alive)}
        w = {'hits': [[10, 3], [50, 2], [90, 0], [200, 1]], 'window': [[11, 12, 3, 1, 0], [12, 11, 3, 1, 1], [51, 12, 2, 1, 0], [91, 12, 0, 0, 0],
                                                                      [201, 12, 1, 1, 1]], 'bombs': [b(12), b(201, 0), b(300, 1, (True, True))]}
        an = ev.window_anatomy(w)
        self.assertEqual([(x['allowed'], x['saved'], x['requests']) for x in an], [(True, True, 1), (True, False, 0), (False, False, 0),
                                                                                 (True, False, 1)])
        self.assertEqual(ev.recall([an]), {'hits': 4, 'hits_bomb_allowed': 3, 'saved': 1, 'recall': 1 / 3})
        self.assertIsNone(ev.recall([[]])['recall'])

    def test_budget(self):
        self.assertEqual(sum(ev.shard_worst('cp1', i) for i in range(6)), 240 * 20_015)
        s = ev.shard_stops('cp2', 8_700_000)
        self.assertTrue(s['ok'])
        self.assertLessEqual(s['total_if_all_stop'], 20_000_000)
        self.assertLessEqual(tr.CHECKS_STOP + ev.CHECKS_LIMIT, 700_000)
        self.assertGreaterEqual(tr.CHECKS_STOP, 8 * 25_088 + 25_088 + tr.SMOKE_STEPS)

    def test_paired(self):
        self.assertEqual(ev.paired({1: True, 2: False, 3: True}, {1: False, 2: True, 3: True}), (1, 1, 1))
        self.assertRaises(ValueError, ev.paired, {1: True}, {2: True})


if __name__ == '__main__':
    unittest.main()
