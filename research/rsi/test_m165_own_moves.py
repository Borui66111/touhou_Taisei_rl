"""Pure tests for M165 (m165_own_moves.py training driver, m165_own_eval.py evaluation driver); no simulator."""
import json
import pathlib
import subprocess
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m165_own_eval as ev  # noqa: E402
import m165_own_moves as tr  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M165 preregistration (lane B)', 'status': 'running'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M165 CP1 x', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}


def ref_event(cp):
    return {'event_id': 'T-3', 'kind': 'decision', 'intervention': f'{ev.REF_MARK} {cp}: M163 stopped', 'status': 'succeeded'}


def child(code):
    """Wiring rebinds module state: run it in its own process."""
    r = subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); sys.path.insert(0, {str(HERE.parents[1] / "my_test")!r})\n' + code],
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def phase(own):
    """Three decisions, the second overridden (drawn 2, shield 5, recipe label 7)."""
    rows = [[1, 1, 0, None, None, 0, 0, 0, 0, 1, 1, 0], [2, 5, 1, 9, None, 0, 0, 0, 0, 1, 1, 0], [3, 3, 0, None, None, 0, 1, 0, 1, 1, 1, 0]]
    base = [4, 7, 6]
    move = [1, 2 if own else 5, 3]
    steps = [{'k': i, 'move': m, 'skill': r[8], 'v31': r[1] if r[2] else b, 'alive': True, 'post_alive': True, 'post_deaths': 0, 'digest_after': 10 * i + m}
             for i, (m, r, b) in enumerate(zip(move, rows, base))]
    return steps, rows, base, [[m, r[8]] for m, r in zip(move, rows)], [[-1.0, -1.00001]] * 3


class Training(unittest.TestCase):
    def test_recipe_is_m163s_with_own_names(self):
        code = '''
import json, {0} as t
m = t.{1}(2)
c = t if '{0}' == 'm163_teach_both' else t.m163
print(json.dumps({{'lo': [m.START, m.LO, m.HI], 'sd': [list(m.m143_sd(j)) for j in range(180, 216)], 'blk': [m.BLOCK143, m.BLOCK_WIDTH143], 'caps': sorted(m.CAPS[m.ARMS[0]].items()),
  'window': [str(m.labels_source(p, j)) for p in (48500, 48600, 48700) for j in range(172, 180)], 'parent': [list(map(str, c.parent_model(p, 2))) for p in (48500, 48600, 48700)],
  'audit': dict(c.m157.AUDIT), 'stop': [m.TRAIN_DECISIONS, m.TRAIN_JOB_STOP], 'task': m.TASK_ID, 'arm': list(m.ARMS), 'job': m.JOBS['train'], 'chain': str(c.chain_dir(48500)),
  'me': m.ME[-1], 'mark': m.PREREG_MARK}}))'''
        a, b = child(code.format('m163_teach_both', 'wire')), child(code.format('m165_own_moves', 'wire165'))
        own = ('task', 'arm', 'job', 'chain', 'me', 'mark')
        self.assertEqual({k: v for k, v in a.items() if k not in own}, {k: v for k, v in b.items() if k not in own})
        self.assertEqual([b[k] for k in ('task', 'arm', 'job', 'mark')], ['M165', ['own'], tr.JOBS['train'], tr.PREREG_MARK])
        self.assertEqual((b['chain'], a['chain']), (str(tr.chain_dir(48500)), str(tr.CTRL_DIR[48500])))
        self.assertTrue(b['me'].endswith('m165_own_moves.py'))

    def test_phase_child_gates(self):
        for extra, why in ((['--phase', '179'], 'M165 trains'), (['--phase', '216'], 'M165 trains'), (['--phase', '180', '--identity'], 'M165 trains'),
                           (['--phase', '180', '--moves', 'shield'], 'plumbing phases only'), (['--phase', '180', '--moves', 'x', '--smoke-stage', '3'], 'plumbing phases only')):
            r = subprocess.run(tr.ME + ['phase', '--arm', 'own', '--parent', '48600', '--work-dir', '/x', '--cdir', '/x/y'] + extra, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(why, r.stderr)

    def test_own_check(self):
        for own, moves in ((True, tr.OWN), (False, tr.SHIELD)):
            s, r, b, a, lp = phase(own)
            x = tr.own_check(s, r, b, a, lp, moves)
            self.assertTrue(x['ok'], x)
            self.assertEqual((x['overrides'], x['first_override']), (1, 1))
            self.assertFalse(tr.own_check(s, r, b, a, lp, tr.SHIELD if own else tr.OWN)['ok'])      # the other switch's condition fails
        for what, change in (('label on the override', lambda s, r, b, a, lp: s[1].update(v31=7)), ('label elsewhere', lambda s, r, b, a, lp: s[0].update(v31=1)),
                             ('stored action', lambda s, r, b, a, lp: a.__setitem__(1, [5, 0])), ('log-probability', lambda s, r, b, a, lp: lp.__setitem__(2, [-1.0, -1.001])),
                             ('skill', lambda s, r, b, a, lp: a.__setitem__(2, [3, 0])), ('length', lambda s, r, b, a, lp: lp.pop())):
            q = [list(z) for z in phase(True)]
            change(*q)
            self.assertFalse(tr.own_check(*q, tr.OWN)['ok'], what)

    def test_rows_as_played_satisfies_m106s_check(self):
        m106 = tr.m139.m106mod()
        s, r, *_ = phase(True)
        brec = {'bomb_steps': [2], 'confirmed': 1}
        self.assertFalse(m106.check_phase_rows(s, r, brec, 'bomb')['ok'])
        x = m106.check_phase_rows(s, tr.rows_as_played(r), brec, 'bomb')
        self.assertTrue(x['ok'])
        self.assertEqual(x['overrides'], 1)
        s[1]['move'] = 5                                            # the shield's move was executed after all
        self.assertFalse(m106.check_phase_rows(s, tr.rows_as_played(r), brec, 'bomb')['ok'])

    def test_prefix_up_to_override(self):
        (sa, ra, *_), (sb, rb, *_) = phase(True), phase(False)
        x = tr.prefix_up_to_override((sa, ra), (sb, rb))
        self.assertTrue(x['ok'], x)
        self.assertEqual((x['first_override'], x['moves_there'], x['first_difference']), (1, [2, 5], 1))
        sb[0]['digest_after'] = 99
        self.assertFalse(tr.prefix_up_to_override((sa, ra), (sb, rb))['ok'])
        self.assertFalse(tr.prefix_up_to_override((sa, ra), (sa, ra))['ok'])    # the same run twice is not the contrast
        sb, rb = phase(False)[:2]
        rb[1][0] = 4                                                # another drawn move at the override
        self.assertFalse(tr.prefix_up_to_override((sa, ra), (sb, rb))['ok'])

    def test_rollout_stats(self):
        s, r, *_ = phase(True)
        s[2].update(k=6000, alive=False)
        s[1].update(k=3000)
        x = tr.rollout_stats(s, r, 1)
        self.assertEqual((x['alive'], x['overrides_per_1000'], x['hits_per_1000'], x['episodes']), (2, 500.0, 500.0, 1))
        self.assertAlmostEqual(x['past_3000'], 2 / 3)
        self.assertAlmostEqual(x['past_6000'], 1 / 3)
        y = tr.pool([x, x])
        self.assertEqual((y['decisions'], y['overrides_per_1000'], y['episodes']), (6, 500.0, 2))
        self.assertAlmostEqual(y['past_6000'], 1 / 3)

    def test_train_part_rule(self):
        r = {'window_172_179': {'ok': True}, 'same_vendor': True, 'identity': {'steps': True, 'update_stats': True},
             'plumbing': {k: {'pass': True, 'own': {'ok': True, 'moves': x[3]}} for k, x in tr.PLUMBING.items()},
             'prefix': {k: {'ok': True, 'first_override': 3} for k in ('s3h', 's5n')}}
        self.assertTrue(tr.train_part_ok(r))
        for path, bad in ((('identity', 'steps'), False), (('plumbing', 'own_s3h'), {'pass': True, 'own': {'ok': True, 'moves': 'shield'}}),
                          (('plumbing', 'own_s5n'), {'pass': True, 'own': {'ok': False, 'moves': 'own'}}), (('prefix', 's3h'), {'ok': True, 'first_override': None}),
                          (('window_172_179', 'ok'), False)):
            q = json.loads(json.dumps(r))
            q[path[0]][path[1]] = bad
            self.assertFalse(tr.train_part_ok(q), path)


class Evaluation(unittest.TestCase):
    def test_specs_are_m163s_pairs(self):
        import m163_both_eval as e63
        self.assertIs(ev.SEEDS, e63.SEEDS)
        s1, s2 = ev.run_specs('cp1'), ev.run_specs('cp2')
        self.assertEqual((len(s1), len(set(s1)), len(s2), len(set(s2))), (144, 144, 240, 240))
        self.assertTrue(all('own215' in x[1] for x in s1 + s2))
        self.assertEqual((len(ev.run_specs('cp1', 'ref')), len(ev.run_specs('cp2', 'ref'))), (144, 480))
        for (cp, who), n in ev.SHARDS.items():
            self.assertEqual(sorted(sum((ev.fec.shard_of(ev.run_specs(cp, who), i, n) for i in range(n)), [])), sorted(ev.run_specs(cp, who)))
        self.assertEqual({(x[0], x[4]) for x in s2}, {(g, s) for g in ev.ROWS['cp2'] for s in ev.SEEDS['cp2'][g]})

    def test_seed_gate(self):
        a, r, d, pi = (ev.cand(48600, w) for w in (ev.ARM, ev.REF, ev.PAR, ev.PIPE_WHO))
        ok = ev.seed_allowed
        self.assertFalse(ok(a, 's3h', 187420, 'run', []))
        self.assertTrue(ok(a, 's3h', 187420, 'run', [PRE]))
        self.assertFalse(ok(a, 's5e', 175420, 'run', [PRE]))
        self.assertTrue(ok(a, 's5e', 175420, 'run', [PRE, CP1]))
        self.assertFalse(ok(a, 's5e', 175420, 'run', [PRE, dict(CP1, status='review_required')]))
        self.assertFalse(ok(r, 's3h', 187420, 'run', [PRE, CP1]))                       # M163's episodes unless the ledger opens it
        self.assertTrue(ok(r, 's3h', 187420, 'run', [PRE, ref_event('CP1')]))
        self.assertFalse(ok(r, 's5e', 175420, 'run', [PRE, CP1, ref_event('CP1')]))
        self.assertTrue(ok(d, 's5e', 175420, 'run', [PRE, CP1, ref_event('CP2')]))
        self.assertFalse(ok(d, 's3h', 187420, 'run', [PRE, CP1, ref_event('CP1')]))     # DBT-179 is not compared at CP1
        self.assertFalse(ok(a, 's3h', 175340, 'run', [PRE, CP1]))                       # another row's seed
        self.assertTrue(ok(pi, 's5e', 187530, 'pipeline', []))
        self.assertFalse(ok(pi, 's5e', 175420, 'run', [PRE, CP1]))
        self.assertTrue(ok(ev.IDENT_CAND, 's4h', 178896, 'identity', []))
        for m in ('run', 'pipeline', 'identity'):
            self.assertFalse(ok(a, 's3h', 43000, m, [PRE, CP1]))

    def test_child_is_m163s_with_these_names(self):
        self.assertEqual((ev.ev.TASK_ID, ev.ev.OUT_DIR, ev.ev.ME), ('M165', ev.OUT_DIR, ev.ME))
        self.assertIs(ev.ev.assemble, ev.ev63.assemble)
        self.assertIs(ev.ev.install_window_recorder, ev.ev63.install_recorders)
        self.assertIs(ev.ev.seed_allowed, ev.seed_allowed)
        self.assertEqual(ev.ev63.SWEPT, (ev.ARM, ev.REF, ev.PIPE_WHO, 'ident'))
        self.assertEqual([ev.committed_model_sha(ev.cand(p, ev.PAR)) for p in ev.PARENTS], [tr.m163.DBT_SHA[p] for p in ev.PARENTS])

    def vc(self, rows, d, ratio, par_d=0, par_ratio=1.0):
        v = {g: {ev.ARM: [int(10_000 * ratio)] * 48, ev.REF: [10_000] * 48, ev.PAR: [int(10_000 * ratio / par_ratio)] * 48} for g in rows}
        c = {g: {ev.ARM: 20 + (d if i == 0 else 0), ev.REF: 20, ev.PAR: 20 + (d - par_d if i == 0 else 0)} for i, g in enumerate(rows)}
        return v, c

    def test_cp1_rule_edges(self):
        for d, r, want in ((10, 1.04, 'PASS'), (9, 1.04, 'BORDERLINE'), (10, 1.0399, 'BORDERLINE'), (1, 1.0, 'BORDERLINE'), (0, 1.2, 'FALSIFIED'), (30, 0.9999, 'FALSIFIED')):
            self.assertEqual(ev.cp1_rule(*self.vc(ev.ROWS['cp1'], d, r), True)['verdict'], want, (d, r))
        self.assertEqual(ev.cp1_rule(*self.vc(ev.ROWS['cp1'], 30, 1.5), False)['verdict'], 'INTEGRITY_STOP')

    def test_cp2_rule_edges(self):
        for d, r, rep, want in ((16, 1.04, True, 'SUPPORTED'), (15, 1.04, True, 'INDETERMINATE'), (16, 1.0399, True, 'INDETERMINATE'), (16, 1.04, False, 'INDETERMINATE'),
                                (3, 1.0, True, 'INDETERMINATE'), (2, 1.5, True, 'FALSIFIED'), (40, 0.9999, True, 'FALSIFIED')):
            self.assertEqual(ev.cp2_rule(*self.vc(ev.ROWS['cp2'], d, r), True, rep)['verdict'], want, (d, r, rep))
        self.assertEqual(ev.cp2_rule(*self.vc(ev.ROWS['cp2'], 16, 1.04), False, True)['verdict'], 'INDETERMINATE')

    def test_best_policy_claim_is_against_dbt179(self):
        for par_d, par_r, want in ((20, 1.05, True), (19, 1.05, False), (20, 1.04, False)):
            x = ev.cp2_rule(*self.vc(ev.ROWS['cp2'], 16, 1.05, par_d, par_r), True, True)
            self.assertEqual((x['best_learned_only_v_dbt179']['D'], x['best_learned_only_v_dbt179']['claim_holds'], x['D']), (par_d, want, 16))

    def test_alarm_counts(self):
        rs = [0] * 100
        rs[10] = 2
        rs[60] = 3
        x = ev.alarm_counts([39, 40, 60, 99], rs)
        self.assertEqual((x['alarm_in_last_30'], x['alarm_at_the_hit'], x['no_alarm_in_30'], x['override_decisions']), (1, 0, 2, 1))
        self.assertEqual(ev.alarm_counts([0], [2])['alarm_at_the_hit'], 1)

    def test_alarm_table_reproduces_the_briefs_on_m153_cp2(self):
        n = {k: 0 for k in ('hits', 'alarm_in_last_30', 'alarm_at_the_hit', 'no_alarm_in_30')}
        for f in (ev.tr.m153.OUT_DIR / 'cp2').glob('*/m153_dbt179_of_*/learned/*.win.json'):
            w = json.loads(f.read_text())
            x = ev.alarm_counts([h[0] for h in w['hits']], [r[3] for r in ev.read_gz(str(f)[:-9] + '.tti.jsonl.gz')])
            n = {k: n[k] + x[k] for k in n}
        self.assertEqual(list(n.values()), [884, 739, 454, 109])

    def test_episode_sources(self):
        for here, w, want in ((False, ev.REF, ('m163', 'm163_dbs215_of_48500')), (False, ev.PAR, ('m163', 'm163_dbt179_of_48500')), (True, ev.REF, ('m165', 'm165_dbs215_of_48500')),
                              (False, ev.ARM, ('m165', 'm165_own215_of_48500'))):
            f, c = ev.episode_file('cp2', w, 's3n', 48500, 175340, here)
            self.assertEqual(c, want[1])
            self.assertIn(f'/{want[0]}_', str(f))
            self.assertEqual(str(f).split('/')[-5:], ['cp2', 's3n', want[1], 'learned', '175340.json'])

    def test_stops_keep_the_hard_total(self):
        r = ev.shard_stops('cp2', 7_000_000)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= ev.TOTAL_HARD_STOP)
        self.assertFalse(ev.shard_stops('cp2', 15_000_000)['ok'])
        self.assertEqual(set(ev.shard_stops('cp1', 3_700_000)['stops'].values()), {24 * 20_015})

    def test_r_is_exact(self):
        self.assertEqual((ev.CP1_R, ev.CP2_R, ev.BEST_R), (Fraction(26, 25), Fraction(26, 25), Fraction(21, 20)))


if __name__ == '__main__':
    unittest.main()
