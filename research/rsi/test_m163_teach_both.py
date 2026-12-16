"""Pure tests for M163 (m163_teach_both.py training driver, m163_both_eval.py evaluation driver); no simulator."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m163_both_eval as ev  # noqa: E402
import m163_teach_both as tr  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M163 preregistration (lane A)', 'status': 'running'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M163 CP1 x', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}


def child(code):
    """Wiring rebinds module state: run it in its own process."""
    r = subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); sys.path.insert(0, {str(HERE.parents[1] / "my_test")!r})\n' + code],
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


class Training(unittest.TestCase):
    def test_parents_are_m153s_committed_models(self):
        t = json.loads((tr.m153.OUT_DIR / 'train' / 'train.json').read_text())['per_lineage']
        for p in tr.PARENTS:
            self.assertEqual(t[str(p)]['model_sha'], tr.DBT_SHA[p])
            self.assertEqual(tr.parent_model(p, 2)[1], tr.DBT_SHA[p])
        self.assertNotEqual(tr.parent_dir(48500, 2), tr.parent_dir(48500, 3))

    def test_wiring_is_m149_segment_2_on_m153_sources(self):
        x = child('''
import json, m163_teach_both as tr
import m149_long_scale as m149
sched, blk = dict(m149.SCHEDULE), dict(m149.BLOCK149)
m = tr.wire(2)
print(json.dumps({'lo': [m.START, m.LO, m.HI], 'sd': [list(m149.scale_sd(j)) for j in range(180, 216)], 'want': [list(sched[j % 12]) for j in range(180, 216)],
  'blk': [m.BLOCK143 == blk, m.BLOCK_WIDTH143], 'job': m.JOBS['train'], 'arm': list(m.ARMS), 'cap': sorted(set(m.CAPS['dbs'].values())),
  'window': str(m.labels_source(48600, 175)), 'old': str(m.labels_source(48600, 143)), 'parent': str(m.lateh_dir(48600)),
  'audit': [str(tr.m157.wire(2).lateh_dir(48600)), m149._SEG['seg']], 'back': [str(tr.m157.wire().lateh_dir(48600)), m149._SEG['seg']]}))''')
        self.assertEqual(x['lo'], [179, 180, 215])
        self.assertEqual(x['sd'], x['want'])
        self.assertEqual(x['blk'], [True, 800])
        self.assertEqual((x['job'], x['arm'], x['cap']), (tr.JOBS['train'], ['dbs'], [10_000]))
        self.assertEqual(x['window'], str(tr.dbt_dir(48600)))
        self.assertEqual(x['parent'], str(tr.dbt_dir(48600)))
        self.assertIn('m143', x['old'])
        self.assertEqual(x['audit'], [str(tr.chain_dir(48600)), 3])
        self.assertEqual(x['back'], [str(tr.dbt_dir(48600)), 2])

    def test_phase_child_refuses_other_indices_and_identities(self):
        for extra in (['--phase', '179', '--parent', '48600', '--cdir', '/x/y'], ['--phase', '216', '--parent', '48600', '--cdir', '/x/y'],
                      ['--phase', '180', '--parent', '48600', '--cdir', '/x/identity_db/y', '--identity'],
                      ['--phase', '144', '--parent', '48600', '--cdir', '/x/other/y', '--identity'],
                      ['--phase', '144', '--parent', '48500', '--cdir', '/x/identity_db/y', '--identity']):
            r = subprocess.run(tr.ME + ['phase', '--arm', 'hn', '--work-dir', '/x'] + extra, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertRegex(r.stderr, 'identity: index 144|M163 trains indices')

    def test_audit_phases(self):
        self.assertEqual([tr.m149.SCHEDULE[j % 12] for j in tr.AUDIT.values()], [(3, 4), (5, 2), (4, 4)])
        self.assertTrue(all(tr.LO <= j <= tr.HI for j in tr.AUDIT.values()))

    def test_rule_reads(self):
        F = np.zeros((4, 18), np.uint8)
        O = F.copy()
        F[1, 3], F[2, 5] = 4, 20
        steps = [{'alive': True}, {'alive': True}, {'alive': True}, {'alive': False}]
        rows = [[0, 0, 0, None, None, 0, 0], [2, 3, 1, None, 4, 1, 1], [5, 5, 0, 20, 20, 0, 0], [0, 0, 0, None, None, 0, 1]]
        r = tr.rule_reads(rows, F, O, steps)
        self.assertEqual((r['m98_requests'], r['ok'], r['m98_requests_other_value_with_old_test'], r['shield_rows_other_value_with_old_test']), (1, True, 1, 1))
        rows[1][4] = 6                                              # not the swept frame
        self.assertEqual(tr.rule_reads(rows, F, None, steps)['m98_requests_not_on_swept'], [1])
        rows[1][4], F[1, 3] = 12, 12                                # beyond T_BOMB
        self.assertFalse(tr.rule_reads(rows, F, None, steps)['ok'])

    def test_new_seeds(self):
        self.assertTrue(tr.new_seeds({'179': [[176107, 5]]}, {'180': [[176108, 5]]}))
        self.assertFalse(tr.new_seeds({'179': [[176107, 5]]}, {'180': [[176107, 5]]}))

    def test_train_part_rule(self):
        k = {x: True for x in tr.m143.IDENT_KEYS + ('update_stats_identical', 'record_identical')}
        r = {'window_136_143': {'ok': True}, 'window_172_179': {'ok': True}, 'same_vendor': True, 'identity': {x: dict(k) for x in tr.KINDS},
             'plumbing': [{'pass': True, 'db': {'accepted': 0}}, {'pass': True, 'db': {'accepted': 1}}]}
        self.assertTrue(tr.train_part_ok(r))
        for path, bad in ((('window_172_179', 'ok'), False), (('plumbing', 1), {'pass': True, 'db': {'accepted': 0}}), (('plumbing', 0), {'pass': False, 'db': {'accepted': 2}}), (('identity', 'identity_db'), dict(k, update_stats_identical=False)),
                          (('identity', 'identity_swept'), dict(k, record_identical=False))):
            q = json.loads(json.dumps(r))
            q[path[0]][path[1]] = bad
            self.assertFalse(tr.train_part_ok(q))


class Evaluation(unittest.TestCase):
    def test_rows_seeds_and_pairs(self):
        self.assertEqual(ev.SEEDS['cp1'], {g: ev.ev.SEEDS['cp2'][g] for g in ('s2h', 's3n', 's3h')})
        s1, s2 = ev.run_specs('cp1'), ev.run_specs('cp2')
        self.assertEqual((len(s1), len(set(s1)), len(s2), len(set(s2))), (144, 144, 480, 480))
        self.assertTrue(all('dbs215' in x[1] for x in s1))
        self.assertEqual({x[4] for x in s2}, set(range(175340, 175436)) - set(range(175356, 175360)) - set(range(175376, 175380))
                         - set(range(175396, 175400)) - set(range(175416, 175420)))
        self.assertTrue(all(x[-1] == (30_015 if x[0] == 's5e' else 20_015) for x in s2))
        for cp in ev.SHARDS:
            self.assertEqual(sorted(sum((ev.fec.shard_of(ev.run_specs(cp), i, n) for n in [ev.SHARDS[cp]] for i in range(n)), [])), sorted(ev.run_specs(cp)))

    def test_seed_gate(self):
        a, r, pi = ev.cand(48500, ev.ARM), ev.cand(48500, ev.REF), ev.cand(48600, ev.PIPE_WHO)
        ok = ev.seed_allowed
        self.assertFalse(ok(a, 's3h', 187420, 'run', []))
        self.assertTrue(ok(a, 's3h', 187420, 'run', [PRE]))
        self.assertFalse(ok(r, 's3h', 187420, 'run', [PRE]))        # REF's CP1 episodes are M153's
        self.assertFalse(ok(a, 's5e', 175420, 'run', [PRE]))
        self.assertTrue(ok(r, 's5e', 175420, 'run', [PRE, CP1]))
        self.assertFalse(ok(a, 's5e', 175420, 'run', [PRE, dict(CP1, status='review_required')]))
        self.assertFalse(ok(a, 's3h', 175340, 'run', [PRE, CP1]))   # another row's seed
        self.assertTrue(ok(pi, 's5e', 178897, 'pipeline', []))
        self.assertFalse(ok(pi, 's5e', 175420, 'run', [PRE, CP1]))
        for m in ('run', 'pipeline', 'identity'):
            self.assertFalse(ok(a, 's3h', 43000, m, [PRE, CP1]))

    def rule(self, f, d, ratio, n_rows, genuine=True, **kw):
        rows = ev.ROWS['cp1' if n_rows == 3 else 'cp2']
        v = {g: {ev.ARM: [int(10_000 * ratio)] * 48, ev.REF: [10_000] * 48} for g in rows}
        c = {g: {ev.ARM: 10 + (d if i == 0 else 0), ev.REF: 10} for i, g in enumerate(rows)}
        return f(v, c, genuine, **kw)

    def test_cp1_rule_edges(self):
        for d, r, want in ((12, 1.04, 'PASS'), (11, 1.04, 'BORDERLINE'), (12, 1.0399, 'BORDERLINE'), (1, 1.0, 'BORDERLINE'), (0, 1.2, 'FALSIFIED'),
                           (30, 0.9999, 'FALSIFIED')):
            self.assertEqual(self.rule(ev.cp1_rule, d, r, 3)['verdict'], want, (d, r))
        self.assertEqual(self.rule(ev.cp1_rule, 30, 1.5, 3, False)['verdict'], 'INTEGRITY_STOP')

    def test_cp2_rule_edges(self):
        for d, r, rep, want in ((20, 1.05, True, 'SUPPORTED'), (19, 1.05, True, 'INDETERMINATE'), (20, 1.0499, True, 'INDETERMINATE'),
                                (20, 1.05, False, 'INDETERMINATE'), (5, 1.01, True, 'INDETERMINATE'), (4, 1.5, True, 'FALSIFIED'), (40, 1.0099, True, 'FALSIFIED')):
            self.assertEqual(self.rule(ev.cp2_rule, d, r, 5, replays_ok=rep)['verdict'], want, (d, r, rep))
        self.assertEqual(self.rule(ev.cp2_rule, 20, 1.05, 5, False, replays_ok=True)['verdict'], 'INDETERMINATE')
        v = {g: {w: [1] * 48 for w in ev.WHO} for g in ev.ROWS['cp2']}
        c = {g: {ev.ARM: 2, ev.REF: 3} for g in ev.ROWS['cp2']}
        self.assertEqual(ev.cp2_rule(v, c, True, True)['first_learned_only_clears'], {g: {ev.ARM: False, ev.REF: True} for g in ('s4n', 's4h', 's5e')})

    def test_ref_cp1_episodes_are_committed(self):
        for g in ev.ROWS['cp1']:
            n = 0
            for p in tr.PARENTS:
                for s in ev.SEEDS['cp1'][g]:
                    e = json.loads(ev.episode_file('cp1', ev.REF, g, p, s).read_text())
                    self.assertEqual((e['model_sha256'], e['cap'], e['row'], e['seed']), (tr.DBT_SHA[p], 20_000, g, s))
                    n += e['cleared'] and e['genuine']
            self.assertEqual(n, {'s2h': 43, 's3n': 35, 's3h': 7}[g])

    def test_stops_keep_the_hard_total(self):
        r = ev.shard_stops('cp2', 6_000_000)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= ev.TOTAL_HARD_STOP)
        self.assertFalse(ev.shard_stops('cp2', 14_500_000)['ok'])
        self.assertEqual(set(ev.shard_stops('cp1', 3_800_000)['stops'].values()), {24 * 20_015})

    def test_hit_rates(self):
        e = {'report': {'alive_frames': 2000}, 'window_anatomy': [{}, {}], 'killers': [[3, 'laser'], [9, 'body']]}
        r = ev.hit_rates([e, e])
        self.assertEqual((r['per_1000'], r['by_killer']['laser']), (1.0, {'hits': 2, 'per_1000': 0.5}))
        self.assertIsNone(ev.hit_rates([e, {k: v for k, v in e.items() if k != 'killers'}])['by_killer'])

    def test_assemble_fails_closed_and_uses_the_rows_cap(self):
        seen, orig = [], ev._ORIG['assemble']
        with tempfile.TemporaryDirectory() as d:
            pre = f'{d}/x'

            def fake(prefix, c, g, seed, h):
                seen.append(ev.ev.CAP)
                e = {'decisions': 9, 'window_anatomy': [{'decision': 4}], 'cap': ev.ev.CAP}
                pathlib.Path(f'{prefix}.json').write_text(json.dumps(e))
                return e
            ev._ORIG['assemble'] = fake
            try:
                for who, sw, hits, ok in ((ev.ARM, 10, [[4, 'body']], True), (ev.ARM, None, [[4, 'body']], False), (ev.REF, None, [[4, 'body']], True),
                                          (ev.REF, 10, [[4, 'body']], False), (ev.ARM, 9, [[4, 'body']], False), (ev.ARM, 10, [], False)):
                    pathlib.Path(f'{pre}.killers.json').write_text(json.dumps({'hits': hits, 'swept_inputs': None if sw is None else {
                        'calls': sw, 'independent_mismatches': 0}}))
                    if ok:
                        self.assertEqual(ev.assemble(pre, ev.cand(48500, who), 's5e', 1, 'h')['cap'], 30_000)
                    else:
                        self.assertRaises(RuntimeError, ev.assemble, pre, ev.cand(48500, who), 's5e', 1, 'h')
                        self.assertFalse(pathlib.Path(f'{pre}.json').exists())
            finally:
                ev._ORIG['assemble'] = orig
        self.assertEqual(set(seen), {30_000})
        self.assertIsNone(ev.ev.CAP)

    def test_same_rows(self):
        a = [[0, 3, 0, 0, None, None, 0.5, 1, 3], [1, 4, 1, 1, 7, None, 0.25, 1, 3]]
        b = json.loads(json.dumps(a))
        b[1][6] += 1e-6
        self.assertTrue(ev.same_rows(a, a, True)['rows_ok'])
        self.assertTrue(ev.same_rows(a, b, False)['rows_ok'])
        self.assertFalse(ev.same_rows(a, b, True)['rows_ok'])       # like for like stays exact
        b[1][6] += 1e-5
        self.assertFalse(ev.same_rows(a, b, False)['rows_ok'])
        b = json.loads(json.dumps(a))
        b[1][1] = 5
        self.assertFalse(ev.same_rows(a, b, False)['rows_ok'])
        self.assertFalse(ev.same_rows(a, a[:1], False)['rows_ok'])

    def test_r_is_exact(self):
        self.assertEqual(ev.CP1_R, Fraction(26, 25))


if __name__ == '__main__':
    unittest.main()
