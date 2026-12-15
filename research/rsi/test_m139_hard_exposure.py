"""Pure tests for M139 (m139_hard_exposure.py training driver, m139_hard_eval.py evaluation driver); no simulator."""
import json
import pathlib
import re
import sys
import types
import unittest
from collections import Counter
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m139_hard_eval as ev  # noqa: E402
import m139_hard_exposure as tr  # noqa: E402

F = Fraction


class Training(unittest.TestCase):
    def test_schedule(self):
        sd = [tr.lateh_sd(j) for j in range(108, 126)]
        self.assertEqual(sd[:6], [(3, 3), (5, 1), (3, 1), (4, 3), (3, 3), (6, 1)])
        self.assertEqual(Counter(sd), {(3, 3): 6, (3, 1): 3, (4, 3): 3, (5, 1): 3, (6, 1): 3})
        for j in (107, 126):
            self.assertRaises(ValueError, tr.lateh_sd, j)

    def test_source_schedule_matches_committed_m111(self):
        for p in tr.PARENTS:
            for j in range(90, 108):
                s = json.loads((tr.late_src(p) / 'skill' / f'phase{j}.json').read_text())
                self.assertEqual((s['stage'], s['difficulty']), tr.late_sd(j), (p, j))

    def test_seed_blocks(self):
        rng = [(b, b + tr.BLOCK_WIDTH139 - 1) for b in tr.BLOCK139.values()]
        self.assertEqual(rng, [(159000, 159199), (159200, 159399), (159400, 159599)])
        held = [s for v in ev.STAGES.values() for s in v[3]] + list(ev.PIPE.values()) + [tr.PIPELINE_LEARNED] + \
            tr.VAL_FORGET['s3e'][2]
        self.assertEqual(len(held), len(set(held)))
        for s in held:
            self.assertTrue(tr.RESERVED[0] <= s <= tr.RESERVED[1])
            self.assertFalse(any(a <= s <= b for a, b in rng))

    def test_budgets(self):
        self.assertGreaterEqual(tr.TRAIN_JOB_STOP, tr.WINDOW_DECISIONS + tr.TRAIN_DECISIONS + tr.FORGET_WORST)
        self.assertGreaterEqual(tr.CHECKS_STOP, 2 * tr.WINDOW_DECISIONS + 2 * tr.PHASE_DECISIONS + 2 * tr.SMOKE_STEPS
                                + tr.EPW20)
        self.assertGreaterEqual(tr.SMOKE_PART_STOP, tr.WINDOW_DECISIONS + 2 * tr.SMOKE_STEPS)

    def test_step0_gate(self):
        ok = {k: True for k in ('steps_identical', 'labels_identical', 'skill_rows_identical', 'bomb_record_identical',
                                'skill_summary_identical')}
        t = {'window': {'ok': True}, 'window_at_98': {'ok': True}, 'identity_train': {'99': ok, '100': dict(ok)},
             'n_phases': 126, 'pipeline_learned': {'difficulty': [1], 'stage_ids': [3]}}
        self.assertTrue(tr.train_part_ok(t))
        self.assertFalse(tr.train_part_ok(dict(t, identity_train={'99': ok})))
        self.assertFalse(tr.train_part_ok(dict(t, identity_train={'99': ok, '100': dict(ok, labels_identical=False)})))
        s = {'window': {'ok': True}, 'n_phases': 126, 'smoke': {'s3': {'pass': True}, 's4': {'pass': True}}}
        self.assertTrue(tr.smoke_part_ok(s))
        self.assertFalse(tr.smoke_part_ok(dict(s, smoke={'s3': {'pass': True}, 's4': {'pass': False}})))
        self.assertFalse(tr.smoke_part_ok(dict(s, smoke={'s3': {'pass': True}})))

    def test_pins_and_late_sha(self):
        import m115_late_combo as m115
        self.assertEqual(tr.LATE_SHA, m115.LATE_SHA)
        for n, h in (('m111_late_exposure.py', tr.M111_SHA256), ('m114_mix_curriculum.py', tr.M114_SHA256),
                     ('m106_learned_bomb.py', tr.M106_SHA256), ('m109_stage_exposure.py', tr.M109_SHA256)):
            self.assertEqual(tr.sha256(HERE / n), h)
        for p in tr.PARENTS:
            self.assertEqual(tr.late_model(p)[1], tr.LATE_SHA[p])

    def test_prereg_id(self):
        e = {'event_id': 'X', 'kind': 'experiment_plan', 'intervention': 'M139 preregistration (lane A)'}
        self.assertEqual(tr.prereg_id([e]), 'X')
        self.assertIsNone(tr.prereg_id([dict(e, kind='measurement')]))
        self.assertIsNone(tr.prereg_id([dict(e, intervention='M138 preregistration')]))

    def test_no_sealed_seed_named(self):
        for n in ('m139_hard_exposure.py', 'm139_hard_eval.py'):
            hits = set(re.findall(r'\b43[01]\d\d\b', (HERE / n).read_text()))
            self.assertLessEqual(hits, {'43099', '43100'} | {'43000'})     # guards only


def vals(ref, arm, n3=36, n5=24):
    v = {g: {'ref': [ref] * n3, 'arm': [arm] * n3} for g in ev.PRIMARY}
    v.update({g: {'ref': [100] * n5, 'arm': [100] * n5} for g in ev.SECONDARY})
    return v


def cl(a, b):
    return {'s3h': {'arm': a, 'ref': b}, 's4h': {'arm': 0, 'ref': 0}, 's5e': {'arm': 0, 'ref': 0},
            's6e': {'arm': 0, 'ref': 0}}


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = ev.cp1_rule(vals(100, 110), cl(5, 2), True, True)
        self.assertEqual((r['verdict'], r['self_continue'], r['cp2_rows']), ('PASS_UNAMBIGUOUS', True, ['s3h', 's4h']))
        self.assertEqual(ev.cp1_rule(vals(100, 110), cl(4, 2), True, True)['verdict'], 'PASS_BORDERLINE')
        self.assertEqual(ev.cp1_rule(vals(1000, 1099), cl(9, 2), True, True)['verdict'], 'PASS_BORDERLINE')
        self.assertEqual(ev.cp1_rule(vals(100, 105), cl(1, 2), True, True)['verdict'], 'MISS')
        self.assertEqual(ev.cp1_rule(vals(100, 104), cl(9, 2), True, True)['verdict'], 'MISS')
        self.assertEqual(ev.cp1_rule(vals(100, 100), cl(9, 2), True, True)['verdict'], 'MISS')
        self.assertEqual(ev.cp1_rule(vals(100, 99), cl(9, 2), True, True)['verdict'], 'FALSIFIED')
        for gen, trn in ((False, True), (True, False)):
            r = ev.cp1_rule(vals(100, 120), cl(9, 2), gen, trn)
            self.assertEqual((r['verdict'], r['self_continue'], r['outcome']), ('INTEGRITY_STOP', False, 'PASS_UNAMBIGUOUS'))

    def test_cp1_secondary(self):
        v = vals(100, 110)
        v['s6e']['arm'] = [105] * 24
        self.assertEqual(ev.cp1_rule(v, cl(5, 2), True, True)['cp2_rows'], ['s3h', 's4h', 's6e'])

    def test_cp2(self):
        self.assertEqual(ev.cp2_rule(vals(100, 105, 48), cl(27, 19), True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(ev.cp2_rule(vals(100, 104, 48), cl(27, 19), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(ev.cp2_rule(vals(100, 105, 48), cl(26, 19), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(ev.cp2_rule(vals(100, 130, 48), cl(19, 19), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(ev.cp2_rule(vals(100, 99, 48), cl(40, 19), True, True)['verdict'], 'FALSIFIED')
        for g, rp in ((False, True), (True, False)):
            self.assertEqual(ev.cp2_rule(vals(100, 105, 48), cl(27, 19), g, rp)['verdict'], 'INDETERMINATE')

    def test_secondary(self):
        f = ev.secondary_rule
        self.assertEqual(f('s5e', [102], [100], 26, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(f('s5e', [102], [100], 25, True, True)['verdict'], 'NOT_SUPPORTED')
        self.assertEqual(f('s6e', [102], [100], 3, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(f('s6e', [101], [100], 3, True, True)['verdict'], 'NOT_SUPPORTED')

    def test_unpaired(self):
        self.assertRaises(ValueError, ev.ratio, [1], [1, 2])


PRE = {'event_id': 'P', 'kind': 'experiment_plan', 'intervention': 'M139 preregistration'}


def cp1_event(status='succeeded', un=True, rows=('s3h', 's4h')):
    return {'event_id': 'C', 'kind': 'measurement', 'intervention': 'M139 CP1', 'status': status,
            'metrics': {'task': 'M139', 'checkpoint': 'CP1', 'cp1_unambiguous': un, 'cp2_rows': list(rows)}}


class Gates(unittest.TestCase):
    def ns(self, **k):
        d = dict(seed=159600, stage=3, difficulty=3, arm='bomb', cand=ev.cand(48600, 'ref'), identity=False, dev=False,
                 check=False)
        return types.SimpleNamespace(**dict(d, **k))

    def test_val(self):
        self.assertFalse(ev.seed_allowed(self.ns(), []))
        self.assertTrue(ev.seed_allowed(self.ns(), [PRE]))
        self.assertTrue(ev.seed_allowed(self.ns(cand=ev.cand(48600, 'arm')), [PRE]))
        for k in (dict(seed=42152), dict(seed=159000), dict(seed=159650), dict(stage=4, seed=159600), dict(difficulty=1),
                  dict(seed=43010), dict(arm='none')):
            self.assertFalse(ev.seed_allowed(self.ns(**k), [PRE]), k)

    def test_dev(self):
        d = dict(seed=42152, dev=True, cand=ev.cand(48600, 'arm'))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE]))
        self.assertTrue(ev.seed_allowed(self.ns(**d), [PRE, cp1_event()]))
        self.assertFalse(ev.seed_allowed(self.ns(**dict(d, stage=5, difficulty=1)), [PRE, cp1_event()]))
        self.assertFalse(ev.seed_allowed(self.ns(**dict(d, cand=ev.cand(48600, 'ref'))), [PRE, cp1_event()]))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE, cp1_event(un=False)]))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE, cp1_event('review_required')]))
        am = {'event_id': 'A', 'kind': 'experiment_plan', 'intervention': 'M139 Amendment A', 'parent_ids': ['C']}
        self.assertTrue(ev.seed_allowed(self.ns(**d), [PRE, cp1_event('review_required', False), am]))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE, am, cp1_event('review_required', False)]))

    def test_identity_and_check(self):
        self.assertTrue(ev.seed_allowed(self.ns(seed=42152, identity=True), []))
        self.assertFalse(ev.seed_allowed(self.ns(seed=42153, identity=True), []))
        self.assertTrue(ev.seed_allowed(self.ns(seed=159998, check=True), []))
        self.assertFalse(ev.seed_allowed(self.ns(seed=159999, check=True), []))


class Wiring(unittest.TestCase):
    def test_bound_module(self):
        ev.bind()
        self.assertEqual(ev.m112.TASK_ID, 'M139')
        self.assertIs(ev.m112.seed_allowed, ev.seed_allowed)
        self.assertEqual(ev.m112.CP2_PROJECTION_MARGIN, ev._PRISTINE['CP2_PROJECTION_MARGIN'])

    def test_ref_model_gate(self):
        for p in ev.PARENTS:
            self.assertEqual(ev.committed_model_sha(ev.cand(p, 'ref')), tr.LATE_SHA[p])

    def test_specs_and_budget(self):
        s = ev.run_specs('cp1', 48600, 'arm')
        self.assertEqual(len(s), 40)
        self.assertEqual(sum(x[-1] for x in s), ev.CP1_JOB_WORST)
        self.assertLessEqual(ev.CP1_JOB_WORST, ev.CP1_JOB_STOP)
        self.assertEqual(len(ev.run_specs('cp2', 48600, rows=['s3h', 's4h'])), 32)
        worst = tr.CHECKS_STOP + ev.CHECKS_LIMIT + 3 * tr.TRAIN_JOB_STOP + 6 * ev.CP1_JOB_STOP
        self.assertTrue(ev.cp2_launch(worst, list(ev.GROUPS))[0])
        self.assertFalse(ev.cp2_launch(12_000_000, list(ev.GROUPS))[0])

    def test_outputs_if_present(self):
        for cp in ('cp1', 'cp2'):
            f = ev.OUT_DIR / f'{cp}.json'
            if f.exists():
                self.assertIn('rule', json.loads(f.read_text()))


if __name__ == '__main__':
    unittest.main()
