"""Pure tests for M143 (m143_long_caps.py training driver, m143_long_eval.py evaluation driver); no simulator."""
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
import m143_long_caps as tr  # noqa: E402
import m143_long_eval as ev  # noqa: E402

F = Fraction


class Training(unittest.TestCase):
    def test_schedule(self):
        sd = [tr.m143_sd(j) for j in range(126, 144)]
        self.assertEqual(sd[:6], [(3, 3), (5, 1), (4, 3), (3, 3), (6, 1), (4, 3)])
        self.assertEqual(Counter(sd), {(3, 3): 6, (4, 3): 6, (5, 1): 3, (6, 1): 3})
        for j in (125, 144):
            self.assertRaises(ValueError, tr.m143_sd, j)

    def test_caps_are_the_only_difference(self):
        self.assertEqual(tr.CAPS['short'], {3: 10_000, 4: 10_000, 5: 10_000, 6: 10_000})
        self.assertEqual(tr.CAPS['long'], {3: 10_000, 4: 20_000, 5: 30_000, 6: 30_000})

    def test_source_schedule_matches_committed_m139(self):
        for p in tr.PARENTS:
            for j in range(118, 126):
                s = json.loads((tr.lateh_dir(p) / 'skill' / f'phase{j}.json').read_text())
                self.assertEqual((s['stage'], s['difficulty']), tr.m139.lateh_sd(j), (p, j))
                self.assertEqual(s['max_frames'], 10_000)

    def test_parent_gate_and_ledger_sha(self):
        for line in tr.m139.LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e['event_id'] == 'T-20261128-456':
                self.assertEqual(e['metrics']['lateh_125_sha256'], {str(k): v for k, v in tr.LATEH_SHA.items()})
                break
        else:
            self.fail('T-20261128-456 missing')
        for p in tr.PARENTS:
            self.assertEqual(tr.lateh_model(p)[1], tr.LATEH_SHA[p])

    def test_label_sources_exist(self):
        for p in tr.PARENTS:
            for i in range(72, 126):
                d = tr.labels_source(p, i)
                self.assertTrue((d / 'labels' / f'phase{i}.npz').exists(), (p, i))
                self.assertTrue((d / 'skill' / f'phase{i}.labels.npz').exists(), (p, i))

    def test_seed_blocks(self):
        rng = [(b, b + tr.BLOCK_WIDTH143 - 1) for b in tr.BLOCK143.values()]
        self.assertEqual(rng, [(171000, 171199), (171200, 171399), (171400, 171599)])
        held = [s for v in ev.STAGES.values() for s in v[3]] + list(ev.PIPE.values())
        self.assertEqual((len(held), len(set(held))), (46, 46))
        for s in held:
            self.assertTrue(tr.RESERVED[0] <= s <= tr.RESERVED[1])
        self.assertEqual([len(ev.STAGES[g][3]) for g in ev.GROUPS], [12, 12, 12, 8])

    def test_budgets(self):
        self.assertGreaterEqual(tr.TRAIN_JOB_STOP, tr.WINDOW_DECISIONS + tr.TRAIN_DECISIONS)
        self.assertGreaterEqual(tr.CHECKS_STOP, 2 * tr.WINDOW_DECISIONS + 2 * tr.PHASE_DECISIONS + 2 * tr.SMOKE_STEPS)
        self.assertLessEqual(tr.CHECKS_STOP + ev.CHECKS_LIMIT, 800_000)
        self.assertGreater(tr.SMOKE_STEPS, tr.CAP10)

    def test_past_cap_share(self):
        self.assertEqual(tr.past_cap_share([10_000, 10_000]), 0)
        self.assertEqual(tr.past_cap_share([20_000]), 0.5)
        self.assertEqual(tr.past_cap_share([25_088, 5_000]), 15_088 / 30_088)

    def test_episode_rows(self):
        self.assertEqual(tr.episode_rows([{'ep': 1, 'k': 0}, {'ep': 1, 'k': 1}, {'ep': 2, 'k': 0}]), [(1, 2), (2, 1)])
        self.assertRaises(ValueError, tr.episode_rows, [{'ep': 1, 'k': 0}, {'ep': 1, 'k': 2}])
        self.assertRaises(ValueError, tr.episode_rows, [{'ep': 1, 'k': 3}])

    def test_step0_gate(self):
        ok = {k: True for k in tr.IDENT_KEYS}
        t = {'window': {'ok': True}, 'window_at_107': {'ok': True}, 'identity_train': {'108': ok, '109': dict(ok)},
             'n_phases': 144, 'smoke': {'s6': {'pass': True, 'continues_past_10k': True}, 's4': {'pass': True}}}
        self.assertTrue(tr.train_part_ok(t))
        self.assertFalse(tr.train_part_ok(dict(t, identity_train={'108': ok})))
        self.assertFalse(tr.train_part_ok(dict(t, identity_train={'108': ok, '109': dict(ok, steps_identical=False)})))
        self.assertFalse(tr.train_part_ok(dict(t, smoke={'s6': {'pass': True, 'continues_past_10k': False},
                                                         's4': {'pass': True}})))
        self.assertFalse(tr.train_part_ok(dict(t, smoke={'s6': {'pass': True, 'continues_past_10k': True}})))

    def test_prereg_id(self):
        e = {'event_id': 'X', 'kind': 'experiment_plan', 'intervention': 'M143 preregistration (lane A)'}
        self.assertEqual(tr.prereg_id([e]), 'X')
        self.assertIsNone(tr.prereg_id([dict(e, kind='measurement')]))
        self.assertIsNone(tr.prereg_id([dict(e, intervention='M139 preregistration')]))

    @staticmethod
    def _phase(alive=False, before=3, after=1, delta=1, alive_after=True, post_deaths=0):
        """Four decisions, one label at decision 2 (default: an accepted death-bomb)."""
        steps = [{'alive': True, 'post_alive': True, 'pre_deaths': 0, 'post_deaths': 0} for _ in range(4)]
        steps[2] = {'alive': alive, 'post_alive': alive_after, 'pre_deaths': 0, 'post_deaths': post_deaths}
        return [0, 0, 1, 0], {'bombs': [{'step': 2, 'alive': [alive, alive_after], 'bombs_before': before, 'bombs_after': after,
                                         'bombs_used_delta': delta}]}, steps

    def test_amendment_a_label_check(self):
        f = tr.amended_label_check
        r = f(*self._phase(), True)                                                     # the death-bomb passes
        self.assertEqual((r['ok'], r['not_alive_labels'], r['not_alive_not_accepted']), (True, [2], []))
        self.assertFalse(tr.m139.m111mod().smoke_label_check(*self._phase()[:2])['ok'])  # M111's stricter check flags it
        self.assertTrue(f(*self._phase(alive=True, after=2), True)['ok'])
        for k in (dict(delta=0, after=3), dict(after=3), dict(alive_after=False), dict(post_deaths=1)):
            self.assertFalse(f(*self._phase(**k), True)['ok'], k)                       # unconfirmed / refused / died
        lab, b, st = self._phase()
        self.assertFalse(f(lab, b, st, False)['ok'])                                    # check_phase_rows failed
        self.assertFalse(f(lab, {'bombs': []}, st, True)['ok'])                         # label without any Bomb
        self.assertFalse(f([0, 0, 0, 0], b, st, True)['ok'])                            # Bomb without a label
        self.assertFalse(f([0, 1, 0, 0], b, st, True)['ok'])                            # same number, another decision
        self.assertFalse(f(lab, {'bombs': [dict(b['bombs'][0], alive=[True, True], bombs_after=3)]}, st, True)['ok'])

    def test_amendment_a_on_the_committed_phase(self):
        d = tr.model_file(48700, 'long').parent
        read_gz = tr.wire114('long').read_gz
        st = read_gz(d / 'steps' / 'phase139.steps.jsonl.gz')
        lab = [int(r[8]) for r in read_gz(d / 'skill' / 'phase139.rows.jsonl.gz')]       # stored skill label (no numpy in CI)
        r = tr.amended_label_check(lab, json.loads((d / 'bomb' / 'phase139.json').read_text()), st, True)
        self.assertEqual((r['ok'], r['labels'], r['confirmed'], r['not_alive_labels']), (True, 3, 3, [13_470]))

    def test_no_sealed_seed_named(self):
        for n in ('m143_long_caps.py', 'm143_long_eval.py'):
            self.assertLessEqual(set(re.findall(r'\b43[01]\d\d\b', (HERE / n).read_text())), {'43000', '43099'})


def vals(ref=100, short=100, long=100, s3=100):
    v = {g: {'ref': [ref] * 36, 'short': [short] * 36, 'long': [long] * 36} for g in ev.CORE}
    v['s3h'] = {'ref': [100] * 24, 'short': [s3] * 24, 'long': [s3] * 24}
    return v


def cl(ref, short, long):
    c = {g: {'ref': 0, 'short': 0, 'long': 0} for g in ev.GROUPS}
    c['s4h'] = {'ref': ref, 'short': short, 'long': long}
    c['s3h'] = {'ref': 9, 'short': 0, 'long': 0}          # S3H never counts in C
    return c


class Rules(unittest.TestCase):
    def test_R_is_the_mean_of_row_ratios(self):
        v = vals()
        v['s4h']['long'] = [130] * 36
        self.assertEqual(ev.R(v, 'long', 'ref'), F(110, 100))

    def test_cp1(self):
        def f(v, c, gen=True, trn=True):
            return ev.cp1_rule(v, c, gen, trn, True)
        r = f(vals(long=108), cl(2, 2, 6))
        self.assertEqual((r['verdict'], r['chosen_arm'], r['self_continue']), ('PASS_UNAMBIGUOUS', 'long', True))
        self.assertEqual(f(vals(long=108), cl(2, 2, 5))['verdict'], 'PASS_BORDERLINE')
        self.assertEqual(f(vals(ref=1000, short=900, long=1079), cl(2, 2, 9))['verdict'], 'PASS_BORDERLINE')
        self.assertEqual(f(vals(long=120, s3=91), cl(2, 2, 9))['verdict'], 'MISS')
        self.assertEqual(f(vals(long=120, s3=92), cl(2, 2, 9))['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(f(vals(long=120), cl(2, 2, 1))['verdict'], 'MISS')
        self.assertEqual(f(vals(long=103), cl(2, 2, 9))['verdict'], 'MISS')
        self.assertEqual(f(vals(short=100, long=99), cl(2, 2, 9))['verdict'], 'MISS')
        self.assertEqual(f(vals(short=98, long=99), cl(2, 2, 9))['verdict'], 'FALSIFIED')
        for gen, trn in ((False, True), (True, False)):
            r = f(vals(long=120), cl(2, 2, 9), gen, trn)
            self.assertEqual((r['verdict'], r['self_continue']), ('INTEGRITY_STOP', False))

    def test_cp1_choice(self):
        g = lambda v, c: ev.cp1_rule(v, c, True, True, True)['chosen_arm']  # noqa: E731
        self.assertEqual(g(vals(short=110, long=109), cl(0, 0, 9)), 'short')
        self.assertEqual(g(vals(short=110, long=110), cl(0, 5, 4)), 'short')
        self.assertEqual(g(vals(short=110, long=110), cl(0, 5, 5)), 'long')

    def test_cap_claim(self):
        f = ev.cap_claim
        self.assertEqual(f(vals(long=108), cl(0, 2, 5), True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(f(vals(long=108), cl(0, 2, 4), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(f(vals(long=107), cl(0, 2, 9), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(f(vals(long=100), cl(0, 2, 9), True, True)['verdict'], 'FALSIFIED')
        for long in (90, 120):
            self.assertEqual(f(vals(long=long), cl(0, 2, 9), False, True)['verdict'], 'INDETERMINATE')

    def test_cp2(self):
        def f(v, c, gen=True, rp=True):
            return ev.cp2_rule(v, c, gen, rp, 'long')
        def c(ref, arm, s3ref=10, s3arm=6, s6=0):
            x = cl(ref, 0, arm)
            x['s3h'] = {'ref': s3ref, 'long': s3arm}
            x['s6e'] = {'ref': 0, 'long': s6}
            return x
        self.assertEqual(f(vals(long=105), c(10, 16))['verdict'], 'SUPPORTED')
        self.assertEqual(f(vals(long=105), c(10, 15))['verdict'], 'INDETERMINATE')
        self.assertEqual(f(vals(long=104), c(10, 16))['verdict'], 'INDETERMINATE')
        self.assertEqual(f(vals(long=105), c(10, 16, s3arm=5))['verdict'], 'INDETERMINATE')
        self.assertEqual(f(vals(long=130), c(10, 10))['verdict'], 'FALSIFIED')
        self.assertEqual(f(vals(long=99), c(10, 30))['verdict'], 'FALSIFIED')
        for g, r in ((False, True), (True, False)):
            self.assertEqual(f(vals(long=105), c(10, 16), g, r)['verdict'], 'INDETERMINATE')
        self.assertEqual(f(vals(long=105), c(10, 16, s6=3))['s6e_first_capability']['verdict'], 'SUPPORTED')
        self.assertEqual(f(vals(long=105), c(10, 16, s6=2))['s6e_first_capability']['verdict'], 'NOT_SUPPORTED')

    def test_loss_rates_and_pairs(self):
        r = ev.loss_rates([(20_000, [100, 9_999, 10_000]), (5_000, [4_999])])
        self.assertEqual((r['losses_before'], r['losses_after'], r['frames_before'], r['frames_after']), (3, 1, 15_000, 10_000))
        self.assertEqual((r['per_10k_before'], r['per_10k_after']), (2.0, 1.0))
        self.assertEqual(ev.paired({1: True, 2: True, 3: False}, {1: True, 2: False, 3: True}),
                         {'only_first': 1, 'only_second': 1, 'both': 1})
        self.assertRaises(ValueError, ev.paired, {1: True}, {2: True})


PRE = {'event_id': 'P', 'kind': 'experiment_plan', 'intervention': 'M143 preregistration'}


def cp1_event(status='succeeded', un=True, arm='long'):
    return {'event_id': 'C', 'kind': 'measurement', 'intervention': 'M143 CP1', 'status': status,
            'metrics': {'task': 'M143', 'checkpoint': 'CP1', 'cp1_unambiguous': un, 'chosen_arm': arm}}


class Gates(unittest.TestCase):
    def ns(self, **k):
        d = dict(seed=174000, stage=4, difficulty=3, arm='bomb', cand=ev.cand(48600, 'ref'), identity=False, dev=False,
                 check=False)
        return types.SimpleNamespace(**dict(d, **k))

    def test_val(self):
        self.assertFalse(ev.seed_allowed(self.ns(), []))
        for w in ev.WHO:
            self.assertTrue(ev.seed_allowed(self.ns(cand=ev.cand(48700, w)), [PRE]))
        for k in (dict(seed=42152), dict(seed=171000), dict(seed=174100), dict(stage=5, difficulty=1), dict(difficulty=1),
                  dict(seed=43050), dict(arm='none'), dict(cand='m139_lateh125stack_of_48600')):
            self.assertFalse(ev.seed_allowed(self.ns(**k), [PRE]), k)

    def test_dev(self):
        d = dict(seed=42152, dev=True, cand=ev.cand(48600, 'long'))
        ok = [PRE, cp1_event()]
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE]))
        self.assertTrue(ev.seed_allowed(self.ns(**d), ok))
        self.assertFalse(ev.seed_allowed(self.ns(**dict(d, cand=ev.cand(48600, 'short'))), ok))
        self.assertFalse(ev.seed_allowed(self.ns(**dict(d, cand=ev.cand(48600, 'ref'))), ok))
        self.assertTrue(ev.seed_allowed(self.ns(**dict(d, cand=ev.cand(48600, 'ref'), stage=6, difficulty=1)), ok))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE, cp1_event(un=False)]))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE, cp1_event('review_required')]))
        am = {'event_id': 'A', 'kind': 'experiment_plan', 'intervention': 'M143 Amendment A', 'parent_ids': ['C']}
        self.assertTrue(ev.seed_allowed(self.ns(**d), [PRE, cp1_event('review_required', False), am]))
        self.assertFalse(ev.seed_allowed(self.ns(**d), [PRE, am, cp1_event('review_required', False)]))

    def test_identity_and_check(self):
        self.assertTrue(ev.seed_allowed(self.ns(seed=159650, identity=True), []))
        self.assertFalse(ev.seed_allowed(self.ns(seed=159651, identity=True), []))
        self.assertTrue(ev.seed_allowed(self.ns(seed=174990, check=True), []))
        self.assertFalse(ev.seed_allowed(self.ns(seed=174991, check=True), []))


class Wiring(unittest.TestCase):
    def test_bound_modules(self):
        ev.bind()
        self.assertEqual((ev.m112.TASK_ID, ev.e9.TASK_ID), ('M143', 'M143'))
        self.assertIs(ev.m112.seed_allowed, ev.seed_allowed)
        self.assertEqual(ev.m112.ME, ev.ME)
        self.assertEqual(ev.m112.CP2_PROJECTION_MARGIN, ev.e9._PRISTINE['CP2_PROJECTION_MARGIN'])
        self.assertEqual(ev.e9._m112_who(ev.cand(48500, 'long')), ev.e9._PRISTINE['B89'])

    def test_ref_model_gate(self):
        for p in ev.PARENTS:
            self.assertEqual(ev.committed_model_sha(ev.cand(p, 'ref')), tr.LATEH_SHA[p])
            self.assertEqual(tr.sha256(ev.model_path(ev.cand(p, 'ref'))), tr.LATEH_SHA[p])

    def test_identity_sources_committed(self):
        for v in ev.IDENTITIES.values():
            self.assertTrue(pathlib.Path(f'{v[4]}.json').exists(), v[4])

    def test_specs_and_budget(self):
        s = ev.run_specs('cp1', 48600, 'long')
        self.assertEqual((len(s), len({(x[0], x[4]) for x in s})), (44, 44))
        self.assertEqual(sum(x[-1] for x in s), ev.CP1_JOB_STOP)
        s = ev.run_specs('cp2', 48600, 'long')
        self.assertEqual((len(s), sum(x[-1] for x in s)), (64, ev.CP2_JOB_LINE))
        s = ev.run_specs('cp2', 48600, 'ref')
        self.assertEqual((len(s), {x[0] for x in s}, sum(x[-1] for x in s)), (16, {'s6e'}, ev.CP2_REF_LINE))
        worst1 = tr.CHECKS_STOP + ev.CHECKS_LIMIT + 6 * tr.TRAIN_JOB_STOP + 9 * ev.CP1_JOB_STOP
        self.assertLessEqual(worst1, ev.TOTAL_HARD_STOP)
        self.assertTrue(ev.cp2_launch(12_000_000)[0])
        self.assertFalse(ev.cp2_launch(13_000_000)[0])

    def test_late_loss_report_on_committed_m139_val(self):
        """The loss-rate reading reproduces the brief's premise row (M139 CP1 ARM S4H: 39 of 93 losses from frame 10,000)."""
        eps = []
        for p in ev.PARENTS:
            d = ev.RESULTS / 'm139-cp1arm-20261215' / f'cp1-{p}' / 'cp1' / 's4h' / f'm139_lateh125stack_of_{p}' / 'bomb'
            for x in range(159650, 159662):
                b = json.loads((d / f'{x}.bomb.json').read_text())
                eps.append((json.loads((d / f'{x}.json').read_text())['decisions'], [z['step'] for z in b['life_losses']]))
        r = ev.loss_rates(eps)
        self.assertEqual((r['losses_before'] + r['losses_after'], r['losses_after']), (93, 39))

    def test_outputs_if_present(self):
        for cp in ('cp1', 'cp2'):
            f = ev.OUT_DIR / f'{cp}.json'
            if f.exists():
                self.assertIn('rule', json.loads(f.read_text()))


if __name__ == '__main__':
    unittest.main()
