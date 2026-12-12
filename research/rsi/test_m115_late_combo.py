"""Tests for research/rsi/m115_late_combo.py (M115: M111 LATE-107 vs M106 ARM-B-89 as the BOMB-stack base on Stage 5/6
Easy + Stage 3 Normal; pins, rebinding, seeds, budget, score rules, gates)."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m115_late_combo as m  # noqa: E402
import m112_b89_combo as m112  # noqa: E402


def _v(s5, s6, s3, n=24):
    """values per group: REF all 10,000; ARM = 10,000 x ratio."""
    out = {}
    for g, r in (('s5e', s5), ('s6e', s6), ('s3n', s3)):
        out[g] = {'b89': [Fraction(10000)] * n, 'late': [Fraction(10000) * Fraction(r)] * n}
    return out


def _c(r5=7, a5=7, r6=0, a6=0, r3=24, a3=24):
    return {'s5e': {'b89': r5, 'late': a5}, 's6e': {'b89': r6, 'late': a6}, 's3n': {'b89': r3, 'late': a3}}


def _ns(**kw):
    d = dict(seed=141000, stage=5, difficulty=1, arm='bomb', cand='m111_late_of_48500', identity=False, dev=False,
             check=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M115 preregistration (lane B)', 'event_id': 'T-1'}
CP1_OK = {'kind': 'measurement', 'intervention': 'M115 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
          'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}


class Design(unittest.TestCase):
    def test_m112_pinned_and_rebound(self):
        self.assertEqual(m._sha256(HERE / 'm112_b89_combo.py'), m.M112_SHA)
        self.assertEqual(m.M112_SHA[:8], '4f580ac7')
        self.assertEqual(m112.TASK_ID, 'M115')
        self.assertEqual(m112.PREREG_MARK, 'M115 preregistration')
        self.assertEqual(m112.CP1_MARK, 'M115 CP1')
        self.assertEqual(m112.OUT_DIR, m.OUT_DIR)
        self.assertEqual(m112.ME[-1], str(HERE / 'm115_late_combo.py'))
        self.assertEqual(m112.ALL_CANDS, m.ALL_CANDS)
        self.assertIs(m112.model_path, m.model_path)
        self.assertIs(m112.committed_model_sha, m.committed_model_sha)
        self.assertIs(m112.seed_scan, m.seed_scan)

    def test_arms(self):
        self.assertEqual(m.cand(48600, 'b89'), 'm106_bomb_of_48600')
        self.assertEqual(m.cand(48600, 'late'), 'm111_late_of_48600')
        self.assertEqual(len(m.ALL_CANDS), 6)
        self.assertEqual(m.who_of_arm('m111_late_of_48700'), 'late')
        self.assertEqual(m.who_of_arm('m106_bomb_of_48700'), 'b89')
        with self.assertRaises(ValueError):
            m.who_of_arm('m75_arm_of_48500')
        # M112's view: both arms are learned-Bomb arms (learned layer installed / learned record required)
        self.assertEqual(m112.who_of('m111_late_of_48500'), m112.B89)
        self.assertEqual(m112.who_of('m106_bomb_of_48500'), m112.B89)
        self.assertEqual(m.REF, m112.B89)

    def test_models_pinned_and_manifest(self):
        self.assertEqual({p: h[:8] for p, h in m.LATE_SHA.items()},
                         {48500: '4672d401', 48600: '8995cd24', 48700: 'c3298e4a'})
        for p in m.PARENTS:
            late = m.model_path(m.cand(p, 'late'))
            self.assertEqual(late.name, 'cp2_model_phase107.pt')
            self.assertIn(f'm111-cp1-20261212/cp1-{p}/m111_late_of_{p}', str(late))
            self.assertEqual(m.committed_model_sha(m.cand(p, 'late')), m.LATE_SHA[p])
            self.assertEqual(m.committed_model_sha(m.cand(p, 'b89')), m112.B89_SHA[p])
            self.assertEqual(m.model_path(m.cand(p, 'b89')).name, 'cp2_model_phase89.pt')

    def test_stages(self):
        self.assertEqual({g: v[:3] for g, v in m.STAGES.items()},
                         {'s5e': (5, 1, 30000), 's6e': (6, 1, 30000), 's3n': (3, 2, 20000)})
        self.assertEqual(m112.STAGES, m.STAGES)

    def test_seeds(self):
        val = [s for v in m.STAGES.values() for s in v[3]]
        self.assertEqual(val, list(range(141000, 141008)) + list(range(141100, 141108)) + list(range(141200, 141208)))
        self.assertEqual(m.PIPELINE_SEEDS, list(range(141990, 142000)))
        allv = val + m.PIPELINE_SEEDS
        self.assertEqual(len(set(allv)), len(allv))
        self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for s in allv))
        self.assertTrue(all(m.LANE_B[0] <= s <= m.LANE_B[1] for s in allv))
        self.assertFalse(set(allv) & set(m.DEV_SEEDS))
        self.assertFalse(set(allv) & m.SEALED)
        self.assertFalse(any(137000 <= s <= 139999 for s in allv))
        self.assertTrue(set(m.PIPE.values()) | set(m.PIPE_EXTRA_S3N) <= set(m.PIPELINE_SEEDS))
        self.assertIn((140000, 140999), m.USED)

    def test_budget(self):
        self.assertEqual(m.CP1_JOB_WORST, 1_280_720)
        self.assertGreaterEqual(m.CP1_JOB_STOP, m.CP1_JOB_WORST)
        self.assertEqual(m.CP2_JOB_WORST, 2_561_440)
        self.assertEqual(m.REPLAY_RESERVE, 80_045)
        self.assertLessEqual(m.STEP0_LIMIT + 3 * m.CP1_JOB_STOP, m.TOTAL_HARD_STOP)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (6_000_000, 7_000_000))

    def test_cp2_launch(self):
        ok, stop, proj = m.cp2_launch(2_300_000, {48500: 700_000, 48600: 720_000, 48700: 690_000})
        self.assertEqual(stop, (7_000_000 - 2_300_000 - 80_045) // 3)
        self.assertTrue(ok)
        self.assertEqual(proj[48600], 2 * 720_000 * Fraction(105, 100))
        ok, stop, _ = m.cp2_launch(2_300_000, {48500: 760_000, 48600: 700_000, 48700: 700_000})
        self.assertFalse(ok)                                       # 1,596,000 > 1,539,985
        ok, stop, _ = m.cp2_launch(200_000, {48500: 600_000, 48600: 600_000, 48700: 600_000})
        self.assertEqual(stop, (7_000_000 - 200_000 - 80_045) // 3)            # always below the worst case
        self.assertLess(stop, m.CP2_JOB_WORST)

    def test_specs_seed_major(self):
        s = m112.specs('cp1', 48600)
        self.assertEqual(len(s), 48)
        self.assertEqual(s[0], ('s5e', 'm106_bomb_of_48600', 5, 1, 141000, False, 30015))
        self.assertEqual(s[1], ('s5e', 'm111_late_of_48600', 5, 1, 141000, False, 30015))
        self.assertEqual(s[5], ('s3n', 'm111_late_of_48600', 3, 2, 141200, False, 20015))
        self.assertEqual(sum(x[-1] for x in s), m.CP1_JOB_WORST)
        s2 = m112.specs('cp2', 48500)
        self.assertEqual(len(s2), 96)
        self.assertTrue(all(x[5] and x[4] in m.DEV_SEEDS for x in s2))
        self.assertEqual(sum(x[-1] for x in s2), m.CP2_JOB_WORST)

    def test_identities(self):
        for g, (c, st, d, seed, ref) in m.IDENTITIES.items():
            self.assertEqual(m.who_of_arm(c), 'b89')
            self.assertEqual((st, d), m.STAGES[g][:2])
            for suf in ('json', 'bomb.json', 'learned.json', 'm97obs.json', 'trace.jsonl.gz', 'shield.jsonl.gz'):
                self.assertTrue(pathlib.Path(f'{ref}.{suf}').exists(), f'{ref}.{suf}')


class Rules(unittest.TestCase):
    def test_cp1(self):
        self.assertEqual(m.cp1_rule(_v('1.20', '1.10', '1.00'))['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(m.cp1_rule(_v('1.08', '1.08', '0.95'))['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(_v('1.08', '1.08', '0.9499'))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp1_rule(_v('1.30', '0.99', '1.10'))['verdict'], 'PASS_STOP')    # S6 < 1.00
        self.assertEqual(m.cp1_rule(_v('1.15', '1.15', '0.99'))['verdict'], 'PASS_STOP')    # S3N < 1.00
        self.assertEqual(m.cp1_rule(_v('1.10', '1.05', '1.20'))['verdict'], 'INDETERMINATE')  # score 1.075 < 1.08
        self.assertEqual(m.cp1_rule(_v('1.00', '0.99', '1.20'))['verdict'], 'FALSIFIED')    # 0.995 < 1.00
        r = m.cp1_rule(_v('1.20', '1.00', '1.00'))
        self.assertEqual(r['score'], Fraction(110, 100))
        self.assertFalse(r['unambiguous_pass'])                                              # score < 1.15
        self.assertTrue(m.cp1_rule(_v('1.30', '1.00', '1.00'))['unambiguous_pass'])

    def test_final(self):
        ok = {'s5e': True, 's6e': True, 's3n': True}
        r = m.final_rule(_v('1.12', '1.08', '0.95', 48), _c(7, 9, 0, 1, 24, 22), True, ok)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['arm_cleared_stages'], ['s5e', 's6e', 's3n'])
        self.assertEqual(m.final_rule(_v('1.12', '1.08', '0.95', 48), _c(7, 6), True, ok)['verdict'],
                         'INDETERMINATE')                                                    # S5 clears < REF
        self.assertEqual(m.final_rule(_v('1.12', '1.08', '0.94', 48), _c(), True, ok)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(_v('1.12', '1.07', '1.00', 48), _c(), True, ok)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(_v('1.20', '1.20', '1.00', 48), _c(), False, ok)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(_v('1.20', '1.20', '1.00', 48), _c(), True, dict(ok, s3n=False))['verdict'],
                         'INDETERMINATE')
        # a stage without an ARM clear needs no replay
        self.assertEqual(m.final_rule(_v('1.20', '1.20', '1.00', 48), _c(a6=0), True, dict(ok, s6e=False))['verdict'],
                         'SUPPORTED')
        self.assertEqual(m.final_rule(_v('0.99', '1.00', '1.20', 48), _c(), True, ok)['verdict'], 'FALSIFIED')

    def test_s6_capability(self):
        self.assertTrue(m.s6_capability(3, True))
        self.assertFalse(m.s6_capability(2, True))
        self.assertFalse(m.s6_capability(5, False))


class Gates(unittest.TestCase):
    def test_cp2_gate_unambiguous_only(self):
        self.assertEqual(m112.cp2_gate([PRE, CP1_OK]), 'T-2')
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, status='review_required')]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, metrics={'cp1_unambiguous': False, 'cp1_pass': True})]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, intervention='M113 CP1 (lane B)')]))

    def test_seed_allowed(self):
        self.assertFalse(m112.seed_allowed(_ns(), events=[]))
        self.assertTrue(m112.seed_allowed(_ns(), events=[PRE]))
        self.assertTrue(m112.seed_allowed(_ns(cand='m106_bomb_of_48600'), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(cand='m75_arm_of_48600'), events=[PRE]))      # not an M115 arm
        self.assertTrue(m112.seed_allowed(_ns(seed=141100, stage=6), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(seed=141100), events=[PRE]))                  # S6 seed on S5
        self.assertTrue(m112.seed_allowed(_ns(seed=141200, stage=3, difficulty=2), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(seed=141200, stage=3, difficulty=1), events=[PRE]))  # S3 Easy: no
        self.assertFalse(m112.seed_allowed(_ns(seed=129000), events=[PRE]))                  # M112's seeds: no
        self.assertFalse(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE]))         # dev needs CP1 gate
        self.assertTrue(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, CP1_OK]))
        self.assertTrue(m112.seed_allowed(_ns(seed=141990, check=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=141000, check=True), events=[]))
        self.assertTrue(m112.seed_allowed(_ns(seed=129001, cand='m106_bomb_of_48600', identity=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=129001, cand='m111_late_of_48600', identity=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=43000), events=[PRE]))


class AmendmentA(unittest.TestCase):
    """Supervisor Cycle 76 (brief 2026-12-12-d rank 1): CP2 with REF reused from the M112 CP2 B89 dev episodes."""

    def test_cp2_gate_amendment_a(self):
        # the real M115 CP1 (T-378) is status review_required with cp1_unambiguous true: only Amendment A opens CP2
        cp1 = dict(CP1_OK, status='review_required', metrics={'cp1_unambiguous': True, 'cp1_pass': True})
        amend = {'kind': 'experiment_plan', 'intervention': 'M115 Amendment A (supervisor Cycle 76)', 'event_id': 'T-3',
                 'parent_ids': ['T-2', 'T-1'], 'metrics': {'cites': ['T-2', 'T-1']}}
        self.assertIsNone(m112.cp2_gate([PRE, cp1]))                                   # no amendment: stop
        self.assertEqual(m112.cp2_gate([PRE, cp1, amend]), 'T-2')
        self.assertIsNone(m112.cp2_gate([PRE, amend, cp1]))                            # amendment must follow CP1
        self.assertIsNone(m112.cp2_gate([PRE, cp1, dict(amend, parent_ids=['T-1'], metrics={})]))   # must cite CP1
        self.assertIsNone(m112.cp2_gate([PRE, cp1, dict(amend, intervention='M113 Amendment A')]))  # other task
        self.assertIsNone(m112.cp2_gate([PRE, cp1, dict(amend, kind='measurement')]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(cp1, metrics={'cp1_pass': False}), amend]))     # CP1 must pass
        self.assertTrue(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, cp1, amend]))
        self.assertTrue(m112.seed_allowed(_ns(seed=42152, dev=True, cand='m106_bomb_of_48600', stage=3, difficulty=2),
                                          events=[PRE, cp1, amend]))              # identity-gate REF dev episode
        self.assertFalse(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, cp1]))

    def test_run_specs_arm_only_on_cp2(self):
        self.assertEqual(m.run_specs('cp1', 48600), m112.specs('cp1', 48600))
        s = m.run_specs('cp2', 48700)
        self.assertEqual(len(s), 48)
        self.assertTrue(all(x[1] == 'm111_late_of_48700' and x[5] and x[4] in m.DEV_SEEDS for x in s))
        self.assertEqual(s[0], ('s5e', 'm111_late_of_48700', 5, 1, 42152, True, 30015))
        self.assertEqual(s[2], ('s3n', 'm111_late_of_48700', 3, 2, 42152, True, 20015))
        self.assertEqual(sum(x[-1] for x in s), m.CP2_ARM_JOB_WORST)

    def test_budget_amendment_a(self):
        self.assertEqual(m.CP2_ARM_JOB_WORST, 1_280_720)
        self.assertEqual(m.IDENTITY_WORST, 80_045)
        used = 2_352_873                                     # through CP1 (T-378)
        self.assertLessEqual(m.CP2_ARM_JOB_WORST, (m.TOTAL_HARD_STOP - used - m.IDENTITY_WORST) // 3)
        # worst case 6,355,123 <= the unchanged 7.0M hard stop (expected about 4.8M, the brief)
        self.assertLessEqual(used + m.IDENTITY_WORST + 3 * m.CP2_ARM_JOB_WORST + m.REPLAY_RESERVE, m.TOTAL_HARD_STOP)

    def test_rebound_restores(self):
        before = (m112.TASK_ID, list(m112.ALL_CANDS))
        with self.assertRaises(RuntimeError):
            with m.rebound(TASK_ID='M112', ALL_CANDS=['x']):
                self.assertEqual(m112.TASK_ID, 'M112')
                raise RuntimeError('boom')
        self.assertEqual((m112.TASK_ID, list(m112.ALL_CANDS)), before)
        self.assertEqual(before[0], 'M115')

    def test_identity_passed(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(m.identity_passed(d))
            f = pathlib.Path(d) / m.ID_DIR / 'identity.json'
            f.parent.mkdir()
            ok = {g: {'pass': True, 'equal': {'report': True, 'trace': True}} for g in m.GROUPS}
            f.write_text(json.dumps({'pass': True, 'identity': ok}))
            self.assertTrue(m.identity_passed(d))
            f.write_text(json.dumps({'pass': True, 'identity': dict(ok, s6e={'pass': True, 'equal': {'trace': False}})}))
            self.assertFalse(m.identity_passed(d))
            f.write_text(json.dumps({'pass': True, 'identity': {'s5e': ok['s5e']}}))
            self.assertFalse(m.identity_passed(d))

    def test_ref_dev_reuse(self):
        # the committed M112 CP2 B89 dev episodes (manifests checked, M112's integrity checks): 48 per stage, means =
        # the supervisor's recount (S5E 15,448.81, S6E 16,813.08, S3N 15,264.85)
        ref = m.load_ref_dev()
        self.assertIsNotNone(ref)
        want = {'s5e': '15448.81', 's6e': '16813.08', 's3n': '15264.85'}
        for g in m.GROUPS:
            self.assertEqual(len(ref[g]), 48)
            self.assertTrue(all(m.who_of_arm(x['cand']) == 'b89' and x['ep']['task'] == 'M112' for x in ref[g]))
            self.assertEqual(sorted({x['seed'] for x in ref[g]}), m.DEV_SEEDS)
            self.assertEqual(f"{float(m112.mean([x['ep']['value20'] for x in ref[g]])):.2f}", want[g])
        for g in m.GROUPS:
            for suf in ('json', 'bomb.json', 'learned.json', 'm97obs.json', 'stage.json', 'trace.jsonl.gz',
                        'shield.jsonl.gz'):
                self.assertTrue(pathlib.Path(f'{m.ref_dev_prefix(g, m.ID_LINEAGE, m.ID_SEED)}.{suf}').exists())


if __name__ == '__main__':
    unittest.main()
