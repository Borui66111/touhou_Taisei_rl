"""Tests for research/rsi/m116_hn_combo.py (M116: M110 HN-107 vs M106 ARM-B-89 as the BOMB-stack base on Stage 3
Normal + Stage 3 Hard; pins, rebinding, seeds, budget, clears rules, gates)."""
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m116_hn_combo as m  # noqa: E402
import m112_b89_combo as m112  # noqa: E402
import m113_b89_frontier as m113  # noqa: E402


def _c(rn, an, rh, ah):
    return {'s3n': {'b89': rn, 'hn': an}, 's3h': {'b89': rh, 'hn': ah}}


def _ns(**kw):
    d = dict(seed=142000, stage=3, difficulty=2, arm='bomb', cand='m110_hn_of_48500', identity=False, dev=False,
             check=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M116 preregistration (lane B)', 'event_id': 'T-1'}
CP1_OK = {'kind': 'measurement', 'intervention': 'M116 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
          'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}


class Design(unittest.TestCase):
    def test_pins_and_rebound(self):
        self.assertEqual(m._sha256(HERE / 'm113_b89_frontier.py'), m.M113_SHA)
        self.assertEqual(m._sha256(HERE / 'm112_b89_combo.py'), m.M112_SHA)
        self.assertEqual(m112.TASK_ID, 'M116')
        self.assertEqual(m112.GROUPS, ('s3n', 's3h'))
        self.assertEqual(m113.GROUPS, ('s3n', 's3h'))
        self.assertEqual(m112.OUT_DIR, m.OUT_DIR)
        self.assertEqual(m112.ME, m.ME)
        self.assertIs(m112.seed_scan, m.seed_scan)

    def test_arms(self):
        self.assertEqual(m.cand(48600, 'b89'), 'm106_bomb_of_48600')
        self.assertEqual(m.cand(48600, 'hn'), 'm110_hn_of_48600')
        self.assertEqual([m.who_of_arm(c) for c in m.ALL_CANDS], ['b89'] * 3 + ['hn'] * 3)
        self.assertTrue(all(m112.who_of(c) == m112.B89 for c in m.ALL_CANDS))       # learned layer for both arms
        with self.assertRaises(ValueError):
            m.who_of_arm('m75_arm_of_48600')

    def test_models_pinned_and_manifest(self):
        for c in m.ALL_CANDS:
            self.assertTrue(m.model_path(c).exists(), c)
            self.assertIsNotNone(m.committed_model_sha(c), c)
        self.assertEqual(m.committed_model_sha('m106_bomb_of_48500'), m112.B89_SHA[48500])
        self.assertEqual(m.committed_model_sha('m110_hn_of_48700'), m.HN_SHA[48700])
        self.assertTrue(str(m.model_path('m110_hn_of_48600')).endswith(
            'm110-cp1-20261212/cp1-48600/m110_hn_of_48600/cp2_model_phase107.pt'))

    def test_stages(self):
        self.assertEqual(m.STAGES['s3n'][:3], (3, 2, 20000))
        self.assertEqual(m.STAGES['s3h'][:3], (3, 3, 20000))
        self.assertEqual(m112.group_of(3, 3), 's3h')
        self.assertEqual(m112.group_of(3, 2), 's3n')

    def test_seeds(self):
        val = [s for g in m.GROUPS for s in m.STAGES[g][3]]
        self.assertEqual(len(set(val)), 16)
        self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for s in val + m.PIPELINE_SEEDS))
        self.assertTrue(set(m.PIPE.values()) | set(m.PIPE_EXTRA_S3H) <= set(m.PIPELINE_SEEDS))
        self.assertFalse(set(val) & set(m.PIPELINE_SEEDS))
        self.assertFalse(set(val + m.PIPELINE_SEEDS) & m.SEALED)
        self.assertFalse(any(lo <= s <= hi for s in val + m.PIPELINE_SEEDS for lo, hi in m.USED))
        self.assertFalse(any(138000 <= s <= 138999 for s in val))                      # lane A's M114 block
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))

    def test_budget(self):
        self.assertEqual(m.CP1_JOB_WORST, 640_480)
        self.assertEqual(m.CP2_JOB_WORST, 1_280_960)
        self.assertEqual(m.REPLAY_RESERVE, 40_030)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (5_500_000, 6_500_000))
        worst = m.STEP0_LIMIT + 3 * m.CP1_JOB_WORST + 3 * m.CP2_JOB_WORST + m.REPLAY_RESERVE
        self.assertEqual(worst, 6_004_350)
        self.assertLessEqual(worst, m.TOTAL_HARD_STOP)

    def test_specs_seed_major(self):
        s = m112.specs('cp1', 48600)
        self.assertEqual(len(s), 32)
        self.assertEqual(s[0], ('s3n', 'm106_bomb_of_48600', 3, 2, 142000, False, 20015))
        self.assertEqual(s[1], ('s3n', 'm110_hn_of_48600', 3, 2, 142000, False, 20015))
        self.assertEqual(s[3], ('s3h', 'm110_hn_of_48600', 3, 3, 142100, False, 20015))
        self.assertEqual(sum(x[-1] for x in s), m.CP1_JOB_WORST)
        s2 = m112.specs('cp2', 48500)
        self.assertEqual(len(s2), 64)
        self.assertTrue(all(x[5] and x[4] in m.DEV_SEEDS for x in s2))
        self.assertEqual(sum(x[-1] for x in s2), m.CP2_JOB_WORST)

    def test_identity(self):
        (c, st, d, seed, ref), = m.IDENTITIES.values()
        self.assertEqual(m.who_of_arm(c), 'b89')
        self.assertEqual((st, d), m.STAGES['s3n'][:2])
        for suf in ('json', 'bomb.json', 'learned.json', 'm97obs.json', 'stage.json', 'trace.jsonl.gz',
                    'shield.jsonl.gz'):
            self.assertTrue(pathlib.Path(f'{ref}.{suf}').exists(), f'{ref}.{suf}')


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(_c(8, 16, 0, 0))                     # +8, each stage ARM >= REF
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(r['pooled'], {'b89': 8, 'hn': 16})
        self.assertEqual(m.cp1_rule(_c(8, 14, 0, 0))['verdict'], 'PASS_STOP')        # +6
        self.assertEqual(m.cp1_rule(_c(8, 7, 0, 9))['verdict'], 'PASS_STOP')         # +8 but S3N ARM < REF
        self.assertEqual(m.cp1_rule(_c(8, 6, 0, 10))['verdict'], 'INDETERMINATE')    # S3N ARM < REF - 1
        self.assertEqual(m.cp1_rule(_c(8, 12, 0, 0))['verdict'], 'INDETERMINATE')    # +4
        self.assertEqual(m.cp1_rule(_c(8, 8, 0, 0))['verdict'], 'FALSIFIED')         # pooled 0
        self.assertEqual(m.cp1_rule(_c(8, 6, 1, 2))['verdict'], 'FALSIFIED')         # pooled -1

    def test_final(self):
        ok = {'s3n': True, 's3h': True}
        r = m.final_rule(_c(24, 32, 0, 0), True, {'s3n': True})      # no ARM S3H clear: no S3H replay needed
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['replay_required_stages'], ['s3n'])
        self.assertEqual(m.final_rule(_c(24, 32, 0, 1), True, {'s3n': True})['verdict'], 'INDETERMINATE')  # S3H replay
        self.assertEqual(m.final_rule(_c(24, 32, 0, 1), True, ok)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(_c(24, 31, 0, 0), True, ok)['verdict'], 'INDETERMINATE')   # +7
        self.assertEqual(m.final_rule(_c(24, 21, 0, 11), True, ok)['verdict'], 'INDETERMINATE')  # S3N < REF - 2
        self.assertEqual(m.final_rule(_c(24, 22, 0, 10), True, ok)['verdict'], 'SUPPORTED')      # S3N = REF - 2
        self.assertEqual(m.final_rule(_c(24, 32, 0, 0), False, ok)['verdict'], 'INDETERMINATE')  # non-genuine
        self.assertEqual(m.final_rule(_c(24, 24, 0, 0), True, ok)['verdict'], 'FALSIFIED')

    def test_s3h_capability(self):
        self.assertEqual(m.s3h_capability({'b89': 3, 'hn': 2}, {'b89': True, 'hn': True}), {'b89': True, 'hn': False})
        self.assertEqual(m.s3h_capability({'b89': 0, 'hn': 5}, {'hn': False}), {'b89': False, 'hn': False})

    def test_boss_share(self):
        b = {'a/1': [[10, 1, 3], [20, 0, -1]], 'b/2': [[5, 1, 3], [6, 1, 5]]}
        self.assertEqual(m.boss_share(b), {'life_losses': 4, 'boss_active': 3, 'boss_phase_hist': {'3': 2, '5': 1}})

    def test_replay_targets(self):
        rep = {'report': {'s3n': {'hn': {'lowest_clear': [42152, 48500]}, 'b89': {'genuine_clears': 9}},
                          's3h': {'hn': {'lowest_clear': None}, 'b89': {'genuine_clears': 3}}}}
        self.assertEqual(m.replay_targets(rep), [('hn', 's3n'), ('b89', 's3h')])


class Gates(unittest.TestCase):
    def test_cp2_gate_unambiguous_only(self):
        self.assertEqual(m112.cp2_gate([PRE, CP1_OK]), 'T-2')
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, status='review_required')]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, metrics={'cp1_unambiguous': False, 'cp1_pass': True})]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, intervention='M115 CP1 (lane B)')]))

    def test_seed_allowed(self):
        self.assertFalse(m112.seed_allowed(_ns(), events=[]))
        self.assertTrue(m112.seed_allowed(_ns(), events=[PRE]))
        self.assertTrue(m112.seed_allowed(_ns(cand='m106_bomb_of_48600'), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(cand='m75_arm_of_48600'), events=[PRE]))      # not an M116 arm
        self.assertTrue(m112.seed_allowed(_ns(seed=142100, difficulty=3), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(seed=142100), events=[PRE]))                  # S3H seed on S3N
        self.assertFalse(m112.seed_allowed(_ns(seed=142000, difficulty=1), events=[PRE]))    # S3 Easy: no
        self.assertFalse(m112.seed_allowed(_ns(seed=141200), events=[PRE]))                  # M115's seeds: no
        self.assertFalse(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE]))         # dev needs CP1 gate
        self.assertTrue(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, CP1_OK]))
        self.assertTrue(m112.seed_allowed(_ns(seed=142991, difficulty=3, check=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=142000, check=True), events=[]))
        self.assertTrue(m112.seed_allowed(_ns(seed=129205, cand='m106_bomb_of_48600', identity=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=129205, cand='m110_hn_of_48600', identity=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=43000), events=[PRE]))


if __name__ == '__main__':
    unittest.main()
