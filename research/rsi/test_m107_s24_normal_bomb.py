"""Tests for research/rsi/m107_s24_normal_bomb.py (pure parts; no simulator, no torch). Run in its own process:
importing m107 rebinds the pinned M103 driver's module constants."""
import pathlib
import sys
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m107_s24_normal_bomb as m  # noqa: E402

m103 = m.m103
m98 = m103.m98


class Pins(unittest.TestCase):
    def test_pins_match_files(self):
        for f, h in (('m103_new_stages_bomb.py', m.M103_SHA), ('m98_shield_bomb.py', m103.M98_SHA),
                     ('m89_hard_probe.py', m103.M89_SHA), ('m97_s3_clear_confirm.py', m98.M97_SHA if hasattr(m98, 'M97_SHA')
                                                           else 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'),
                     ('tti_shield_bomb.py', 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e')):
            self.assertEqual(m98.sha256(HERE / f), h)

    def test_rule_unchanged(self):
        self.assertEqual((m98.tsb.H, m98.tsb.FALLBACK, m98.tsb.T_BOMB), (30, True, 10))


class Binding(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((m103.TASK_ID, m103.PREREG_MARK, m103.EASY), ('M107', 'M107 preregistration', 2))
        self.assertEqual(m103.STAGES, (2, 4))
        self.assertEqual(m103.GROUP, {2: 's2n', 4: 's4n'})
        self.assertEqual(m103.VAL, {2: list(range(126200, 126208)), 4: list(range(126300, 126308))})
        self.assertEqual(m103.PIPE, {2: 126290, 4: 126390})
        self.assertEqual(m103.OUT_DIR, m.OUT_DIR)
        self.assertEqual(m103.JOB['cp1'], 'm107-cp1-20261211')
        self.assertIs(m103.seed_scan, m.seed_scan)
        self.assertEqual((m103.CAP, m103.CP1_JOB, m103.CP2_JOB, m103.TOTAL_HARD_STOP),
                         (20_000, 520_000, 590_000, 3_500_000))          # M103's lines, unchanged

    def test_rebind_sets_normal(self):
        for st in (2, 4):
            m103.rebind(st)
            self.assertEqual((m98.TASK_ID, m98.STAGE, m98.DIFF, m98.GROUP), ('M107', st, 2, m.GROUP[st]))
            self.assertEqual((m98.SEEDS, m98.CHECK_SEED), (m.VAL[st], m.PIPE[st]))
            m89 = m103.rebind_m89(st)
            self.assertEqual((m89.STAGE, m89.HARD, m89.CP1_SEEDS, m89.CHECK_SEED), (st, 2, m.VAL[st], m.PIPE[st]))

    def test_seeds_in_block_not_crossing(self):
        for st in (2, 4):
            for s in m.VAL[st] + [m.PIPE[st]]:
                self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])
                self.assertFalse(43000 <= s <= 43099 or 126000 <= s <= 126199 or 136000 <= s <= 136999)

    def test_seed_gate(self):
        ok = m103.seed_ok
        self.assertTrue(ok(2, 126290, 'bomb', check=True))
        self.assertFalse(ok(2, 126290, 'none', check=True))
        self.assertFalse(ok(2, 135690, 'bomb', check=True))                 # M103's pipeline is not M107's
        self.assertFalse(ok(2, 126200, 'bomb'))                             # val needs the prereg
        self.assertTrue(ok(4, 126307, 'none', prereg='T-x'))
        self.assertFalse(ok(4, 126207, 'bomb', prereg='T-x'))
        self.assertFalse(ok(2, 42152, 'bomb', dev=True, prereg='T-x'))
        self.assertTrue(ok(2, 42152, 'bomb', dev=True, prereg='T-x', opened=(2,)))
        self.assertFalse(ok(2, 42152, 'none', dev=True, prereg='T-x', opened=(2,)))

    def test_gate_requires_normal(self):
        import argparse
        a = argparse.Namespace(stage=2, seed=126290, arm='bomb', dev=False, check=True, identity=False,
                               difficulty=2, cand='m75_arm_of_48500')
        with mock.patch.object(m103, 'prereg_id', return_value=None), \
                mock.patch.object(m103, 'cp2_stages', return_value=[]):
            self.assertTrue(m103._gate(a))
            a.difficulty = 1
            self.assertFalse(m103._gate(a))

    def test_cp2_gate_reads_m107_events_only(self):
        ev = [{'kind': 'measurement', 'status': 'succeeded', 'metrics': {'task': 'M103', 'checkpoint': 'CP1',
                                                                         'cp2_stages': [2, 4]}}]
        with mock.patch.object(m103, '_events', return_value=ev):
            self.assertEqual(m103.cp2_stages(), [])
        ev.append({'kind': 'measurement', 'status': 'succeeded', 'metrics': {'task': 'M107', 'checkpoint': 'CP1',
                                                                             'cp2_stages': [4]}})
        with mock.patch.object(m103, '_events', return_value=ev):
            self.assertEqual(m103.cp2_stages(), [4])

    def test_specs_normal(self):
        with mock.patch.object(m103, 'cp2_stages', return_value=[2]):
            s1, s2 = m103.specs(48500, 'cp1'), m103.specs(48600, 'cp2')
        self.assertEqual(len(s1), 32)
        self.assertTrue(all(x[3] == 2 for x in s1 + s2))
        self.assertEqual({x[5] for x in s1[:16]}, {'bomb'})
        self.assertEqual(len(s2), 16)

    def test_rules_unchanged(self):
        self.assertEqual(m103.stage_verdict(0, 1199, 1000), 'FALSIFIED')
        self.assertEqual(m103.stage_verdict(0, 1200, 1000), 'INDETERMINATE')
        self.assertEqual(m103.stage_verdict(2, 100, 1000, 3, True), 'SUPPORTED')
        self.assertEqual(m103.cp1_rule(1, 1), {'pass': True, 'unambiguous': False, 'genuine': 1, 'reported': 1})

    def test_runner_mode_mapping(self):
        with mock.patch.object(m103, 'main', side_effect=lambda argv: argv) as mm:
            self.assertEqual(m.main(['m107-cp1', '--parent', '48500'])[0], 'm103-cp1')
            self.assertEqual(m.main(['collect', '--cp', 'cp1'])[0], 'collect')
            self.assertEqual(mm.call_count, 2)


if __name__ == '__main__':
    unittest.main()
