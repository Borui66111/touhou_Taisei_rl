"""Pure tests for SEALED-3 (sealed3_eval.py): block-3 / Stage 3 Easy guards, check seeds, the 15:00 SGT gate, ledger
order (human_review then plan), budget rule, one-shot refusal, value20, summaries, the gap, genuine clears and the G2
ledger record. No native episode, no torch."""
import datetime
import json
import pathlib
import re
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sealed3_eval as s3  # noqa: E402


class Guards(unittest.TestCase):
    def test_block_3_only_stage3_easy(self):
        self.assertEqual(s3.BLOCK_3, tuple(range(43032, 43048)))
        for seed in (43032, 43047):
            self.assertEqual(s3.check_episode_seed(seed, 'agent', True), seed)
            self.assertEqual(s3.check_episode_seed(seed, 'teacher', True), seed)
        for seed in (43000, 43015, 43016, 43031, 43048, 43099, 42152, 139990):
            with self.assertRaises(SystemExit):
                s3.check_episode_seed(seed, 'agent', True)
        for st, d, cap in ((1, 1, 20000), (3, 2, 20000), (3, 3, 20000), (5, 1, 20000), (3, 1, 10000)):
            with self.assertRaises(SystemExit):
                s3.check_episode_seed(43040, 'agent', True, st, d, cap)

    def test_check_seeds(self):
        self.assertEqual(s3.check_episode_seed(42152, 'agent', False), 42152)
        self.assertEqual(s3.check_episode_seed(42158, 'agent', False), 42158)
        self.assertEqual(s3.check_episode_seed(42152, 'teacher', False, cap=10000), 42152)
        for who, seed, cap in (('agent', 42153, 20000), ('agent', 42152, 10000), ('teacher', 42152, 20000),
                               ('teacher', 42158, 10000), ('agent', 43032, 20000), ('teacher', 43032, 10000)):
            with self.assertRaises(SystemExit):
                s3.check_episode_seed(seed, who, False, cap=cap)

    def test_time_gate(self):
        sgt = datetime.timezone(datetime.timedelta(hours=8))
        self.assertFalse(s3.time_ok(datetime.datetime(2026, 12, 13, 14, 59, 59, tzinfo=sgt)))
        self.assertTrue(s3.time_ok(datetime.datetime(2026, 12, 13, 15, 0, 0, tzinfo=sgt)))

    def test_budget(self):
        w = s3.CAP + s3.EP_SLACK
        self.assertTrue(s3.can_launch(0, 0))
        self.assertTrue(s3.can_launch(s3.SEALED_BUDGET - w, 0))
        self.assertFalse(s3.can_launch(s3.SEALED_BUDGET - w, 1))
        self.assertFalse(s3.can_launch(450_000, 2 * w))
        self.assertEqual(s3.SEALED_BUDGET, 500_000)

    def test_block_3_spent(self):
        if not (HERE / 'evidence' / 'sealed_3_20261213' / 'result.json').exists():
            self.skipTest('no SEALED-3 result yet')
        with self.assertRaises(SystemExit):
            s3.refuse_if_done()

    def test_refuse_if_done(self):
        with tempfile.TemporaryDirectory() as d:
            s3.refuse_if_done(d)
            p = pathlib.Path(d) / 'sealed_3_20261213'
            p.mkdir()
            (p / 'result.json').write_text('{}')
            with self.assertRaises(SystemExit):
                s3.refuse_if_done(d)

    def test_ledger_order(self):
        hr = {'kind': 'human_review', 'event_id': 'T-1', 'intervention': s3.HUMAN_REVIEW_MARK + ' the approval',
              'observation': 'quoted: "' + s3.APPROVAL_QUOTE + '"'}
        plan = {'kind': 'experiment_plan', 'event_id': 'T-2', 'intervention': s3.PLAN_MARK + ' (lane A)'}
        self.assertEqual(s3.ledger_records([hr, plan]), ('T-1', 'T-2'))
        self.assertEqual(s3.ledger_records([plan, hr]), ('T-1', None))          # plan must follow the record
        self.assertEqual(s3.ledger_records([dict(hr, observation='no quote'), plan]), (None, None))
        self.assertEqual(s3.ledger_records([dict(hr, kind='measurement'), plan]), (None, None))

    def test_run_preconditions(self):
        sgt = datetime.timezone(datetime.timedelta(hours=8))
        late = datetime.datetime(2026, 12, 13, 16, 0, tzinfo=sgt)
        hr = {'kind': 'human_review', 'event_id': 'T-1', 'intervention': s3.HUMAN_REVIEW_MARK,
              'observation': s3.APPROVAL_QUOTE}
        plan = {'kind': 'experiment_plan', 'event_id': 'T-2', 'intervention': s3.PLAN_MARK}
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / 'sealed_3_20261213'
            (out / 'checks').mkdir(parents=True)
            (out / 'checks' / 'checks.json').write_text(json.dumps({'all_pass': True}))
            orig = s3.refuse_if_done        # its default evidence dir is bound at import; point it at the tmp dir
            try:
                s3.refuse_if_done = lambda evid=pathlib.Path(d): orig(evid)
                with self.assertRaises(SystemExit):
                    s3.run_preconditions(out, [hr, plan], now=late - datetime.timedelta(hours=2))   # 14:00 SGT
                with self.assertRaises(SystemExit):
                    s3.run_preconditions(out, [hr], now=late)                                       # no plan
                with self.assertRaises(SystemExit):
                    s3.run_preconditions(pathlib.Path(d) / 'other', [hr, plan], now=late)          # dir name
                self.assertEqual(s3.run_preconditions(out, [hr, plan], now=late), ('T-1', 'T-2'))
                (out / 'checks' / 'checks.json').write_text(json.dumps({'all_pass': False}))
                with self.assertRaises(SystemExit):
                    s3.run_preconditions(out, [hr, plan], now=late)
                (pathlib.Path(d) / 'sealed_3_x').mkdir()
                (pathlib.Path(d) / 'sealed_3_x' / 'result.json').write_text('{}')
                (out / 'checks' / 'checks.json').write_text(json.dumps({'all_pass': True}))
                with self.assertRaises(SystemExit):                                               # one-shot
                    s3.run_preconditions(out, [hr, plan], now=late)
            finally:
                s3.refuse_if_done = orig

    def test_agent_pins(self):
        self.assertEqual(s3.AGENT_SHA256, '29329b3d486e7cccf810a2585b3f32b38b71dbffe6eef5a05b419b5ee55bebfb')
        self.assertEqual(s3.AGENT_REL, 'm75_arm_of_48700/cp3_model_phase107.pt')
        self.assertEqual(s3.committed_sha(s3.M75_DIR / 'SHA256SUMS', s3.AGENT_REL), s3.AGENT_SHA256)
        self.assertEqual((s3.H_STAR, s3.STAGE, s3.EASY, s3.CAP), (30, 3, 1, 20000))
        self.assertEqual(set(s3.PINS), {'tti_shield.py', 'm81_tti_shield.py', 'm56_normal_gate.py'})
        for f, h in s3.PINS.items():
            self.assertEqual(s3.sha256(HERE / f), h, f)

    def test_dev_reference_files(self):
        for s in s3.DEV_SEEDS:
            j = json.loads((s3.AGENT_DEV_DIR / f'{s}.json').read_text())
            self.assertEqual((j['stage'], j['difficulty'], j['cap'], j['cand'], j['arm'], j['model_sha256']),
                             (3, 1, 20000, 'm75_arm_of_48700', 'combo', s3.AGENT_SHA256))
        clears = [s for s in s3.DEV_SEEDS if json.loads((s3.AGENT_DEV_DIR / f'{s}.json').read_text())['report']['cleared']]
        self.assertEqual(min(clears), 42158)             # the agent check seed on a clear and VID-3's seed
        self.assertIn(42158, s3.AGENT_CHECK_SEEDS)

    def test_driver_not_imported_by_training_code(self):
        offenders = []
        files = list(HERE.glob('*.py')) + list((HERE.parents[1] / 'my_test' / 'native_rl').glob('*.py'))
        for f in files:
            if f.name in ('sealed3_eval.py', 'sealed_eval.py') or f.name.startswith('test_'):
                continue
            txt = f.read_text(errors='ignore')
            if f.name == 'sealed2_eval.py':              # SEALED-2 driver: BLOCK_2 = range(43016, 43032) (end exclusive)
                self.assertIsNone(re.search(r'\bsealed3_eval\b', txt), f.name)
                self.assertEqual(re.findall(r'\b430(?:3[2-9]|4[0-7])\b', txt), ['43032'], f.name)
                continue
            if f.name == 'vid3_milestone_video.py':      # G4 render driver: dev 42158 only, names no sealed seed
                self.assertIsNone(re.search(r'\b430\d\d\b', txt), f.name)
                continue
            if re.search(r'\bsealed3_eval\b', txt) or re.search(r'\b430(3[2-9]|4[0-7])\b', txt):
                offenders.append(f.name)
        self.assertEqual(offenders, [])


class Analysis(unittest.TestCase):
    def test_value20(self):
        self.assertEqual(s3.value20({'cleared': True, 'alive_frames': 17157}), 20000)
        self.assertEqual(s3.value20({'cleared': False, 'alive_frames': 9000}), 9000)

    def test_summary_and_gap(self):
        per = [{'seed': 1, 'cleared': True, 'won': True, 'deaths': 2, 'bombs': 0, 'alive': 17000, 'frames': 17100,
                'value20': 20000, 'fatal_outward': 0, 'first_hit': 10, 'genuine_clear': True},
               {'seed': 2, 'cleared': False, 'won': False, 'deaths': 3, 'bombs': 0, 'alive': 8000, 'frames': 8200,
                'value20': 8000, 'fatal_outward': 0, 'first_hit': None, 'genuine_clear': None},
               {'seed': 3, 'status': 'not_run'}]
        s = s3.summarize(per)
        self.assertEqual((s['episodes'], s['clears'], s['genuine_clears'], s['deaths'], s['bombs']), (2, 1, 1, 5, 0))
        self.assertEqual(s['mean_value20'], 14000.0)
        self.assertEqual(s['not_run'], [3])
        per[0]['genuine_clear'] = False
        self.assertEqual(s3.summarize(per)['genuine_clears'], 0)
        g = s3.gap({'clears': 4, 'deaths': 46, 'mean_value20': 13000.0, 'mean_alive_report_only': 12000.0}, s)
        self.assertEqual(g['clears'], 3)
        self.assertEqual(g['deaths'], 41)

    def test_genuine(self):
        final = {'episode_status': 2, 'stage_clear': 1, 'game_over': 0, 'practice_mode': 0, 'continues_used': 0,
                 'bombs_used': 0, 'stage_id': 3}
        obs = {'final': final, 'config_stock': True, 'invulnerable_unexplained_alive_frames': 0}
        ep = {'report': {'cleared': True, 'frames': 17299}, 'difficulty_values': [1], 'bombs': 0}
        self.assertEqual(s3.genuine(ep, obs), (True, []))
        self.assertFalse(s3.genuine(ep, dict(obs, invulnerable_unexplained_alive_frames=3))[0])
        self.assertFalse(s3.genuine(ep, dict(obs, final=dict(final, stage_id=1)))[0])
        self.assertFalse(s3.genuine(dict(ep, bombs=1), obs)[0])
        self.assertFalse(s3.genuine(dict(ep, report={'cleared': True, 'frames': 20000}), obs)[0])
        self.assertFalse(s3.genuine(dict(ep, difficulty_values=[2]), obs)[0])


class Ledger(unittest.TestCase):
    def test_g2_record_precedes_any_sealed_3_number(self):
        evs = [json.loads(l) for l in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines()]
        sealed3 = [i for i, e in enumerate(evs) if str(e.get('intervention', '')).startswith('SEALED-3')]
        if not sealed3:
            self.skipTest('no SEALED-3 event yet')
        first = evs[sealed3[0]]
        self.assertEqual(first['kind'], 'human_review')
        self.assertIn('2026-12-01 12:15 SGT', first['observation'])
        self.assertIn(s3.APPROVAL_QUOTE, first['observation'])
        self.assertIn('G2', first['observation'])
        self.assertEqual(first['metrics']['sealed_episodes_played_before_this_event'], 0)


if __name__ == '__main__':
    unittest.main()
