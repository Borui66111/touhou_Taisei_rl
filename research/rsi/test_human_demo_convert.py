#!/usr/bin/env python3
"""Source tests for human_demo_convert.py (H1). Pure: TSR parsing on committed replays, the input-flag model,
refusal rules, trace comparison and the dataset card. No simulator, no torch."""
import gzip
import json
import pathlib
import struct
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import human_demo_convert as h  # noqa: E402

M3 = HERE / 'evidence/m3_replay_render_20261129'
H1 = HERE / 'evidence/h1_human_demo_convert_20261129'


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(line) for line in f if line.strip()]


class Parse(unittest.TestCase):
    def test_committed_m3_replay(self):
        r = h.parse_tsr((M3 / 'e7_dagger_seed48700.tsr').read_bytes())
        self.assertEqual(len(r['stages']), 1)
        st = r['stages'][0]
        self.assertEqual((st['stage'], st['rng_seed'], st['diff'], st['plr_char'], st['plr_shot']), (1, 42152, 1, 0, 0))
        self.assertEqual(st['num_events'], len(st['events']))
        self.assertEqual(st['events'][-1][1], h.EV_OVER)
        self.assertEqual(h.check_supported(st), st['events'][-1][0])

    def test_checksum_detects_modification(self):
        data = bytearray((M3 / 'e7_dagger_seed48700.tsr').read_bytes())
        data[10:12] = struct.pack('<H', 13 | h.COMPRESSION_BIT)
        with self.assertRaises(h.ReplayError):
            h.parse_tsr(bytes(data))
        with self.assertRaises(h.ReplayError):
            h.parse_tsr(b'not a replay at all')

    def test_stage_checksum_function(self):
        st = h.parse_tsr((M3 / 'e2_risk_teacher.tsr').read_bytes())['stages'][0]
        self.assertEqual(h.stage_checksum(st), st['checksum'])
        st2 = dict(st, rng_seed=st['rng_seed'] + 1)
        self.assertNotEqual(h.stage_checksum(st2), st['checksum'])


def stage(events, **kw):
    return dict({'flags': 0, 'events': events}, **kw)


class Refusals(unittest.TestCase):
    def test_gamepad_continue_cheat_and_over(self):
        over = (100, h.EV_OVER, 0)
        for bad in [(5, h.EV_AXIS_LR, 3), (5, h.EV_CONTINUE, 0), (5, h.EV_PRESS, h.KEY_IDDQD)]:
            with self.assertRaises(h.ReplayError):
                h.check_supported(stage([bad, over]))
        with self.assertRaises(h.ReplayError):
            h.check_supported(stage([(1, h.EV_PRESS, h.KEY_UP)]))
        with self.assertRaises(h.ReplayError):
            h.check_supported(stage([over], flags=2))
        self.assertEqual(h.check_supported(stage([(1, h.EV_PRESS, h.KEY_UP), over])), 100)


class InputModel(unittest.TestCase):
    def test_press_release_inflags_death(self):
        m = h.InputModel([(1, h.EV_PRESS, h.KEY_UP), (1, h.EV_PRESS, h.KEY_SHOT), (3, h.EV_PRESS, h.KEY_LEFT),
                          (4, h.EV_RELEASE, h.KEY_UP), (6, h.EV_INFLAGS, 32 | 8 | 16)])
        self.assertEqual(m.frame(0), (0, 0))
        fl, _ = m.frame(1)
        self.assertEqual(h.flags_to_action(fl), 1)  # up
        self.assertTrue(fl & h.INFLAG[h.KEY_SHOT])
        fl, _ = m.frame(3)
        self.assertEqual(h.flags_to_action(fl), 5)  # up-left
        fl, _ = m.frame(4)
        self.assertEqual(h.flags_to_action(fl), 3)  # left
        m.realdeath()
        fl, _ = m.frame(5)
        self.assertEqual(fl, 32)  # movement cleared, shot kept (player_realdeath)
        fl, _ = m.frame(6)
        self.assertEqual(h.flags_to_action(fl), 4 + 9)  # right + focus from EV_INFLAGS
        self.assertEqual(h.flags_to_buttons(fl, 0), 32 | 8 | 16)

    def test_skills_and_apply_once(self):
        m = h.InputModel([(2, h.EV_PRESS, h.KEY_BOMB), (5, h.EV_PRESS, h.KEY_SPECIAL)])
        self.assertEqual(m.frame(2)[1], 1)
        self.assertEqual(m.frame(2)[1], 0)  # a non-advancing step re-uses frame 2 without a second Bomb
        self.assertEqual(m.frame(5)[1], 2)
        self.assertEqual(h.flags_to_buttons(0, 1), h.BUTTON_BOMB)
        self.assertEqual(h.flags_to_buttons(0, 2), h.BUTTON_SPECIAL)

    def test_action_table_matches_env(self):
        dirs = {0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0), 5: (-1, -1), 6: (1, -1), 7: (-1, 1), 8: (1, 1)}
        for a, (dx, dy) in dirs.items():
            fl = (1 if dy < 0 else 0) | (2 if dy > 0 else 0) | (4 if dx < 0 else 0) | (8 if dx > 0 else 0)
            self.assertEqual(h.flags_to_action(fl), a)
            self.assertEqual(h.flags_to_action(fl | 16), a + 9)
        self.assertEqual(h.flags_to_action(1 | 2), 0)  # opposite keys cancel, as in player_applymovement

    def test_committed_m3_events_reproduce_logged_actions(self):
        """The flag model alone (no simulator) reproduces every logged M3 action, given the trace's deaths."""
        for name in ('e7_dagger_seed48700', 'e2_risk_teacher'):
            st = h.parse_tsr((M3 / f'{name}.tsr').read_bytes())['stages'][0]
            m = h.InputModel(st['events'], st['plr_inputflags'])
            prev = 0
            for r in read_gz(M3 / f'{name}.trace.jsonl.gz'):
                f = r['lf'] - 1
                fl, _ = m.frame(f)
                self.assertEqual(h.flags_to_action(fl), r['move'], (name, r['i']))
                if r['deaths'] > prev:
                    m.realdeath()
                prev = r['deaths']


class Compare(unittest.TestCase):
    def test_committed_conversion_matches_trace(self):
        steps_p = H1 / 'm3__e7_dagger_seed48700.steps.jsonl.gz'
        if not steps_p.exists():
            self.skipTest('H1 evidence not committed yet')
        res = h.compare(read_gz(steps_p), read_gz(M3 / 'e7_dagger_seed48700.trace.jsonl.gz'))
        self.assertTrue(res['pass'], res)
        self.assertEqual(res['steps_converter'], 4997)

    def test_mismatch_detected(self):
        tr = read_gz(M3 / 'e7_dagger_seed48700.trace.jsonl.gz')[:50]
        steps = [{'action': r['move'], 'post_alive': r['alive'], 'deaths': r['deaths'], 'x': r['x'], 'y': r['y'],
                  'logical_frame': r['lf'] - 1, 'post_logical_frame': r['lf'], 'hit': False} for r in tr]
        self.assertTrue(h.compare(steps, tr)['pass'])
        steps[10] = dict(steps[10], action=(steps[10]['action'] + 1) % 18)
        self.assertEqual(h.compare(steps, tr)['action_mismatches'], 1)

    def test_validation_summary(self):
        p = H1 / 'validation.json'
        if not p.exists():
            self.skipTest('H1 evidence not committed yet')
        v = json.loads(p.read_text())
        self.assertTrue(v['all_pass'])
        self.assertEqual(v['passed'], v['replays'])
        for r in v['results']:
            self.assertTrue(r['roundtrip']['identical'], r['name'])
            self.assertEqual(r['comparison']['action_mismatches'], 0, r['name'])


class Card(unittest.TestCase):
    def test_card_statistics(self):
        meta = {'rng_seed': 47001, 'stage': 1, 'difficulty': 1, 'source_tsr_sha256': 'x'}
        steps = []
        for k in range(200):
            steps.append({'logical_frame': k + 1, 'post_logical_frame': k + 2, 'action': 0 if k % 2 else 4,
                          'shot_held': True, 'skill': 1 if k == 7 else 0, 'pre_vulnerable': True, 'hit': k == 150,
                          'teacher_top2_margin': 0.5 if k < 100 else 2.0, 'teacher_argmax': 0})
        c = h.dataset_card([(meta, steps)], name='t', source_policy='human', purpose='test')
        self.assertEqual(c['states_game_frames'], 200)
        self.assertAlmostEqual(c['stay_share'], 0.5)
        self.assertAlmostEqual(c['teacher_near_tie_share_top2_margin_lt_1'], 0.5)
        self.assertAlmostEqual(c['share_within_120_frames_before_death_of_labelling_policy'], 120 / 200)
        self.assertEqual(c['bomb_presses'], 1)
        self.assertEqual(c['game_seeds']['dev_eval_used'], [])


if __name__ == '__main__':
    unittest.main()
