#!/usr/bin/env python3
"""H1: convert a Taisei replay (.tsr) into (state, action) training pairs by re-playing it in the rebuilt
simulator. Brief claude/taisei-rsi-worker-brief-20261129-f.md/-g task H1; strategy §8 (human demonstrations).

Pipeline (fail-closed at every step):
  1. parse   TSR v14 (struct version 14 | compression bit, zstd): header, stage metadata, input events.
             One stage is converted (--stage-index, default 0). Keyboard input only (gamepad axis events,
             continues and cheat events are refused). Stage practice is inferred from the starting lives.
             The simulator's re-recorded stage metadata must reproduce the input's starting conditions
             (seed, stage, difficulty, character, shot, lives, bombs, power, position, ...), otherwise the
             replay is refused (e.g. later stages of a story run, which carry resources over).
  2. replay  reset the simulator with the replay's own RNG seed, stage, difficulty, character and shot
             mode, then step one logic frame at a time. The input of each frame is the game's own
             player input-flag model, rebuilt from the events exactly as src/player.c does it:
             EV_PRESS/EV_RELEASE of a movement/focus/shot key set/clear its flag, EV_INFLAGS replaces
             the flags, and the movement flags are cleared when the player's death is realised
             (player_realdeath; observed as the deaths counter rising). KEY_BOMB / KEY_SPECIAL presses
             become one-frame Bomb / Special button presses. Events of frame f apply to the step that
             starts at logical frame f.
  3. extract per step: the 546-feature skill observation (torch_ppo.skill_features) of the pre-step state,
             the 18-way movement action (direction + focus, env.DIRECTIONS order), the skill (0 none,
             1 Bomb, 2 Special), shot held, alive / hit / death / Bomb flags, position, logical frame.
  4. verify  (a) the simulator's own re-recorded replay must contain exactly the same gameplay events
             (press/release/inflags/axis/continue/over) as the input replay, and (b) the episode must end
             at the replay's EV_OVER frame. Either mismatch means the conversion is not faithful: no
             output is written.

Seeds: the replay's RNG seed must not be an evaluation seed (42152-42167) or a sealed seed (43000-43099)
unless --allow-eval-seed is given (only for the validation on the agent's own replays, which are never
used as training data).

Modes:
  convert  TSR -> <out>.npz (obs float32 N x 546, action, skill, shot, alive, hit, ...) + <out>.json
  validate run `convert` on the agent's committed M3/M7 replays and compare every extracted action and
           state with the committed traces (acceptance test of H1); writes validation.json
  parse    print the parsed header/metadata/event summary (no simulator)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(ROOT / 'research' / 'rsi'))

SCHEMA = 'taisei_human_demo_v1'
MAGIC = bytes((0x68, 0x6f, 0x6e, 0x6f, 0xe2, 0x9d, 0xa4, 0x75, 0x6d, 0x69))
VERSION_TS104000_REV1 = 14
COMPRESSION_BIT = 0x8000
EV_PRESS, EV_RELEASE, EV_OVER, EV_AXIS_LR, EV_AXIS_UD, EV_CHECK_DESYNC, EV_FPS, EV_INFLAGS, EV_CONTINUE, \
    EV_RESUME = range(10)
GAMEPLAY_EVENTS = (EV_PRESS, EV_RELEASE, EV_OVER, EV_AXIS_LR, EV_AXIS_UD, EV_INFLAGS, EV_CONTINUE)
# src/config.h KEYDEFS order (KeyIndex): replays store these indices
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_FOCUS, KEY_SHOT, KEY_BOMB, KEY_SPECIAL, KEY_SKIP = range(9)
KEY_IDDQD, KEY_HAHAIWIN, KEY_POWERUP, KEY_POWERDOWN = 11, 12, 14, 15
# src/player.h INFLAGS bits
INFLAG = {KEY_UP: 1, KEY_DOWN: 2, KEY_LEFT: 4, KEY_RIGHT: 8, KEY_FOCUS: 16, KEY_SHOT: 32, KEY_SKIP: 64}
INFLAGS_MOVE = 1 | 2 | 4 | 8
# my_test/native_rl/taisei_ffi.py buttons
BUTTON = {1: 1, 2: 2, 4: 4, 8: 8, 16: 16, 32: 32}  # UP DOWN LEFT RIGHT FOCUS SHOT share bit values
BUTTON_BOMB, BUTTON_SPECIAL = 64, 128
# env.DIRECTIONS order: stay, up, down, left, right, up-left, up-right, down-left, down-right
DIRECTION_INDEX = {(0, 0): 0, (0, -1): 1, (0, 1): 2, (-1, 0): 3, (1, 0): 4,
                   (-1, -1): 5, (1, -1): 6, (-1, 1): 7, (1, 1): 8}
EVAL_SEEDS = set(range(42152, 42168))
SEALED = set(range(43000, 43100))
STAGE_FIELDS = ('flags', 'stage', 'start_time', 'rng_seed', 'diff', 'skip_frames', 'plr_points',
                'plr_total_lives_used', 'plr_total_bombs_used', 'plr_total_continues_used', 'plr_char',
                'plr_shot', 'plr_pos_x', 'plr_pos_y', 'plr_power', 'plr_lives', 'plr_life_fragments',
                'plr_bombs', 'plr_bomb_fragments', 'plr_inputflags', 'plr_graze', 'plr_point_item_value',
                'plr_points_final', 'plr_stage_lives_used_final', 'plr_stage_bombs_used_final',
                'plr_stage_continues_used_final', 'num_events', 'checksum')
STAGE_FMT = '<IHQQBHQBBBBBHHHBHBHBIIQBBBHI'  # src/replay/write.c replay_write_stage, version 14
# stage metadata that describes the starting conditions; the simulator's re-recorded replay must match the
# input on all of them (stage, seed, difficulty, character, shot, initial player resources and position)
INITIAL_STATE_FIELDS = ('stage', 'rng_seed', 'diff', 'skip_frames', 'plr_points', 'plr_total_lives_used',
                        'plr_total_bombs_used', 'plr_total_continues_used', 'plr_char', 'plr_shot', 'plr_pos_x',
                        'plr_pos_y', 'plr_power', 'plr_lives', 'plr_life_fragments', 'plr_bombs',
                        'plr_bomb_fragments', 'plr_inputflags', 'plr_graze', 'plr_point_item_value')
PLR_START_LIVES = 2  # src/player.h; stage practice starts with PLR_STGPRACTICE_LIVES = PLR_MAX_LIVES instead


class ReplayError(ValueError):
    pass


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256(path):
    return sha256_bytes(pathlib.Path(path).read_bytes())


# ------------------------------------------------------------------ pure: TSR parsing (tested)
def _zstd():
    try:
        from compression import zstd  # Python >= 3.14
    except ImportError:
        from backports import zstd
    return zstd


def stage_checksum(st):
    """src/replay/rw_common.c replay_struct_stage_metadata_checksum, version 14 (uint32 arithmetic)."""
    cs = (st['stage'] + st['rng_seed'] + st['diff'] + st['skip_frames'] + st['plr_points'] + st['plr_char']
          + st['plr_shot'] + st['plr_pos_x'] + st['plr_pos_y'] + st['plr_power'] + st['plr_lives']
          + st['plr_life_fragments'] + st['plr_bombs'] + st['plr_bomb_fragments'] + st['plr_inputflags']
          + st['num_events'] + st['plr_total_lives_used'] + st['plr_total_continues_used']
          + st['plr_total_continues_used'] + st['flags'] + st['plr_graze'] + st['plr_point_item_value']
          + st['plr_points_final'])
    return (1 + ~cs) & 0xFFFFFFFF


def parse_tsr(data):
    """Return {'version', 'game_version', 'playername', 'flags', 'stages': [stage dict + 'events']}."""
    if data[:10] != MAGIC:
        raise ReplayError('not a Taisei replay (bad magic)')
    version, = struct.unpack_from('<H', data, 10)
    if version != (VERSION_TS104000_REV1 | COMPRESSION_BIT):
        raise ReplayError(f'unsupported replay struct version {version:#x} (need 14, compressed: Taisei 1.4 format)')
    game_version = struct.unpack_from('<BBBH', data, 12)
    events_offset, = struct.unpack_from('<I', data, 17)
    zstd = _zstd()
    dec = zstd.ZstdDecompressor()
    meta = dec.decompress(data[21:])
    o = 0
    n = meta[o]
    o += 1
    playername = meta[o:o + n].decode('utf-8', errors='replace')
    o += n
    flags, nstages = struct.unpack_from('<IH', meta, o)
    o += 6
    stages = []
    size = struct.calcsize(STAGE_FMT)
    for _ in range(nstages):
        st = dict(zip(STAGE_FIELDS, struct.unpack_from(STAGE_FMT, meta, o)))
        o += size
        if stage_checksum(st) != st['checksum']:
            raise ReplayError('stage metadata checksum mismatch (corrupt or modified replay)')
        stages.append(st)
    if o != len(meta):
        raise ReplayError(f'{len(meta) - o} unexpected trailing metadata bytes')
    if events_offset >= len(data):
        raise ReplayError('event offset beyond end of file')
    dec = zstd.ZstdDecompressor()
    ev = dec.decompress(data[events_offset:])
    if len(ev) % 7:
        raise ReplayError('event stream length is not a multiple of 7')
    recs = [struct.unpack_from('<IBH', ev, 7 * k) for k in range(len(ev) // 7)]
    if sum(s['num_events'] for s in stages) != len(recs):
        raise ReplayError('event count does not match the stage metadata')
    k = 0
    for st in stages:
        st['events'] = recs[k:k + st['num_events']]
        k += st['num_events']
    return {'version': version, 'game_version': list(game_version), 'playername': playername,
            'flags': flags, 'stages': stages}


def check_supported(stage):
    """v1 scope: keyboard-only, no continues/cheats. (The initial player state is checked after the run:
    the simulator's re-recorded stage metadata must equal the input's, see INITIAL_STATE_FIELDS.)"""
    if stage['flags'] & 0b11:
        raise ReplayError('replay uses continues or cheats (stage flags) — refused')
    for f, t, v in stage['events']:
        if t in (EV_AXIS_LR, EV_AXIS_UD):
            raise ReplayError(f'gamepad analog input at frame {f} — record with the keyboard (v1)')
        if t == EV_CONTINUE:
            raise ReplayError(f'continue at frame {f} — refused')
        if t == EV_PRESS and v in (KEY_IDDQD, KEY_HAHAIWIN, KEY_POWERUP, KEY_POWERDOWN):
            raise ReplayError(f'cheat key {v} at frame {f} — refused')
    overs = [f for f, t, _ in stage['events'] if t == EV_OVER]
    if len(overs) != 1 or stage['events'][-1][1] != EV_OVER:
        raise ReplayError('replay must end with exactly one EV_OVER event')
    return overs[0]


class InputModel:
    """The game's own input-flag model (src/player.c player_event / player_realdeath), per frame."""

    def __init__(self, events, initial_flags=0):
        self.by_frame = {}
        for f, t, v in events:
            self.by_frame.setdefault(f, []).append((t, v))
        self.flags = initial_flags
        self.applied = set()

    def frame(self, f):
        """Apply the events of frame f (once: a step that does not advance the logical frame re-uses the
        flags); return (inflags, skill) for the step starting at frame f."""
        skill = 0
        if f in self.applied:
            return self.flags, 0
        self.applied.add(f)
        for t, v in self.by_frame.get(f, ()):
            if t == EV_PRESS and v in INFLAG:
                self.flags |= INFLAG[v]
            elif t == EV_RELEASE and v in INFLAG:
                self.flags &= ~INFLAG[v]
            elif t == EV_INFLAGS:
                self.flags = v
            elif t == EV_PRESS and v == KEY_BOMB:
                skill = 1
            elif t == EV_PRESS and v == KEY_SPECIAL:
                skill = 2 if skill == 0 else skill
        return self.flags, skill

    def realdeath(self):
        self.flags &= ~INFLAGS_MOVE


def flags_to_action(flags):
    dx = bool(flags & INFLAG[KEY_RIGHT]) - bool(flags & INFLAG[KEY_LEFT])
    dy = bool(flags & INFLAG[KEY_DOWN]) - bool(flags & INFLAG[KEY_UP])
    return DIRECTION_INDEX[(dx, dy)] + (9 if flags & INFLAG[KEY_FOCUS] else 0)


def flags_to_buttons(flags, skill):
    b = flags & (1 | 2 | 4 | 8 | 16 | 32)  # identical bit layout for these six
    if skill == 1:
        b |= BUTTON_BOMB
    elif skill == 2:
        b |= BUTTON_SPECIAL
    return b


def gameplay_events(events):
    return [e for e in events if e[1] in GAMEPLAY_EVENTS]


# ------------------------------------------------------------------ native conversion
def convert(tsr, out_prefix, library, resource_path, allow_eval_seed=False, stage_index=0):
    import numpy as np
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.taisei_ffi import STATUS_RUNNING
    from native_rl.torch_ppo import skill_features
    from risk_aware_teacher import risk_aware_scores

    data = pathlib.Path(tsr).read_bytes()
    rpy = parse_tsr(data)
    if not 0 <= stage_index < len(rpy['stages']):
        raise ReplayError(f'stage index {stage_index} out of range ({len(rpy["stages"])} stages)')
    st = rpy['stages'][stage_index]
    practice = st['plr_lives'] != PLR_START_LIVES  # stage practice starts with max lives (src/stage.c)
    over = check_supported(st)
    seed = st['rng_seed']
    if (seed in EVAL_SEEDS or seed in SEALED) and not allow_eval_seed:
        raise ReplayError(f'replay seed {seed} is an evaluation/sealed seed — refused as training data')
    if seed in SEALED:
        raise ReplayError('sealed seeds 43000-43099 are never replayed')
    cfg = EnvConfig(library_path=library, resource_path=resource_path, stage_id=st['stage'], difficulty=st['diff'],
                    character=st['plr_char'], shot_mode=st['plr_shot'], practice=practice,
                    max_frames=over + 10, frames_per_action=1)
    model = InputModel(st['events'], st['plr_inputflags'])
    obs_rows, rows = [], []
    with tempfile.TemporaryDirectory() as td:
        rerec = pathlib.Path(td) / 're.tsr'
        with TaiseiEnv(cfg) as env:
            obs, _ = env.reset(seed=seed)
            snap = env.prev
            i = 0
            while snap[0].episode_status == STATUS_RUNNING:
                f = int(snap[0].logical_frame)
                if f >= over and int(snap[0].gameover_frame) < 0:
                    break  # the recording stopped here with the stage still running (time cap / quit)
                if f > over:
                    raise ReplayError(f'episode still running after the replay end (frame {f} > EV_OVER {over})')
                flags, skill = model.frame(f)
                pre_alive = bool(obs['skill_state'][0])
                pre_vulnerable = pre_alive and not bool(obs['player'][7])
                obs_rows.append(skill_features(obs))
                sc = risk_aware_scores(obs)  # E2 teacher scores: card statistics only, never the label
                ranked = sorted(sc, reverse=True)
                deaths0, bombs0 = int(snap[0].deaths), int(snap[0].bombs_used)
                snap = env.native.step(flags_to_buttons(flags, skill), frames=1)
                env.prev = snap
                obs = env._observe(snap)
                post_alive = bool(obs['skill_state'][0])
                died = int(snap[0].deaths) > deaths0
                if died:
                    model.realdeath()
                rows.append({'i': i, 'logical_frame': f, 'post_logical_frame': int(snap[0].logical_frame),
                             'action': flags_to_action(flags), 'skill': skill,
                             'shot_held': bool(flags & INFLAG[KEY_SHOT]), 'inflags': flags,
                             'pre_alive': pre_alive, 'pre_vulnerable': pre_vulnerable, 'post_alive': post_alive,
                             'teacher_argmax': max(range(18), key=lambda j: (sc[j], -j)),
                             'teacher_top2_margin': ranked[0] - ranked[1],
                             'teacher_regret': max(sc) - sc[flags_to_action(flags)], 'hit': pre_alive and not post_alive,
                             'death_realised': died, 'bomb_used': int(snap[0].bombs_used) > bombs0,
                             'x': obs['player'][0], 'y': obs['player'][1], 'deaths': int(snap[0].deaths),
                             'gameplay_digest': obs['gameplay_digest']})
                i += 1
            end_frame = int(snap[0].logical_frame)
            status = int(snap[0].episode_status)
            env.native.save_replay(str(rerec))
        re_stage = parse_tsr(rerec.read_bytes())['stages'][0]
        re_events = re_stage['events']
    initial_diff = {k: (st[k], re_stage[k]) for k in INITIAL_STATE_FIELDS if st[k] != re_stage[k]}
    if initial_diff:
        raise ReplayError(f'starting conditions differ from the simulator\'s (input, simulator): {initial_diff}; '
                          f'v1 needs a first stage started from the menu (Start Game or Stage Practice)')
    want, got = gameplay_events(st['events']), gameplay_events(re_events)
    first_diff = next((k for k, (a, b) in enumerate(zip(want, got)) if a != b), None)
    if first_diff is None and len(want) != len(got):
        first_diff = min(len(want), len(got))
    roundtrip = {'input_gameplay_events': len(want), 'rerecorded_gameplay_events': len(got),
                 'identical': first_diff is None,
                 'first_difference': None if first_diff is None else
                 {'index': first_diff, 'input': want[first_diff] if first_diff < len(want) else None,
                  'rerecorded': got[first_diff] if first_diff < len(got) else None},
                 'end_frame': end_frame, 'ev_over_frame': over, 'end_matches_ev_over': end_frame == over}
    if not (roundtrip['identical'] and roundtrip['end_matches_ev_over']):
        raise ReplayError(f'conversion is not faithful: {roundtrip}')
    meta = {'schema': SCHEMA, 'source_tsr_sha256': sha256_bytes(data), 'source_bytes': len(data),
            'playername': rpy['playername'], 'game_version': rpy['game_version'],
            'stage_index': stage_index, 'stages_in_replay': len(rpy['stages']), 'practice': practice,
            'initial_state_matches_simulator': True,
            'stage': st['stage'], 'difficulty': st['diff'], 'character': st['plr_char'], 'shot_mode': st['plr_shot'],
            'rng_seed': seed, 'decisions': len(rows), 'end_status': status, 'roundtrip': roundtrip,
            'observation': 'torch_ppo.skill_features (546 floats, TSKILL2 contract) of the pre-step state',
            'action': '18-way movement index (env.DIRECTIONS order, +9 = focus) from the game input flags',
            'library_sha256': sha256(library)}
    out = pathlib.Path(out_prefix)
    np.savez_compressed(str(out) + '.npz', obs=np.stack(obs_rows).astype(np.float32),
                        action=np.array([r['action'] for r in rows], dtype=np.int8),
                        skill=np.array([r['skill'] for r in rows], dtype=np.int8),
                        shot_held=np.array([r['shot_held'] for r in rows], dtype=bool),
                        pre_alive=np.array([r['pre_alive'] for r in rows], dtype=bool),
                        hit=np.array([r['hit'] for r in rows], dtype=bool),
                        bomb_used=np.array([r['bomb_used'] for r in rows], dtype=bool),
                        logical_frame=np.array([r['logical_frame'] for r in rows], dtype=np.int32),
                        frame_advanced=np.array([r['post_logical_frame'] != r['logical_frame'] for r in rows],
                                                dtype=bool))
    with gzip.GzipFile(str(out) + '.steps.jsonl.gz', 'wb', mtime=0) as fh:
        for r in rows:
            fh.write((json.dumps(r) + '\n').encode())
    pathlib.Path(str(out) + '.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return meta, rows


# ------------------------------------------------------------------ pure: dataset card (strategy §6)
PRE_DEATH_WINDOW = 120


def dataset_card(episodes, *, name, source_policy, purpose, known_defects=()):
    """episodes: list of (meta, steps) from `convert`. Statistics over game-frame steps (frame advanced)."""
    hist = [0] * 18
    n = vuln = near_tie = pre_death = agree = shot_off = bombs = specials = 0
    for meta, steps in episodes:
        hit_idx = [k for k, r in enumerate(steps) if r['hit']]
        for k, r in enumerate(steps):
            if r['post_logical_frame'] == r['logical_frame']:
                continue
            n += 1
            hist[r['action']] += 1
            shot_off += not r['shot_held']
            bombs += r['skill'] == 1
            specials += r['skill'] == 2
            if r.get('pre_vulnerable'):
                vuln += 1
                near_tie += r['teacher_top2_margin'] < 1.0
                agree += r['teacher_argmax'] == r['action']
                pre_death += any(0 <= h - k < PRE_DEATH_WINDOW for h in hit_idx)
    seeds = sorted({m['rng_seed'] for m, _ in episodes})
    return {'schema': 'dataset_card_v1', 'name': name, 'purpose': purpose, 'source_policy': source_policy,
            'source_replays_sha256': sorted(m['source_tsr_sha256'] for m, _ in episodes),
            'game_seeds': {'all': seeds, 'dev_eval_used': sorted(set(seeds) & EVAL_SEEDS),
                           'sealed_used': sorted(set(seeds) & SEALED)},
            'stages': sorted({m['stage'] for m, _ in episodes}),
            'difficulties': sorted({m['difficulty'] for m, _ in episodes}),
            'episodes': len(episodes), 'states_game_frames': n, 'states_vulnerable': vuln,
            'action_histogram': hist, 'stay_share': (hist[0] + hist[9]) / n if n else None,
            'shot_not_held_share': shot_off / n if n else None, 'bomb_presses': bombs, 'special_presses': specials,
            'teacher_near_tie_share_top2_margin_lt_1': near_tie / vuln if vuln else None,
            'teacher_agreement_exact': agree / vuln if vuln else None,
            'share_within_120_frames_before_death_of_labelling_policy': pre_death / vuln if vuln else None,
            'oracle_fatal_label_rate': None,
            'oracle_fatal_label_rate_note': 'not computed by the converter: run the M16 oracle audit '
                                            '(oracle_lookahead.py, alive_drop hit rule) on >= 100 sampled states '
                                            'before any training use',
            'known_defects': list(known_defects)}


# ------------------------------------------------------------------ pure: comparison with a committed trace
def trace_steps(rows):
    """Normalise the two committed trace formats to (action, post_alive, deaths, x, y, post_logical_frame)."""
    out = []
    for r in rows:
        if 'move' in r:  # m3_replay_gate trace
            out.append((int(r['move']), bool(r['alive']), int(r['deaths']), float(r['x']), float(r['y']), int(r['lf'])))
        else:            # torch_ppo.evaluate trace (M7)
            p = r['post']
            out.append((int(r['movement_action']), bool(p['alive']), int(p['deaths']), float(p['player_x']),
                        float(p['player_y']), int(p['logical_frame'])))
    return out


def compare(steps, trace):
    """Frame-by-frame comparison of converter steps with the committed trace."""
    t = trace_steps(trace)
    n = min(len(steps), len(t))
    # Steps that do not advance the logical frame (the game-over sequence after the final frame) process no
    # input, so the replay cannot contain their actions: actions are compared on game frames only.
    advancing = [k for k in range(n) if steps[k]['post_logical_frame'] != steps[k]['logical_frame']]
    act = [k for k in advancing if steps[k]['action'] != t[k][0]]
    act_frozen = [k for k in range(n) if k not in set(advancing) and steps[k]['action'] != t[k][0]]
    alive = [k for k in range(n) if steps[k]['post_alive'] != t[k][1]]
    deaths = [k for k in range(n) if steps[k]['deaths'] != t[k][2]]
    pos = [k for k in range(n) if (steps[k]['x'], steps[k]['y']) != (t[k][3], t[k][4])]
    frame = [k for k in range(n) if steps[k]['post_logical_frame'] != t[k][5]]
    hits_c = [k for k in range(n) if steps[k]['hit']]
    hits_t = [k for k in range(n) if (t[k - 1][1] if k else True) and not t[k][1]]
    res = {'steps_converter': len(steps), 'steps_trace': len(t), 'compared': n,
           'game_frame_steps': len(advancing), 'non_advancing_steps': n - len(advancing),
           'action_mismatches': len(act), 'non_advancing_action_differences_info_only': len(act_frozen),
           'alive_mismatches': len(alive), 'deaths_mismatches': len(deaths),
           'position_mismatches': len(pos), 'frame_mismatches': len(frame),
           'hit_steps_converter': hits_c, 'hit_steps_trace': hits_t,
           'first_action_mismatch': act[0] if act else None}
    res['pass'] = (len(steps) == len(t) and not (act or alive or deaths or pos or frame) and hits_c == hits_t)
    return res


# ------------------------------------------------------------------ validation on the agent's own replays
def validation_set():
    m3 = 'research/rsi/evidence/m3_replay_render_20261129'
    m7 = 'research/rsi/evidence/m7_stage3_lasers_20261129'
    items = [(f'm3/{p}', f'{m3}/{p}.tsr', f'{m3}/{p}.trace.jsonl.gz') for p in ('e7_dagger_seed48700', 'e2_risk_teacher')]
    items += [(f'm7/{p}', f'{m7}/{p}.tsr', f'{m7}/{p}.trace.jsonl.gz') for p in ('S1', 'S2')]
    items.append(('m7/rideon_42152', f'{m7}/rideon/42152.tsr', f'{m7}/rideon/42152.trace.jsonl.gz'))
    for arm in sorted(p.name for p in (ROOT / m7 / 'eval').iterdir() if p.is_dir()):
        for tsr in sorted((ROOT / m7 / 'eval' / arm).glob('*.tsr')):
            s = tsr.name[:-4]
            items.append((f'm7/eval/{arm}/{s}', f'{m7}/eval/{arm}/{s}.tsr', f'{m7}/eval/{arm}/{s}.trace.jsonl.gz'))
    return items


def cmd_validate(a):
    import concurrent.futures as cf
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = validation_set() + [tuple(x) for x in a.extra]

    def one(item):
        name, tsr, trace = item
        prefix = out / name.replace('/', '__')
        cmd = [sys.executable, __file__, 'convert', str(ROOT / tsr), '--out-prefix', str(prefix),
               '--library', a.library, '--allow-eval-seed'] + (['--resource-path', a.resource_path]
                                                               if a.resource_path else [])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        rec = {'name': name, 'tsr': tsr, 'tsr_sha256': sha256(ROOT / tsr), 'trace': trace, 'rc': p.returncode}
        if p.returncode != 0:
            rec['error'] = p.stderr[-2000:]
            return rec
        with gzip.open(str(prefix) + '.steps.jsonl.gz', 'rt') as fh:
            steps = [json.loads(line) for line in fh]
        with gzip.open(ROOT / trace, 'rt') as fh:
            tr = [json.loads(line) for line in fh]
        meta = json.loads(pathlib.Path(str(prefix) + '.json').read_text())
        rec.update({'roundtrip': meta['roundtrip'], 'decisions': meta['decisions'], 'stage': meta['stage'],
                    'rng_seed': meta['rng_seed'], 'comparison': compare(steps, tr)})
        rec['pass'] = rec['comparison']['pass'] and meta['roundtrip']['identical']
        return rec

    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        results = list(pool.map(one, items))
    summary = {'schema': 'h1_validation_v1', 'replays': len(results),
               'passed': sum(bool(r.get('pass')) for r in results),
               'decisions': sum(r.get('decisions') or 0 for r in results),
               'all_pass': all(r.get('pass') for r in results), 'results': results}
    (out / 'validation.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
    eps = []
    for r in results:
        if r.get('pass'):
            prefix = out / r['name'].replace('/', '__')
            with gzip.open(str(prefix) + '.steps.jsonl.gz', 'rt') as fh:
                eps.append((json.loads(pathlib.Path(str(prefix) + '.json').read_text()),
                            [json.loads(line) for line in fh]))
    card = dataset_card(eps, name='h1_validation_agent_replays',
                        source_policy='agent policies of M3 (E7-48700, E2 teacher) and M7 (teacher, heuristic, '
                                      'E8 children 48600/48700) — converted from their committed .tsr files',
                        purpose='VALIDATION ONLY: dev evaluation seeds; never training data',
                        known_defects=['Agent replays, not human demonstrations: action statistics describe the '
                                       'agents.', 'Stay share and teacher statistics over game-frame steps only.'])
    (out / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: summary[k] for k in ('replays', 'passed', 'decisions', 'all_pass')}))
    return 0 if summary['all_pass'] else 1


def cmd_record_skills(a):
    """Engineering check for the parts the agents never use (Bomb, Special, shot released, focus): drive one
    episode on a TRAINING seed with a fixed pseudo-random button script, log an m3-format trace, save its
    replay. `validate --extra` then converts it like any other replay."""
    import random
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.taisei_ffi import STATUS_RUNNING
    if not 47000 <= a.seed <= 47999:
        sys.exit('training game seeds 47000-47999 only')
    rng = random.Random(a.seed)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                    practice=False, max_frames=a.frames, frames_per_action=1)
    rows = []
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=a.seed)
        snap = env.prev
        i, held = 0, 0
        while snap[0].episode_status == STATUS_RUNNING and i < a.frames:
            if i % 7 == 0:  # change the held keys every 7 frames
                held = rng.choice([0, 1, 2, 4, 8, 5, 6, 9, 10]) | (16 if rng.random() < 0.3 else 0) \
                    | (32 if rng.random() < 0.8 else 0)
            extra = BUTTON_BOMB if i in (300, 1500) else BUTTON_SPECIAL if i in (900, 2100) else 0
            snap = env.native.step(held | extra, frames=1)
            env.prev = snap
            obs = env._observe(snap)
            fl = held & 31
            rows.append({'i': i, 'move': flags_to_action(fl), 'lf': int(snap[0].logical_frame),
                         'alive': bool(obs['skill_state'][0]), 'deaths': int(snap[0].deaths),
                         'x': obs['player'][0], 'y': obs['player'][1], 'buttons': held | extra,
                         'bombs_used': int(snap[0].bombs_used)})
            i += 1
        env.native.save_replay(a.tsr)
    with gzip.GzipFile(a.trace_out, 'wb', mtime=0) as fh:
        for r in rows:
            fh.write((json.dumps(r) + '\n').encode())
    print(json.dumps({'decisions': len(rows), 'bombs_used': rows[-1]['bombs_used'], 'deaths': rows[-1]['deaths']}))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('parse')
    s.add_argument('tsr')
    s = sub.add_parser('convert')
    s.add_argument('tsr')
    s.add_argument('--out-prefix', required=True)
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path')
    s.add_argument('--stage-index', type=int, default=0, help='which stage of a multi-stage replay (v1: the '
                   'simulator must reproduce its starting conditions, so in practice the first stage)')
    s.add_argument('--allow-eval-seed', action='store_true',
                   help='validation on the agent\'s own replays only; never for training data')
    s = sub.add_parser('record-skills')
    s.add_argument('--seed', type=int, default=47950)
    s.add_argument('--frames', type=int, default=2500)
    s.add_argument('--tsr', required=True)
    s.add_argument('--trace-out', required=True)
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path')
    s = sub.add_parser('validate')
    s.add_argument('--extra', nargs=3, action='append', default=[], metavar=('NAME', 'TSR', 'TRACE'),
                   help='additional (name, tsr, m3-format trace) to validate')
    s.add_argument('--out-dir', required=True)
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path')
    s.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    a = p.parse_args(argv)
    if a.mode == 'parse':
        r = parse_tsr(pathlib.Path(a.tsr).read_bytes())
        for st in r['stages']:
            ev = st.pop('events')
            st['event_types'] = {str(t): sum(1 for e in ev if e[1] == t) for t in sorted({e[1] for e in ev})}
        print(json.dumps(r, indent=1))
        return 0
    if a.mode == 'convert':
        try:
            meta, _ = convert(a.tsr, a.out_prefix, a.library, a.resource_path, a.allow_eval_seed, a.stage_index)
        except ReplayError as e:
            sys.exit(f'REFUSED: {e}')
        print(json.dumps({k: meta[k] for k in ('stage', 'rng_seed', 'decisions', 'roundtrip')}))
        return 0
    if a.mode == 'record-skills':
        return cmd_record_skills(a)
    return cmd_validate(a)


if __name__ == '__main__':
    sys.exit(main())
