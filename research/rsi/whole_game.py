"""M161: several stages in one process, on one native player. Plumbing only; no rule, no policy.

  GameNative    stands in for native_rl's NativeTaisei. The first reset() is the simulator's; every later one calls taisei_sim_next_stage (patch 0003), which
                finishes the cleared stage the way the game does and enters the next story stage with the player as the game hands it over. It refuses any other
                stage, any difficulty change and any stage that was not won. mode 'fresh' resets every time instead (identity tests only).
  RepoState     the pinned drivers are written for one episode per process: their installers patch modules. RepoState snapshots every module of this repository
                and restores it between two stages, so that observation, fork histories and layers start afresh at each stage, as at every episode start.
  run_child     runs one pinned episode child; its final os._exit(0) ends the stage, not the process.
"""
from __future__ import annotations

import contextlib
import copy
import ctypes as C
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATUS_WON = 2
PLAYER_FIELDS = ('lives', 'bombs', 'life_fragments', 'bomb_fragments', 'stored_power', 'point_item_value', 'score', 'graze', 'voltage')


def state_row(st):
    """What the player holds, for the per-stage table."""
    p = st.player
    return {**{k: int(getattr(p, k)) for k in PLAYER_FIELDS}, 'position': [p.position.x, p.position.y], 'deaths': int(st.deaths), 'bombs_used': int(st.bombs_used),
            'continues_used': int(st.continues_used), 'stage_id': int(st.stage_id), 'difficulty': int(st.difficulty), 'practice_mode': int(st.practice_mode),
            'game_over': int(st.game_over), 'episode_status': int(st.episode_status), 'logical_frame': int(st.logical_frame), 'digest': str(int(st.gameplay_digest))}


class GameNative:
    def __init__(self, library_path, resource_path, mode='game'):
        from native_rl.taisei_ffi import NativeTaisei
        if mode not in ('game', 'fresh'):
            raise ValueError(mode)
        self.real, self.mode, self.cfg = NativeTaisei(library_path, resource_path), mode, None
        self.starts, self.ends = [], []
        if mode == 'game':
            f = self.real.lib.taisei_sim_next_stage
            f.argtypes, f.restype = [C.c_void_p, C.c_uint64], C.c_int32

    def reset(self, *, seed, stage_id=1, difficulty=2, character=0, shot_mode=0, practice=False):
        cfg = (int(difficulty), int(character), int(shot_mode), bool(practice))
        if not self.starts or self.mode == 'fresh':
            out = self.real.reset(seed=seed, stage_id=stage_id, difficulty=difficulty, character=character, shot_mode=shot_mode, practice=practice)
        else:
            end = self.ends[-1] if len(self.ends) == len(self.starts) else None
            if end is None or cfg != self.cfg or practice or int(stage_id) != end['stage_id'] + 1 or end['episode_status'] != STATUS_WON \
                    or end['game_over']:
                raise RuntimeError('whole game: the next stage needs the stage before it, just won, at the same settings (fail closed)')
            self.real._check(self.real.lib.taisei_sim_next_stage(self.real.handle, int(seed)))
            out = self.real.get_state()
        self.cfg = cfg
        self.starts.append({**state_row(out[0]), 'seed': int(seed)})
        return out

    def step(self, buttons, frames=1):
        out = self.real.step(buttons, frames=frames)
        if out[0].episode_status != 1:                                        # no longer running: won or lost
            self.ends.append(state_row(out[0]))
        return out

    def get_state(self):
        return self.real.get_state()

    def save_replay(self, path):
        self.real.save_replay(path)

    def close(self):
        """Called by the environment at the end of every stage: the game goes on."""


@contextlib.contextmanager
def shared_native(game):
    """Every TaiseiEnv made inside uses `game`."""
    from native_rl import env
    orig = env.NativeTaisei
    env.NativeTaisei = lambda *_a, **_k: game
    try:
        yield
    finally:
        env.NativeTaisei = orig


class RepoState:
    KEEP = ('whole_game',)

    @staticmethod
    def modules():
        out = {}
        for n, m in list(sys.modules.items()):
            f = getattr(m, '__file__', None)
            if f and n not in RepoState.KEEP and pathlib.Path(f).resolve().is_relative_to(ROOT):
                out[n] = m
        return out

    def __init__(self):
        self.saved = {}
        for n, m in self.modules().items():
            d = dict(vars(m))
            self.saved[n] = (m, d, {k: copy.copy(v) for k, v in d.items() if type(v) in (dict, list, set) and not k.startswith('__')})

    def restore(self):
        for n in set(self.modules()) - set(self.saved):
            del sys.modules[n]                                                # imported by a child after the snapshot: import it again when it is needed
        for n, (m, d, boxes) in self.saved.items():
            cur = vars(m)
            for k in [k for k in cur if k not in d]:
                del cur[k]
            cur.update(d)
            for k, v in boxes.items():                                        # containers that a child changed in place
                box = d[k]
                box.clear()
                box.extend(v) if isinstance(box, list) else box.update(v)
            sys.modules[n] = m


class ChildDone(BaseException):
    pass


def run_child(fn, argv):
    """Run a pinned episode child to its os._exit; raises if it ends in any other way."""
    real = os._exit

    def done(code):
        raise ChildDone(int(code))
    os._exit = done
    try:
        fn(argv)
    except ChildDone as e:
        if e.args[0] != 0:
            raise RuntimeError(f'episode child ended with {e.args[0]}') from None
        return
    finally:
        os._exit = real
    raise RuntimeError('episode child returned without finishing')
