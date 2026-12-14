#!/usr/bin/env python3
"""The full game's private stdio policy worker. No socket or network service."""
import ctypes
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from native_rl.taisei_ffi import API_VERSION, State, Projectile, Item, Laser, LaserPoint

HEADER = struct.Struct("<II")
MAGIC = 0x314E4846
LIMIT = 8 * 1024 * 1024
ARRAYS = (("projectiles", Projectile, "projectile_count"),
          ("items", Item, "item_count"),
          ("lasers", Laser, "laser_count"),
          ("laser_points", LaserPoint, "laser_point_count"))

def decode_packet(data):
    offset = ctypes.sizeof(State)
    if len(data) < offset:
        raise ValueError("missing snapshot header")
    state = State.from_buffer_copy(data)
    if state.struct_size != offset or state.api_version != API_VERSION:
        raise ValueError("snapshot ABI mismatch")
    arrays = {"enemies": ()}
    for key, cls, count_field in ARRAYS:
        count = getattr(state, count_field)
        end = offset + count * ctypes.sizeof(cls)
        if end > len(data):
            raise ValueError("truncated snapshot array")
        arrays[key] = (cls * count).from_buffer_copy(data, offset) if count else ()
        offset = end
    if offset != len(data):
        raise ValueError("unexpected snapshot bytes")
    return state, arrays

def policy(path):
    import numpy as np
    import torch
    from live_tskill3_demo import load_tskill3_policy
    from native_rl import obs_tskill3 as t3, torch_ppo
    from native_rl.env import EnvConfig, TaiseiEnv, action_buttons
    from native_rl.ppo_v2 import apply_movement_mask, movement_action_mask
    from native_rl.taisei_ffi import BUTTON_BOMB, BUTTON_SPECIAL
    torch.set_num_threads(1)
    model, _ = load_tskill3_policy(path)
    observation = TaiseiEnv(EnvConfig(library_path=""), native=object())
    def select(snapshot):
        obs = observation._observe(snapshot)
        x = np.concatenate((torch_ppo.skill_features(obs), np.asarray(t3.tskill3_block(snapshot), dtype=np.float32)))
        with torch.no_grad():
            logits, skills, _ = model(torch.from_numpy(x).unsqueeze(0))
        move = int(apply_movement_mask(logits, [movement_action_mask(obs)]).argmax(1).item())
        skill = int(torch_ppo.apply_skill_action_mask(skills, [torch_ppo.skill_action_mask(obs)]).argmax(1).item())
        return action_buttons(move) | (0, BUTTON_BOMB, BUTTON_SPECIAL)[skill]
    return select

def serve(reader, writer, select):
    writer.write(b"\xa1")
    writer.flush()
    while raw := reader.read(HEADER.size):
        tag, count = HEADER.unpack(raw)
        if tag != MAGIC or not ctypes.sizeof(State) <= count <= LIMIT:
            raise ValueError("invalid snapshot message")
        data = reader.read(count)
        if len(data) != count:
            raise EOFError("incomplete snapshot")
        writer.write(bytes((0xA2, select(decode_packet(data)))))
        writer.flush()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: hn107_worker.py MODEL.pt")
    serve(sys.stdin.buffer, sys.stdout.buffer, policy(sys.argv[1]))
