#!/usr/bin/env python3
"""M190 step 0 (b) probe: M186's own MOVE stack child (m186_move_stack.cmd_episode, pinned, unchanged) on one Stage 1 start, in a process that imports only
M186's driver (as M186's own episode child does). Only M186's row table and seed gate are widened, in this process, to the one probe stage (Stage 1 Lunatic,
48600 / 190694, --check); the first 200 forward passes of the policy network (inputs, movement logits, skill logits) are written to <out-prefix>.probe.npz and
the process then ends (the game is not played on; nothing here is counted).
Usage: m190_m186_probe.py episode <M186's episode arguments> (--cand m186_move_move_of_48600 ... --stage 1 --difficulty 4 --seed 190694 --check)"""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m186_move_stack.py': '9167612cc86b2c9cc14caf03c9c9fe51f66698660bef66a4104e684c2ed3107b'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M190 probe: the pinned {_f} differs')
import m186_move_stack as m186  # noqa: E402

PROBE = ('s1l', 1, 4, 48600, 190694)
ROWS = 200


def widen():
    """M186's names, in this process only: the probe row in its stage table and a seed gate that admits exactly the probe stage of M186's MOVE candidate."""
    g, k, d, p, x = PROBE
    m186.STAGES[g] = (k, d, 20_000, [x])                                       # M161's Stage 1 cap
    real = m186.seed_allowed

    def seed_allowed(a, events=None):
        ok = (a.cand, int(a.stage), int(a.difficulty), int(a.seed), bool(a.check), bool(a.identity)) == (m186.cand(p, m186.MOVE), k, d, x, True, False)
        return ok and a.arm == m186.BOMB and not a.dev and int(a.seed) not in m186.m144.SEALED
    seed_allowed.real = real
    m186.seed_allowed = seed_allowed
    m186.NAMES['seed_allowed'] = seed_allowed


def install_probe(path):
    """= m190_move_whole_game.install_probe (exit_after=True), written out here so that this process imports nothing but M186's driver."""
    import numpy as np
    import torch
    from native_rl import torch_ppo
    xs, ms, ss = [], [], []

    def hook(mod, inp, out):
        if len(xs) >= ROWS or not isinstance(mod, torch_ppo.SkillActorCritic) or inp[0].shape[0] != 1:
            return
        xs.append(inp[0].detach()[0].numpy().copy())
        ms.append(out[0].detach()[0].numpy().copy())
        ss.append(out[1].detach()[0].numpy().copy())
        if len(xs) == ROWS:
            np.savez(path, x=np.stack(xs), lg=np.stack(ms), sk=np.stack(ss))
            sys.stdout.flush()
            os._exit(0)
    torch.nn.modules.module.register_module_forward_hook(hook)


def main(argv):
    if not argv or argv[0] != 'episode':
        sys.exit('usage: m190_m186_probe.py episode ...')
    pre = argv[argv.index('--out-prefix') + 1]
    widen()
    install_probe(f'{pre}.probe.npz')
    return m186.cmd_episode(argv)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
