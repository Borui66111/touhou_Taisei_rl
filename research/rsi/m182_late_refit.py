#!/usr/bin/env python3
"""M182 (LONG, lane B): a cheap refit of the best policy alone on its own whole late-stage games, with a safe set that sees moving lasers -- OFFLINE driver
(data games, diagnosis gate G0, fits, offline gate G1, export); games of CP1: m182_cp1_eval.py.

Brief claude/taisei-rsi-worker-brief-20261221-b.md, lane B 3 (supervisor Cycle 142).
H182: the policy alone fails late in Stages 5-6, mostly to lasers; a supervised refit on its own complete late-stage games, with the safe set taken from the
moving-laser hit times, cuts those hits without new PPO.
BASE = what M181 decided (evidence/m181_fresh_panel_20261221/games/result.json `base_for_m182`): LATE-251, SAFE-251 or SAFE-215; three lineages.

DATA (`m182-data`, runner, one job per lineage): greedy games of the base alone to their natural end (M169's evaluation child, unchanged: argmax, wall mask, skill head
  unforced, no shield, no rule, swept inputs), training seeds 187610-187699, 30 different seeds per lineage: 5 S5E, 8 S5N, 5 S5H (cap 30,000), 8 S6E, 4 S6N (40,000).
  Read-only additions per decision: M172's Final frames = M175's 18 hit times of the final stack's shield (combined fork, swept + body contact, MOVING lasers), the 18 hit
  times the policy reads (swept projectiles, STATIC lasers), the wall mask, alive / invulnerable, the played move; sha256 of the 612 inputs of the whole game.
  Split BY GAME: in every row of every lineage every fourth game (index 3, 7) is held out: 23 fit games, 7 held-out games per lineage.
SAFE SET S (M168): a move is free iff the wall mask allows it and its first predicted hit is none or later than 30 frames. `new` = moving-laser times, `old` = static.
G0 (`g0`, before any fit; rule = supervisor event T-20261128-611, which replaced the brief's plain 40 % bar before this task was preregistered). UNSAFE decision = alive, S not
  empty, the played move not in S, by the new times. p_hit = share of the hits at decision >= 10,000 with at least one unsafe decision among the last 30 alive decisions of
  the game up to and including the hit's step. p_base = the same share over disjoint blocks of 30 consecutive alive decisions >= 10,000 with no life loss in the block or in
  the 30 decisions after it, per row, weighted by the rows' share of the hits. PASS iff p_hit >= 0.40 AND (p_hit - p_base) / (1 - p_base) >= 0.40, lineages pooled; else H182
  is FALSIFIED at G0 and no fit is made. Report: the same with the old times, by killer, row and lineage, unsafe decisions per window (hit v base), the same before 10,000.
FITS (`m182-fit`, runner, one job per lineage, only after an 'M182 G0' PASS event): the 30 games are replayed open loop from their committed actions (native digest and the
  sha256 of the inputs must be equal), then M168's loop: start = the base + its Adam state, lr 1e-4, gradient clip 0.5, 18,816 updates, each = the label loss (cross
  entropy on 64 uniform rows of the fit games) + 1.0 x L_safe (64 counting rows; counting = alive, S not empty, some allowed move not in S).
  Label = the shield's S30F answer on the played move (M106's rule, tti_shield_ext: the move of latest predicted hit when the played one is predicted hit within 30 frames,
  ties by the base's logits; else the played move), as in every training phase of the recipe, computed from the arm's OWN hit times.
  MOVE   = new times for S and label + M175's zero-initialised input layer (add_in reads the 18 new times; 630 inputs).
  STATIC = old times for S and label, no new input (612). Same rows, same label-loss draws, the same random stream for the safe-set draws from the arm's own counting rows.
G1 (`g1`, read once, held-out games of the three lineages pooled): counting decisions by the NEW times; unsafe = the masked best move is not in S_new.
  PASS iff unsafe(MOVE) <= 0.75 x unsafe(base) on decisions >= 10,000 AND unsafe(MOVE) <= 1.05 x unsafe(base) before 10,000. A miss -> FALSIFIED at the gate; no other weight,
  size or arm. Report: STATIC, by row and lineage, the share of moves changed, the Bomb head's answer in the death window against the base's.
BUDGET soft 9M, hard 11M in all; the replay of the data games for the fits is counted (the 612 inputs are too large to commit).
Modes: episode / features (children), smoke (local), m182-data / m182-fit (runner entries), seed-scan, g0, g1, card."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f',
       'm168_safe_set.py': 'a6dc023378f983a9571effed5cbad2c8453788ea26dc05a6729bda5117fab71a'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M182: the pinned {_f} differs')
import numpy as np  # noqa: E402
import m175_shield_inputs_train as m175  # noqa: E402  (first: m172's Final captures its first-hit functions at import, before any installer)
import m181_fresh_panel as m181  # noqa: E402  (model table and gates of the three possible bases; binds c74, rebound below)

c74 = m181.c74
e69, ev63, ev, fec, read_gz, _wj, m172 = c74.e69, c74.ev63, c74.ev, c74.fec, c74.read_gz, c74._wj, m175.m172
TASK_ID, PREREG_MARK, G0_MARK, G1_MARK = 'M182', 'M182 preregistration', 'M182 G0', 'M182 G1'
OUT_DIR = HERE / 'evidence' / 'm182_late_refit_20261221'
RESULTS, PARENTS = c74.RESULTS, (48500, 48600, 48700)
GAMES = (('s5e', 5), ('s5n', 8), ('s5h', 5), ('s6e', 8), ('s6n', 4))            # the order of the seeds inside a lineage's block of 30
SD = {'s5e': (5, 1), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1), 's6n': (6, 2)}
CAPS = {g: {5: 30_000, 6: 40_000}[x[0]] for g, x in SD.items()}
BLOCK = {48500: 187610, 48600: 187640, 48700: 187670}
SMOKE = ('s5n', 187700)
SCAN_BLOCKS, LANE = ((187610, 187699), (187700, 187709)), (180000, 189999)
USED = [(182000, 182679), (182776, 182855), (187500, 187609), (188456, 189955)]
JOBS = {'data': 'm182-data-20261221', 'fit': 'm182-fit-20261221'}
CAP10, H_FREE, LAST = 10_000, 30, 30
G0_HIT, G0_CORRECTED, G1_LATE, G1_EARLY = Fraction(2, 5), Fraction(2, 5), (3, 4), (21, 20)      # exact: 0.40, 0.40 (T-20261128-611), 0.75, 1.05
TIMES = ('new', 'old')
STEPS, STREAM, WEIGHT = 18_816, 182, 1.0
MOVE, STATIC = 'move', 'static'
ARMS = (MOVE, STATIC)
OLD, NEW = slice(552, 570), slice(612, 630)
BUDGET, TOTAL_HARD_STOP = 9_000_000, 11_000_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ base, seeds, gates (tested)
def base_who(result=None):
    """M181's committed decision."""
    f = pathlib.Path(result or m181.OUT_DIR / 'result.json')
    w = json.loads(f.read_text())['base_for_m182'] if f.exists() else None
    if w is not None and w not in m181.WHO:
        raise SystemExit(f'M182: unknown base {w}')
    return w


def seeds_of(p):
    """[(row, seed, held_out)] of one lineage, in seed order."""
    out, s = [], BLOCK[p]
    for g, n in GAMES:
        for i in range(n):
            out.append((g, s, i % 4 == 3))
            s += 1
    return out


def cand(p, who='base'):
    return f'm182_{who}_of_{p}'


def parse(c):
    if c in [cand(p) for p in PARENTS]:
        return 'base', int(c.split('_')[-1])
    raise ValueError(f'not an M182 data candidate: {c}')


def model_path(c):
    p, w = parse(c)[1], base_who()
    if w == m181.REF:
        return e69.safe_dir(p) / 'cp1_model_phase215.pt'
    job, name = {m181.LATE: ('m179-train-20261221', 'm179'), m181.S251: ('m174-train-20261218', 'm174')}[w]
    return RESULTS / job / f'train-safe-{p}' / f'{name}_safe_of_{p}' / 'cp1_model_phase251.pt'


def committed_model_sha(c):
    """file == state == runner manifest == the sha M181 wrote down."""
    p, w = parse(c)[1], base_who()
    if w is None:
        return None
    shas, phase, _ = m181.MODELS[w]
    f = model_path(c)
    h = e69.m149._gated_sha(f, phase) if f.exists() else None
    return h if h is not None and h == shas[p] == fec.sha256(f) else None


def prereg_base(events):
    """The base written into M182's preregistration (None without one)."""
    for e in events:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return (e.get('metrics') or {}).get('base')
    return None


def gate_open(events, mark):
    """Pure. The first event of that gate is an unambiguous PASS."""
    for e in events:
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(mark):
            return e.get('status') == 'succeeded' and (e.get('metrics') or {}).get('verdict') == 'PASS'
    return False


def seed_allowed(c, g, seed, mode, events=None):
    p, s = parse(c)[1], int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'pipeline':
        return p == ev.P0 and (g, s) == SMOKE
    evs = ev._events() if events is None else events
    return mode == 'run' and (g, s) in [x[:2] for x in seeds_of(p)] and prereg_base(evs) is not None and prereg_base(evs) == base_who()


def seed_scan(blocks=SCAN_BLOCKS):
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, ev._events()) for lo, hi in blocks}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def run_specs(p):
    """Longest rows first, so that the last games of a job are short."""
    return sorted(((g, cand(p), *SD[g], s, False, CAPS[g] + 15) for g, s, _ in seeds_of(p)), key=lambda x: (-x[-1], x[4]))


def rebind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M182 data has no checkpoint', TRAIN_OUT=OUT_DIR, OUT_DIR=OUT_DIR, ARM='base', REF='base', WHO=('base',),
                     PRIMARY=tuple(SD), ROWS=tuple(SD), SD=SD, CAPS=CAPS, IDENT={}, PIPE=SMOKE, ME=ME, cand=cand, parse=parse, model_path=model_path,
                     committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, training_passed=lambda: True).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M182 data has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ME) != (TASK_ID, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M182: unexpected wiring')


# ------------------------------------------------------------------ children: the data game, its open-loop replay
class Rows:
    """Per decision, from the observation the policy decided on."""

    def __init__(self):
        self.x, self.m, self.alive, self.inv, self.move, self.skill = [], [], [], [], [], []

    def add(self, x, obs, action):
        from native_rl.ppo_v2 import movement_action_mask
        self.x.append(np.asarray(x, np.float32))
        self.m.append(np.asarray(movement_action_mask(obs), bool))
        self.alive.append(bool(obs['skill_state'][0]))
        self.inv.append(bool(obs['player'][7]))
        self.move.append(int(action[0]))
        self.skill.append(int(action[1]))

    def arrays(self, frames):
        """frames = Final's answer per observation (reset + every step); the last one belongs to no decision."""
        n = len(self.x)
        if len(frames) != n + 1:
            raise RuntimeError(f'{len(frames)} hit-time calls for {n} decisions (fail closed)')
        X, M = np.stack(self.x), np.stack(self.m)
        if X.shape != (n, 612):
            raise RuntimeError(f'inputs {X.shape}')
        return X, M, {'alive': np.asarray(self.alive), 'inv': np.asarray(self.inv), 'move': np.asarray(self.move, np.uint8), 'skill': np.asarray(self.skill, np.uint8),
                      'old': m172.decoded_frames(X[:, OLD]).astype(np.uint8), 'new': np.stack(frames[:n]).astype(np.uint8), 'mask': np.packbits(M, axis=1)}


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def record_of(X, M, arr, extra):
    return dict(extra, decisions=len(X), x_sha256=digest(X), mask_sha256=digest(M), new_sha256=digest(arr['new']), old_sha256=digest(arr['old']), resets=len(m175._ST['final'].resets))


def cmd_episode(argv):
    """M169's evaluation child, unchanged, with a read-only recorder: writes <prefix>.late.npz and <prefix>.feat.json."""
    import m157_swept_inputs as m157
    m175.hook_swept(m157, record_only=True)                                     # the policy's 612 inputs stay as they are; Final's frames are recorded
    prefix = argv[argv.index('--out-prefix') + 1]
    real = ev.install_window_recorder

    def install_recorders(pre):
        real(pre)
        import torch
        from native_rl import torch_ppo
        rows, last = Rows(), {'x': None, 'differ': 0}

        def hook(mod, inp, out):
            if isinstance(mod, torch_ppo.SkillActorCritic):
                last['x'] = inp[0].detach()[0].numpy().copy()
        torch.nn.modules.module.register_module_forward_hook(hook)

        class Late(torch_ppo.TaiseiEnv):
            def reset(self, *args, **kw):
                o = super().reset(*args, **kw)
                self._m182 = o[0]
                return o

            def step(self, action):
                x, last['x'] = last['x'], None
                if x is None:
                    raise RuntimeError('no fresh policy input (fail closed)')
                last['differ'] += int(not np.array_equal(x, torch_ppo.skill_features(self._m182)))
                rows.add(x, self._m182, action)
                o = super().step(action)
                self._m182 = o[0]
                return o

            def __exit__(self, *exc):
                X, M, arr = rows.arrays(m175._ST['rec'].frames)
                np.savez_compressed(f'{prefix}.late.npz', **arr)
                pathlib.Path(f'{prefix}.feat.json').write_text(json.dumps(record_of(X, M, arr, {'inputs_differ': last['differ']}), sort_keys=True) + '\n')
                return super().__exit__(*exc)
        torch_ppo.TaiseiEnv = Late
    ev.install_window_recorder = install_recorders
    return e69.cmd_episode(argv)


def cmd_features(argv):
    """Open-loop replay of one committed data game: inputs X, masks, hit times again; everything must equal the committed record."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    import m157_swept_inputs as m157
    import m61_stage3_ppo as m61
    m175.hook_swept(m157, record_only=True)
    m157.install_swept(compare=0, independent=False)
    m61._install()
    m61._single_thread()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    e, want = (json.loads(pathlib.Path(f'{a.episode_prefix}.{k}').read_text()) for k in ('json', 'feat.json'))
    z = np.load(f'{a.episode_prefix}.late.npz')
    rows, info, n = Rows(), {}, 0
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'], difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
    with torch_ppo.TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=int(e['seed']))
        for mv, sk in zip(z['move'].tolist(), z['skill'].tolist()):
            rows.add(torch_ppo.skill_features(obs), obs, (mv, sk))
            obs, _, term, trunc, info = env.step((mv, sk))
            n += 1
            if term or trunc:
                break
    X, M, arr = rows.arrays(m175._ST['rec'].frames)
    got = record_of(X, M, arr, {'inputs_differ': 0})
    r = {'decisions': n, 'digest_equal': str(int(info['digest'])) == str(e['report']['digest']), 'record_equal': got == want, 'differing': sorted(k for k in want if got.get(k) != want[k]),
         'arrays_equal': all(np.array_equal(arr[k], z[k]) for k in arr)}
    r['pass'] = bool(r['digest_equal'] and r['record_equal'] and r['arrays_equal'] and n == e['decisions'])
    np.save(f'{a.out_prefix}.X.npy', X)
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
    sys.stdout.flush()
    os._exit(0 if r['pass'] else 1)


# ------------------------------------------------------------------ pure measures (tested)
def free_moves(frames, mask):
    """S: allowed by the wall mask and first predicted hit none (0) or later than 30 frames (60 = none inside the horizon)."""
    f = np.asarray(frames)
    return np.asarray(mask, bool) & ((f == 0) | (f > H_FREE))


def ignored(S, move, alive):
    """Per decision: alive, some move free, the played one not."""
    r = np.arange(len(S))
    return np.asarray(alive, bool) & S.any(1) & ~S[r, np.asarray(move, np.int64)]


def counting(S, mask, alive):
    """M168's counting rows: alive, S not empty, at least one allowed move outside S."""
    return np.asarray(alive, bool) & S.any(1) & (np.asarray(mask, bool) & ~S).any(1)


def far_blocks(alive, hits, lo, hi):
    """Disjoint runs of 30 consecutive alive decisions inside [lo, hi) that hold no hit and are followed by none within 30 decisions."""
    n = len(alive)
    far = np.asarray(alive, bool).copy()
    for k in hits:
        far[max(0, k - LAST):k + 1] = False
    out, run = [], 0
    for i in range(max(0, lo), min(n, hi)):
        run = run + 1 if far[i] else 0
        if run == LAST:
            out.append(i - LAST + 1)
            run = 0
    return out


def game_g0(z, killers):
    """One game -> hits [[k, killer, unsafe decisions (new), (old), decisions of the window]] over the last 30 alive decisions up to the hit's step, and the base blocks
    before / from decision 10,000: {'blocks', w: blocks with an unsafe decision, 'n_' + w: unsafe decisions in them, ...}."""
    M = np.unpackbits(z['mask'], axis=1)[:, :18].astype(bool)
    al, mv = np.asarray(z['alive'], bool), z['move']
    S = {w: free_moves(z[w], M) for w in TIMES}
    un = {w: ignored(S[w], mv, al) for w in TIMES}
    alive_ix, hits = np.flatnonzero(al), []
    for k, who in killers:
        win = alive_ix[alive_ix <= int(k)][-LAST:]
        if not len(win) or win[-1] != int(k):
            raise RuntimeError('a hit on a decision that was not alive (fail closed)')
        hits.append([int(k), who, *(int(un[w][win].sum()) for w in TIMES), len(win)])
    n, ks, base, no_way = len(al), [int(k) for k, _ in killers], {}, al & ~S['new'].any(1)
    for name, lo, hi in (('before', 0, CAP10), ('from', CAP10, n)):
        bl = far_blocks(al, ks, lo, hi)
        c = {w: [int(un[w][b:b + LAST].sum()) for b in bl] for w in TIMES}
        base[name] = {'blocks': len(bl), **{w: sum(x > 0 for x in c[w]) for w in TIMES}, **{f'n_{w}': sum(c[w]) for w in TIMES},
                      'alive': int(al[lo:hi].sum()), **{f'unsafe_{w}': int(un[w][lo:hi].sum()) for w in TIMES}, 'no_free_move_new': int(no_way[lo:hi].sum())}
    return {'hits': hits, 'base': base}


def g0_measure(games, w='new', late=True):
    """Pure. games = [(row, game_g0 record)]. Exact fractions: p_hit, p_base (per row, weighted by the rows' share of the hits), corrected."""
    part, h, b = ('from' if late else 'before'), {}, {}
    i = 2 + TIMES.index(w)
    for g, r in games:
        x = [v for v in r['hits'] if (v[0] >= CAP10) == late]
        q = h.setdefault(g, [0, 0, 0])
        q[0] += len(x)
        q[1] += sum(v[i] > 0 for v in x)
        q[2] += sum(v[i] for v in x)
        y = b.setdefault(g, [0, 0, 0])
        for n, k in enumerate(('blocks', w, f'n_{w}')):
            y[n] += r['base'][part][k]
    H = sum(q[0] for q in h.values())
    ok = H > 0 and all(b[g][0] for g in h if h[g][0])
    p_hit = Fraction(sum(q[1] for q in h.values()), H) if H else None
    p_base = sum((Fraction(h[g][0], H) * Fraction(b[g][1], b[g][0]) for g in h if h[g][0]), Fraction(0)) if ok else None
    return {'hits': H, 'hits_unsafe': sum(q[1] for q in h.values()), 'blocks': sum(y[0] for y in b.values()), 'blocks_unsafe': sum(y[1] for y in b.values()), 'p_hit': p_hit, 'p_base': p_base,
            'corrected': (p_hit - p_base) / (1 - p_base) if ok and p_base < 1 else None, 'unsafe_decisions_per_hit_window': Fraction(sum(q[2] for q in h.values()), H) if H else None,
            'unsafe_decisions_per_base_block': Fraction(sum(y[2] for y in b.values()), sum(y[0] for y in b.values())) if any(y[0] for y in b.values()) else None,
            'by_row': {g: {'hits': h[g][0], 'hits_unsafe': h[g][1], 'blocks': b[g][0], 'blocks_unsafe': b[g][1]} for g in h}}


def g0_rule(games):
    m = g0_measure(games)
    c = {'p_hit': m['p_hit'] is not None and m['p_hit'] >= G0_HIT, 'corrected': m['corrected'] is not None and m['corrected'] >= G0_CORRECTED}
    return {**m, 'conditions': c, 'bars': {'p_hit': G0_HIT, 'corrected': G0_CORRECTED}, 'verdict': 'PASS' if all(c.values()) else 'FALSIFIED'}


def g1_counts(S, cnt, k, moves):
    """{'before' | 'from': {'counting', arm: unsafe}} for one game. moves = {arm: masked best move per decision}."""
    r, out = np.arange(len(S)), {}
    for name, sel in (('before', k < CAP10), ('from', k >= CAP10)):
        c = cnt & sel
        out[name] = {'counting': int(c.sum()), **{a: int((c & ~S[r, m]).sum()) for a, m in moves.items()}}
    return out


def g1_rule(per):
    """per = [g1_counts of every held-out game]; pooled integer counts."""
    t = {w: {k: sum(x[w][k] for x in per) for k in ('counting', 'base', *ARMS)} for w in ('before', 'from')}
    late, early = t['from'], t['before']
    c = {'late': bool(late['base'] and G1_LATE[1] * late[MOVE] <= G1_LATE[0] * late['base']), 'early': bool(early['base'] and G1_EARLY[1] * early[MOVE] <= G1_EARLY[0] * early['base'])}
    return {'pooled': t, 'ratio': {w: {a: t[w][a] / t[w]['base'] if t[w]['base'] else None for a in ARMS} for w in t}, 'conditions': c, 'bars': {'late': 0.75, 'early': 1.05},
            'verdict': 'PASS' if all(c.values()) else 'FALSIFIED'}


def shield_labels(frames, mask, lg, move):
    """S30F with fallback (M106's label rule; tti_shield_ext.shield_action_ext): vectorised, checked against the pinned function row by row in `labels_checked`."""
    f = np.asarray(frames, np.int64)
    later = np.where((f == 0) | (f >= 60), 61, f)
    r, mv = np.arange(len(f)), np.asarray(move, np.int64)
    danger = later[r, mv] <= H_FREE
    v = np.where(mask, later, -1)
    best = np.where(v == v.max(1, keepdims=True), np.where(mask, lg, -np.inf), -np.inf).argmax(1)
    return np.where(danger, best, mv), danger


def labels_checked(frames, mask, lg, move):
    """The labels, every danger row (and every 50th other one) recomputed by the pinned shield function."""
    import tti_shield_ext
    y, danger = shield_labels(frames, mask, lg, move)
    enc, bad = m172.encoded(np.asarray(frames)), 0
    for i in np.flatnonzero(danger | (np.arange(len(y)) % 50 == 0)):
        x = np.zeros(612)
        x[OLD] = enc[i]
        a, _, _ = tti_shield_ext.shield_action_ext(x, np.where(mask[i], lg[i], -np.inf).tolist(), int(move[i]), H_FREE, True)
        bad += int(a != y[i])
    if bad:
        raise RuntimeError(f'{bad} labels differ from the shield function (fail closed)')
    return y, danger


# ------------------------------------------------------------------ data job and G0
def cmd_data(a):
    p = int(a.parent)
    if prereg_base(ev._events()) is None or prereg_base(ev._events()) != base_who() or committed_model_sha(cand(p)) is None:
        sys.exit('M182 data needs its preregistration naming M181\'s base, and the committed model')
    specs = run_specs(p)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("hard stop above this job's own worst case")
    rc = fec.run_shard(a, ev.shim(), specs, 'data', p, arm='learned')
    bad = [s[4] for s in specs if not game_ok(pathlib.Path(a.out_dir) / 'data' / s[0] / s[1] / 'learned' / str(s[4]))]
    print(json.dumps({'games': len(specs), 'bad_records': bad}))
    return 1 if rc or bad else 0


def game_ok(pre):
    f = [pathlib.Path(f'{pre}.{k}') for k in ('json', 'feat.json', 'late.npz')]
    if not all(x.exists() for x in f):
        return False
    e, r = (json.loads(x.read_text()) for x in f[:2])
    return r['inputs_differ'] == 0 and r['resets'] == 1 and r['decisions'] == e['decisions']


def data_dir(p, results=None):
    return pathlib.Path(results or RESULTS) / JOBS['data'] / f'data-{p}'


def manifest_ok(d):
    for line in (pathlib.Path(d) / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        if fec.sha256(pathlib.Path(d) / rel) != h:
            raise SystemExit(f'manifest mismatch {d}/{rel}')
    return True


def games_of(p, results=None):
    """[(row, seed, held_out, prefix, episode record)] of one lineage; every game there, one file each, the committed model."""
    d, out, h = data_dir(p, results), [], committed_model_sha(cand(p))
    for g, s, held in seeds_of(p):
        pre = d / 'data' / g / cand(p) / 'learned' / str(s)
        if not game_ok(pre):
            raise SystemExit(f'INCOMPLETE or bad record: {pre}')
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        if (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (TASK_ID, cand(p), g, s, CAPS[g], h):
            raise SystemExit(f'record mismatch {pre}')
        out.append((g, s, held, str(pre), e))
    return out


def cmd_g0(a):
    per, dec = {}, 0
    for p in PARENTS:
        manifest_ok(data_dir(p))
        for g, s, held, pre, e in games_of(p):
            per[f'{p}/{g}/{s}'] = dict(game_g0(np.load(f'{pre}.late.npz'), e['killers']), held_out=held, decisions=e['decisions'], cleared=e['cleared'])
            dec += e['decisions']

    def games(q=lambda n: True, killer=None):
        return [(n.split('/')[1], r if killer is None else dict(r, hits=[h for h in r['hits'] if h[1] == killer])) for n, r in per.items() if q(n)]
    r = {'task': TASK_ID, 'gate': 'G0', 'rule_event': 'T-20261128-611', 'base': base_who(), 'driver_sha256': fec.sha256(__file__), 'games': len(per), 'decisions': dec,
         'clears': sum(bool(x['cleared']) for x in per.values()), **g0_rule(games()), 'old_times_report': g0_measure(games(), 'old'),
         'before_10000_report': {w: g0_measure(games(), w, False) for w in TIMES},
         'by_killer': {k: {w: g0_measure(games(killer=k), w) for w in TIMES} for k in sorted({h[1] for x in per.values() for h in x['hits']})},
         'by_lineage': {str(p): {w: g0_measure(games(lambda n: n.startswith(str(p))), w) for w in TIMES} for p in PARENTS},
         'by_row_corrected': {g: {w: g0_measure(games(lambda n: n.split('/')[1] == g), w) for w in TIMES} for g in SD},
         'decisions_table': {part: {k: sum(x['base'][part][k] for x in per.values()) for k in ('alive', 'unsafe_new', 'unsafe_old', 'no_free_move_new')} for part in ('before', 'from')},
         'per_game': per}
    r = ev.jsonable(r)
    _wj(OUT_DIR / 'g0.json', r)
    print(json.dumps({k: v for k, v in r.items() if k != 'per_game'}, indent=1))
    return 0


# ------------------------------------------------------------------ fit job
def load_base(p, wide):
    """The base as the recipe's training child builds it: m61's input layer, M169's skip layer; wide: + M175's add_in = 0. Returns (model, file, sha)."""
    import m61_stage3_ppo as m61
    import m169_safe_train as m169t
    from native_rl import torch_ppo
    m61._install()
    if not getattr(torch_ppo, '_m182', False):
        m169t.install_skip(False)
        if wide:
            m175.install_model()
        torch_ppo._m182 = 'wide' if wide else 'narrow'
    if torch_ppo._m182 != ('wide' if wide else 'narrow'):
        raise RuntimeError('one kind of model per process (fail closed)')
    f, h = model_path(cand(p)), committed_model_sha(cand(p))
    if h is None:
        raise SystemExit('base model gate failed')
    return torch_ppo.load_policy(str(f), 'cpu')[0], f, h


def assemble(p, work, results=None, held=False):
    """Rows of the fit games (held False) or the held-out games, in seed order: X (612), M, alive, move, skill, old, new, k = decision index, game index."""
    z = {k: [] for k in ('X', 'M', 'alive', 'move', 'skill', 'old', 'new', 'k', 'game')}
    names = []
    for g, s, h, pre, _ in games_of(p, results):
        if h != held:
            continue
        q = np.load(f'{pre}.late.npz')
        X = np.load(pathlib.Path(work) / f'{p}_{s}.X.npy')
        if digest(X) != json.loads(pathlib.Path(f'{pre}.feat.json').read_text())['x_sha256']:
            raise SystemExit(f'inputs of {s} differ from the committed record')
        n = len(X)
        z['X'].append(X)
        z['M'].append(np.unpackbits(q['mask'], axis=1)[:, :18].astype(bool))
        for k in ('alive', 'move', 'skill', 'old', 'new'):
            z[k].append(q[k])
        z['k'].append(np.arange(n))
        z['game'].append(np.full(n, len(names)))
        names.append([g, s])
    out = {}
    for k in list(z):
        out[k] = np.concatenate(z.pop(k))
    return out, names


def logits(model, X, chunk=8192):
    import torch
    with torch.no_grad():
        o = [model(torch.as_tensor(X[i:i + chunk])) for i in range(0, len(X), chunk)]
    return np.concatenate([x[0].numpy() for x in o]), np.concatenate([x[1].numpy() for x in o])


def cmd_fit_arm(argv):
    """Child: one fit of one lineage. M168's loop (cmd_gate_arm) with this task's rows, labels and safe set."""
    ap = argparse.ArgumentParser()
    for k in ('work-dir', 'arm', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, required=True)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--results')
    a = ap.parse_args(argv[1:])
    import torch
    import e17_ppo_aux_oracle as e17
    import m168_safe_set as m168
    import m61_stage3_ppo as m61
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    p, wide = a.parent, a.arm == MOVE
    if a.arm not in ARMS:
        sys.exit('arm')
    model, f, h = load_base(p, wide)
    d, names = assemble(p, a.work_dir, a.results)
    F = d['new'] if wide else d['old']
    X = np.concatenate([d['X'], m172.encoded(d['new'])], 1) if wide else d['X']
    d['X'] = None
    lg, _ = logits(model, X)                                                    # add_in = 0: the base's own logits in both arms
    same = float((np.where(d['M'], lg, -np.inf).argmax(1) == d['move']).mean())
    y, danger = labels_checked(F, d['M'], lg, d['move'])
    S = free_moves(F, d['M'])
    cnt = counting(S, d['M'], d['alive'])
    S2, cnt2 = m168.safe_set(m172.encoded(F), d['M'], d['alive'])
    if not (np.array_equal(S, S2) and np.array_equal(cnt, cnt2)):
        raise RuntimeError('S differs from M168\'s safe_set (fail closed)')
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=m61.LR)
    torch_ppo._restore_init_optimizer(opt, str(f), m61.LR)
    buf = e17.AuxBuffer(cap=len(y))
    buf.add(np.arange(len(y)), X, d['M'], y)
    fn = m168.add_losses(e17.aux_loss_factory(buf, np.random.default_rng([p, STREAM, 0])), m168.safe_factory(X, d['M'], S, cnt, np.random.default_rng([p, STREAM, 1]), WEIGHT))
    log, every, acc = [], max(1, a.steps // 12), []
    for n in range(1, a.steps + 1):
        loss, st = fn(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        acc.append([st.get('loss'), st.get('safe_loss'), st.get('safe_unsafe_share'), float(norm)])
        if n % every == 0:
            log.append({'step': n, **{k: float(np.mean([x[i] for x in acc if x[i] is not None])) for i, k in enumerate(('label_loss', 'safe_loss', 'safe_unsafe_share', 'grad_norm_preclip'))}})
            acc = []
            print(json.dumps(log[-1]), flush=True)
    model.eval()
    obj = torch.load(f, map_location='cpu', weights_only=False)
    obj = {k: v for k, v in obj.items() if k not in ('optimizer', 'training_state')}
    obj.update(model={k: v.detach().clone() for k, v in model.state_dict().items()}, input_dim=X.shape[1])
    if sorted(obj['model']) != sorted(set(torch.load(f, map_location='cpu', weights_only=False)['model']) | ({'add_in.weight'} if wide else set())):
        raise RuntimeError(f'unexpected parameter names {sorted(obj["model"])}')
    torch.save(obj, a.out)
    probe = X[:4096]
    again = torch_ppo.load_policy(str(a.out), 'cpu')[0]
    eq = all(np.array_equal(u, v) for u, v in zip(logits(model, probe), logits(again, probe)))
    pathlib.Path(f'{a.out}.json').write_text(json.dumps({
        'task': TASK_ID, 'arm': a.arm, 'lineage': p, 'base': base_who(), 'start_sha256': h, 'steps': a.steps, 'weight': WEIGHT, 'lr': opt.param_groups[0]['lr'], 'adam_restored': True,
        'inputs': int(X.shape[1]), 'fit_games': names, 'fit_rows': len(y), 'fit_counting': int(cnt.sum()), 'label_changed_rows': int((y != d['move']).sum()), 'danger_rows': int(danger.sum()),
        'base_argmax_equals_played': same, 'log': log, 'logits_equal_after_reload': eq, 'model_sha256': fec.sha256(a.out),
        'add_in_abs_max': float(model.add_in.weight.detach().abs().max()) if wide else None}, indent=1, sort_keys=True) + '\n')
    return 0 if eq else 1


def cmd_moves(argv):
    """Child: masked best move and Bomb-head answer of one model on the held-out rows -> npz (per game arrays)."""
    ap = argparse.ArgumentParser()
    for k in ('work-dir', 'arm', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, required=True)
    ap.add_argument('--model')
    ap.add_argument('--results')
    a = ap.parse_args(argv[1:])
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    model, _, _ = load_base(a.parent, a.arm == MOVE)
    if a.arm != 'base':
        model, _ = torch_ppo.load_policy(a.model, 'cpu')
    d, names = assemble(a.parent, a.work_dir, a.results, held=True)
    X = np.concatenate([d['X'], m172.encoded(d['new'])], 1) if a.arm == MOVE else d['X']
    lg, sk = logits(model, X)
    mv = np.where(d['M'], lg, -np.inf).argmax(1).astype(np.uint8)
    bomb = (sk[:, 1] > sk[:, 0]).astype(np.uint8)                               # the head's own preference; the native Bomb mask is applied where it is read
    np.savez_compressed(a.out, **{f'{k}_{s}': v[d['game'] == i] for i, (_, s) in enumerate(names) for k, v in (('move', mv), ('bomb', bomb))})
    return 0


def cmd_fit(a):
    p, out, work = int(a.parent), pathlib.Path(a.out_dir) / 'fit', pathlib.Path(a.work_dir)
    evs = ev._events()
    if prereg_base(evs) != base_who() or not gate_open(evs, G0_MARK):
        sys.exit('M182 fits need the preregistration and an unambiguous M182 G0 PASS event')
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    manifest_ok(data_dir(p))
    gs = games_of(p)
    need = sum(e['decisions'] for *_, e in gs)
    if int(a.hard_stop) < need or int(a.hard_stop) > need + 1000:
        sys.exit(f'hard stop must be the {need} decisions of the committed games')
    m81 = __import__('m81_tti_shield')

    def one(s, pre):
        rc, wall = m81._run(ME + ['features', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', pre, '--out-prefix', str(work / f'{p}_{s}')],
                            str(work / f'{p}_{s}.log'))
        if rc:
            raise RuntimeError(f'{s} rc {rc}: ' + pathlib.Path(work / f'{p}_{s}.log').read_text()[-1500:])
    errs = m81.pool_run([lambda s=s, pre=pre: one(s, pre) for _, s, _, pre, _ in sorted(gs, key=lambda x: -x[4]['decisions'])], a.nproc)
    reps = {str(s): json.loads((work / f'{p}_{s}.json').read_text()) for _, s, *_ in gs if (work / f'{p}_{s}.json').exists()}
    _wj(out / 'replay.json', {'lineage': p, 'errors': [str(e) for e in errs], 'games': reps, 'decisions': sum(r['decisions'] for r in reps.values()),
                              'ok': not errs and len(reps) == len(gs) and all(r['pass'] for r in reps.values()), 'library_sha256': fec.sha256(a.library)})
    if errs or not json.loads((out / 'replay.json').read_text())['ok']:
        sys.exit(f'replay failed: {errs}')

    def child(cmd, log):
        rc, _ = m81._run(ME + cmd, str(out / log))
        if rc:
            raise RuntimeError(f'{log} rc {rc}')
    errs = m81.pool_run([lambda arm=arm: child(['fit-arm', '--parent', str(p), '--arm', arm, '--work-dir', str(work), '--out', str(out / f'm182_{arm}_of_{p}.pt')], f'fit_{arm}.log')
                         for arm in ARMS], 2)
    if errs:
        sys.exit(f'fits failed: {errs}')
    errs = m81.pool_run([lambda arm=arm: child(['moves', '--parent', str(p), '--arm', arm, '--work-dir', str(work), '--out', str(out / f'held_{arm}.npz'),
                                                *([] if arm == 'base' else ['--model', str(out / f'm182_{arm}_of_{p}.pt')])], f'moves_{arm}.log') for arm in ('base', *ARMS)], 2)
    if errs:
        sys.exit(f'held-out moves failed: {errs}')
    return 0


def fit_dir(p, results=None):
    return pathlib.Path(results or RESULTS) / JOBS['fit'] / f'fit-{p}' / 'fit'


def cmd_g1(a):
    f = OUT_DIR / 'g1.json'
    if f.exists():
        sys.exit('G1 has been read')
    per, extra, fits = {}, {}, {}
    for p in PARENTS:
        manifest_ok(fit_dir(p).parent)
        if not json.loads((fit_dir(p) / 'replay.json').read_text())['ok']:
            sys.exit(f'{p}: replay not ok')
        for arm in ARMS:
            r = fits[f'{p}_{arm}'] = json.loads((fit_dir(p) / f'm182_{arm}_of_{p}.pt.json').read_text())
            if r['steps'] != STEPS or r['start_sha256'] != committed_model_sha(cand(p)) or r['logits_equal_after_reload'] is not True or r['model_sha256'] != fec.sha256(
                    fit_dir(p) / f'm182_{arm}_of_{p}.pt'):
                sys.exit(f'{p} {arm}: unfinished or foreign fit')
        mv = {w: np.load(fit_dir(p) / f'held_{w}.npz') for w in ('base', *ARMS)}
        for g, s, held, pre, e in games_of(p):
            if not held:
                continue
            z = np.load(f'{pre}.late.npz')
            M = np.unpackbits(z['mask'], axis=1)[:, :18].astype(bool)
            S, k = free_moves(z['new'], M), np.arange(len(M))
            m = {w: mv[w][f'move_{s}'].astype(np.int64) for w in mv}
            if any(len(x) != len(M) or not M[k, x].all() for x in m.values()):
                sys.exit(f'{s}: held-out moves do not fit the game')
            n = f'{p}/{g}/{s}'
            per[n] = g1_counts(S, counting(S, M, z['alive']), k, m)
            So = free_moves(z['old'], M)
            al = z['alive']
            extra[n] = {'alive': int(al.sum()), 'dead': int((~al).sum()), 'base_equals_played': int((m['base'] == z['move']).sum()), 'decisions': len(M),
                        **{f'changed_{w}': int((m[w] != m['base'])[al].sum()) for w in ARMS},
                        **{f'bomb_differs_dead_{w}': int((mv[w][f'bomb_{s}'] != mv['base'][f'bomb_{s}'])[~al].sum()) for w in ARMS},
                        **{f'bomb_differs_alive_{w}': int((mv[w][f'bomb_{s}'] != mv['base'][f'bomb_{s}'])[al].sum()) for w in ARMS},
                        'static_set': g1_counts(So, counting(So, M, al), k, m)}
    r = {'task': TASK_ID, 'gate': 'G1', 'base': base_who(), 'driver_sha256': fec.sha256(__file__), 'held_out_games': len(per), **g1_rule(list(per.values())),
         'by_lineage': {str(p): {k: v for k, v in g1_rule([x for n, x in per.items() if n.startswith(str(p))]).items() if k in ('pooled', 'ratio')} for p in PARENTS},
         'by_row': {g: {k: v for k, v in g1_rule([x for n, x in per.items() if n.split('/')[1] == g]).items() if k in ('pooled', 'ratio')} for g in SD},
         'static_set_report': {k: v for k, v in g1_rule([x['static_set'] for x in extra.values()]).items() if k in ('pooled', 'ratio')},
         'totals': {k: sum(x[k] for x in extra.values()) for k in next(iter(extra.values())) if k != 'static_set'}, 'per_game': per, 'per_game_extra': extra, 'fits': fits}
    _wj(f, r)
    print(json.dumps({k: v for k, v in r.items() if k not in ('per_game', 'per_game_extra', 'fits')}, indent=1))
    return 0


# ------------------------------------------------------------------ dataset card, smoke, main
def cmd_card(a):
    """DATASET_CARD.json (strategy section 6) from the committed games."""
    rows, tot = {}, {'games': 0, 'decisions': 0}
    for p in PARENTS:
        for g, s, held, pre, e in games_of(p):
            x = rows.setdefault(g, {'games': 0, 'held_out': 0, 'decisions': 0, 'decisions_from_10000': 0, 'hits': 0, 'clears': 0})
            x['games'] += 1
            x['held_out'] += held
            x['decisions'] += e['decisions']
            x['decisions_from_10000'] += max(0, e['decisions'] - CAP10)
            x['hits'] += len(e['killers'])
            x['clears'] += bool(e['cleared'])
            tot['games'] += 1
            tot['decisions'] += e['decisions']
    _wj(OUT_DIR / 'DATASET_CARD.json', {
        'name': 'm182_late_games_20261221', 'task': TASK_ID, 'purpose': 'refit of the base policy on its own whole late-stage games (training data, never an evaluation)',
        'source': 'rebuilt Taisei simulator; greedy games of the base policy alone, own moves executed, no shield, no rule', 'policy': base_who(),
        'model_sha256': {str(p): committed_model_sha(cand(p)) for p in PARENTS}, 'seeds': {str(p): [BLOCK[p], BLOCK[p] + 29] for p in PARENTS},
        'split': 'by game: every fourth game of a row held out (index 3, 7)', 'held_out_seeds': {str(p): [s for _, s, h in seeds_of(p) if h] for p in PARENTS}, 'rows': rows, 'totals': tot,
        'fields': {'late.npz': 'per decision: alive, inv, move, skill, old / new = 18 first-hit frames (static / moving lasers; 0 = none), mask = packed wall mask',
                   'inputs': 'the 612 policy inputs are not committed (size); they are rebuilt by open-loop replay and checked by sha256 (feat.json)'},
        'labels': 'movement: S30F shield answer on the played move from the arm\'s own hit times; safe set: M168', 'label_noise': 'hit times are predictions (constant velocity / measured laser motion), not outcomes',
        'integrity': 'native digest + input sha256 checked in the fit job before use', 'license': 'generated data; simulator upstream taisei-project (MIT / CC-BY)', 'leakage': 'no dev, sealed or evaluation seed',
        'files': [str(data_dir(p).relative_to(HERE)) for p in PARENTS]})
    return 0


def cmd_smoke(a):
    """Local, not counted as data: one S5N game of the base (187700), its open-loop feature replay, and the identity of the played game's inputs with the policy's."""
    out, k = OUT_DIR / 'checks', None
    out.mkdir(parents=True, exist_ok=True)
    c74.child_env()
    k = fec.Checks(ev.shim('pipeline'), out / 'budget.json', 2 * (CAPS[SMOKE[0]] + 15))
    pre, rp = out / 'smoke' / str(SMOKE[1]), pathlib.Path(a.work_dir) / f'smoke_{SMOKE[1]}'
    rp.parent.mkdir(parents=True, exist_ok=True)
    cmd = ev.episode_cmd(a.library, a.resource_path, cand(ev.P0), *SMOKE, pre, 'pipeline')
    k.run('game', cmd, pre, CAPS[SMOKE[0]] + 15)
    pathlib.Path(f'{pre}.logits.npz').unlink(missing_ok=True)
    e = json.loads(pathlib.Path(f'{pre}.json').read_text())
    k.run('features', ME + ['features', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pre), '--out-prefix', str(rp)], rp, e['decisions'] + 15)
    r = {'task': TASK_ID, 'base': base_who(), 'models': {cand(p): committed_model_sha(cand(p)) for p in PARENTS}, 'seed_scan': seed_scan(), 'game': {'row': SMOKE[0], 'seed': SMOKE[1]},
         'record': json.loads(pathlib.Path(f'{pre}.feat.json').read_text()), 'record_ok': game_ok(pre), 'decisions_game': e['decisions'], 'cleared': e['cleared'],
         'swept_inputs': e['swept_inputs'], 'features_replay': json.loads(pathlib.Path(f'{rp}.json').read_text()), 'g0_of_this_game': game_g0(np.load(f'{pre}.late.npz'), e['killers']),
         'old_times_equal_the_observer': old_times_agree(np.load(f'{pre}.late.npz'), read_gz(f'{pre}.tti.jsonl.gz')), 'library_sha256': fec.sha256(a.library), 'driver_sha256': fec.sha256(__file__),
         'decisions': sum(json.loads((out / 'budget.json').read_text())['charged'].values())}
    r['pass'] = bool(r['record_ok'] and r['features_replay']['pass'] and all(r['models'].values()) and r['seed_scan']['free'] and r['swept_inputs']['independent_mismatches'] == 0
                     and r['old_times_equal_the_observer'])
    _wj(out / 'checks.json', r)
    print(json.dumps({q: v for q, v in r.items() if q != 'seed_scan'}, indent=1))
    return 0 if r['pass'] else 1


def old_times_agree(z, tti):
    """The pinned observer's own record of every decision (move, S30F reason, t of the played move) against the stored old times."""
    r = np.arange(len(tti))
    f = z['old'][r, z['move'].astype(np.int64)].astype(int)
    return bool(len(tti) == len(z['move']) and all(int(x[1]) == int(m) for x, m in zip(tti, z['move'])) and all((x[4] or 0) == t for x, t in zip(tti, f))
                and all((x[3] != 0) == (0 < t <= H_FREE) for x, t in zip(tti, f)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rebind()
    children = {'episode': cmd_episode, 'features': cmd_features, 'fit-arm': cmd_fit_arm, 'moves': cmd_moves}
    if argv and argv[0] in children:
        return children[argv[0]](argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m182-data', 'm182-fit'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--parent', type=int, required=True)
        s.add_argument('--hard-stop', type=int, required=True)
    s = sub.add_parser('smoke')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    for name in ('seed-scan', 'g0', 'g1', 'card'):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        print(json.dumps(seed_scan(), indent=1))
        return 0
    return {'m182-data': cmd_data, 'm182-fit': cmd_fit, 'smoke': cmd_smoke, 'g0': cmd_g0, 'g1': cmd_g1, 'card': cmd_card}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
