#!/usr/bin/env python3
"""M172 (LONG, lane A): the policy sees what the shield sees -- OFFLINE driver (inputs, replay, refit, gate, export); games: m172_shield_eval.py.

Brief claude/taisei-rsi-worker-brief-20261218-c.md, lane A 2 (supervisor Cycle 124).
H172: with the final shield's predicted hit times in its 18 time-to-impact inputs, the safe-set refit is hit less by lasers and enemy bodies and clears more alone.

THE ONE CHANGE: the function behind x[552:570]. Old (M157 `install_swept`, what OWN-215 and M169's refits read): swept projectiles on v1's position model + v1's
STATIC lasers. New (`Final`): the first-hit frames of the final stack's shield (M166's ARM), computed by the pinned modules in M166's order:
    old   = tti_fork_comb.first_hit(snapshot, projectile history)           combined fork: fork2 fd2 + v1 projectiles, active lasers static, telegraphs
    body  = tti_fork_swept.first_hit(snapshot, history, bodies, old=old)    SWEPT + BODY (M155)
    first = combine(body, moving lasers 'ltc')                              tti_fork_moving_laser.moving_hits (M160 / M166)
  The 18 held player paths, horizon 60, encoding 1 - t / 60: as v1 (only entries 6-23 of the 66-value block can differ; checked on every call).
  HISTORY: the three histories (projectiles, bodies, lasers) start EMPTY at every episode start. A call whose snapshot frame is lower than the previous call's
  starts a new episode (the env resets go back to the stage's first frame); in the replay this is checked against the steps log's episode starts (k = 0) on
  every row, in the games there is one episode per process. The same class runs in the replay, the fit's rows and the games.
  DISCLOSED (QA-20): these inputs use simulator values that are not on screen (laser death_time, timespan, time_shift, speed). "Policy alone" = no shield,
  no rule; not "reads only the screen".
REFIT (exactly M169's SAFE+SKIP, M168's loop and streams): start OWN-215 + its Adam, lr of the recipe, clip 0.5, weight 1.0, 64 counting rows, 18,816 updates,
  label loss on the recipe's aux buffer, a zero-initialised 18 x 18 skip layer, fit on OWN-215's phases 204..209, hold out 210..215; random streams
  default_rng([lineage, 168, 0 | 1]). The ONE difference: x[552:570] (hence S and the skip layer's input) = the new frames on every row.
  Checked on the runner: the same loop with the OLD inputs = M168's own gate-arm function for the first 192 updates (state dict equal).
GATE (declared in the preregistration before any number; read once, three lineages pooled = summed counts; a miss of either -> FALSIFIED at the gate, stop):
  1. Inputs: laser and body hits of the 36 replayed phases (killer = M155's measurement, read-only); announced five decisions ahead for the EXECUTED move =
     at decision k - 4 (hit in step k, same episode, alive) that move's first-hit frame is in 1..7. share(new) >= 1.5 x share(old) AND share(new) >= 35 %.
  2. Refit: held-out unsafe share under the NEW S of the new refit (new inputs) <= 0.6 x that of M169's committed SAFE+SKIP refit (old inputs), on the
     held-out counting rows of the new S.
  Drift against the old refit: reported, no bar.
Modes: restore (child), m172-gate (runner entry, --lineage), gate (local, once), export, shield-check (local identity against M166's child), skip-zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m169_safe_refit.py': '7eb0b7a28936a444fe5f81407996f167065764764bbe4877977cdd5c4733f5f1',
       'm165_own_moves.py': '2510b99aeed6895944cf8f4e53896f2475d93f02264442303a60d8f728465bf4',
       'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
       'tti_fork_swept.py': '1cef4bfff6354e931af2f73e7c16faf20a3e834c672abb85935f391982c201f9',
       'tti_fork_moving_laser.py': '4cf06be00f2eb6852c30c5040417ec4f4442adcdbf30a164c8f8dead9b078817',
       'm166_full_lasers.py': None}                                    # read in shield-check only (its own pins hold there)
for _f, _h in PIN.items():
    if _h and hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M172: the pinned {_f} differs')
import numpy as np  # noqa: E402
import tti_fork2 as f2  # noqa: E402
import tti_fork_comb as fc  # noqa: E402
import tti_fork_moving_laser as fm  # noqa: E402
import tti_fork_swept as fs  # noqa: E402
from native_rl import obs_tskill3 as t3  # noqa: E402

FC_FIRST, FS_FIRST, MEMBER = fc.first_hit, fs.first_hit, fm.LTC              # captured at import, before any installer rebinds the module names
TASK_ID, PREREG_MARK = 'M172', 'M172 preregistration'
OUT_DIR = HERE / 'evidence' / 'm172_shield_inputs_20261218'
PARENTS = (48500, 48600, 48700)
FIT, HOLD = list(range(204, 210)), list(range(210, 216))
TTI = slice(552, 570)
D_AHEAD, WITHIN = 5, 7
GATE_SHARE_RATIO, GATE_SHARE_MIN, GATE_UNSAFE = 1.5, 0.35, 0.6
KILLERS = ('laser', 'body')
CHECK_STEPS = 192
JOB = 'm172-gate-20261218'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ the new inputs (tested)
class Final:
    """The final stack's shield frames for every observation of one process; histories reset at every episode start (frame went back)."""

    def __init__(self):
        self.last, self.resets, self.calls = None, [], 0
        self._new()

    def _new(self):
        self.hist, self.bodies, self.lasers = f2.ProjectileHistory(), fs.BodyHistory(), fm.LaserHistory()

    def first(self, snapshot):
        f = f2.snapshot_frame(snapshot)
        if self.last is None or f < self.last:
            self._new()
            self.resets.append(self.calls)
        self.last = f
        self.calls += 1
        self.hist.push(snapshot)
        old = FC_FIRST(snapshot, self.hist)[0]
        self.bodies.push(snapshot)
        body = FS_FIRST(snapshot, self.hist, self.bodies, old=old)[0]
        self.lasers.push(snapshot)
        st = snapshot[0]
        hit, _ = fm.moving_hits(t3.player_paths(st.player.position.x, st.player.position.y, fc.HORIZON), snapshot, self.lasers, MEMBER)
        return fc.combine(body, fs.first_of(hit))


def encoded(frames):
    """(N, 18) frames -> the float32 values of x[552:570] (v1's encoding: 1 - t / 60, 0 = none)."""
    f = np.asarray(frames, dtype=np.float64)
    return np.where(f > 0, 1.0 - f / t3.TTI_HORIZON, 0.0).astype(np.float32)


def decoded_frames(tti):
    """x[552:570] -> frames 0..59 (60 encodes as 0)."""
    v = np.asarray(tti, dtype=np.float64)
    return np.where(v > 1e-6, np.rint(t3.TTI_HORIZON * (1.0 - v)), 0).astype(np.int64)


class Rec:
    """What assemble() and the replay need (the attributes of M157's Record that they read)."""

    def __init__(self):
        self.calls, self.independent, self.brute_bad, self.frames, self.t_new = 0, False, 0, [], 0.0


def make_block(v1_block, v1_first, final, rec):
    """The v1 block with its single first_hit_frames call answered by Final (M157's substitution pattern); fails closed on anything else."""
    def block(snapshot, *args, **kw):
        if args or kw:
            raise RuntimeError('the M172 block replaces the v1 block only (fail closed)')
        t0, got = time.perf_counter(), []
        frames = final.first(snapshot)

        def first(paths, bullets, geometry='true', lasers=None):
            if geometry != 'true' or got or paths.shape[:2] != (18, t3.TTI_HORIZON):
                raise RuntimeError('unexpected v1 block call (fail closed)')
            got.append(1)
            return frames
        t3.first_hit_frames = first
        try:
            out = v1_block(snapshot)
        finally:
            t3.first_hit_frames = v1_first
        if len(got) != 1 or list(np.asarray(out[6:24], dtype=np.float32)) != list(encoded([frames])[0]):
            raise RuntimeError('the new frames are not what the block returns at 6..23 (fail closed)')
        rec.frames.append(np.asarray(frames, np.uint8))
        rec.calls += 1
        rec.t_new += time.perf_counter() - t0
        return out
    return block


_FINAL = {'rec': None, 'final': None}


def install_final():
    """Rebind t3.tskill3_block in this process (the policy's inputs); returns (rec, final)."""
    if _FINAL['rec'] is not None:
        raise RuntimeError('M172 inputs already installed')
    rec, final = Rec(), Final()
    _FINAL.update(rec=rec, final=final)
    t3.tskill3_block = make_block(t3.tskill3_block, t3.first_hit_frames, final, rec)
    return rec, final


# ------------------------------------------------------------------ pure rules (tested)
def announced(hits, steps, old, new):
    """Per laser / body hit at step k: at decision j = k - D_AHEAD + 1 (same episode, alive), is the executed move's first-hit frame in 1..WITHIN?
    hits [{'step', 'killer'}], old / new (N, 18) frames (0 = none)."""
    out = []
    for h in hits:
        if h['killer'] not in KILLERS:
            continue
        k = int(h['step'])
        j = k - D_AHEAD + 1
        x = {'step': k, 'killer': h['killer'], 'counted': False}
        if j >= 0 and steps[j]['ep'] == steps[k]['ep'] and steps[j]['alive']:
            m = int(steps[j]['move'])
            x.update(counted=True, old=bool(0 < int(old[j][m]) <= WITHIN), new=bool(0 < int(new[j][m]) <= WITHIN))
        out.append(x)
    return out


def unsafe_counts(S, counts, moves):
    """Counting rows whose move is outside S."""
    return int((counts & ~S[np.arange(len(S)), moves]).sum())


def gate_rule(per):
    """per = {lineage: {'hits': {'n', 'old', 'new'}, 'unsafe': {'counting', 'new_refit', 'm169_refit'}}}; three lineages pooled."""
    if sorted(int(p) for p in per) != sorted(PARENTS):
        raise ValueError('the gate pools the three lineages')
    h = {k: sum(v['hits'][k] for v in per.values()) for k in ('n', 'old', 'new')}
    u = {k: sum(v['unsafe'][k] for v in per.values()) for k in ('counting', 'new_refit', 'm169_refit')}
    s_old, s_new = (h['old'] / h['n'], h['new'] / h['n']) if h['n'] else (None, None)
    ratio = u['new_refit'] / u['m169_refit'] if u['m169_refit'] else float('inf')
    c = {'announced_ratio': bool(h['n'] and 2 * h['new'] >= 3 * h['old'] and h['new'] > 0), 'announced_share': bool(h['n'] and 100 * h['new'] >= 35 * h['n']),
         'unsafe_ratio': bool(u['m169_refit'] and 10 * u['new_refit'] <= 6 * u['m169_refit'])}
    return {'hits': h, 'share_old': s_old, 'share_new': s_new, 'unsafe': u, 'unsafe_ratio': ratio, 'conditions': c,
            'verdict': 'PASS' if all(c.values()) else 'FALSIFIED',
            'thresholds': {'announced': f'new >= {GATE_SHARE_RATIO} x old and >= {GATE_SHARE_MIN}', 'unsafe_ratio': GATE_UNSAFE}}


def reset_rows(steps):
    """Call indices (M157's convention: one call per reset and per step) at which an episode starts."""
    import m157_swept_inputs as m157
    ix = m157.call_index(steps)
    return [ix[g] for g, r in enumerate(steps) if r['k'] == 0]


# ------------------------------------------------------------------ the replay child
def _m165():
    import m165_own_moves as m165
    return m165


def cmd_restore(argv):
    """M169's replay child (m165_own_moves.py restore --audit -> M157's digest-checked replay) on lineage p, phase i, with two read-only additions:
    Final's frames of every observation, and the killer of every hit (M155's measurement). M157's own swept wrapper runs as always (the stored OLD inputs
    must equal OWN-215's committed ones), without its independent recomputation (the committed inputs are the check)."""
    m165 = _m165()
    m157 = m165.m163.m157
    m143 = m157.m143
    out, i = argv[argv.index('--out') + 1], int(argv[argv.index('--phase') + 1])
    if i not in FIT + HOLD:
        sys.exit('M172 replays phases 204..215 only')
    orig_install, state = m157.install_swept, {}

    def install_swept(compare=0, independent=False):
        r = orig_install(compare=compare, independent=False)
        rec, final = Rec(), Final()
        inner, frames = t3.tskill3_block, []

        def block(snapshot, *a, **kw):
            o = inner(snapshot, *a, **kw)
            frames.append(np.asarray(final.first(snapshot), np.uint8))
            return o
        t3.tskill3_block = block
        state.update(final=final, frames=frames)
        return r
    m157.install_swept = install_swept
    m114, hits = m143.wire114(), []
    real = m114.cmd_restore

    def restore(a):
        import m155_contact_check as cc
        from native_rl import torch_ppo

        class Killers(torch_ppo.TaiseiEnv):
            n = 0

            def step(self, action):
                before = self.prev
                r = super().step(action)
                if before[0].player.alive and not self.prev[0].player.alive:
                    hits.append({'step': Killers.n, 'killer': cc.killer(cc.projectile_contacts(before, self.prev)[0], cc.body_contacts(before, self.prev),
                                                                        cc.laser_contacts(before, self.prev))})
                Killers.n += 1
                return r
        torch_ppo.TaiseiEnv = Killers
        inner_exit = os._exit

        def _exit(code):
            if code == 0:
                steps = m157.m153.read_gz(m143.wire114().hn_src(int(a[a.index('--parent') + 1])) / 'steps' / f'phase{i}.steps.jsonl.gz')
                ix = m157.call_index(steps)
                F = np.stack(state['frames'])
                ok = len(F) in (ix[-1] + 2, ix[-1] + 3) and state['final'].resets == reset_rows(steps)
                np.savez_compressed(f'{out}.final.npz', frames=F[ix])
                pathlib.Path(f'{out}.m172.json').write_text(json.dumps({'calls': len(F), 'rows': len(steps), 'resets': len(state['final'].resets), 'ok': bool(ok),
                                                                         'hits': hits}, sort_keys=True) + '\n')
                if not ok:
                    code = 96
            inner_exit(code)
        os._exit = _exit
        return real(a)
    m114.cmd_restore = restore
    return m165.cmd_restore(['restore'] + list(argv[1:]), audit=True)


# ------------------------------------------------------------------ the refit (M168's loop, inputs substituted)
def rf_mod():
    import m169_safe_refit as rf
    return rf


def fit(p, work, new_frames, steps_n, out_path):
    """M168's cmd_gate_arm for arm safe_skip on lineage p (M169's at_lineage), with x[552:570] := the new frames on every fit row (new_frames None = old)."""
    import torch
    import e17_ppo_aux_oracle as e17
    from native_rl import torch_ppo
    rf = rf_mod()
    m168 = rf.at_lineage(p)
    torch.set_num_threads(1)
    f, h = m168.own_model()
    model = m168.load_own()
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=m168.m143.bind().apply87().m61.LR)
    torch_ppo._restore_init_optimizer(opt, str(f), opt.param_groups[0]['lr'])
    d = m168.gate_rows(work, FIT)                                       # checks S of the OLD inputs against the committed shield rows
    if new_frames is not None:
        d['X'][:, TTI] = encoded(new_frames)
    S, counts = m168.safe_set(d['X'][:, TTI], d['M'], d['A'])
    buf = e17.AuxBuffer(cap=len(d['Y']))
    buf.add(np.arange(len(d['Y'])), d['X'], d['M'], d['Y'])
    model = m168.skip_policy(model)
    opt.add_param_group({'params': list(model.skip.parameters())})
    fn = m168.add_losses(e17.aux_loss_factory(buf, np.random.default_rng([m168.LINEAGE, m168.STREAM, 0])),
                         m168.safe_factory(d['X'], d['M'], S, counts, np.random.default_rng([m168.LINEAGE, m168.STREAM, 1]), m168.WEIGHT))
    log, every, acc = [], max(1, m168.GATE_STEPS // 12), []
    for n in range(1, steps_n + 1):
        loss, st = fn(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        acc.append([st.get('loss'), st.get('safe_loss'), float(norm)])
        if n % every == 0:
            log.append({'step': n, **{k: float(np.mean([x[i] for x in acc if x[i] is not None])) if any(x[i] is not None for x in acc) else None
                                      for i, k in enumerate(('label_loss', 'safe_loss', 'grad_norm_preclip'))}})
            acc = []
    torch.save({'state': model.state_dict(), 'arm': 'safe_skip', 'steps': steps_n, 'log': log, 'start_sha256': h, 'fit_rows': len(d['Y']), 'fit_counting': int(counts.sum()),
                'lr': opt.param_groups[0]['lr'], 'adam_restored': True, 'inputs': 'old' if new_frames is None else 'm172_final'}, out_path)
    return out_path


def loop_identity(p, work):
    """The loop above with the OLD inputs = M168's own cmd_gate_arm (pinned) for CHECK_STEPS updates: state dicts equal."""
    import torch
    rf = rf_mod()
    m168 = rf.at_lineage(p)
    a = pathlib.Path(work) / 'loopcheck'
    a.mkdir(parents=True, exist_ok=True)
    for i in FIT:
        for k in ('X', 'M', 'Y'):
            dst = a / f'phase{i}.{k}.npy'
            if not dst.exists():
                os.link(pathlib.Path(work) / f'phase{i}.{k}.npy', dst)
    m168.cmd_gate_arm(argparse.Namespace(work_dir=str(a), arm='safe_skip', steps=CHECK_STEPS))
    mine = fit(p, work, None, CHECK_STEPS, a / 'mine.pt')
    x, y = (torch.load(q, weights_only=False)['state'] for q in (a / 'gate_safe_skip.pt', mine))
    return sorted(x) == sorted(y) and all(torch.equal(x[k], y[k]) for k in x)


# ------------------------------------------------------------------ runner entry: replay, fit, gate numbers of one lineage
def gate_numbers(p, work, new_of, fit_path):
    """Everything the gate reads for one lineage: hit rows (input part) and held-out unsafe counts (refit part); plus report numbers."""
    import torch
    rf = rf_mod()
    m168 = rf.at_lineage(p)
    m165 = _m165()
    src = m168.CTRL_DIR[p]
    rows, per_phase = [], {}
    for i in FIT + HOLD:
        steps = m165.m163.m157.m153.read_gz(src / 'steps' / f'phase{i}.steps.jsonl.gz')
        old = decoded_frames(np.load(pathlib.Path(work) / f'phase{i}.X.npy', mmap_mode='r')[:, TTI])
        r = announced(json.loads((pathlib.Path(work) / f'phase{i}.m172.json').read_text())['hits'], steps, old, new_of[i])
        rows += [dict(x, phase=i) for x in r]
        per_phase[str(i)] = {'killers': json.loads((pathlib.Path(work) / f'phase{i}.m172.json').read_text())['hits'], 'laser_body_hits': len(r)}
    q = [x for x in rows if x['counted']]
    hits = {'n': len(q), 'old': sum(x['old'] for x in q), 'new': sum(x['new'] for x in q), 'by_killer': {k: {'n': sum(1 for x in q if x['killer'] == k),
            'old': sum(x['old'] for x in q if x['killer'] == k), 'new': sum(x['new'] for x in q if x['killer'] == k)} for k in KILLERS}, 'not_counted': len(rows) - len(q)}
    d = m168.gate_rows(work, HOLD)
    X_old = d['X'].copy()
    d['X'][:, TTI] = encoded(np.concatenate([new_of[i] for i in HOLD]))
    S, counts = m168.safe_set(d['X'][:, TTI], d['M'], d['A'])
    S_old, counts_old = m168.safe_set(X_old[:, TTI], d['M'], d['A'])
    new = m168.skip_policy(m168.load_own())
    z = torch.load(fit_path, weights_only=False)
    new.load_state_dict(z['state'])
    new.eval()
    g_new, g_169 = m168.greedy(new, d['X'], d['M']), m168.greedy(rf.fit_model(p, rf.SKIP), X_old, d['M'])
    g_start = m168.greedy(m168.load_own(), X_old, d['M'])
    k = counts & S[np.arange(len(S)), g_169]
    unsafe = {'counting': int(counts.sum()), 'new_refit': unsafe_counts(S, counts, g_new), 'm169_refit': unsafe_counts(S, counts, g_169),
              'start': unsafe_counts(S, counts, g_start)}
    report = {'drift_v_m169_refit': float((g_new[k] != g_169[k]).mean()) if k.any() else None, 'changed_all_alive_v_m169_refit': float((g_new != g_169)[d['A']].mean()),
              'old_S_counting': int(counts_old.sum()), 'old_S_unsafe_m169_refit': unsafe_counts(S_old, counts_old, g_169),
              'old_S_unsafe_new_refit_on_old_inputs_not_defined': True, 'rows_new_S_smaller': int((S.sum(1) < S_old.sum(1)).sum()),
              'rows_new_S_larger': int((S.sum(1) > S_old.sum(1)).sum()), 'held_out_alive': int(d['A'].sum())}
    return {'lineage': p, 'hits': hits, 'unsafe': unsafe, 'report': report, 'per_phase': per_phase, 'hit_rows': rows, 'fit_log': z['log']}


def cmd_gate_job(a):
    """Runner: the 12 replays of one lineage (nproc at a time), the replay checks, the loop identity, the new refit, the lineage's gate numbers."""
    m81 = __import__('m81_tti_shield')
    p, work, out = int(a.lineage), pathlib.Path(a.work_dir) / str(a.lineage), pathlib.Path(a.out_dir)
    if p not in PARENTS or not prereg_ok():
        sys.exit('M172 gate jobs need the preregistration and one of the three lineages')
    work.mkdir(parents=True, exist_ok=True)
    (out / 'frames').mkdir(parents=True, exist_ok=True)
    rf = rf_mod()
    m168 = rf.at_lineage(p)

    def one(i):
        o = work / f'phase{i}'
        rc, wall = m81._run(ME + ['restore', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p), '--phase', str(i), '--out', str(o)], f'{o}.log')
        print(p, i, rc, wall, flush=True)
        if rc:
            raise RuntimeError(f'phase {i} rc {rc}')
    errs = m81.pool_run([lambda i=i: one(i) for i in FIT + HOLD], a.nproc)
    rec = {'task': TASK_ID, 'lineage': p, 'driver_sha256': sha256(__file__), 'library_sha256': sha256(a.library), 'cpu': m168.m143.bind().apply87().cpu_record(),
           'errors': [str(e) for e in errs], 'replay': {}, 'decisions': 0}
    for i in FIT + HOLD if not errs else []:
        s, x, m = (json.loads((work / f'phase{i}.{k}.json').read_text()) for k in ('summary', 'swept', 'm172'))
        t = json.loads((m168.CTRL_DIR[p] / 'swept' / f'phase{i}.json').read_text())
        rec['replay'][str(i)] = {'digest_mismatches': s['digest_mismatches'], 'states': s['states'], 'inputs_equal': x['inputs_sha256'] == t['inputs_sha256'],
                                 'tti_equal': x['tti_sha256'] == t['tti_sha256'], 'new_frames_ok': m['ok'], 'resets': m['resets'], 'block_ms_old': x['block_ms']}
        rec['decisions'] += int(s['states'])
        (out / 'frames' / f'phase{i}.final.npz').write_bytes((work / f'phase{i}.final.npz').read_bytes())
    rec['replay_ok'] = len(rec['replay']) == 12 and all(v['digest_mismatches'] == 0 and v['inputs_equal'] and v['tti_equal'] and v['new_frames_ok'] for v in rec['replay'].values())
    _wj(out / 'replay.json', rec)
    if not rec['replay_ok']:
        sys.exit('replay failed')
    new_of = {i: np.load(work / f'phase{i}.final.npz')['frames'] for i in FIT + HOLD}
    rec['loop_identity'] = loop_identity(p, work)
    _wj(out / 'replay.json', rec)
    if not rec['loop_identity']:
        sys.exit('the fit loop differs from M168\'s')
    t0 = time.time()
    fit(p, work, np.concatenate([new_of[i] for i in FIT]), m168.GATE_STEPS, out / 'fit_safe_skip_m172.pt')
    rec['fit_wall_s'] = round(time.time() - t0, 1)
    _wj(out / 'replay.json', rec)
    _wj(out / 'gate_numbers.json', gate_numbers(p, work, new_of, out / 'fit_safe_skip_m172.pt'))
    return 0


# ------------------------------------------------------------------ local
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _wj(path, obj):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')


def events():
    f = HERE / 'trajectory' / 'events.jsonl'
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def prereg_ok(evs=None):
    return any(e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK) for e in (events() if evs is None else evs))


def job_dir(p, results=None):
    root = pathlib.Path(results or HERE / 'fanout' / 'results') / JOB
    return root / f'gate-{p}'


def cmd_gate(a):
    """Read once: the three lineages' committed gate numbers, pooled."""
    f = OUT_DIR / 'gate' / 'gate.json'
    if f.exists():
        sys.exit('the gate has been read')
    per = {}
    for p in PARENTS:
        d = job_dir(p)
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            h, _, rel = line.partition('  ')
            if sha256(d / rel) != h:
                sys.exit(f'manifest mismatch {d}/{rel}')
        r = json.loads((d / 'replay.json').read_text())
        if not (r['replay_ok'] and r['loop_identity']):
            sys.exit(f'{p}: replay or loop identity failed')
        per[str(p)] = json.loads((d / 'gate_numbers.json').read_text())
    g = gate_rule({p: {'hits': x['hits'], 'unsafe': x['unsafe']} for p, x in per.items()})
    g.update(task=TASK_ID, per_lineage={p: {k: x[k] for k in ('hits', 'unsafe', 'report')} for p, x in per.items()}, driver_sha256=sha256(__file__))
    _wj(f, g)
    print(json.dumps({k: g[k] for k in ('verdict', 'conditions', 'hits', 'share_old', 'share_new', 'unsafe', 'unsafe_ratio')}, indent=1))
    return 0


def model_file(p):
    return OUT_DIR / 'models' / f'm172_shield_in_of_{p}.pt'


def cmd_export(a):
    """Each new refit as a policy checkpoint (OWN-215's file with the fitted weights + skip.weight), loaded again through M169's loader: logits equal."""
    import torch
    g = json.loads((OUT_DIR / 'gate' / 'gate.json').read_text())
    if g['verdict'] != 'PASS':
        sys.exit('no export without a gate PASS')
    rf = rf_mod()
    from native_rl import torch_ppo
    out, x = {}, torch.rand(4096, 612, generator=torch.Generator().manual_seed(172))
    (OUT_DIR / 'models').mkdir(parents=True, exist_ok=True)
    for p in PARENTS:
        m168 = rf.at_lineage(p)
        m168.load_own()
        rf.install_skip_loader()
        src, h = m168.own_model()
        fitf = job_dir(p) / 'fit_safe_skip_m172.pt'
        z = torch.load(fitf, map_location='cpu', weights_only=False)
        if z['steps'] != m168.GATE_STEPS or z['start_sha256'] != h or z['inputs'] != 'm172_final':
            sys.exit(f'{p}: unfinished or foreign fit')
        ref = m168.skip_policy(m168.load_own())
        ref.load_state_dict(z['state'])
        ref.eval()
        obj = {k: v for k, v in torch.load(src, map_location='cpu', weights_only=False).items() if k not in ('optimizer', 'training_state')}
        obj['model'] = rf.flat_state(z['state'], rf.SKIP)
        torch.save(obj, model_file(p))
        with torch.no_grad():
            same = all(torch.equal(u, v) for u, v in zip(torch_ppo.load_policy(str(model_file(p)))[0](x), ref(x)))
        if not same:
            sys.exit(f'{p}: the exported policy differs from the fit')
        out[str(p)] = {'file': str(model_file(p).relative_to(OUT_DIR)), 'sha256': sha256(model_file(p)), 'fit_sha256': sha256(fitf), 'start_sha256': h, 'steps': z['steps'],
                       'logits_equal': same}
    _wj(OUT_DIR / 'models' / 'models.json', out)
    print(json.dumps(out, indent=1))
    return 0


def models_record():
    f = OUT_DIR / 'models' / 'models.json'
    return json.loads(f.read_text()) if f.exists() else {}


def cmd_skip_zero(a):
    """The skip layer at zero = the old network, logits bit for bit, on every lineage (M169's attach_skip on OWN-215)."""
    import torch
    rf = rf_mod()
    x, out = torch.rand(4096, 612, generator=torch.Generator().manual_seed(1720)), {}
    for p in PARENTS:
        m168 = rf.at_lineage(p)
        a0, b0 = m168.load_own(), rf.attach_skip(m168.load_own())
        with torch.no_grad():
            out[str(p)] = all(torch.equal(u, v) for u, v in zip(a0(x), b0(x)))
    _wj(OUT_DIR / 'checks' / 'skip_zero.json', out)
    print(out)
    return 0 if all(out.values()) else 1


def cmd_shield_check(argv):
    """Child: M166's ARM child in its pinned identity mode `id160` (contact 'ltc', DB only; committed episode S5N 48600 / 185113) with one read-only hook:
    at every observation the shield's own frames (the outermost tti_fork_comb.first_hit after M166's installers) against Final's on the same snapshot."""
    import m166_full_lasers as m166
    rec, final = {'observations': 0, 'differ': [], 'resets': None}, Final()
    real = m166.m98.cmd_episode
    prefix = argv[argv.index('--out-prefix') + 1]

    def episode(av):
        inner = fc.first_hit

        def hook(snapshot, *x, **kw):
            o = inner(snapshot, *x, **kw)
            mine = final.first(snapshot)
            if [int(v) for v in o[0]] != [int(v) for v in mine]:
                rec['differ'].append(rec['observations'])
            rec['observations'] += 1
            return o
        fc.first_hit = hook
        orig = os._exit

        def _exit(code):
            rec['resets'] = final.resets
            pathlib.Path(f'{prefix}.m172check.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            orig(code)
        os._exit = _exit
        return real(av)
    m166.m98 = type('M98', (), {'cmd_episode': staticmethod(episode)})
    return m166.cmd_episode(argv)

def cmd_shield_check_local(a):
    """Step 0: M166's pinned identity episode id160 (contact 'ltc'; S5N 48600 / 185113, made on an Intel runner) through the hook above. PASS iff the shield's
    frames = Final's on every observation, the history starts once, and the episode still equals the committed one on every field M166 compares."""
    import m166_full_lasers as m166
    import m81_tti_shield as m81
    g, p, x, ref = m166.IDENTITY['id160']
    m93 = m166.m112.apply(g, 'cp1')
    out = OUT_DIR / 'checks' / 'shield'
    pre = out / g / str(x)
    pre.parent.mkdir(parents=True, exist_ok=True)
    cm = m93.episode_cmd(a, m166.cand(p, 'id160'), *m166.SD[g][:2], x, m166.BOMB, pre, identity=True)
    rc, wall = m81._run(ME + ['episode-check'] + cm[cm.index('episode') + 1:], f'{pre}.log')
    r = json.loads(pathlib.Path(f'{pre}.m172check.json').read_text()) if pathlib.Path(f'{pre}.m172check.json').exists() else {}
    eq = m166.compare_identity(pre, HERE / ref, 'id160') if rc == 0 else {}
    res = {'rc': rc, 'wall_s': wall, 'episode': ref, 'observations': r.get('observations'), 'frames_differ': len(r.get('differ', [])) if r else None,
           'first_differ': (r.get('differ') or [None])[0] if r else None, 'resets': r.get('resets'), 'identity_equal': eq}
    res['pass'] = bool(rc == 0 and r and not r['differ'] and r['resets'] == [0] and eq and all(eq.values()))
    _wj(out / 'shield.json', res)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    if argv and argv[0] == 'episode-check':
        return cmd_shield_check(['episode'] + argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m172-gate')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--lineage', type=int, required=True)
    for name in ('gate', 'export', 'skip-zero'):
        sub.add_parser(name)
    s = sub.add_parser('shield-check')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv)
    return {'m172-gate': cmd_gate_job, 'gate': cmd_gate, 'export': cmd_export, 'skip-zero': cmd_skip_zero, 'shield-check': cmd_shield_check_local}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
