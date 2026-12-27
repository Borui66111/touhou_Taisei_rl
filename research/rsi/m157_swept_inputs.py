#!/usr/bin/env python3
"""M157 (LONG, lane B): train with the game's own contact test in the policy's inputs -- wrapper + TRAINING driver (evaluation: m157_swept_eval.py).

Brief claude/taisei-rsi-worker-brief-20261216-h.md, lane B 1 (supervisor Cycle 112).
H157: the M149 recipe with the swept contact test in the 18 time-to-impact inputs (and through them in the rollout shield, its labels and the Bomb
rule) gives a policy that is hit less and clears more ALONE than the same training with the old test.

THE ONE CHANGE (`install_swept`). e23_tskill3_aux.install_tskill3 takes every 66-value block from `t3.tskill3_block(snapshot)` (module attribute, looked
up at call time). That name is rebound in the child process to a wrapper that runs the pinned v1 block code with its single `first_hit_frames` call
answered by
    first = combine(swept projectiles, lasers):
      projectiles  tti_fork_swept.swept_hits (1cef4bff...) on v1's own position model: exported position + exported velocity * t, t = 0 = the current
                   snapshot, player paths = v1's 18 held actions, clamped;
      lasers       v1's own code on v1's own segments (static, visual half-width).
Entries 0-5 and 24-65 of the block are therefore v1's by construction; only entries 6-23 (x[552:570]) can differ. NOT included: fork2 / telegraph
models, enemy bodies, any margin. obs_tskill3.py is not edited. The same wrapper runs in the rollouts, the window replay and the evaluation child.
The network, the teachers' own labels (v3.1 / v3-m3) and everything else stay as they are.

TRAINING. One arm, SWT, three lineages: SHORT-143 -> indices 144..179 = M149 segment 1 byte for byte (pinned m149_long_scale.py dd48799c...: schedule,
caps, torch seeds, the same rollout seeds 176000-178399 on purpose) with swept inputs. Aux windows 136..143: the committed replay runs through the same
wrapper, so the stored inputs are swept; actions, state digests and the committed labels stay (these eight phases carry the OLD shield's labels).
CTRL = SCALE-179 (M149's committed index-179 models, no new training).

Records per phase (<cdir>/swept/phase<j>.json): number of block calls, sha256 of the stored inputs and of their 18 swept entries, stored inputs = the
wrapper's frames on every row, the shield's row (t of the drawn and of the executed action) = the stored input; phase 144 also the first decision whose
inputs differ from the old test's (both tests evaluated over the first rollout); AUDIT phases also keep the frames (npz) for the open-loop check.

Step 0 (`m157-checks`, before the preregistration), one lineage (like for like on the CPU vendor): ONE window replay 136..143 that evaluates both tests
(inputs under both tests are stored; the old ones feed the identity phase) and the mechanism gate; (a) identity = this child with the wrapper OFF on
index 144 == M149's committed phase 144 incl. all update statistics; (b) a 2,048-decision smoke phase with the wrapper ON, whose stored inputs equal an
independent recomputation (`brute_first`, other code) on every row and whose shield rows follow them.
  MECHANISM GATE (c): hits of the eight replayed phases whose killer (M155's measurement, pinned m155_contact_check.py) is a projectile; predicted d
  decisions before = at decision k - d + 1 (hit in step k) the test's first-hit frame of the EXECUTED action is in 1..d + 2 (M155's convention).
  PASS iff at d = 1: share(swept) >= 2 x share(old) AND share(swept) >= 40 %.
Modes: phase / restore (children), m157-checks, m157-train (runner), audit, train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))

PINS = {'m149_long_scale.py': 'dd48799c47cc1584deed813622473b222ac905003239e217c92e85c5ca840acb',
        'm153_teach_deathbomb.py': '038a9431d57f15c246493ca73d8e500720659a37886e58e8b6107de9a1ec8cfd',
        'm155_contact_check.py': '9fd90faf746595aac8d968407fc2da3def66cf5299d7c799599e1c970b793ef6',
        'tti_fork_swept.py': '1cef4bfff6354e931af2f73e7c16faf20a3e834c672abb85935f391982c201f9',
        'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
        '../../my_test/native_rl/obs_tskill3.py': 'a054c1a08efd06dc21a785c1c247954db6880c6f2abb4d63adca396a0ecc2d5c'}
for _f, _h in PINS.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M157: the pinned {_f} differs')
import m153_teach_deathbomb as m153  # noqa: E402  (pinned; constants, M149's committed chains and pure helpers only, its wiring is not used)
import tti_fork_comb as fc  # noqa: E402
import tti_fork_swept as fs  # noqa: E402
from native_rl import obs_tskill3 as t3  # noqa: E402

m149, m143, m139 = m153.m149, m153.m143, m153.m139
TASK_ID, EXPERIMENT, PREREG_MARK = 'M157', 'E51sweptinputs', 'M157 preregistration'
OUT_DIR = HERE / 'evidence' / 'm157_swept_inputs_20261216'
RESULTS, PARENTS = m153.RESULTS, list(m153.PARENTS)
SWT = 'swt'
START, LO, HI = 143, 144, 179
JOBS = {'checks': 'm157-step0-20261216', 'train': 'm157-train-20261216'}
CTRL_DIR, CTRL_SHA, IDENTITY_BY_VENDOR = dict(m153.CTRL_DIR), dict(m153.CTRL_SHA), dict(m153.IDENTITY_BY_VENDOR)
SMOKE_STEPS = 2_048
ROLLOUT = 512                                                       # the first PPO update (with the swept aux window) comes after it
CHECKS_STOP = 8 * 25_088 + 25_088 + SMOKE_STEPS                     # 227,840
AUDIT = {48500: 147, 48600: 151, 48700: 152}                        # S3L, S5N, S4L: one trained phase per lineage, fixed before training
D_SET, TOL = (1, 5, 15), 2
GATE_RATIO, GATE_SHARE = 2.0, 0.40
TTI = slice(552, 570)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_SW = {'enabled': True, 'rec': None}


# ------------------------------------------------------------------ the wrapper (tested)
def swept_first(paths, p0, bullets, lasers, v1_first):
    """Swept projectiles on v1's position model, combined with v1's own laser part."""
    t = np.arange(1, paths.shape[1] + 1, dtype=np.float64)[:, None, None]
    bpos = bullets['pos'][None] + bullets['vel'][None] * t
    sw = fs.first_of(fs.swept_hits(paths, p0, bullets['pos'], bpos, bullets['axes'], bullets['angle']))
    if not lasers:
        return sw
    none = {'pos': np.zeros((0, 2)), 'vel': np.zeros((0, 2)), 'axes': np.zeros((0, 2)), 'angle': np.zeros(0)}
    return fc.combine(sw, v1_first(paths, none, geometry='true', lasers=lasers))


class Record:
    """What the wrapper saw, one entry per block call (reset + every step)."""

    def __init__(self, compare=0, independent=False):
        self.compare, self.independent = compare, independent       # compare: number of first calls that also evaluate the old test (-1: all)
        self.frames, self.old, self.brute_bad, self.calls, self.t_new, self.t_old = [], [], 0, 0, 0.0, 0.0


def make_block(v1_block, v1_first, rec):
    def block(snapshot, *args, **kw):
        if args or kw:
            raise RuntimeError('the swept block replaces the v1 block only (fail closed)')
        p = snapshot[0].player.position
        p0, got = (p.x, p.y), []

        def first(paths, bullets, geometry='true', lasers=None):
            if geometry != 'true' or got:
                raise RuntimeError('unexpected v1 block call (fail closed)')
            got.append(swept_first(paths, p0, bullets, lasers, v1_first))
            return got[0]
        t0 = time.perf_counter()
        t3.first_hit_frames = first
        try:
            out = v1_block(snapshot)
        finally:
            t3.first_hit_frames = v1_first
        rec.t_new += time.perf_counter() - t0
        if len(got) != 1:
            raise RuntimeError('the v1 block did not ask for the first-hit frames (fail closed)')
        rec.frames.append(got[0].astype(np.uint8))
        if rec.compare < 0 or rec.calls < rec.compare:
            t0 = time.perf_counter()
            v = v1_block(snapshot)
            rec.t_old += time.perf_counter() - t0
            if list(v[:6]) + list(v[24:]) != list(out[:6]) + list(out[24:]):
                raise RuntimeError('an entry outside 6-23 changed (fail closed)')
            rec.old.append(np.asarray(frames_of(v[6:24]), np.uint8))
        if rec.independent and brute_first(snapshot).tolist() != [int(x) for x in got[0]]:
            rec.brute_bad += 1
        rec.calls += 1
        return out
    return block


def install_swept(compare=0, independent=False):
    """Rebind t3.tskill3_block in this process; returns the Record."""
    if _SW['rec'] is not None:
        raise RuntimeError('swept inputs already installed')
    _SW['rec'] = rec = Record(compare, independent)
    t3.tskill3_block = make_block(t3.tskill3_block, t3.first_hit_frames, rec)
    return rec


def frames_of(tti):
    """Encoded entries 1 - t / 60 (0 = none) -> first-hit frames 1..60 (60 encodes as 0 and comes back as 0)."""
    return [0 if v <= 1e-6 else int(round(t3.TTI_HORIZON * (1.0 - float(v)))) for v in tti]


def encoded(frames):
    """(N, 18) frames -> the float32 values the policy's input vector holds."""
    f = np.asarray(frames, dtype=np.float64)
    return np.where(f > 0, 1.0 - f / t3.TTI_HORIZON, 0.0).astype(np.float32)


def brute_first(snapshot):
    """Independent recomputation of the 18 frames from the raw snapshot: own paths, own rotation, every projectile at every frame, geometry.c's
    formulation (second axis scaled to a circle of radius axes.x / 2, distance of the origin to the segment). Shares no code with the wrapper."""
    st, arrays = snapshot
    px, py, s = st.player.position.x, st.player.position.y, math.sqrt(0.5)
    dirs = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-s, -s), (s, -s), (-s, s), (s, s)]
    q = np.zeros((18, 61, 2))
    for a in range(18):
        sp = 2.5 if a >= 9 else 5.625
        for t in range(61):
            q[a, t] = (min(max(px + dirs[a % 9][0] * sp * t, 16.0), 464.0), min(max(py + dirs[a % 9][1] * sp * t, 16.0), 544.0))
        q[a, 0] = (px, py)
    hit = np.zeros((18, 61), bool)
    for z in arrays['projectiles']:
        w, h = z.collision_size.x, z.collision_size.y
        if z.category != 1 or not (w > 0 and h > 0):
            continue
        tt = np.arange(61.0)
        rx, ry = q[..., 0] - (z.position.x + z.velocity.x * tt), q[..., 1] - (z.position.y + z.velocity.y * tt)
        c, d = math.cos(-(z.angle + math.pi / 2)), math.sin(-(z.angle + math.pi / 2))
        u, v = rx * c - ry * d, (rx * d + ry * c) * (w / h)
        ax, ay, bx, by = u[:, :-1], v[:, :-1], u[:, 1:], v[:, 1:]
        ex, ey = bx - ax, by - ay
        L = ex * ex + ey * ey
        with np.errstate(divide='ignore', invalid='ignore'):
            f = np.where(L > 0, np.clip(-(ax * ex + ay * ey) / L, 0, 1), 0.0)
        hit[:, 1:] |= np.hypot(ax + f * ex, ay + f * ey) <= w / 2
    pts = arrays['laser_points']
    for z in arrays['lasers']:
        if not z.collision_active:
            continue
        for k in range(z.first_point, z.first_point + z.point_count - 1):
            A, B = pts[k], pts[k + 1]
            ex, ey = B.position.x - A.position.x, B.position.y - A.position.y
            L = ex * ex + ey * ey
            dx, dy = q[:, 1:, 0] - A.position.x, q[:, 1:, 1] - A.position.y
            f = np.clip((dx * ex + dy * ey) / L, 0, 1) if L > 0 else 0.0
            r = max(A.half_width, B.half_width)
            hit[:, 1:] |= (dx - f * ex) ** 2 + (dy - f * ey) ** 2 <= r * r
    return np.array([int(np.argmax(h)) if h.any() else 0 for h in hit])


# ------------------------------------------------------------------ pure rules (tested)
def cand(p, arm=SWT):
    if arm != SWT:
        raise ValueError(arm)
    return f'm157_{arm}_of_{p}'


def call_index(steps):
    """Block call that produced the inputs of every row: one call per reset plus one per step, so row g of the e-th episode (from 0) is call g + e."""
    out, e = [], -1
    for g, r in enumerate(steps):
        e += int(r['k'] == 0)
        out.append(g + e)
    return out


def decoded(f):
    return None if int(f) in (0, 60) else int(f)


def phase_record(X, steps, rows, rec):
    """Pure. One phase: the stored inputs are the wrapper's frames on every row, and the shield read them (t of the drawn action, t of the executed
    action on overrides). first_difference: first row whose 18 inputs differ between the tests, over the calls evaluated with both."""
    ix = call_index(steps)
    n, episodes = len(steps), ix[-1] - len(steps) + 2
    F = np.stack(rec.frames)[ix] if rec.calls > ix[-1] else None
    tti = np.ascontiguousarray(X[:, TTI])
    r = {'rows': n, 'calls': rec.calls, 'calls_ok': rec.calls in (n + episodes, n + episodes + 1), 'independent': rec.independent,
         'independent_mismatches': rec.brute_bad if rec.independent else None, 'inputs_sha256': hashlib.sha256(X.tobytes()).hexdigest(),
         'tti_sha256': hashlib.sha256(tti.tobytes()).hexdigest(), 'block_ms': 1000 * rec.t_new / max(rec.calls, 1)}
    r['inputs_equal_frames'] = bool(F is not None and X.dtype == np.float32 and np.array_equal(tti, encoded(F)))
    bad = None
    if F is not None and rows is not None:
        bad = sum(1 for f, s in zip(F, rows) if s[3] != decoded(f[s[0]]) or (s[2] and s[4] != decoded(f[s[1]])))
        r['shield_rows'] = len(rows)
    r['shield_mismatches'] = bad
    if rec.old:
        both = [g for g in range(n) if ix[g] < len(rec.old)]
        r['both_tests_rows'] = len(both)
        r['first_difference'] = next((g for g in both if not np.array_equal(encoded(rec.frames[ix[g]]), encoded(rec.old[ix[g]]))), None)
    r['ok'] = bool(r['calls_ok'] and r['inputs_equal_frames'] and bad in (None, 0) and not rec.brute_bad)
    return r, F


def prefix_limit(first_difference):
    """Rows of phase 144 that must equal CTRL's: up to the first decision whose inputs differ, and at most the first rollout (its update already uses
    the swept aux window)."""
    return ROLLOUT if first_difference is None else min(int(first_difference), ROLLOUT)


def gate_rows(hits, F, O, steps):
    """Pure. Per projectile hit and d: was a hit of the executed action predicted at decision k - d + 1 by each test (1..d + 2)?"""
    out = []
    for h in hits:
        k = h['step']
        x = {'step': k, 'killer': h['killer'], 'd': {}}
        for d in D_SET:
            j = k - d + 1
            if j < 0 or steps[j]['ep'] != steps[k]['ep'] or not steps[j]['alive']:
                continue
            m = int(steps[j]['move'])
            x['d'][str(d)] = {'old': bool(0 < int(O[j][m]) <= d + TOL), 'swept': bool(0 < int(F[j][m]) <= d + TOL)}
        out.append(x)
    return out


def gate_table(rows):
    """Pure. Pooled shares at the real projectile hits + the mechanism gate (brief)."""
    pr = [r for r in rows if r['killer'].startswith('projectile')]
    kinds = {}
    for r in rows:
        kinds[r['killer']] = kinds.get(r['killer'], 0) + 1
    t = {}
    for d in map(str, D_SET):
        q = [r['d'][d] for r in pr if d in r['d']]
        t[d] = {'hits': len(q), **{k: sum(x[k] for x in q) for k in ('old', 'swept')},
                **{f'share_{k}': sum(x[k] for x in q) / len(q) if q else None for k in ('old', 'swept')}}
    a = t['1']
    ok = bool(a['hits'] and a['share_swept'] >= GATE_RATIO * a['share_old'] and a['share_swept'] >= GATE_SHARE)
    return {'killers': dict(sorted(kinds.items())), 'projectile_hits': len(pr), 'by_d': t, 'gate_pass': ok,
            'gate': f'd = 1: swept >= {GATE_RATIO} x old and >= {GATE_SHARE}'}


def change_stats(F, O, steps):
    """Pure. How often do the 18 inputs change (alive decisions)? Compared as the policy sees them (frame 60 encodes as 0)."""
    al = np.array([bool(s['alive']) for s in steps])
    D = encoded(F)[al] != encoded(O)[al]
    later = int((np.where(F > 0, F, 99).astype(int) > np.where(O > 0, O, 99).astype(int)).sum())
    return {'alive': int(al.sum()), 'inputs_changed': int(D.sum()), 'decisions_changed': int(D.any(axis=1).sum()), 'moved_later': later}


def train_part_ok(r):
    it, sm = r.get('identity_train') or {}, r.get('smoke') or {}
    return bool((r.get('window') or {}).get('ok') and r.get('same_vendor') is True and sorted(it) == [str(LO)]
                and all(it[k].get(x) is True for k in it for x in m143.IDENT_KEYS + ('update_stats_identical',))
                and sm.get('pass') is True and (r.get('mechanism') or {}).get('gate_pass') is True and r['mechanism'].get('moved_later') == 0)


def checks_passed(out_dir=None):
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    rec = {}
    for k in ('train', 'eval'):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec['train']) and rec['eval'].get('pass') is True)


# ------------------------------------------------------------------ wiring
def wire(seg=1):
    """M149's wiring under M157's names. seg 1 = training (window 136..143 of SHORT); seg 2 = replay sources rebound to this task's own index
    144..179 chain (the open-loop audit only)."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, SCALE=SWT, cand=cand,
                     CAPS={m143.SHORT: dict(m149.CAPS[m143.SHORT]), SWT: dict(m149.CAPS[m143.SHORT])},
                     JOBS={'checks': JOBS['checks'], 1: JOBS['train'], 2: 'm157-no-segment-2'}, ME=list(ME), checks_passed=checks_passed,
                     SMOKE_STEPS=SMOKE_STEPS).items():
        if not hasattr(m149, k):
            raise SystemExit(f'm149 has no {k}')
        setattr(m149, k, v)
    m = m149.wire(seg)
    if seg == 1 and (m.START, m.LO, m.HI) != (START, LO, HI):
        raise SystemExit('M157: unexpected segment')
    return m


def _rows_of(cdir, j):
    return m153.read_gz(pathlib.Path(cdir) / 'skill' / f'phase{j}.rows.jsonl.gz')


def cmd_phase(argv):
    """One M157 phase (144..179, after the preregistration), the step-0 smoke phase, or --identity (wrapper off, index 144)."""
    argv = list(argv)
    identity, smoke = '--identity' in argv, '--smoke-stage' in argv
    j, p = (int(argv[argv.index(k) + 1]) for k in ('--phase', '--parent'))
    cdir, work = (pathlib.Path(argv[argv.index(k) + 1]) for k in ('--cdir', '--work-dir'))
    wire()
    if not LO <= j <= HI or p not in PARENTS:
        sys.exit('M157 trains indices 144..179 of the three lineages')
    if identity:
        argv.remove('--identity')
        if j != LO or p not in IDENTITY_BY_VENDOR.values() or smoke:
            sys.exit('identity: index 144 of the IDENTITY_BY_VENDOR lineages only')
        argv[argv.index('--arm') + 1] = SWT
        m143.prereg_id, m143.checks_passed = (lambda events=None: 'checks'), (lambda out_dir=None: True)   # step 0 only, wrapper off
        return m143.cmd_phase(argv)
    if (cdir / 'swept' / f'phase{j}.json').exists():
        sys.exit('phase already recorded')
    rec = install_swept(compare=-1 if smoke else ROLLOUT + 8 if j == LO else 0, independent=smoke)
    import m67_v4_demo_ppo as m67
    m106 = m139.m106mod()
    real = m106.install106

    def install106(arm, pp, jj, w, cd):
        r = real(arm, pp, jj, w, cd)
        m67.EXIT_HOOKS.append(finish)                               # after M106's own finish, which writes the rows
        return r

    def finish():
        steps = m153.read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
        r, F = phase_record(np.load(work / f'phase{j}.X.npy'), steps, _rows_of(cdir, j), rec)
        d = cdir / 'swept'
        d.mkdir(parents=True, exist_ok=True)
        if smoke:
            r['change'] = change_stats(F, np.stack(rec.old)[call_index(steps)], steps)
        if smoke or j == AUDIT[p]:
            np.savez_compressed(d / f'phase{j}.frames.npz', frames=F)
        (d / f'phase{j}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
        if not r['ok']:
            (work / f'state_phase{j}.json').unlink(missing_ok=True)  # the chain sees a failed phase
    m106.install106 = install106
    return m143.cmd_phase(argv)


def cmd_restore(argv, compare=False, audit=False):
    """The pinned digest-checked replay child under the wrapper. compare: both tests on every row (+ killers of the hits, + the old inputs).
    audit: source = this task's own committed phase, independent recomputation on every row."""
    argv = list(argv)
    i, out = int(argv[argv.index('--phase') + 1]), argv[argv.index('--out') + 1]
    wire(2 if audit else 1)
    if not (LO <= i <= HI if audit else START - 7 <= i <= START):
        sys.exit('M157 restores 136..143 (audit: 144..179)')
    rec, hits = install_swept(compare=-1 if compare else 0, independent=audit), []
    m61 = m143.bind().apply87().m61
    m61._install()
    if compare:
        import m155_contact_check as cc
        from native_rl import torch_ppo

        class Hits(torch_ppo.TaiseiEnv):
            n = 0

            def step(self, action):
                before = self.prev
                r = super().step(action)
                after = self.prev
                if before[0].player.alive and not after[0].player.alive:
                    hits.append({'step': Hits.n, 'killer': cc.killer(cc.projectile_contacts(before, after)[0], cc.body_contacts(before, after),
                                                                     cc.laser_contacts(before, after))})
                Hits.n += 1
                return r
        torch_ppo.TaiseiEnv = Hits
    src = m143.wire114().hn_src(int(argv[argv.index('--parent') + 1]))
    orig = os._exit

    def _exit(code):
        if code == 0:
            steps = m153.read_gz(src / 'steps' / f'phase{i}.steps.jsonl.gz')
            X = np.load(f'{out}.X.npy')
            r, F = phase_record(X, steps, None, rec)
            if compare:
                O = np.stack(rec.old)[call_index(steps)]
                Xo = X.copy()
                Xo[:, TTI] = encoded(O)
                np.save(f'{out}.Xold.npy', Xo)
                r.update(change=change_stats(F, O, steps), hits=gate_rows(hits, F, O, steps), old_block_ms=1000 * rec.t_old / rec.calls)
            pathlib.Path(f'{out}.swept.json').write_text(json.dumps(r, sort_keys=True) + '\n')
            if not r['ok']:
                code = 98
        orig(code)
    os._exit = _exit
    return m143.wire114().cmd_restore(argv)


# ------------------------------------------------------------------ step 0, training part
def cmd_checks(a):
    wire()
    m75 = m143.bind().apply87()
    m67, vendor = m75.m67, m149.vendor_of(m75.cpu_record()['model_name'])
    if vendor not in IDENTITY_BY_VENDOR:
        sys.exit(f'no committed M149 phase for this CPU vendor ({vendor})')
    p = IDENTITY_BY_VENDOR[vendor]
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    made = json.loads((CTRL_DIR[p].parent / 'runner_job.json').read_text())['cpu']['model_name']
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'committed_phase_cpu': made,
           'same_vendor': m149.vendor_of(made) == vendor, 'parent_gates': {str(q): m149.parent_model(q, 1)[1] for q in PARENTS},
           'pins': dict(PINS, **{f: m143.sha256(HERE / f) for f in m149.PIN_FILES}), 'driver_sha256': m143.sha256(__file__),
           'library_sha256': m143.sha256(a.library),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        m139._wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'identity_train', 'smoke', 'mechanism')}, default=str))
        return 0 if ok else 1
    ident, smoke = f'm157_identity_of_{p}', f'm157_smoke_of_{p}'
    m143.ME = ME + ['--compare']                                    # this window replay evaluates both tests
    ws = m143.prepare143(a, R, bud, p, rec, [ident, smoke])
    m143.ME = list(ME)
    if ws is None:
        return done(False, 'window restore failed')
    shared, sw = pathlib.Path(a.work_dir) / f'window_{p}_at{START}', {}
    for i in rec['window']['indices']:
        sw[i] = json.loads((shared / f'phase{i}.swept.json').read_text())
        f = ws[ident] / f'phase{i}.X.npy'                           # a hard link: replace the name, not the file
        f.unlink()
        os.link(shared / f'phase{i}.Xold.npy', f)
    ch = {k: sum(x['change'][k] for x in sw.values()) for k in ('alive', 'inputs_changed', 'decisions_changed', 'moved_later')}
    rec['mechanism'] = dict(gate_table([h for x in sw.values() for h in x['hits']]), **ch,
                            inputs_changed_per_1000_alive=1000 * ch['inputs_changed'] / ch['alive'],
                            decisions_changed_per_1000_alive=1000 * ch['decisions_changed'] / ch['alive'],
                            block_ms={k: sum(x[k] for x in sw.values()) / len(sw) for k in ('block_ms', 'old_block_ms')},
                            per_phase={str(i): {'sd': list(m149.chain_sd(i)), 'change': x['change'], **{k: gate_table(x['hits'])[k] for k in (
                                'killers', 'by_d')}} for i, x in sw.items()})
    m139._wj(out / 'mechanism_hits.json', {str(i): x['hits'] for i, x in sw.items()})
    m114 = m143.wire114(SWT)
    m114.hn_src, m114.ME = (lambda q: CTRL_DIR[q]), list(ME)
    cdir, scdir, res = out / 'identity_train' / ident, out / 'smoke' / smoke, {}

    def run_identity():
        res['identity'] = m114.identity_phase(a, R, bud, out, p, LO, ws[ident], cdir)

    def run_smoke():
        s, d = m149.SMOKES[0]
        cmd = m114._phase_cmd(a, p, LO, ws[smoke], scdir, SWT, ['--smoke-stage', str(s), '--smoke-difficulty', str(d), '--smoke-steps',
                                                                str(SMOKE_STEPS), '--smoke-warmup', '0'])
        res['rc'] = R.job(bud, 'smoke_s3h', SMOKE_STEPS, cmd, str(out / 'smoke_s3h.log'), 0)[0]
    m75._threads([(run_identity, ()), (run_smoke, ())])
    r = res['identity']
    theirs = m149.update_stats(CTRL_DIR[p] / 'train.jsonl', LO)
    mine = m149.update_stats(cdir / 'train.jsonl', LO) if (cdir / 'train.jsonl').exists() else None
    r.update(update_stats_identical=bool(theirs) and mine == theirs, updates_compared=len(theirs))
    rec['identity_train'] = {str(LO): r}
    rec['smoke'] = dict(m149.smoke_result(scdir), rc=res.get('rc'))
    f = scdir / 'swept' / f'phase{LO}.json'
    rec['smoke']['swept'] = x = json.loads(f.read_text()) if f.exists() else {}
    rec['smoke']['pass'] = bool(res.get('rc') == 0 and rec['smoke']['pass'] and x.get('ok') and x.get('independent')
                                and x.get('independent_mismatches') == 0 and x.get('shield_mismatches') == 0
                                and x.get('shield_rows') == SMOKE_STEPS)
    return done(train_part_ok(rec))


# ------------------------------------------------------------------ worker side
def chain_dir(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{SWT}-{p}' / cand(p)


def cmd_audit(a):
    """One trained phase per lineage (AUDIT) re-simulated open loop: digest-equal (the restore child fails otherwise), stored inputs of the training
    process == the replay's == the independent recomputation on every row."""
    wire()
    m81 = __import__('m81_tti_shield')
    out = OUT_DIR / 'train' / 'audit'
    work = pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    def one(p):
        j = AUDIT[p]
        o = work / f'audit_{p}_phase{j}'
        rc, wall = m81._run(ME + ['restore', '--audit', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p), '--phase',
                                  str(j), '--out', str(o)], str(out / f'{p}.log'))
        r = {'lineage': p, 'phase': j, 'sd': list(m149.scale_sd(j)), 'rc': rc, 'wall_s': wall, 'decisions': m143.PHASE_DECISIONS, 'pass': False}
        if rc == 0:
            x = json.loads(pathlib.Path(f'{o}.swept.json').read_text())
            t = json.loads((chain_dir(p) / 'swept' / f'phase{j}.json').read_text())
            F = np.load(chain_dir(p) / 'swept' / f'phase{j}.frames.npz')['frames']
            s = json.loads(pathlib.Path(f'{o}.summary.json').read_text())
            r.update(digest_mismatches=s['digest_mismatches'], tti_equal=x['tti_sha256'] == t['tti_sha256'], inputs_equal=x['inputs_sha256'] == t['inputs_sha256'],
                     frames_equal=bool(np.array_equal(encoded(F), np.load(f'{o}.X.npy')[:, TTI])), independent_mismatches=x['independent_mismatches'])
            r['pass'] = bool(s['digest_mismatches'] == 0 and r['tti_equal'] and r['frames_equal'] and x['independent'] and x['independent_mismatches'] == 0)
            (out / f'{p}.log').unlink(missing_ok=True)
        m139._wj(out / f'{p}.json', r)
        print(json.dumps(r), flush=True)
    errs = m81.pool_run([lambda p=p: one(p) for p in PARENTS], a.nproc)
    ok = not errs and all(json.loads((out / f'{p}.json').read_text())['pass'] for p in PARENTS)
    print(json.dumps({'pass': ok, 'errors': [str(e) for e in errs]}))
    return 0 if ok else 1


def prefix_vs_ctrl(p, results=RESULTS):
    """Phase 144 equals CTRL's up to the first decision whose inputs differ (same CPU vendor only; else reported)."""
    c = chain_dir(p, results)
    cpu = [json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name'] for d in (c, CTRL_DIR[p])]
    same = m149.vendor_of(cpu[0]) == m149.vendor_of(cpu[1])
    s = json.loads((c / 'swept' / f'phase{LO}.json').read_text())
    until = prefix_limit(s.get('first_difference'))
    a, b = (m153.read_gz(d / 'steps' / f'phase{LO}.steps.jsonl.gz') for d in (c, CTRL_DIR[p]))
    eq = m153.common_prefix(a, b, until)
    return {'cpu': cpu, 'same_vendor': same, 'first_input_difference': s.get('first_difference'), 'rows_compared': until,
            'first_row_difference': next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None), 'equal': eq, 'ok': eq if same else None}


def phase_stats(c, j):
    """Report: hits, Bombs and overrides of one committed phase."""
    b = json.loads((c / 'bomb' / f'phase{j}.json').read_text())
    s = json.loads((c / 'skill' / f'phase{j}.json').read_text())
    return {'sd': list(m149.scale_sd(j)), 'hits': len(b.get('life_losses', [])), 'alive': s.get('alive_decisions'), 'overrides': s.get('overrides'),
            'fallbacks': s.get('fallbacks'), 'rule_bombs': s.get('confirmed')}


def train_integrity(results=RESULTS):
    wire()
    m143.LATEH_SHA = {p: m149.parent_model(p, 1)[1] for p in PARENTS}
    per = {}
    for p in PARENTS:
        r = per[str(p)] = m143.lineage_report(p, SWT, results)
        c = chain_dir(p, results)
        r['progress'], r['progress_ctrl'] = m149.progress(c, 1), m149.progress(CTRL_DIR[p], 1)
        r['phase_stats'] = {str(j): phase_stats(c, j) for j in range(LO, HI + 1) if (c / 'bomb' / f'phase{j}.json').exists()}
        r['phase_stats_ctrl'] = {str(j): phase_stats(CTRL_DIR[p], j) for j in range(LO, HI + 1)}
        sw = {str(j): json.loads((c / 'swept' / f'phase{j}.json').read_text()) for j in range(LO, HI + 1) if (c / 'swept' / f'phase{j}.json').exists()}
        r['swept'], r['swept_ok'] = sw, len(sw) == HI - LO + 1 and all(x['ok'] and x['shield_mismatches'] == 0 for x in sw.values())
        r['prefix_vs_ctrl'] = prefix_vs_ctrl(p, results) if str(LO) in sw else {'ok': False}
        f = OUT_DIR / 'train' / 'audit' / f'{p}.json'
        r['audit'] = json.loads(f.read_text()) if f.exists() else {'pass': False, 'missing': True}
        r['pass'] = bool(r['pass'] and r['swept_ok'] and r['prefix_vs_ctrl']['ok'] is not False and r['audit']['pass'])
    return {'per_lineage': per, 'pass': all(r['pass'] for r in per.values()), 'decisions': sum(r['decisions'] for r in per.values())}


def dataset_card(results=RESULTS):
    wire()
    c = m149.dataset_card(1, results)
    c.update(name='M157 SWT continuation training rollouts and labels (swept contact test in the 18 time-to-impact inputs)', task=TASK_ID, arm=SWT,
             created_by='lane B worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
             inputs='x[552:570] = first-hit frames of the swept projectile test (tti_fork_swept 1cef4bff) on the exported velocity model + v1 lasers',
             seeds_note='the same rollout seeds and torch seeds as M149 segment 1 on purpose (matched control SCALE-179)',
             excluded='dev 42152-42167, the sealed range, evaluation seeds 187000-187499, pipelines 187500-187509')
    c['labels']['note'] = ('the S30F overrides and the M98 rule read the swept inputs; the aux window 136..143 keeps the labels made with the old test, its '
                           'stored inputs are recomputed with the swept test')
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = {f: f in argv for f in ('--compare', '--audit')}
    argv = [x for x in argv if x not in flags]
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv, compare=flags['--compare'], audit=flags['--audit'])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m157-checks', 'm157-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm157-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[SWT], default=SWT)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode == 'm157-checks':
        return cmd_checks(a)
    if a.mode == 'm157-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        wire()
        return m143.cmd_train(a)
    if a.mode == 'audit':
        return cmd_audit(a)
    r = train_integrity()
    m139._wj(OUT_DIR / 'train' / 'train.json', r)
    m139._wj(OUT_DIR / 'train' / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'],
                      'per_lineage': {p: {**{k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}, 'prefix': x['prefix_vs_ctrl'],
                                          'audit': x['audit']} for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
