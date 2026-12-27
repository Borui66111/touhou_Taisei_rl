#!/usr/bin/env python3
"""M180, base rate for step-0 gate (b). REPORT ONLY, no gate, no new game. Written AFTER step 0 and after the preregistration (supervisor Cycle 140 asked for it),
before segment 1 was committed.

Question: gate (b) found the played move outside S (first hit predicted within 30 frames) in the 30 decisions before 19 of 19 late laser hits with the new hit
times and 10 of 19 with the old. How often is the played move outside S when NO hit follows?

Data: the digest-checked audit replays of three training phases (`m180_report.py audit`; <work>/audit_<lineage>_phase<j>.X.npy, 630 inputs per decision, and .M.npy,
the wall mask) + the committed steps logs. old = x[552:570] (static lasers), new = x[612:630] (moving lasers). No project code is imported.
FAR decision: alive, and no life lost in this step or in the next 30 steps of the same episode ("more than 30 before any hit").
unsafe: stored value 1 - t / 60 of the played move decodes to 1 <= t <= 30, or the wall mask forbids it (= not in S).
  share          unsafe FAR decisions / FAR decisions (the brief's number); also without the invulnerable ones, and before / from frame 10,000 of the episode
  window_share   the gate's own measure: consecutive disjoint blocks of 30 FAR decisions of one episode with at least one unsafe played move
  before_hits    the same "at least one unsafe in the last 30 alive decisions" before every hit of any kind of these phases (few: context only)
LIMITS: these are TRAINING rollouts (sampled moves, S3 Lunatic / S5 Normal / S4 Lunatic, one lineage each; no Stage 6), while the gate's 19 hits are from argmax games on
S5 / S6 Easy after frame 10,000. The last 30 rows of an episode cut by the phase end count as FAR although their future is unknown (reported as `cut_tail`).
Usage: base_rate.py --work-dir W --steps-root R [--out F]  |  base_rate.py --self-test"""
import argparse
import gzip
import json
import pathlib

import numpy as np

AUDIT = {48500: 219, 48600: 223, 48700: 224}
COLS = {'old': slice(552, 570), 'new': slice(612, 630)}
H = 30


def far_mask(alive, hit, ep_start):
    """FAR per row; hits counted inside the row's own episode only."""
    n = len(alive)
    ends = np.append(np.flatnonzero(ep_start)[1:], n)
    far = np.asarray(alive, bool).copy()
    for lo, hi in zip(np.flatnonzero(ep_start), ends):
        for k in range(lo, hi):
            if hit[k]:
                far[max(lo, k - H):k + 1] = False
    return far


def unsafe_played(v, moves, wall):
    r = np.arange(len(moves))
    x = np.asarray(v, np.float64)[r, moves]
    t = np.where(x <= 1e-6, 0, np.rint(60 * (1 - x)))
    return ((t >= 1) & (t <= H)) | ~np.asarray(wall, bool)[r, moves]


def blocks(far, ep):
    """Disjoint runs of 30 consecutive FAR rows inside one episode."""
    out, run = [], []
    for i, f in enumerate(far):
        if run and (not f or ep[i] != ep[run[-1]]):
            run = []
        if f:
            run.append(i)
            if len(run) == H:
                out.append(run)
                run = []
    return out


def measure(steps, X, M):
    alive = np.array([s['alive'] for s in steps])
    hit = np.array([bool(s['alive'] and not s['post_alive']) for s in steps])
    k, mv = np.array([s['k'] for s in steps]), np.array([s['move'] for s in steps])
    inv = np.array([bool(s['invulnerable']) for s in steps])
    start = k == 0
    ep = np.cumsum(start)
    far, blk = far_mask(alive, hit, start), None
    blk = blocks(far, ep)
    tail = np.zeros(len(steps), bool)
    if alive[-1]:
        tail[max(int(np.flatnonzero(start)[-1]), len(steps) - H):] = True
    res = {'rows': len(steps), 'alive': int(alive.sum()), 'hits': int(hit.sum()), 'far': int(far.sum()), 'cut_tail': int((far & tail).sum()), 'far_blocks': len(blk),
           'longest_episode': int(k.max()) + 1}
    for w, c in COLS.items():
        u = unsafe_played(X[:, c], mv, M)
        r = {'unsafe': int(u[far].sum())}
        r['share'] = r['unsafe'] / res['far']
        for name, sel in (('vulnerable', far & ~inv), ('before_10000', far & (k < 10_000)), ('from_10000', far & (k >= 10_000))):
            r[name] = {'far': int(sel.sum()), 'unsafe': int(u[sel].sum()), 'share': float(u[sel].mean()) if sel.any() else None}
        r['window_unsafe'] = sum(bool(u[b].any()) for b in blk)
        r['window_share'] = r['window_unsafe'] / len(blk) if blk else None
        pre = [[j for j in range(max(0, h - H + 1), h + 1) if ep[j] == ep[h] and alive[j]] for h in np.flatnonzero(hit)]
        r['before_hits'] = {'hits': len(pre), 'any_unsafe': sum(bool(u[q].any()) for q in pre)}
        res[w] = r
    return res


def self_test():
    n = 200
    steps = [{'alive': True, 'post_alive': i != 100, 'k': i if i < 150 else i - 150, 'move': 1, 'invulnerable': False} for i in range(n)]
    for i in range(101, 110):
        steps[i].update(alive=False, post_alive=i == 109)
    X, M = np.zeros((n, 630), np.float32), np.ones((n, 18), bool)
    X[10, 612 + 1] = 1 - 30 / 60                                                 # t 30: unsafe, new only
    X[11, 612 + 1] = 1 - 31 / 60                                                 # t 31: safe
    X[12, 612 + 2] = 1 - 5 / 60                                                  # another move: ignored
    X[90, 552 + 1] = X[90, 612 + 1] = 1 - 5 / 60                                 # inside the 30 before the hit: never FAR
    X[160, 552 + 1] = 1 - 1 / 60                                                 # old only, second episode
    r = measure(steps, X, M)
    assert r['hits'] == 1 and r['alive'] == n - 9 and r['far'] == 70 + 40 + 50, r        # rows 0..69, 110..149, 150..199
    assert r['new']['unsafe'] == 1 and r['old']['unsafe'] == 1, r
    assert r['far_blocks'] == 2 + 1 + 1 and r['new']['window_unsafe'] == 1 and r['old']['window_unsafe'] == 1, r
    assert r['new']['before_hits'] == {'hits': 1, 'any_unsafe': 1} and r['cut_tail'] == 30, r
    M[20, 1] = False
    assert measure(steps, X, M)['new']['unsafe'] == 2
    print('self-test ok')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work-dir', type=pathlib.Path)
    p.add_argument('--steps-root', type=pathlib.Path, help='fanout/results/<job>')
    p.add_argument('--out', type=pathlib.Path)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    res = {'task': 'M180', 'report_only': True, 'written': 'after step 0 and the preregistration, before segment 1 was committed', 'per_phase': {}}
    for q, j in AUDIT.items():
        with gzip.open(a.steps_root / f'train-safe-{q}' / f'm180_safe_of_{q}' / 'steps' / f'phase{j}.steps.jsonl.gz', 'rt') as z:
            steps = [json.loads(x) for x in z]
        X, M = np.load(a.work_dir / f'audit_{q}_phase{j}.X.npy'), np.load(a.work_dir / f'audit_{q}_phase{j}.M.npy')
        if X.shape != (len(steps), 630) or M.shape != (len(steps), 18):
            raise SystemExit(f'unexpected shapes {X.shape} {M.shape}')
        res['per_phase'][f'S{steps[0]["stage"]} ({q}, phase {j})'] = measure(steps, X, M)
    txt = json.dumps(res, indent=1, sort_keys=True) + '\n'
    if a.out:
        a.out.write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
