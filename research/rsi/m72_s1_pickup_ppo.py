#!/usr/bin/env python3
"""M72 (G6 LONG): P2 collectibles on Stage 1 only -- M70's pickup bonus without the Stage 3 drop confound.

claude/taisei-rsi-worker-brief-20261205-b.md task M72 (rank 1; supervisor Cycle 37).
H72 (brief): M70 failed because the bonus was paid mostly for auto-attracted Stage 3 enemy drops, which dominated the
reward and wrecked Stage 3 survival, while Stage 1 got only 3 short phases. With Stage 1 Easy as the only training
stage, the same bonus raises confirmed Stage 1 Easy pickups by >= 25% over a trained CONTROL without losing clears.

THIN WRAPPER around research/rsi/m70_pickup_ppo.py (byte-identical, sha256 pinned in M70_SHA256 and checked in every
process), which wraps the byte-identical m67_v4_demo_ppo.py (CONTROL path) and m61_stage3_ppo.py (the M61 / M63
anchored-PPO driver), and uses the validated research/rsi/pickup_meter.py (M70 CP1). No simulator patch, no core-module
change. The only changes to the M70 run are module constants set in apply():
  * m61.STAGE_OF_PHASE = [1] * 12 -> every phase (incl. the phase-0 critic warm-up) is Stage 1 Easy (cap 20k);
  * rollout blocks, preregistration id, task id, output names (m72_*), validation on Stage 1 96400-96403 only;
  * smoke chain: both smoke processes Stage 1 Easy.
Everything else is M70's code path unchanged: M63 recipe (m61.cmd_phase), parents = E28r children (M63 model.pt),
torch seeds 100 p + j + 1,000,000, lr 1e-4, aux CE lambda 1 with the FIFO 200k buffer that starts from the lineage's
rebuilt M54 aggregate and receives each phase's rollout states labelled by m61.teacher_label(stage 1) = v3-m3, ARM
('pick') = + BETA = 30 unscaled (x reward_scale 0.01 = +0.30) per item counted collected by pickup_meter, CONTROL
('ctrl') beta 0, same rollout seed block per lineage in both arms. Added (report only): a read-only mechanism
telemetry layer in the training env (pickups by y-band, alive decisions above the auto-collect line, summed returned
reward) -> mech/phase<j>.json.

Modes: checks / cp1 / cp2 / recompute; children: rebuild / phase / val-episode.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import queue
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m70_pickup_ppo as m70  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import pickup_meter as pm  # noqa: E402
from m58_oracle_relabel import sha256, read_gz  # noqa: E402

M70_SHA256 = '60a6a5c9d302561b0af896dc1d354a057fa72b030533ad9590c7b13964af6f79'
PREREGISTRATION = 'T-20261128-219'
PREREG_MARK = 'M72 preregistration'
TASK_ID, EXPERIMENT = 'M72', 'E34'
ARMS = ('ctrl', 'pick')
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm72_s1_pickup_ppo_20261205'
EASY = 1
# Rollout blocks: the brief suggests 85000+ / 86000+ / 87000+; any collision -> the next free 1,000-block upward
# (rule fixed before the scan; checks/checks.json -> seed_scan). 86000-86999 and 87000-87999 overlap M64's used
# 86100-88199; 88000-99999 are all used or collide (M64, M70, M67/M68/M69, M67's rejected 98000-99999).
SUGGESTED_BLOCKS = [85000, 86000, 87000]
BLOCK = {48500: 85000, 48600: 100000, 48700: 101000}
VAL_SEEDS = {1: list(range(96400, 96404))}          # brief: M70's Stage 1 val seeds (reused, training-side)
DEV_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
M70_BLOCKS = [(92000, 92999), (89000, 89999), (84000, 84999)]
NEW_BLOCKS = [(BLOCK[p], BLOCK[p] + 999) for p in PARENTS]
USED_BLOCKS = list(m70.USED_BLOCKS) + M70_BLOCKS + [(96400, 96403), (96500, 96503), (96600, 96603), (96650, 96650)]
FORBIDDEN_RANGES = list(m70.FORBIDDEN_RANGES) + M70_BLOCKS + [(98000, 99999)]
STAGE_OF_PHASE = [1] * 12
LAST_PHASE = 5
SMOKE_CHAIN = ((0, 1, 2048, 1024), (1, 1, 2048, 0))
CP1_HARD_STOP, CP2_HARD_STOP, TOTAL_BUDGET = 2_200_000, 2_000_000, 4_200_000
CP1_PICK_RATIO, CP1_CLEAR_SLACK, CP1_DEATH_SLACK = Fraction(115, 100), 1, 6
WALL_LIMIT_S = int(3.5 * 3600)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p, arm):
    return f'm72_{arm}_of_{p}'


def m70_file_ok():
    return sha256(HERE / 'm70_pickup_ppo.py') == M70_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan' \
                and PREREG_MARK in json.dumps(e):
            return True
    return False


# ------------------------------------------------------------------ pure helpers (tested)
def overlaps(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def choose_blocks(candidates, busy):
    """Brief-suggested 1,000-blocks first (in order); each colliding one is replaced by the next free 1,000-block
    upward from 88000 (not yet chosen). busy(start) -> True if [start, start + 999] collides."""
    out, nxt = [], 88000
    for s in candidates:
        if not busy(s) and s not in out:
            out.append(s)
            continue
        while busy(nxt) or nxt in out or nxt in candidates:
            nxt += 1000
        out.append(nxt)
        nxt += 1000
    return out


def cp1_pass(arm_pick, ctrl_pick, arm_clears, ctrl_clears, arm_deaths, ctrl_deaths):
    """Brief CP1: ARM pooled S1 val pickups >= 1.15 x CONTROL, ARM S1 val clears >= CONTROL - 1 (of 12), ARM pooled
    S1 val deaths <= CONTROL + 6."""
    ratio = Fraction(arm_pick, ctrl_pick) if ctrl_pick else None
    p1 = (ctrl_pick == 0 and arm_pick > 0) or (ratio is not None and ratio >= CP1_PICK_RATIO)
    p2 = arm_clears >= ctrl_clears - CP1_CLEAR_SLACK
    p3 = arm_deaths <= ctrl_deaths + CP1_DEATH_SLACK
    return {'pickup_ratio': float(ratio) if ratio is not None else None, 'pickups_pass': bool(p1),
            'arm_pickups': arm_pick, 'ctrl_pickups': ctrl_pick, 'clears': [arm_clears, ctrl_clears],
            'clears_pass': bool(p2), 'deaths': [arm_deaths, ctrl_deaths], 'deaths_pass': bool(p3),
            'pass': bool(p1 and p2 and p3)}


def final_verdict(*args, **kw):
    """M70's final criteria verbatim (m70.final_verdict, committed and tested)."""
    return m70.final_verdict(*args, **kw)


def seed_audit():
    for blk in NEW_BLOCKS:
        if any(overlaps(blk, u) for u in USED_BLOCKS) or any(overlaps(blk, f) for f in FORBIDDEN_RANGES):
            raise ValueError(f'{blk} overlaps a used / forbidden block')
        if overlaps(blk, (43000, 43099)) or overlaps(blk, (42152, 42167)):
            raise ValueError(f'{blk} overlaps dev / sealed')
    for i, x in enumerate(NEW_BLOCKS):
        for y in NEW_BLOCKS[i + 1:]:
            if overlaps(x, y):
                raise ValueError(f'{x} and {y} overlap')
    return {'new_blocks': NEW_BLOCKS, 'pass': True}


def mech_summary(mech, pick):
    """Per phase report: pickups, lost, bonus share of the summed returned reward, alive time above the auto-collect
    line, pickups above it."""
    tot = mech['reward_sum_scaled']
    return {'decisions': mech['decisions'], 'pickups': pick['confirmed_item_pickups'],
            'lost': sum(pick['lost'].values()), 'collected_by_class': pick['collected'],
            'bonus_scaled_sum': pick['bonus_scaled_sum'], 'reward_sum_scaled': tot,
            'bonus_share_of_return': (pick['bonus_scaled_sum'] / tot) if tot else None,
            'alive_decisions': mech['alive_decisions'], 'alive_above_poc': mech['alive_above_poc'],
            'share_alive_above_poc': (mech['alive_above_poc'] / mech['alive_decisions'])
            if mech['alive_decisions'] else None,
            'pickups_by_y_band': mech['pickups_y_band'], 'episodes': pick['episodes']}


# ------------------------------------------------------------------ wiring into m70 / m67 / m61
def apply():
    if not m70_file_ok():
        raise SystemExit('m70_pickup_ppo.py differs from the pinned M70 driver (sha256) -- refusing to run')
    m70.PREREGISTRATION, m70.PREREG_MARK, m70.TASK_ID, m70.EXPERIMENT = PREREGISTRATION, PREREG_MARK, TASK_ID, EXPERIMENT
    m70.BLOCK = dict(BLOCK)
    m70.VAL_SEEDS = {k: list(v) for k, v in VAL_SEEDS.items()}
    m70.NEW_BLOCKS = list(NEW_BLOCKS)
    m70.USED_BLOCKS = list(USED_BLOCKS)
    m70.FORBIDDEN_RANGES = list(FORBIDDEN_RANGES)
    m70.OUT_DIR = OUT_DIR
    m70.TOTAL_BUDGET = TOTAL_BUDGET
    m70.SMOKE_CHAIN = tuple(SMOKE_CHAIN)
    m70.cand = cand
    m70.ME = list(ME)
    m70.make_pickup_env = make_pickup_env
    m70.apply()                       # -> m67.apply() (m61 pins, blocks, forbidden ranges, ME, parents)
    m61.STAGE_OF_PHASE = list(STAGE_OF_PHASE)
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    if [m61.phase_stage(j) for j in range(LAST_PHASE + 1)] != [1] * (LAST_PHASE + 1):
        raise SystemExit('stage schedule not applied')


_M70_MAKE_PICKUP_ENV = m70.make_pickup_env
MECH = {'decisions': 0, 'alive_decisions': 0, 'alive_above_poc': 0, 'reward_sum_scaled': 0.0,
        'pickups_y_band': {b: 0 for b in pm.Y_BANDS}}


def make_mech_env(base, mech):
    """Read-only telemetry around M70's PickupEnv (report only; the returned tuple is untouched)."""

    class MechEnv(base):
        def step(self, action):
            pre = self.prev
            out = super().step(action)
            post = self.prev
            pp = pm.player_of(pre)
            r = pm.diff(pm.items_of(pre), pp, pm.items_of(post), pm.player_of(post))
            mech['decisions'] += 1
            if pp[2]:
                mech['alive_decisions'] += 1
                if pp[1] < pm.POC_Y:
                    mech['alive_above_poc'] += 1
            for c in r['collected']:
                mech['pickups_y_band'][c[7]] += 1
            mech['reward_sum_scaled'] += float(out[1])
            return out
    return MechEnv


def make_pickup_env(base, beta, tel):
    return make_mech_env(_M70_MAKE_PICKUP_ENV(base, beta, tel), MECH)


def cmd_phase_child(argv):
    argv = list(argv)
    cdir = pathlib.Path(argv[argv.index('--cdir') + 1])
    j = int(argv[argv.index('--phase') + 1])
    m67.EXIT_HOOKS.append(lambda: m67._write_json(cdir / 'mech' / f'phase{j}.json', dict(MECH, phase=j)))
    return m70.cmd_phase_child(argv)


# ------------------------------------------------------------------ orchestration helpers
def _w(path, obj):
    m70._w(path, obj)


def provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'python': sys.version.split()[0], 'torch': torch.__version__,
            'm70_sha256': M70_SHA256, 'm67_sha256': m70.M67_SHA256, 'm61_sha256': m67.M61_SHA256,
            'pickup_meter_sha256': sha256(HERE / 'pickup_meter.py'), 'm72_sha256': sha256(HERE / 'm72_s1_pickup_ppo.py')}


def evidence_seed_values(root=EVIDENCE, skip_prefix='m72_'):
    """One pass of M67's evidence_seed_scan rule (every integer under a seed-named key, m64._seed_values, in every
    evidence *.json / *.jsonl except this task's own directory) -> [(file, value)]."""
    import m64_e29_normal_ppo as m64
    vals, files = [], 0
    for q in sorted(pathlib.Path(root).rglob('*')):
        if q.suffix not in ('.json', '.jsonl') or not q.is_file() or q.relative_to(root).parts[0].startswith(skip_prefix):
            continue
        files += 1
        try:
            text = q.read_text()
            objs = [json.loads(text)] if q.suffix == '.json' else [json.loads(l) for l in text.splitlines() if l.strip()]
        except (ValueError, UnicodeDecodeError):
            continue
        rel = str(q.relative_to(root))
        for o in objs:
            vals.extend((rel, v) for v in m64._seed_values(o))
    return vals, files


def evidence_scan(starts):
    import m64_e29_normal_ppo as m64
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    vals, files = evidence_seed_values()
    led_vals = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    res = {}
    for s in starts:
        blk = (s, s + 999)
        hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
        led = [[i, v] for i, v in led_vals if blk[0] <= v <= blk[1]]
        res[str(s)] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
                       'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': led[:5],
                       'used_or_forbidden_overlaps': [u for u in USED_BLOCKS + FORBIDDEN_RANGES if overlaps(u, blk)]}
    return res


def scan_and_choose(max_start=101000):
    """Scan the suggested blocks and every 1,000-block 88000..max_start; choose per choose_blocks."""
    starts = SUGGESTED_BLOCKS + list(range(88000, max_start + 1000, 1000))
    res = evidence_scan(starts)

    def busy(s):
        r = res[str(s)]
        return bool(r['evidence_overlaps'] or r['ledger_seed_key_hits'] or r['used_or_forbidden_overlaps'])
    chosen = choose_blocks(SUGGESTED_BLOCKS, busy)
    return {'scan': res, 'chosen': chosen, 'rule': 'suggested 85000/86000/87000 first; each collision -> next free '
                                                    '1,000-block upward from 88000'}


class Pool:
    """nproc worker threads over a job queue (at most nproc budget reservations outstanding)."""

    def __init__(self, n):
        self.q, self.n = queue.Queue(), n

    def run(self, jobs):
        for j in jobs:
            self.q.put(j)

        def work():
            while True:
                try:
                    fn = self.q.get_nowait()
                except queue.Empty:
                    return
                fn()
        ts = [threading.Thread(target=work) for _ in range(self.n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()


# ------------------------------------------------------------------ checks (before the preregistration)
def smoke_compare(a):
    r = m70.smoke_compare(a)          # M70's comparison; its stage expectation was [[3], [1]] -> re-gated below
    try:
        fr = r['first_rollout']
        ok1 = (r['first_rollout_identical_ctrl_vs_pick'] and fr['pickups_pick'] == fr['pickups_ctrl']
               and abs(fr['total_reward_diff'] - m70.bonus_scaled(fr['pickups_pick'])) < 1e-6
               and fr['pickup_component'] == m70.BETA * fr['pickups_pick'] and not fr['ctrl_has_pickup_component'])
        ok2 = all(abs((x[3] or 0.0) - m70.BETA * x[2]) < 1e-6 for x in r['arm_updates_pickup_component'])
        out = pathlib.Path(a.out_dir) / 'checks'
        mech = [json.loads((out / 'smoke_pick_A' / 'mech' / f'phase{j}.json').read_text()) for j in (0, 1)]
        r['mech_telemetry_decisions'] = [x['decisions'] for x in mech]
        ok = (all(r['pick_identical_step_logs']) and all(r['pick_identical_train_logs'])
              and all(r['pick_identical_pickups']) and r['pick_identical_final_model'] and ok1 and ok2
              and r['difficulty_reported'] == [[EASY], [EASY]] and r['stage_ids'] == [[1], [1]]
              and r['torch_seeds'] == [m70.actual_torch_seed(m70.SMOKE_PARENT, 0),
                                       m70.actual_torch_seed(m70.SMOKE_PARENT, 1)]
              and r['phase0_init_is_parent'] and r['phase1_adam'] == 'restored from the previous phase'
              and all(m == 0 for m in r['tskill3_cache_misses'])
              and r['mech_telemetry_decisions'] == [SMOKE_CHAIN[0][2], SMOKE_CHAIN[1][2]])
        r['m70_pass_with_m70_stage_expectation'] = r.get('pass')
        r['pass'] = bool(ok)
    except (KeyError, TypeError, FileNotFoundError, ValueError) as exc:
        r['pass'], r['error'] = False, repr(exc)
    return r


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    apply()
    res = {'m70_sha256_ok': m70_file_ok(), 'm67_sha256_ok': m70.m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'stage_of_phase': [m61.phase_stage(j) for j in range(LAST_PHASE + 1)],
           'beta_unscaled': m70.BETA, 'beta_scaled': m70.bonus_scaled(1), 'provenance': provenance(a)}
    sc = scan_and_choose()
    res['seed_scan'] = sc
    res['blocks_match_scan'] = sc['chosen'] == [BLOCK[p] for p in PARENTS]
    res['seed_audit'] = seed_audit()
    res['m61_seed_audit'] = m61.seed_audit()
    _w(out / 'checks.json', res)
    if not (res['m70_sha256_ok'] and res['m67_sha256_ok'] and res['m61_sha256_ok']
            and all(res['parent_sha256_ok'].values()) and res['blocks_match_scan']):
        print(json.dumps({k: v for k, v in res.items() if k != 'seed_scan'}, indent=1, default=float))
        print(json.dumps(sc['chosen']))
        return 1
    if a.static_only:
        print(json.dumps({k: v for k, v in res.items() if k != 'seed_scan'}, indent=1, default=float))
        return 0
    R = m70.Run(a)
    bud = m67.Budget(out / 'budget.json', 0, TOTAL_BUDGET)
    Pool(a.nproc).run([lambda p=p, it=it: m70.rebuild_job(R, bud, p, it) for p in PARENTS
                       for it in range(m61.M54_ITERS)])
    sm = {}
    if m61.rebuild_ok(a.work_dir, m70.SMOKE_PARENT)[0]:
        st = [threading.Thread(target=lambda arm=arm, tag=tag: sm.__setitem__(f'{arm}_{tag}',
                                                                            m70.smoke_chain(R, bud, arm, tag)))
              for arm, tag in (('ctrl', 'A'), ('pick', 'A'))]
        for t in st:
            t.start()
        for t in st:
            t.join()
        sm['pick_B'] = m70.smoke_chain(R, bud, 'pick', 'B')
    res['rebuild'] = {str(p): m61.rebuild_ok(a.work_dir, p) for p in PARENTS}
    res['smoke_runs'] = sm
    res['smoke'] = smoke_compare(a)
    res['decisions'] = sum(bud.meta['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud.meta['charged'].items() if kk.startswith(k))
                                for k in ('rebuild_', 'smoke_')}
    res['failed_jobs'] = [j for j in bud.meta['jobs'] if j.get('rc') not in (0, None)]
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('seed_scan',)}, indent=1, default=float)[:6000])
    return 0


# ------------------------------------------------------------------ CP1: training + Stage 1 validation
def chain(R, bud, p, arm, t0):
    a = R.a
    name = cand(p, arm)
    cdir, work = pathlib.Path(a.out_dir) / name, pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(LAST_PHASE + 1):
        if (work / f'state_phase{j}.json').exists():
            continue
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{name}_phase{j}', 'skipped': 'wall_limit'})
            return
        worst = m61.phase_total(j)
        key = f'train_{name}_phase{j}'
        if not bud.reserve(key, worst):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return
        cmd = m61._phase_cmd(a, p, j, work, cdir) + ['--arm', arm]
        rc, wall = R.run(cmd, str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        bud.settle(key, worst, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': worst})
        print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} total {bud.total()}', flush=True)
        if not ok:
            return
    model = work / f'model_phase{LAST_PHASE}.pt'
    shutil.copyfile(model, cdir / f'cp1_model_phase{LAST_PHASE}.pt')
    shutil.copyfile(work / f'state_phase{LAST_PHASE}.json', cdir / f'cp1_state_phase{LAST_PHASE}.json')
    sha = sha256(model)
    for s in VAL_SEEDS[1]:
        m70.episode_job(R, bud, 'val', name, model, sha, 1, s, cdir / f'val_phase{LAST_PHASE}', 1)


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M72 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    for p in PARENTS:
        ok, _ = m61.rebuild_ok(a.work_dir, p)
        if not ok:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    apply()
    R = m70.Run(a)
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    bud = m67.Budget(out / 'cp1' / 'budget.json', chk['decisions'], CP1_HARD_STOP)
    t0 = time.time()
    mp = out / 'cp1' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = provenance(a)
    _w(mp, meta)
    ths = [threading.Thread(target=chain, args=(R, bud, p, arm, t0)) for p in PARENTS for arm in ARMS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return cp1_finalize(out)


def cp1_compute(out):
    out = pathlib.Path(out)
    vals = {cand(p, arm): m70.val_summary(out / cand(p, arm) / f'val_phase{LAST_PHASE}', stages=(1,))
            for p in PARENTS for arm in ARMS}
    if not all(v is not None for v in vals.values()):
        return vals, {'pass': False, 'reason': 'incomplete (infrastructure failure, budget or wall stop)'}

    def tot(arm, k):
        return sum(vals[cand(p, arm)]['s1'][k] for p in PARENTS)
    g = cp1_pass(tot('pick', 'pickups'), tot('ctrl', 'pickups'), tot('pick', 'clears'), tot('ctrl', 'clears'),
                 tot('pick', 'deaths'), tot('ctrl', 'deaths'))
    g['difficulty_ok'] = all(v['s1']['difficulty_ok'] for v in vals.values())
    g['bombs'] = {arm: tot(arm, 'bombs') for arm in ARMS}
    g['fatal_outward'] = {arm: tot(arm, 'fatal_outward') for arm in ARMS}
    if not g['difficulty_ok']:
        g['pass'], g['reason'] = False, 'difficulty check failed'
    return vals, g


def training_summary(cdir):
    cdir = pathlib.Path(cdir)
    ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] \
        if (cdir / 'phases.jsonl').exists() else []
    per = []
    for j in range(LAST_PHASE + 1):
        pk, mc = cdir / 'pickups' / f'phase{j}.json', cdir / 'mech' / f'phase{j}.json'
        if pk.exists() and mc.exists():
            per.append(dict(mech_summary(json.loads(mc.read_text()), json.loads(pk.read_text())), phase=j))
    dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(LAST_PHASE + 1)
           if (cdir / 'difficulty' / f'phase{j}.json').exists()]
    mp = cdir / f'cp1_model_phase{LAST_PHASE}.pt'
    return ph, {'phases_done': len(ph), 'stages': [x['stage'] for x in ph],
                'decisions_per_s': [x['decisions_per_s'] for x in ph],
                'episodes_started': [x['episodes_started'] for x in ph], 'mechanism_per_phase': per,
                'difficulty_reported': [x['reported'] for x in dif],
                'stage_ids': [x.get('stage_ids') for x in dif],
                'model_phase5_sha256': sha256(mp) if mp.exists() else None}


def write_card(cdir, p, arm, ph):
    if not ph:
        return
    pk = [json.loads((pathlib.Path(cdir) / 'pickups' / f'phase{x["phase"]}.json').read_text()) for x in ph]
    _w(pathlib.Path(cdir) / 'DATASET_CARD.json', {
        'name': f'{cand(p, arm)}_rollout_aux_labels', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'content': 'on-policy Stage 1 Easy rollout states of phase indices 0-5 (incl. the phase-0 critic warm-up; '
                   'TSKILL3 v1 features in the work dir; step logs + label files committed) labelled by '
                   'm61.teacher_label(stage 1) = v3-m3 (m58.v3m3), used as aux-CE targets in a FIFO 200k buffer '
                   'that starts from the lineage M54 aggregate (rebuilt by replay; 3 Stage 3 v3.1 + 3 Stage 1 v3-m3 '
                   'iterations, 150,000 states)',
        'states': sum(x['decisions'] for x in ph), 'phases': [x['phase'] for x in ph],
        'stages': [x['stage'] for x in ph], 'difficulty': 'Easy (1)',
        'game_seed_block': [BLOCK[p], BLOCK[p] + 999], 'game_seeds_used': sorted({s for x in ph for s in x['game_seeds']}),
        'torch_seeds': [m70.actual_torch_seed(p, x['phase']) for x in ph],
        'labels_mask_invalid': sum(x['labels_mask_invalid'] for x in ph),
        'item_pickups_in_rollouts': sum(x['confirmed_item_pickups'] for x in pk),
        'reward': 'v2.1' + (f' + {m70.BETA} (unscaled) per collected item (pickup_meter)' if arm == 'pick' else ''),
        'oracle_fatal_sample': 'not drawn (labeller identical to M63 Stage 1 phases, whose cards gave 0-1/50 '
                               'oracle-fatal v3-m3 labels)',
        'known_limits': ['teacher labels are a geometric risk model, not ground truth',
                         'pickup meter counts disappear-while-attracted / within grab radius (pickup_meter.py)']})


def cp1_finalize(out):
    out = pathlib.Path(out)
    vals, g = cp1_compute(out)
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'cp1': g,
           'complete': all(v is not None for v in vals.values()), 'val_seeds': VAL_SEEDS[1], 'val': vals,
           'beta_unscaled': m70.BETA, 'training': {}}
    for p in PARENTS:
        for arm in ARMS:
            ph, summ = training_summary(out / cand(p, arm))
            res['training'][cand(p, arm)] = summ
            write_card(out / cand(p, arm), p, arm, ph)
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res['decisions_cp1'] = bud['checks_decisions'] + sum(bud['charged'].values())
    res['decisions_by_kind'] = {'checks (rebuild + smoke)': bud['checks_decisions']}
    res['decisions_by_kind'].update({k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                     for k in ('train_', 'val_')})
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP1_HARD_STOP
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({'cp1': g, 'decisions_cp1': res['decisions_cp1']}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ CP2: dev evaluation (M70's CP3 episode + verdict code)
def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M72 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
    if not c1['cp1']['pass']:
        sys.exit('CP1 did not pass: no dev evaluation')
    apply()
    R = m70.Run(a)
    bud = m67.Budget(out / 'cp2' / 'budget.json', 0, CP2_HARD_STOP)
    t0 = time.time()
    jobs = []
    for s in DEV_SEEDS:
        for p in PARENTS:
            for arm in ARMS:
                cdir = out / cand(p, arm)
                model = cdir / f'cp1_model_phase{LAST_PHASE}.pt'
                sha = c1['training'][cand(p, arm)]['model_phase5_sha256']
                if sha256(model) != sha:
                    sys.exit(f'{model} sha256 differs from cp1.json')
                jobs.append(lambda n=cand(p, arm), m=model, h=sha, d=cdir / 'dev_s1', s=s:
                            m70.episode_job(R, bud, 'dev', n, m, h, 1, s, d, 1, deadline=a.deadline_epoch))
            jobs.append(lambda p=p, s=s: m70.episode_job(R, bud, 'dev', f'parent_{p}', m67.parent_model(p),
                                                         m67.parent_sha(p), 1, s, out / f'parent_{p}' / 'dev_s1', 1,
                                                         deadline=a.deadline_epoch))
    Pool(a.nproc).run(jobs)
    _w(out / 'cp2' / 'run_meta.json', {'wall_s': round(time.time() - t0, 1), 'provenance': provenance(a)})
    return cp2_finalize(out)


def cp2_finalize(out):
    import competence_eval
    out = pathlib.Path(out)
    dev, v, match = m70.cp3_compute(out)
    res = {'task': TASK_ID, 'checkpoint': 'CP2', 'preregistration': PREREGISTRATION, 'verdict': v, 'dev': dev,
           'parents_equal_m63_dev_games': match, 'dev_seeds': DEV_SEEDS}
    if all(x is not None for x in dev.values()):
        res['sums'] = {g: {k: sum(dev[cand(p, g)][k] if g in ARMS else dev[f'parent_{p}'][k] for p in PARENTS)
                           for k in ('pickups', 'point', 'power', 'other', 'lost', 'clears', 'deaths', 'bombs')}
                       for g in ('pick', 'ctrl', 'parents')}
        res['report_metrics'] = {}
        for g in ('pick', 'ctrl', 'parents'):
            rows = {}
            for p in PARENTS:
                dd = dev[cand(p, g)] if g in ARMS else dev[f'parent_{p}']
                for r, n in zip(dd['per_seed'], dd['per_seed_pickups']):
                    rows[f"{p}_{r['seed']}"] = {'cleared': r['cleared'], 'deaths': r['deaths'], 'alive_frames': r['alive'],
                                                'bombs_used': 0, 'boss_damage': 0.0, 'confirmed_item_pickups': n}
            res['report_metrics'][g] = competence_eval.report_metrics(rows)
    bud = json.loads((out / 'cp2' / 'budget.json').read_text())
    res['decisions_cp2'] = sum(bud['charged'].values())
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    _w(out / 'cp2' / 'result.json', res)
    print(json.dumps({'verdict': v, 'sums': res.get('sums'), 'parents_match': match}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ recompute
def cmd_recompute(a):
    apply_names_only()
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if (out / n).exists() and sha256(out / n) != d]
    res = {'manifest_mismatches': bad}
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        _, g = cp1_compute(out)
        res['cp1_reproduced'] = json.loads(json.dumps(g, default=float)) == com['cp1']
        res['cp1_pass'] = g['pass']
    if (out / 'cp2' / 'result.json').exists():
        com = json.loads((out / 'cp2' / 'result.json').read_text())
        _, v, _ = m70.cp3_compute(out)
        res['cp2_reproduced'] = json.loads(json.dumps(v, default=float)) == com['verdict']
        res['verdict'] = v['verdict']
    print(json.dumps(res))
    ok = not bad and res.get('cp1_reproduced', True) and res.get('cp2_reproduced', True)
    return 0 if ok else 1


def apply_names_only():
    """Recompute path (no native code, no torch): only the module constants the summaries read."""
    m70.cand = cand
    m70.VAL_SEEDS = {k: list(v) for k, v in VAL_SEEDS.items()}


def write_manifest(out, name='SHA256SUMS'):
    m70.write_manifest(out, name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply()
        return cmd_phase_child(argv)
    if mode == 'rebuild':
        apply()
        return m61.main(argv)
    if mode == 'val-episode':
        apply()
        return m70.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('checks', 'cp1', 'cp2'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=int, default=WALL_LIMIT_S)
        s.add_argument('--static-only', action='store_true')
        s.add_argument('--deadline-epoch', type=float, default=None, help='cp2: start no new episode after this time')
    s = sub.add_parser('recompute')
    s.add_argument('evidence_dir', nargs='?', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'cp1': cmd_cp1, 'cp2': cmd_cp2, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
