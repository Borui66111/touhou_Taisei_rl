#!/usr/bin/env python3
"""M88 (G6 LONG, lane A): Stage 3 long-horizon training — Stage 3 rollouts to the 20k cap.

Brief claude/taisei-rsi-worker-brief-20261210.md task M88 (rank 3, lane A queued after M85; supervisor Cycle 53).
H88: Stage 3 training rollouts end at 10k decisions, so the policy never trains on the second half of Stage 3 (late
boss; v4's recurring trap ~13,800-14,600). Continuing M75's index-107 models with Stage 3 rollouts allowed to run to
the 20k cap raises the Stage 3 20k value and produces learned Stage 3 clears.

Step 0 (fail closed, before the preregistration; `step0` mode, committed files only): the committed M61 / M68 / M75
code trains Stage 3 with EnvConfig(max_frames=m61.TRAIN_CAP[3] = 10,000) (m61.cmd_phase -> torch_ppo.train(_cfg(a,
stage, TRAIN_CAP[stage]))), and M75's 102 committed steps logs per lineage contain no Stage 3 decision with episode
step k >= 10,000; the v3.1 aux label (m54.v31_label) is a function of the current snapshot only (no frame / time
input), so it is defined past 10k exactly as before 10k but no such state ever entered the buffer.

THIN WRAPPER over research/rsi/m75_scale_ppo.py (sha256 pinned, = the M87 pin) and through it the pinned M68 / M67 /
M61 phase process (the M75 recipe = M68 CONTROL anchored PPO; phases alternate Stage 3 Easy (even index) / Stage 1
Normal (odd index)). Lane B's files are not touched; M75's evidence is read only.
  * Parent (both arms): M75's committed index-107 checkpoints m75_arm_of_<p>/cp3_model_phase107.pt (model + Adam;
    sha256 = cp3_state_phase107.json). FIFO window at index 108 restored as M75 CP3 / M87 do: phase<i>.Y.npy of indices
    0..99 from the committed labels (sizes only), X / M / Y of the window indices 100..107 by digest-checked replay of
    M75's committed steps logs (m75 `restore --source m75`, every per-step digest equal, fail closed).
  * Indices 108..131 (24 phases) per arm and lineage, the M75 phase child unchanged except:
      - rollout seeds: lane-A blocks 109000-109199 (48500), 109200-109399 (48600), 109400-109599 (48700), episode
        counter restarted at 0; the same seeds in both arms;
      - torch seed of index j: 100 p + j + 8,800,000 (both arms);
      - ARM ('long') only: Stage 3 rollout episodes capped at 20,000 decisions instead of 10,000 (m61.TRAIN_CAP[3] =
        20,000 in the phase process); decisions per phase unchanged; Stage 1 Normal phases unchanged (20k as before);
      - CONTROL ('ctrl'): recipe unchanged (Stage 3 cap 10,000).
    Every phase process records the EnvConfig torch_ppo.train received (stage, max_frames) and fails closed if it is not
    the arm's cap.
  * Validation (policy only, deterministic argmax, mask on, skills NONE, torch_ppo.evaluate with TSKILL3 v1 (the M81 /
    M85 harness), simulator difficulty / stage checked at every reset and pre-step state): Stage 3 Easy 20k
    109800-109807, Stage 1 Normal 20k 109900-109907, Stage 1 Easy guard 20k 109950-109953.
Checkpoints (brief, verbatim):
  CP1 (<= 6M) val, policy only, both arms: PASS iff ARM arm-mean S3 20k value >= 1.05 x CONTROL; >= 2/3 lineages
      improve; ARM Normal val clears >= CONTROL - 2; Easy guard >= 10/12; Bombs 0.
  CP2 (<= 3M) dev 42152-42167, policy only, both arms: S3 Easy 20k + Normal 20k + Easy 20k guard. SUPPORTED iff ARM dev
      S3 arm-mean 20k value >= 1.05 x CONTROL AND ARM Easy >= 46/48, <= 24 deaths AND ARM Normal clears >= CONTROL - 2.
      FALSIFIED: CP1 FAIL or CP2 ratio < 1.00. (CP2 is coded only after a CP1 pass and a supervisor budget decision.)
20k value = alive frames, a clear counts 20,000 (clear-as-cap, QA-15).
Execution: GitHub-hosted runners (M80 fan-out, per-vendor F0'): one job per lineage running BOTH arms (same CPU, CPU
recorded), each chain atomic in its job; outputs committed back and collected locally with manifests.

Modes: phase / restore / val-episode (children), step0, checks, m88-cp1 (runner entry), collect / recompute.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, EXPERIMENT = 'M88', 'E37longS3'
PREREG_MARK = 'M88 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm88_long_horizon_20261210'
M75_DIR = HERE / 'evidence' / 'm75_scale_ppo_20261209'
M75_SHA256 = '934813a30c94c715c949ab7ea65b317cc44a805ef41ce26081f55eb9be54fa72'   # m75_scale_ppo.py (= M87's pin)
PARENTS = [48500, 48600, 48700]
ARMS = ('ctrl', 'long')
START, LO, HI = 107, 108, 131
N_INDICES = HI + 1
S3_CAP_ARM = {'ctrl': 10_000, 'long': 20_000}
S1_CAP = 20_000
BLOCK88 = {48500: 109000, 48600: 109200, 48700: 109400}
BLOCK_WIDTH88 = 200
VAL88 = {'s3e': (3, 1, list(range(109800, 109808))),
         's1n': (1, 2, list(range(109900, 109908))),
         's1e': (1, 1, list(range(109950, 109954)))}
VAL_CAP = 20_000
LANE_A = (104000, 109999)
TORCH_SEED_OFFSET88 = 8_800_000
CP1_RATIO, MIN_IMPROVED, NORMAL_SLACK, EASY_MIN = Fraction(105, 100), 2, 2, 10
UNAMBIGUOUS_REL = Fraction(2, 100)
EP_SLACK = 15
TRAIN_PER_ARM = (HI - LO + 1) * 25_088                          # 602,112
VAL_WORST_PER_ARM = sum(len(s) for _, _, s in VAL88.values()) * (VAL_CAP + EP_SLACK)    # 400,300
WINDOW_REPLAY = 8 * 25_088                                      # 200,704
JOB_HARD_STOP = WINDOW_REPLAY + 2 * TRAIN_PER_ARM + 2 * VAL_WORST_PER_ARM   # 2,205,528
CP1_HARD_STOP = 3 * JOB_HARD_STOP                               # 6,616,584 (worst case; expected <= 6.0M)
M88_BUDGET = 9_000_000
JOB_WALL_S = 4.9 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, arm):
    return f'm88_{arm}_of_{p}'


def block_of(p):
    return (BLOCK88[p], BLOCK88[p] + BLOCK_WIDTH88 - 1)


# ------------------------------------------------------------------ pure rules
def value20(rep):
    return VAL_CAP if rep.get('cleared') else int(rep['alive_frames'])


def cp1_rule(vals):
    """vals: {p: {'ctrl': {'s3_values': [8 x 20k value], 'n_clears', 'e_clears', 'bombs'}, 'long': {...}}}.
    PASS iff ARM arm-mean S3 20k value >= 1.05 x CONTROL; >= 2/3 lineages improve (ARM lineage mean > CONTROL's);
    ARM Normal val clears >= CONTROL - 2 (pooled over the 3 lineages); ARM Easy guard >= 10/12; Bombs 0 (all val
    episodes of both arms). Unambiguous: > 2 % relative or >= 1 count per condition."""
    means = {p: {a: Fraction(sum(vals[p][a]['s3_values']), len(vals[p][a]['s3_values'])) for a in ARMS}
             for p in PARENTS}
    arm = {a: sum(means[p][a] for p in PARENTS) / len(PARENTS) for a in ARMS}
    ratio = {p: means[p]['long'] / means[p]['ctrl'] for p in PARENTS}
    improved = sum(1 for p in PARENTS if ratio[p] > 1)
    n = {a: sum(int(vals[p][a]['n_clears']) for p in PARENTS) for a in ARMS}
    easy = sum(int(vals[p]['long']['e_clears']) for p in PARENTS)
    bombs = sum(int(vals[p][a]['bombs']) for p in PARENTS for a in ARMS)
    c = {'arm_ratio': arm['long'] >= CP1_RATIO * arm['ctrl'], 'improved': improved >= MIN_IMPROVED,
         'normal': n['long'] >= n['ctrl'] - NORMAL_SLACK, 'easy_guard': easy >= EASY_MIN, 'bombs': bombs == 0}
    un = {'arm_ratio': arm['long'] > CP1_RATIO * arm['ctrl'] * (1 + UNAMBIGUOUS_REL),
          'improved': improved >= MIN_IMPROVED + 1, 'normal': n['long'] >= n['ctrl'] - NORMAL_SLACK + 1,
          'easy_guard': easy >= EASY_MIN + 1, 'bombs': bombs == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'arm_mean': arm, 'arm_ratio': arm['long'] / arm['ctrl'],
            'lineage_means': means, 'lineage_ratio': ratio, 'improved': improved, 'normal_clears': n,
            'easy_clears_arm': easy, 'bombs': bombs}


def segment_ends(rows):
    """Stage 3 steps-log rows of ONE phase (in order) -> [(final k, end)] per episode segment, end = 'cap' (k reached
    9,999 = the 10k training cap), 'phase_end' (the last segment of the phase, cut by the phase's 25,088 decisions) or
    'game_over' (any other segment: the episode ended before the cap)."""
    segs = {}
    for r in rows:
        segs.setdefault(r['ep'], []).append(int(r['k']))
    items = list(segs.values())
    out = []
    for n, ks in enumerate(items):
        k = ks[-1]
        out.append((k, 'cap' if k == 9_999 else ('phase_end' if n == len(items) - 1 else 'game_over')))
    return out


def step0_scan(steps_dir_of=None, parents=PARENTS):
    """Committed-file premise check: per lineage, max episode step k per stage over every committed M75 steps log, the
    number of Stage 3 decisions with k >= 10,000, and how each Stage 3 training episode segment ended (game over / phase
    boundary / the 10k cap) -- only 'cap' segments would continue under a 20k cap."""
    res = {}
    for p in parents:
        d = (steps_dir_of or (lambda q: M75_DIR / f'm75_arm_of_{q}' / 'steps'))(p)
        maxk, ge, files, dec, ends, s3_phases, finals = {1: -1, 3: -1}, 0, 0, {1: 0, 3: 0}, {}, 0, []
        per_phase = {}
        for f in sorted(d.glob('phase*.steps.jsonl.gz'), key=lambda q: int(q.name[5:].split('.')[0])):
            files += 1
            with gzip.open(f, 'rt') as fh:
                rows = [json.loads(line) for line in fh]
            for r in rows:
                s, k = int(r['stage']), int(r['k'])
                dec[s] += 1
                maxk[s] = max(maxk[s], k)
                if s == 3 and k >= 10_000:
                    ge += 1
            if rows and int(rows[0]['stage']) == 3:
                s3_phases += 1
                se = segment_ends(rows)
                per_phase[int(f.name[5:].split('.')[0])] = sum(1 for _, e in se if e == 'cap')
                for k, e in se:
                    ends[e] = ends.get(e, 0) + 1
                    finals.append(k)
        finals.sort()
        res[str(p)] = {'files': files, 'stage3_phases': s3_phases, 'decisions': {str(k): v for k, v in dec.items()},
                       'max_k': {str(k): v for k, v in maxk.items()}, 'stage3_decisions_k_ge_10000': ge,
                       'stage3_segment_ends': ends, 'stage3_segments': len(finals),
                       'stage3_segment_final_k_median': finals[len(finals) // 2] if finals else None,
                       'stage3_cap_share': round(ends.get('cap', 0) / max(1, len(finals)), 4),
                       'cap_segments_by_s3_phase': {str(k): v for k, v in sorted(per_phase.items()) if v},
                       'cap_segments_last_12_s3_phases': sum(v for k, v in sorted(per_phase.items())[-12:])}
    lin = [r for r in res.values()]
    res['premise_true'] = all(r['stage3_decisions_k_ge_10000'] == 0 and r['max_k']['3'] == 9_999 and r['files'] > 0
                              for r in lin)
    caps = sum(r['stage3_segment_ends'].get('cap', 0) for r in lin)
    segs = sum(r['stage3_segments'] for r in lin)
    ph = sum(r['stage3_phases'] for r in lin)
    res['arm_effect_projection'] = {
        'stage3_segments_reaching_cap': caps, 'stage3_segments': segs, 'cap_share': round(caps / max(1, segs), 4),
        'expected_continued_episodes_per_lineage_in_12_s3_phases': round(caps / max(1, ph) * 12, 2)}
    return res


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in e.get('intervention', ''):
                return e['event_id']
    return None


def used_ranges():
    return [(104000, 104999), (105000, 105999), (106000, 106999), (107000, 107999), (108000, 108999),
            (110000, 129999), (42152, 42167), (43000, 43099)]


def seed_scan88():
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    blk = (109000, 109999)
    vals, files = m72.evidence_seed_values(skip_prefix='m88_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    uo = [u for u in used_ranges() if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_a': LANE_A[0] <= blk[0] and blk[1] <= LANE_A[1], 'free': not hits and not lh and not uo}


# ------------------------------------------------------------------ wiring (children)
def m75mod():
    import m75_scale_ppo as m75
    if sha256(HERE / 'm75_scale_ppo.py') != M75_SHA256:
        raise SystemExit('m75_scale_ppo.py differs from the pinned M75 driver (sha256)')
    return m75


def apply88(arm=None):
    """m75.apply() (M68 CONTROL recipe, pins), then M88's index range, seeds, torch-seed offset, names, and (ARM) the
    Stage 3 rollout cap; all children re-enter through this driver."""
    m75 = m75mod()
    m75.apply()
    m61, m67 = m75.m61, m75.m67
    m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(N_INDICES)]
    m61.N_PHASES = N_INDICES
    m61.BLOCK = dict(BLOCK88)
    m61.BLOCK_WIDTH = BLOCK_WIDTH88
    m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [(109800, 109999)]
    m67.TORCH_SEED_OFFSET = TORCH_SEED_OFFSET88
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = prereg_id(), TASK_ID, EXPERIMENT
    m61.ME = list(ME)
    m61.HARD_STOP_TOTAL = M88_BUDGET
    m75.ME = list(ME)
    if arm is not None:
        m61.TRAIN_CAP = {3: S3_CAP_ARM[arm], 1: S1_CAP}
    for lo, hi in (m61.block_of(p) for p in PARENTS):
        if not (LANE_A[0] <= lo and hi <= LANE_A[1]):
            raise SystemExit('M88 rollout block outside lane A')
    m61.seed_audit()
    return m75


def install_cfg_record(m75, cdir, j, arm):
    """Wrap torch_ppo.train: record the EnvConfig it receives (stage, max_frames) and fail closed if the cap is not the
    arm's; widen only the torch-side seed-request block (M87's orchestration fix, same reason: torch_ppo.train accepts a
    game_seed_block only if width >= 1,000; m61's SpyEnv still resets every episode with episode_seed(block, n) inside
    the lineage's 200-seed block and fails closed outside it)."""
    from native_rl import torch_ppo
    m61 = m75.m61
    orig = torch_ppo.train

    def train(cfg, **kw):
        stage = int(cfg.stage_id)
        want = S3_CAP_ARM[arm] if stage == 3 else S1_CAP
        if int(cfg.max_frames) != want:
            raise RuntimeError(f'M88 {arm}: stage {stage} max_frames {cfg.max_frames} != {want} (fail closed)')
        gb = kw.get('game_seed_block')
        rec = {'phase': j, 'arm': arm, 'stage': stage, 'max_frames': int(cfg.max_frames),
               'difficulty': int(cfg.difficulty), 'total_steps': kw.get('total_steps')}
        if gb is not None:
            lo, hi = int(gb[0]), int(gb[1])
            if (lo, hi) not in [m61.block_of(p) for p in PARENTS] or int(kw.get('game_seed_base')) != lo:
                raise RuntimeError('unexpected training block (fail closed)')
            kw['game_seed_block'] = (lo, lo + 999)
            rec.update(played_block=[lo, hi], torch_request_block=[lo, lo + 999])
        d = pathlib.Path(cdir) / 'm88_cfg'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'phase{j}.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
        return orig(cfg, **kw)
    torch_ppo.train = train


def cmd_phase(argv):
    argv = list(argv)
    smoke = '--smoke-stage' in argv
    if prereg_id() is None and not smoke:
        sys.exit('M88 training phases need the M88 preregistration in the ledger')
    k = argv.index('--arm')
    arm = argv[k + 1]
    del argv[k:k + 2]
    if arm not in ARMS:
        sys.exit('--arm ctrl|long')
    m75 = apply88(arm)
    j = int(argv[argv.index('--phase') + 1])
    if not LO <= j <= HI and not smoke:
        sys.exit('M88 trains indices 108-131 only')
    install_cfg_record(m75, argv[argv.index('--cdir') + 1], j, arm)
    return m75.cmd_phase_child(argv)


def cmd_val_episode(a):
    """One validation episode (policy only) of a chain's model: torch_ppo.evaluate with TSKILL3 v1 (m54._install),
    deterministic argmax, mask on, skills NONE, 20k cap; difficulty / stage of the simulator checked at every reset and
    pre-step state (M56 / M64 method, fail closed)."""
    import m54_stage3_curriculum as m54
    import m81_tti_shield as m81
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    m81._single_thread()
    m54._install()
    seed, stage, diff = int(a.seed), int(a.stage), int(a.difficulty)
    blk = [k for k, (st, dd, seeds) in VAL88.items() if st == stage and dd == diff and seed in seeds]
    if len(blk) != 1:
        sys.exit('M88 validation seeds only')
    if prereg_id() is None and not a.check:
        sys.exit('M88 validation episodes need the M88 preregistration in the ledger')
    if sha256(a.model) != a.model_sha256:
        sys.exit('model sha256 mismatch')
    base = torch_ppo.TaiseiEnv
    st = {'reported': set(), 'stage_ids': set(), 'checked': 0}

    class DiffEnv(base):
        def _chk(self):
            s0 = self.prev[0]
            st['reported'].add(int(s0.difficulty))
            st['stage_ids'].add(int(s0.stage_id))
            st['checked'] += 1
            if int(s0.difficulty) != diff or int(s0.stage_id) != stage:
                raise RuntimeError(f'simulator difficulty {s0.difficulty} stage {s0.stage_id} != {diff} / {stage}')

        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            self._chk()
            return out

        def step(self, action):
            self._chk()
            return super().step(action)
    torch_ppo.TaiseiEnv = DiffEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=diff,
                    practice=False, max_frames=VAL_CAP, **REWARD_PRESETS['v2.1'])
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(a.model), episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=None)
    rep = dict(reps[0])
    import m7_stage3_lasers as m7
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    m57 = __import__('m57_death_anatomy')
    deaths_at = [i for i, t in enumerate(trace) if t[1] and not t[2]]
    res = {'seed': seed, 'stage': stage, 'difficulty': diff, 'cap': VAL_CAP, 'report': rep, 'decisions': len(trace),
           'value20': value20(rep), 'fatal': fatal, 'hit_decisions': deaths_at, 'model_sha256': a.model_sha256,
           'difficulty_check': {'reported': sorted(st['reported']), 'stage_ids': sorted(st['stage_ids']),
                                'states_checked': st['checked']}, 'wall_s': round(time.time() - t0, 1),
           'bombs': int(rep.get('bomb_attempts') or 0) + int(rep.get('bomb_uses_confirmed') or 0)
           + int(rep.get('bombs_used') or 0)}
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    m57.write_gz(f'{prefix}.trace.jsonl.gz', trace)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k not in ('report', 'hit_decisions')}, default=str))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ runner entry: one lineage, both arms
def prepare(a, R, bud, p, rec):
    """FIFO window at index 108 (committed labels for sizes, digest-checked replay of M75's committed steps logs of the
    window indices into a shared dir) and one work dir per arm at index 107 (episode counter restarted at 0)."""
    import numpy as np
    m75 = m75mod()
    work0 = pathlib.Path(a.work_dir)
    src = M75_DIR / m75.cand(p)
    st = json.loads((src / 'cp3_state_phase107.json').read_text())
    if st['phase'] != START or sha256(src / 'cp3_model_phase107.pt') != st['model_sha256']:
        sys.exit('index-107 model / state mismatch')
    sizes = [len(np.load(m75.phase_labels_file(p, i))['v31']) for i in range(START + 1)]
    win = m75.window_indices(sizes)
    if not m75.m54_droppable(sizes):
        sys.exit('window holds M54 states')
    shared = work0 / f'window_{p}'
    shared.mkdir(parents=True, exist_ok=True)
    todo = [i for i in win if not (shared / f'phase{i}.summary.json').exists()]
    m75._threads([(R.job, (bud, f'resume_{p}_phase{i}', m75.m61.PHASE,
                           [sys.executable, str(HERE / 'm75_scale_ppo.py'), 'restore', '--library', a.library,
                            '--resource-path', a.resource_path, '--parent', str(p), '--phase', str(i), '--source',
                            'm75', '--out', str(shared / f'phase{i}')],
                           str(shared / f'resume_phase{i}.log'), 1)) for i in todo])
    sums = {str(i): json.loads((shared / f'phase{i}.summary.json').read_text()) for i in win
            if (shared / f'phase{i}.summary.json').exists()}
    rec['window'] = {'indices': win, 'ok': len(sums) == len(win) and all(s['digest_mismatches'] == 0
                                                                         for s in sums.values()),
                     'digest_mismatches': sum(s['digest_mismatches'] for s in sums.values())}
    if not rec['window']['ok']:
        return False
    for arm in ARMS:
        w = work0 / cand(p, arm)
        w.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / 'cp3_model_phase107.pt', w / f'model_phase{START}.pt')
        (w / f'state_phase{START}.json').write_text(json.dumps({'model_sha256': st['model_sha256'],
                                                                'next_episode_index': 0, 'phase': START},
                                                               indent=1) + '\n')
        for i in range(START + 1):
            if i in win:
                for suf in ('X.npy', 'M.npy', 'Y.npy', 'summary.json'):
                    q = w / f'phase{i}.{suf}'
                    if not q.exists():
                        os.link(shared / f'phase{i}.{suf}', q)
            elif not (w / f'phase{i}.Y.npy').exists():
                np.save(w / f'phase{i}.Y.npy', np.load(m75.phase_labels_file(p, i))['v31'].astype(np.int64))
    return True


def val_jobs(R, bud, label, model, sha, d, check=False):
    jobs = []
    for blk, (stage, diff, seeds) in VAL88.items():
        for s in seeds:
            prefix = pathlib.Path(d) / blk / str(s)

            def one(stage=stage, diff=diff, s=s, prefix=prefix, blk=blk):
                if pathlib.Path(f'{prefix}.json').exists():
                    return
                prefix.parent.mkdir(parents=True, exist_ok=True)
                cmd = ME + ['val-episode', '--library', R.a.library, '--resource-path', R.a.resource_path, '--model',
                            str(model), '--model-sha256', sha, '--stage', str(stage), '--difficulty', str(diff),
                            '--seed', str(s), '--out-prefix', str(prefix)] + (['--check'] if check else [])

                def used(rc):
                    if rc == 0:
                        return json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions']
                    return VAL_CAP + EP_SLACK
                R.job(bud, f'val_{label}_{blk}_{s}', VAL_CAP + EP_SLACK, cmd, f'{prefix}.log', 1, used_fn=used)
            jobs.append((one, ()))
    return jobs


def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M88 CP1 needs the M88 preregistration in the ledger')
    m75 = apply88()
    m67 = m75.m67
    p = int(a.parent)
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    t0 = time.time()
    rec = {'task': TASK_ID, 'checkpoint': 'CP1', 'parent': p, 'cpu': m75.cpu_record(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (out / 'cp1').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'cp1' / f'budget_{p}.json', 0, JOB_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    if not prepare(a, R, bud, p, rec):
        (out / 'cp1' / f'runner_{p}.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
        sys.exit('window restore failed')
    res = {}

    def chain(arm):
        w, cdir = work0 / cand(p, arm), out / cand(p, arm)
        cdir.mkdir(parents=True, exist_ok=True)
        last = START
        for j in range(LO, HI + 1):
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p, arm)}_phase{j}', 'skipped': 'wall_limit'})
                break
            if (w / f'state_phase{j}.json').exists():
                last = j
                continue
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', arm]
            rc, _ = R.job(bud, f'train_{cand(p, arm)}_phase{j}', m75.m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
            if rc != 0 or not (w / f'state_phase{j}.json').exists():
                bud.note({'job': f'{cand(p, arm)}_phase{j}', 'stopped': 'phase failed'})
                break
            last = j
        ok, st = False, None
        if last >= LO:
            st = json.loads((w / f'state_phase{last}.json').read_text())
            ok = st['model_sha256'] == sha256(w / f'model_phase{last}.pt')
            if ok:
                shutil.copyfile(w / f'model_phase{last}.pt', cdir / f'cp1_model_phase{last}.pt')
                shutil.copyfile(w / f'state_phase{last}.json', cdir / f'cp1_state_phase{last}.json')
        res[arm] = {'last_completed_index': last, 'checkpoint_ok': ok, 'complete': ok and last == HI}
        if ok and last == HI:
            m75._threads(val_jobs(R, bud, f'{cand(p, arm)}_cp1', w / f'model_phase{HI}.pt', st['model_sha256'],
                                  cdir / f'val_phase{HI}'))
    m75._threads([(chain, (arm,)) for arm in ARMS])
    rec.update(chains=res, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    (out / 'cp1' / f'runner_{p}.json').write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + '\n')
    return 0 if all(v['complete'] for v in res.values()) else 1


def cmd_step0(a):
    """Premise check from committed files only (0 decisions)."""
    import m61_stage3_ppo as m61
    src61 = (HERE / 'm61_stage3_ppo.py').read_text()
    res = {'m61_TRAIN_CAP': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'm61_phase_uses_TRAIN_CAP': 'torch_ppo.train(_cfg(a, stage, TRAIN_CAP[stage]), **kw)' in src61,
           'm61_cfg_max_frames_is_cap': 'practice=False, max_frames=cap, **REWARD_PRESETS' in src61,
           'm75_sha256': sha256(HERE / 'm75_scale_ppo.py'), 'm75_pin_ok': sha256(HERE / 'm75_scale_ppo.py') == M75_SHA256,
           'v31_label_inputs': 'm54.v31_label(env, obs): risk_aware_scores_geom over the current snapshot\'s raw enemy '
                               'bullets (m49.raw_enemy_bullets_v31 / m36.raw_enemy_bullets); no frame / time argument',
           'scan': step0_scan()}
    res['premise_true'] = bool(res['m61_TRAIN_CAP']['3'] == 10_000 and res['m61_phase_uses_TRAIN_CAP']
                               and res['m61_cfg_max_frames_is_cap'] and res['scan']['premise_true'])
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if res['premise_true'] else 1


def cmd_checks(a):
    """Before the preregistration (local): pins, seed scan, the window restore of lineage 48500 (digest-checked), one
    1,024-decision Stage 3 smoke phase (index 108, M61 smoke block) per arm from the same work-dir state with the
    recorded EnvConfig cap per arm, and one validation pipeline episode (index-107 model, Stage 1 Easy 109950)."""
    import m57_death_anatomy as m57
    m75 = apply88()
    m67 = m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, 260_000)
    bud.write()
    R = m75.Run(a)
    p = PARENTS[0]
    rec = {'m75_sha256': sha256(HERE / 'm75_scale_ppo.py'), 'seed_audit': m75.m61.seed_audit(),
           'seed_scan': seed_scan88(), 'blocks': {str(q): list(block_of(q)) for q in PARENTS},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'budget': {'job_hard_stop': JOB_HARD_STOP,
                                                                  'cp1_hard_stop': CP1_HARD_STOP}}
    if not prepare(a, R, bud, p, rec):
        _wj(out / 'checks.json', rec)
        sys.exit('window restore failed')
    work0 = pathlib.Path(a.work_dir)
    for arm in ARMS:
        w, cdir = work0 / cand(p, arm), out / f'smoke_{arm}'
        if (cdir / 'steps' / 'phase108.steps.jsonl.gz').exists():
            continue
        cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                    '--phase', '108', '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                    '--arm', arm, '--smoke-stage', '3', '--smoke-steps', '1024', '--smoke-warmup', '0']
        rc, _ = R.job(bud, f'smoke_{arm}', 1024, cmd, str(out / f'smoke_{arm}.log'), 0)
        rec[f'smoke_{arm}_rc'] = rc
    st = {arm: m57.read_gz(out / f'smoke_{arm}' / 'steps' / 'phase108.steps.jsonl.gz') for arm in ARMS}
    cfgs = {arm: json.loads((out / f'smoke_{arm}' / 'm88_cfg' / 'phase108.json').read_text()) for arm in ARMS}
    same = all(st['ctrl'][i]['move'] == st['long'][i]['move'] and
               st['ctrl'][i]['digest_after'] == st['long'][i]['digest_after'] for i in range(min(map(len, st.values()))))
    rec['smoke'] = {'cfg': cfgs, 'identical_1024': same, 'decisions': {arm: len(st[arm]) for arm in ARMS}}
    src = M75_DIR / m75.cand(p)
    sha107 = json.loads((src / 'cp3_state_phase107.json').read_text())['model_sha256']
    pre = out / 'pipeline_val' / 's1e' / '109950'
    if not pathlib.Path(f'{pre}.json').exists():
        pre.parent.mkdir(parents=True, exist_ok=True)
        cmd = ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path, '--model',
                    str(src / 'cp3_model_phase107.pt'), '--model-sha256', sha107, '--stage', '1', '--difficulty', '1',
                    '--seed', '109950', '--out-prefix', str(pre), '--check']
        R.job(bud, 'pipeline_val_s1e_109950', VAL_CAP + EP_SLACK, cmd, f'{pre}.log', 1,
              used_fn=lambda rc: json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0
              else VAL_CAP + EP_SLACK)
    pv = json.loads(pathlib.Path(f'{pre}.json').read_text())
    rec['pipeline_val'] = {k: pv[k] for k in ('seed', 'stage', 'difficulty', 'decisions', 'value20', 'difficulty_check',
                                             'bombs')}
    rec['pipeline_val'].update(cleared=pv['report']['cleared'], deaths=pv['report']['deaths'])
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['pass'] = bool(rec['window']['ok'] and same and all(len(st[arm]) == 1024 for arm in ARMS)
                       and cfgs['ctrl']['max_frames'] == 10_000 and cfgs['long']['max_frames'] == 20_000
                       and rec['seed_scan']['free'] and pv['difficulty_check']['reported'] == [1]
                       and pv['difficulty_check']['stage_ids'] == [1])
    _wj(out / 'checks.json', rec)
    print(json.dumps(rec, indent=1, default=str))
    return 0 if rec['pass'] else 1


def _wj(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


# ------------------------------------------------------------------ worker side: collect + compute
CP1_JOB = 'm88-cp1-20261210'


def collect(job_id, out_dir=OUT_DIR, results=HERE / 'fanout' / 'results'):
    root = pathlib.Path(results) / job_id
    runners = {}
    for d in sorted(root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    return runners


def _val(d):
    """{'s3_values', 'n_clears', 'e_clears', 'bombs', ...} of one model's val dir, or None if incomplete."""
    d = pathlib.Path(d)
    eps = {}
    for blk, (stage, diff, seeds) in VAL88.items():
        e = [json.loads((d / blk / f'{s}.json').read_text()) if (d / blk / f'{s}.json').exists() else None
             for s in seeds]
        if any(x is None for x in e):
            return None
        if any(x['difficulty_check']['reported'] != [diff] or x['difficulty_check']['stage_ids'] != [stage] for x in e):
            raise SystemExit(f'difficulty / stage check failed in {d}/{blk}')
        eps[blk] = e
    s3 = eps['s3e']
    return {'s3_values': [x['value20'] for x in s3], 's3_clears': sum(int(bool(x['report']['cleared'])) for x in s3),
            's3_mean_10k': sum(10_000 if x['decisions'] >= 10_000 else x['report']['alive_frames'] for x in s3) / len(s3),
            's3_deaths': sum(int(x['report']['deaths']) for x in s3),
            's3_hit_decisions': sorted(h for x in s3 for h in x['hit_decisions']),
            'n_clears': sum(int(bool(x['report']['cleared'])) for x in eps['s1n']),
            'n_deaths': sum(int(x['report']['deaths']) for x in eps['s1n']),
            'e_clears': sum(int(bool(x['report']['cleared'])) for x in eps['s1e']),
            'e_deaths': sum(int(x['report']['deaths']) for x in eps['s1e']),
            'bombs': sum(int(x['bombs']) for b in eps.values() for x in b),
            'decisions': sum(int(x['decisions']) for b in eps.values() for x in b)}


def cp1_compute(results=HERE / 'fanout' / 'results' / CP1_JOB):
    vals, dec, mech = {}, 0, {}
    for p in PARENTS:
        out = pathlib.Path(results) / f'cp1-{p}'
        b = out / 'cp1' / f'budget_{p}.json'
        dec += sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
        for arm in ARMS:
            v = _val(out / cand(p, arm) / f'val_phase{HI}')
            if v is None:
                return {'verdict': 'INCOMPLETE', 'decisions': dec}
            vals.setdefault(p, {})[arm] = v
            cf = [json.loads((out / cand(p, arm) / 'm88_cfg' / f'phase{j}.json').read_text())
                  for j in range(LO, HI + 1)]
            mech.setdefault(p, {})[arm] = {'caps_ok': all(c['max_frames'] == (S3_CAP_ARM[arm] if c['stage'] == 3
                                                                               else S1_CAP) for c in cf),
                                           's3_max_k': _max_k(out / cand(p, arm) / 'steps', 3)}
    rule = cp1_rule(vals)
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'val': vals, 'mechanism': mech,
            'decisions': dec}


def _max_k(d, stage):
    m = -1
    for f in sorted(pathlib.Path(d).glob('phase*.steps.jsonl.gz')):
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                r = json.loads(line)
                if int(r['stage']) == stage:
                    m = max(m, int(r['k']))
    return m


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return m75mod().main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('val-episode')
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        s.add_argument(f'--{k}', type=int, required=True)
    s.add_argument('--check', action='store_true')
    s = sub.add_parser('m88-cp1')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
    s = sub.add_parser('step0')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--job-id', default=CP1_JOB)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'val-episode':
        return cmd_val_episode(a)
    if a.mode == 'm88-cp1':
        return cmd_runner_cp1(a)
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'collect':
        r = collect(a.job_id, a.out_dir)
        (pathlib.Path(a.out_dir) / 'cp1').mkdir(parents=True, exist_ok=True)
        (pathlib.Path(a.out_dir) / 'cp1' / 'runners.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    res = cp1_compute()
    (pathlib.Path(a.out_dir) / 'cp1').mkdir(parents=True, exist_ok=True)
    (pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    print(json.dumps(res.get('rule'), default=str, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
