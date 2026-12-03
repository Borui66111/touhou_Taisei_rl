#!/usr/bin/env python3
"""M64 / E29: anchored PPO on Stage 1 Normal from the three verified E28r children
(claude/taisei-rsi-worker-brief-20261203-c.md task M64, rank 1; supervisor Cycle 27).

This file is a THIN WRAPPER around research/rsi/m61_stage3_ppo.py, like M63's. The M61 driver is imported and run
unchanged (byte-identical file, sha256 pinned below and checked at start-up of every process); every training,
labelling, aux-buffer and rebuild code path is M61's own function (m61.cmd_phase, m61.cmd_rebuild). The single
factor vs M63 is the rollout difficulty of the "S3" phases. The wrapper changes only:
  1. phase stage / difficulty: every phase is Stage 1 (m61.STAGE_OF_PHASE = [1] * 12); even phase indices (incl. the
     critic warm-up, which shares process 0) run on **Normal** (difficulty 2), odd ones on Easy (difficulty 1).
     m61._cfg hard-codes difficulty=1 (m61 line 287): it is replaced in this wrapper only by a function that passes
     the phase's difficulty explicitly. The simulator's reported State.difficulty is checked at every reset and every
     pre-step state of every training process (M56 method; any mismatch fails closed) and logged per phase
     (<candidate>/difficulty/phase<j>.json);
  2. parents: the M63 E28r children evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt
     (m61.parent_model / parent_sha, sha256 against M63's SHA256SUMS). The aux buffer starts, as in M61 / M63, from
     the M54 aggregate of the lineage's M54 parent (m61.cmd_rebuild unchanged), then each phase's labelled states;
     aux labels = v3-m3 on both difficulties (m61.teacher_label on Stage 1 = m58.v3m3: the planner labels the state
     it sees);
  3. training-seed blocks 86100+ (48500), 87200+ (48600), 93100+ (48700), width 1,000, both difficulties drawing from
     the block in order; the forbidden list adds every block used so far (brief: 70500-82299; M63 actually used up to
     83199, so 70500-83199 is added); torch seed of process j of parent p = 100 p + j + 2,000,000 (M63's wrapper
     around torch_ppo.train, seed keyword only, actual seed logged to <candidate>/torch_seeds.jsonl);
  4. names (task / preregistration / candidates e29_s1nppo_of_<p>), budget (1.3M per candidate, 4.0M total) and the
     child entry point (m61.ME -> this file);
  5. evaluation: the M54 / M61 / M63 episode child (m54.cmd_episode, unchanged: wall mask on, deterministic argmax,
     skills NONE, 20k cap) with the EnvConfig difficulty replaced 1 -> D by the M56 method (m56 cmd_audit_episode's
     EnvConfig factory, fails closed on anything but stage 1 / difficulty 1) and M56's read-only observer
     (m56.make_observer: State.difficulty at reset and every pre-step state; <prefix>.difficulty.json via
     m56._stamp_report). D = 1 is the M63 path plus the read-only observer (check (a) shows it row-for-row);
  6. orchestration (own run loop): the three training chains first (priority 0), the parents' Normal evaluation
     queued behind them (priority 2), each child's primary evaluations as soon as its chain ends (priority 1);
     an evaluation job reserves its budget only once it holds a process slot. Report-only jobs start only after every
     primary job has finished (barrier), so they can never take budget from a primary job;
  7. the H64 verdict and M64 report-only blocks (own aggregate; m61._train_summary reused).

H64 (brief verbatim): the M61/M63 anchored-PPO recipe with rollouts alternating Stage 1 Normal / Stage 1 Easy raises
  the E28r children's Normal survival by >= 15% without losing Easy.
Primary evaluation (same run, after training): Stage 1 Normal, 16 dev seeds 42152-42167, 20k cap, for the 3 parents
  AND the 3 children: C_N, D_N, S_N (clear-as-cap mean: 20,000 if won else alive frames). Stage 1 Easy, 16 dev seeds,
  20k, children only (parents = M63's committed numbers): C_E, D_E. Wall mask on, deterministic, skills NONE.
Criteria (brief verbatim; decided before the run):
  SUPPORTED   all of: arm mean S_N(children) >= 1.15 x arm mean S_N(parents); S_N(child) > S_N(parent) on >= 2/3;
              sum C_N(children) >= sum C_N(parents); Easy guard sum C_E >= 46 and sum D_E <= 30; Bombs 0 and fatal
              outward 0 in all primary evaluations (children Normal + Easy and parents Normal).
  FALSIFIED   S_N ratio <= 1.03, or sum C_E < 44, or sum D_E > 40.
  otherwise INDETERMINATE; any incomplete candidate (or incomplete parent Normal evaluation) -> INDETERMINATE.
  (SUPPORTED and FALSIFIED cannot both hold: 1.15 > 1.03, 46 >= 44, 30 <= 40.)
Report only: teacher v3-m3 Normal reference from M56 (committed reports; S_N recomputed); per-seed first-hit decision
  on Normal for parents vs children and every hit's decision (do children pass ~3,250 and ~4,590?); learning curve
  S_N on 42152-42155 after phase index 5; clip factor + PG / aux grad norms; v3-m3 label agreement of the rollout
  actions and aux accuracy by difficulty; DATASET_CARD per candidate (oracle-fatal sample n = 100 = 50 Normal + 50
  Easy pre-step-alive vulnerable rollout states, seed 6161, the state's difficulty).
  Cut before the preregistration (budget; brief cut order): mechanism replay, mask-off.
Budget: <= 1.3M decisions per candidate; hard stop 4.0M total incl. checks; one native init per process; every
  process <= 2 h; whole native run <= 3.5 h (projected from the checks).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import random
import re
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m61_stage3_ppo as m61  # noqa: E402
from m58_oracle_relabel import sha256, write_gz, read_gz, committed_sha, _lib, _env  # noqa: E402

M61_SHA256 = '2cadecdeec48659cdcd467a8d1674dc467f5f88e4ae43f1413ab17cbd1fc36f9'   # = M63's pin (db7873b3 / f0762084)
PREREGISTRATION = 'T-20261128-197'
TASK_ID, EXPERIMENT = 'M64', 'E29'
PARENTS = [48500, 48600, 48700]
M63_DIR = HERE / 'evidence' / 'm63_e28r_replicate_20261203'
M56_DIR = HERE / 'evidence' / 'm56_normal_gate_20261201'
EVIDENCE = HERE / 'evidence'
EASY, NORMAL = 1, 2
DIFF_OF_PHASE = [NORMAL, EASY] * 6
BLOCK = {48500: 86100, 48600: 87200, 48700: 93100}
USED_70500_83199 = (70500, 83199)     # brief: 70500-82299; M63's blocks reach 83199 (82200+ width 1,000)
FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [USED_70500_83199]
TORCH_SEED_OFFSET = 2_000_000
HARD_STOP_CAND, HARD_STOP_TOTAL = 1_300_000, 4_000_000
EVAL_SEEDS = list(range(42152, 42168))
CAP = 20_000
EP_SLACK = 15
LC_PHASE, LC_SEEDS = 5, list(range(42152, 42156))
CARD_NN, CARD_NE, CARD_SEED = 50, 50, 6161
CARD_WORST_PER_STATE = 2 * 120
SUPPORT_RATIO, FALSIFY_RATIO = Fraction(115, 100), Fraction(103, 100)
EASY_SUPPORT_C, EASY_SUPPORT_D = 46, 30
EASY_FALSIFY_C, EASY_FALSIFY_D = 44, 40
M63_EASY_C = {48500: 16, 48600: 16, 48700: 16}     # report only (parents' Easy numbers = M63 committed)
M63_EASY_D = {48500: 9, 48600: 4, 48700: 6}
HIT_WINDOWS = {'midboss_a1_3250': (3240, 3260), 'post_midboss_4590': (4580, 4600)}   # M62's two teacher death points
REPORT_ONLY_DEADLINE_S = int(3.0 * 3600)
SMOKE_STEPS, SMOKE_WARMUP = 2048, 1024
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CURRENT = {'difficulty': None}


def cand(p):
    return f'e29_s1nppo_of_{p}'


def parent_model(p):
    return M63_DIR / f'e28r_s3ppo_of_{p}' / 'model.pt'


def parent_sha(p):
    return committed_sha(M63_DIR, f'e28r_s3ppo_of_{p}/model.pt')


def m61_file_ok():
    return sha256(pathlib.Path(m61.__file__)) == M61_SHA256


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ pure helpers (tested)
def phase_difficulty(j):
    return DIFF_OF_PHASE[j]


def actual_torch_seed(p, j, offset=TORCH_SEED_OFFSET):
    return 100 * p + j + offset


def block_of(p):
    return (BLOCK[p], BLOCK[p] + 999)


def seed_audit():
    """Training blocks pairwise disjoint and disjoint from dev, sealed and every forbidden range (fail closed)."""
    blocks = {p: block_of(p) for p in PARENTS}
    for p, (lo, hi) in blocks.items():
        if any(not (hi < a or b < lo) for a, b in FORBIDDEN_RANGES):
            raise ValueError(f'block of {p} overlaps a forbidden range')
    ps = sorted(blocks)
    for i, x in enumerate(ps):
        for y in ps[i + 1:]:
            (l1, h1), (l2, h2) = blocks[x], blocks[y]
            if not (h1 < l2 or h2 < l1):
                raise ValueError(f'blocks {x} and {y} overlap')
    return {'training_blocks': {str(p): list(v) for p, v in blocks.items()}, 'forbidden': FORBIDDEN_RANGES}


def _ints(x):
    if isinstance(x, bool):
        return
    if isinstance(x, int):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _ints(v)
    elif isinstance(x, list):
        for v in x:
            yield from _ints(v)


def _seed_values(obj):
    """Every integer stored under a key containing 'seed' (any depth); 'per_seed' containers hold per-episode
    records (scores etc.), so they are walked, not collected."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if 'seed' in str(k).lower() and 'per_seed' not in str(k).lower():
                yield from _ints(v)
            else:
                yield from _seed_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _seed_values(v)


def evidence_seed_audit(root=EVIDENCE, blocks=None):
    """Scan every *.json / *.jsonl file under evidence/ for integers stored under seed-named keys (game_seeds_used,
    game_seeds, train seeds, ...) and report any that fall inside the M64 training blocks (must be none)."""
    blocks = blocks or {p: block_of(p) for p in PARENTS}
    hits, files, n_ints = [], 0, 0
    for q in sorted(pathlib.Path(root).rglob('*')):
        if q.suffix not in ('.json', '.jsonl') or not q.is_file():
            continue
        files += 1
        try:
            text = q.read_text()
            objs = [json.loads(text)] if q.suffix == '.json' else [json.loads(l) for l in text.splitlines() if l.strip()]
        except (ValueError, UnicodeDecodeError):
            continue
        for o in objs:
            for s in _seed_values(o):
                n_ints += 1
                for p, (lo, hi) in blocks.items():
                    if lo <= s <= hi:
                        hits.append([str(q.relative_to(root)), s, p])
    return {'files_scanned': files, 'seed_integers_scanned': n_ints, 'overlaps': hits[:50], 'n_overlaps': len(hits),
            'pass': not hits}


def clear_as_cap(rec):
    return CAP if rec['won'] else rec['alive']


def s_n(per_seed, seeds=EVAL_SEEDS):
    vals = {r['seed']: clear_as_cap(r) for r in per_seed if 'alive' in r}
    if any(s not in vals for s in seeds):
        return None
    return Fraction(sum(vals[s] for s in seeds), len(seeds))


def verdict_h64(SN_child, SN_parent, CN_child, CN_parent, CE, DE, guard, complete):
    """SN_*: {p: Fraction}; CN_*: {p: Normal clears}; CE / DE: {p: Easy clears / deaths} of the children;
    guard {'bombs', 'fatal_outward'} over all primary episodes; complete: every candidate and parent evaluation done."""
    ev = {'evaluation_complete': bool(complete), 'support_ratio': float(SUPPORT_RATIO), 'falsify_ratio': float(FALSIFY_RATIO),
          'easy_support': {'sum_C_E_min': EASY_SUPPORT_C, 'sum_D_E_max': EASY_SUPPORT_D},
          'easy_falsify': {'sum_C_E_below': EASY_FALSIFY_C, 'sum_D_E_above': EASY_FALSIFY_D}}
    sets = (SN_child, SN_parent, CN_child, CN_parent, CE, DE)
    if not complete or any(len(x) != len(PARENTS) or any(v is None for v in x.values()) for x in sets):
        return 'INDETERMINATE', dict(ev, reason='incomplete candidate or parent evaluation (infrastructure failure or '
                                                'budget stop)')
    arm_c = sum(SN_child.values(), Fraction(0)) / len(PARENTS)
    arm_p = sum(SN_parent.values(), Fraction(0)) / len(PARENTS)
    ratio = arm_c / arm_p
    better = sum(SN_child[p] > SN_parent[p] for p in PARENTS)
    scn, spn = sum(CN_child.values()), sum(CN_parent.values())
    sce, sde = sum(CE.values()), sum(DE.values())
    ev.update({'arm_mean_S_N_children': float(arm_c), 'arm_mean_S_N_parents': float(arm_p), 'S_N_ratio': float(ratio),
               'S_N_ratio_exact': f'{ratio.numerator}/{ratio.denominator}',
               'S_N_children': {str(p): float(SN_child[p]) for p in PARENTS},
               'S_N_parents': {str(p): float(SN_parent[p]) for p in PARENTS},
               'candidates_child_gt_parent': better, 'sum_C_N_children': scn, 'sum_C_N_parents': spn,
               'C_N_children': {str(p): CN_child[p] for p in PARENTS}, 'C_N_parents': {str(p): CN_parent[p] for p in PARENTS},
               'C_E': {str(p): CE[p] for p in PARENTS}, 'D_E': {str(p): DE[p] for p in PARENTS},
               'sum_C_E': sce, 'sum_D_E': sde, 'guard': guard})
    if ratio <= FALSIFY_RATIO or sce < EASY_FALSIFY_C or sde > EASY_FALSIFY_D:
        return 'FALSIFIED', ev
    if (ratio >= SUPPORT_RATIO and better >= 2 and scn >= spn and sce >= EASY_SUPPORT_C and sde <= EASY_SUPPORT_D
            and guard['bombs'] == 0 and guard['fatal_outward'] == 0):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def card_sample(diffs, alive_vul, nn=CARD_NN, ne=CARD_NE, seed=CARD_SEED):
    """M61's card sampler with the strata keyed by difficulty (Normal first, then Easy) instead of stage."""
    rng = random.Random(seed)
    pn = [i for i, (d, ok) in enumerate(zip(diffs, alive_vul)) if ok and d == NORMAL]
    pe = [i for i, (d, ok) in enumerate(zip(diffs, alive_vul)) if ok and d == EASY]
    return sorted(rng.sample(pn, min(nn, len(pn)))), sorted(rng.sample(pe, min(ne, len(pe))))


def hit_decisions(rows):
    """Decision indices of every hit in a compact eval trace (the M57 / m54.first_hit_index rule, all hits)."""
    out = []
    for r in rows:
        pre, post = r['pre'], r['post']
        if pre['alive'] and pre.get('invulnerable') is False and (post['deaths'] > pre['deaths'] or not post['alive']):
            out.append(r['action_index'])
    return out


def projection(rates, n_slots=2):
    """(d) Whole-run wall projection. rates: {'normal_dps', 'easy_dps'} training decisions/s on this machine (rate probe
    and smoke); episode wall times: Easy from M63's committed Stage 1 eval jobs scaled by this machine's Easy-rate
    ratio vs M63's probe; Normal = M56's Normal decisions per episode at the same per-decision eval speed; cards from
    M63's card jobs (max per candidate), same scaling."""
    m63_meta = json.loads((M63_DIR / 'run_meta.json').read_text())
    m63_rate = json.loads((M63_DIR / 'checks' / 'rate.json').read_text())
    scale = m63_rate['s1']['decisions_per_s'] / rates['easy_dps']
    e1 = [j for j in m63_meta['jobs'] if '_eval_s1_' in j.get('job', '') and j.get('wall_s') and j.get('frames')]
    s_per_frame = math.fsum(j['wall_s'] for j in e1) / math.fsum(j['frames'] for j in e1) * scale
    easy_ep = s_per_frame * mean(j['frames'] for j in e1)
    m56 = json.loads((M56_DIR / 'result.json').read_text())
    normal_frames = max(v['mean_alive'] for v in m56['policies'].values())
    normal_ep = s_per_frame * normal_frames * 1.25        # 25% allowance: denser bullets per Normal decision
    card = {}
    for j in m63_meta['jobs']:
        if j.get('job', '').startswith('card_') and j.get('wall_s'):
            card[j['candidate']] = card.get(j['candidate'], 0.0) + j['wall_s']
    card_s = max(card.values()) * scale
    n_n = sum(m61.phase_total(j) for j in range(m61.N_PHASES) if phase_difficulty(j) == NORMAL)
    n_e = sum(m61.phase_total(j) for j in range(m61.N_PHASES) if phase_difficulty(j) == EASY)
    train = n_n / rates['normal_dps'] + n_e / rates['easy_dps'] + m61.N_PHASES * 6.0
    per = {'train': train, 'eval_normal_child': 16 * normal_ep, 'eval_easy_child': 16 * easy_ep,
           'eval_normal_parent': 16 * normal_ep, 'lc_normal': len(LC_SEEDS) * normal_ep, 'card': card_s}
    cpu = len(PARENTS) * math.fsum(per.values())
    chain = train * math.ceil(len(PARENTS) / n_slots)
    primary = len(PARENTS) * (per['train'] + per['eval_normal_child'] + per['eval_easy_child'] + per['eval_normal_parent'])
    wall = max(cpu / n_slots, chain)
    return {'per_candidate_s': per, 'cpu_s': cpu, 'chain_s': chain, 'projected_wall_s': wall,
            'projected_wall_s_primary_only': max(primary / n_slots, chain), 'limit_s': m61.WALL_LIMIT_S,
            'within_limit': wall <= m61.WALL_LIMIT_S, 'scale_vs_m63_easy_probe': scale,
            'inputs': {'rates': rates, 'eval_s_per_frame': s_per_frame, 'easy_episode_s': easy_ep,
                       'normal_episode_s': normal_ep, 'normal_frames_assumed': normal_frames,
                       'normal_frames_source': 'max mean_alive over M56 Normal policies'},
            'cut_before_preregistration': ['mechanism replay', 'mask-off']}


# ------------------------------------------------------------------ patching M61 (every process)
def _cfg(a, stage, cap):
    """Replaces m61._cfg (difficulty hard-coded 1): same EnvConfig with the phase's difficulty passed explicitly."""
    from native_rl.env import EnvConfig, REWARD_PRESETS
    d = CURRENT['difficulty']
    if stage != 1 or d not in (EASY, NORMAL):
        raise RuntimeError(f'M64 trains on Stage 1 only with an explicit difficulty (stage {stage}, difficulty {d})')
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=d,
                     practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])


def apply():
    if not m61_file_ok():
        raise SystemExit('m61_stage3_ppo.py differs from the pinned M61 driver (sha256) -- refusing to run')
    m61.BLOCK = dict(BLOCK)
    m61.FORBIDDEN_RANGES = list(FORBIDDEN_RANGES)
    m61.STAGE_OF_PHASE = [1] * m61.N_PHASES
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.cand = cand
    m61.parent_model = parent_model
    m61.parent_sha = parent_sha
    m61._cfg = _cfg
    m61.ME = list(ME)
    m61.HARD_STOP_CAND, m61.HARD_STOP_TOTAL = HARD_STOP_CAND, HARD_STOP_TOTAL


def install_seed_offset(cdir, phase):
    """M63's wrapper around native_rl.torch_ppo.train: seed -> seed + 2,000,000; the actual seed is logged."""
    from native_rl import torch_ppo
    orig = torch_ppo.train

    def train(cfg, **kw):
        s = int(kw['seed']) + TORCH_SEED_OFFSET
        pathlib.Path(cdir).mkdir(parents=True, exist_ok=True)
        with open(pathlib.Path(cdir) / 'torch_seeds.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'phase': phase, 'm61_formula_seed': int(kw['seed']), 'offset': TORCH_SEED_OFFSET,
                                'torch_seed': s, 'difficulty': CURRENT['difficulty'],
                                'cfg_difficulty': int(cfg.difficulty)}, sort_keys=True) + '\n')
        if int(cfg.difficulty) != CURRENT['difficulty'] or int(cfg.stage_id) != 1:
            raise RuntimeError('training EnvConfig difficulty / stage mismatch')
        return orig(cfg, **dict(kw, seed=s))
    torch_ppo.train = train


def install_difficulty_check(cdir, phase, d):
    """M56 method in the training process: State.difficulty (pre-step snapshot env.prev[0]) == d at every reset and
    every pre-step state, else fail closed; per-phase log written just before the child's os._exit."""
    m61._install()                                   # TSKILL3 env first (it refuses an already patched TaiseiEnv)
    from native_rl import torch_ppo
    base = torch_ppo.TaiseiEnv
    st = {'phase': phase, 'configured_difficulty': d, 'resets': 0, 'pre_step_states_checked': 0, 'reported': set(),
          'stage_ids': set()}

    class DifficultyCheckEnv(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            s0 = self.prev[0]
            st['resets'] += 1
            st['reported'].add(int(s0.difficulty))
            st['stage_ids'].add(int(s0.stage_id))
            if int(s0.difficulty) != d or int(s0.stage_id) != 1:
                raise RuntimeError(f'simulator reports difficulty {s0.difficulty} stage {s0.stage_id}, configured {d}')
            return out

        def step(self, action):
            s0 = self.prev[0]
            if int(s0.difficulty) != d:
                raise RuntimeError('reported difficulty changed during training')
            st['pre_step_states_checked'] += 1
            st['reported'].add(int(s0.difficulty))
            return super().step(action)
    torch_ppo.TaiseiEnv = DifficultyCheckEnv
    orig_exit = os._exit

    def _exit(code):
        out = pathlib.Path(cdir) / 'difficulty'
        out.mkdir(parents=True, exist_ok=True)
        rec = dict(st, reported=sorted(st['reported']), stage_ids=sorted(st['stage_ids']),
                   field='taisei_ffi.State.difficulty (pre-step snapshot env.prev[0])')
        (out / f'phase{phase}.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
        orig_exit(code)
    os._exit = _exit


# ------------------------------------------------------------------ children
def cmd_phase_child(argv):
    cdir = argv[argv.index('--cdir') + 1]
    j = int(argv[argv.index('--phase') + 1])
    d = phase_difficulty(j)
    CURRENT['difficulty'] = d
    install_difficulty_check(cdir, j, d)
    install_seed_offset(cdir, j)
    return m61.main(argv)


def cmd_episode_d(a):
    """Evaluation episode: m54.cmd_episode (the M54 / M61 / M63 child) with the EnvConfig difficulty 1 -> D (M56
    method; fails closed on any other config) and M56's read-only difficulty observer."""
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    d = int(a.difficulty)
    if d not in (EASY, NORMAL):
        sys.exit('--difficulty must be 1 or 2')
    if a.seed in m61.SEALED or a.seed not in EVAL_SEEDS or a.cap != CAP or a.stage != 1:
        sys.exit('development evaluation seeds 42152-42167, Stage 1, 20k only')
    prefix = pathlib.Path(a.out_prefix)
    m54._install()
    from native_rl import torch_ppo
    from native_rl import env as nenv
    holder = {}
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, d, holder)
    real = nenv.EnvConfig

    def cfg_factory(*args, **kw):
        if kw.get('difficulty') != EASY or kw.get('stage_id') != 1:
            raise RuntimeError('unexpected evaluation EnvConfig')
        kw['difficulty'] = d
        return real(*args, **kw)
    nenv.EnvConfig = cfg_factory
    orig_exit = os._exit

    def _exit(code):
        m56._stamp_report(prefix, d)
        orig_exit(code)
    os._exit = _exit
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=a.model,
                            model_sha256=a.model_sha256, stage=1, seed=a.seed, cap=a.cap, out_prefix=str(prefix),
                            stop_after=a.stop_after)
    return m54.cmd_episode(ns)


def cmd_card_label_d(a):
    """e13b lazy-query label job on one training rollout episode with its difficulty (Stage 1, 20k training cap).
    The replay checks every logged step digest, so a wrong difficulty fails closed."""
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    d = int(a.difficulty)
    if d not in (EASY, NORMAL):
        sys.exit('--difficulty must be 1 or 2')
    ol.TASK = dict(ol.TASK, stage_id=1, difficulty=d, max_frames=CAP)
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


# ------------------------------------------------------------------ orchestration
def _episode_cmd(a, model, sha, d, seed, prefix, stop_after=None):
    c = ME + ['episode-d', *_lib(a), '--model', str(model), '--model-sha256', sha, '--stage', '1', '--seed', str(seed),
              '--cap', str(CAP), '--difficulty', str(d), '--out-prefix', str(prefix)]
    if stop_after:
        c += ['--stop-after', str(stop_after)]
    return c


def _eval_job(a, bud, name, model, sha, d, seed, outdir, prio, deadline=None):
    """One evaluation episode; the budget is reserved only once a process slot is held."""
    import m58_oracle_relabel as m58
    job = f'{name}_{outdir.name}_{seed}'
    if deadline is not None and time.time() > deadline:
        bud.note({'job': job, 'candidate': name, 'skipped': 'report_only_wall_deadline'})
        return
    worst = CAP + EP_SLACK
    m61.SLOTS.acquire(prio)
    try:
        if not bud.reserve(name, worst):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return
        outdir.mkdir(parents=True, exist_ok=True)
        prefix = outdir / f's1_{seed}'
        rc, wall = m58._run(_episode_cmd(a, model, sha, d, seed, prefix), str(prefix) + '.stderr.txt',
                            timeout=m61.JOB_TIMEOUT_S)
    finally:
        m61.SLOTS.release()
    ok = rc == 0 and pathlib.Path(str(prefix) + '.difficulty.json').exists()
    rep = read_gz(str(prefix) + '.report.jsonl.gz')[0] if ok else None
    if ok:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for suf in ('trace.jsonl.gz', 'report.jsonl.gz', 'obs.jsonl.gz', 'lasers.jsonl.gz', 'difficulty.json'):
            pathlib.Path(f'{prefix}.{suf}').unlink(missing_ok=True)
    bud.settle(name, worst, rep['frames'] if rep else worst,
               {'job': job, 'candidate': name, 'difficulty': d, 'rc': rc, 'wall_s': wall,
                'frames': rep['frames'] if rep else None})


def _train_chain(a, bud, out, p):
    name, cdir = cand(p), out / cand(p)
    work = pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(m61.N_PHASES):
        worst = m61.phase_total(j)
        job = f'{name}_phase{j}'
        if not bud.reserve(name, worst):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return False
        rc, wall = m61._run(m61._phase_cmd(a, p, j, work, cdir), str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        bud.settle(name, worst, worst, {'job': job, 'candidate': name, 'difficulty': phase_difficulty(j), 'rc': rc,
                                        'wall_s': wall, 'decisions': worst})
        if not ok:
            return False
    return True


def _primary_child(a, bud, out, p):
    if not _train_chain(a, bud, out, p):
        return
    name, cdir = cand(p), out / cand(p)
    model = cdir / 'model.pt'
    sha = sha256(model)
    ts = [threading.Thread(target=_eval_job, args=(a, bud, name, model, sha, d, s, cdir / sub, 1))
          for d, sub in ((NORMAL, 'eval_s1n'), (EASY, 'eval_s1')) for s in EVAL_SEEDS]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def _primary_parent(a, bud, out, p):
    name = f'parent_{p}'
    model = parent_model(p)
    sha = parent_sha(p)
    if sha256(model) != sha:
        bud.note({'job': name, 'candidate': name, 'skipped': 'parent sha256 mismatch'})
        return
    ts = [threading.Thread(target=_eval_job, args=(a, bud, name, model, sha, NORMAL, s,
                                                   out / 'parents' / f'e28r_{p}' / 'eval_s1n', 2))
          for s in EVAL_SEEDS]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def _report_only(a, bud, out, p, deadline):
    name, cdir = cand(p), out / cand(p)
    lcm = cdir / f'lc_phase{LC_PHASE}.pt'
    if lcm.exists():
        sha = sha256(lcm)
        ts = [threading.Thread(target=_eval_job, args=(a, bud, name, lcm, sha, NORMAL, s, cdir / f'lc_phase{LC_PHASE}',
                                                       3, deadline)) for s in LC_SEEDS]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if (cdir / 'phases.jsonl').exists() and len((cdir / 'phases.jsonl').read_text().splitlines()) == m61.N_PHASES:
        _card_jobs(a, bud, name, cdir, deadline)


def rollout_flat(cdir):
    out = []
    for j in range(m61.N_PHASES):
        out += [(j, r) for r in read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')]
    return out


def _card_jobs(a, bud, name, cdir, deadline):
    """M61's card jobs with difficulty strata and the difficulty passed to the label child."""
    from concurrent.futures import ThreadPoolExecutor
    import m58_oracle_relabel as m58
    flat = rollout_flat(cdir)
    sn, se = card_sample([phase_difficulty(j) for j, _ in flat], [r['alive'] and not r['invulnerable'] for _, r in flat])
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    (cd / 'sample.json').write_text(json.dumps({'normal': sn, 'easy': se}) + '\n')
    by = {}
    for g in sn + se:
        j, r = flat[g]
        by.setdefault((j, r['ep']), []).append((r['k'], g))
    rows_by = {}
    for j, r in flat:
        if (j, r['ep']) in by:
            rows_by.setdefault((j, r['ep']), []).append(r)

    def one(item):
        (j, ep), ks = item
        job = f'card_{name}_phase{j}_{ep}'
        if time.time() > deadline:
            bud.note({'job': job, 'candidate': name, 'skipped': 'report_only_wall_deadline'})
            return
        rows = rows_by[(j, ep)]
        upto = max(k for k, _ in ks) + 1
        worst = upto + len(ks) * CARD_WORST_PER_STATE
        m61.SLOTS.acquire(4)
        try:
            if not bud.reserve(name, worst):
                bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
                return
            rp, tf, lp = (cd / f'phase{j}_{ep}.replay.jsonl.gz', cd / f'phase{j}_{ep}.targets.json',
                          cd / f'phase{j}_{ep}.labels.jsonl.gz')
            write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after']} for r in rows[:upto]])
            tf.write_text(json.dumps({str(k): {'query': [flat[g][1]['v31']]} for k, g in ks}))
            cmd = ME + ['card-label-d', *_lib(a), '--difficulty', str(phase_difficulty(j)), '--seed', str(ep),
                        '--replay', str(rp), '--targets', str(tf), '--out', str(lp)]
            rc, wall = m58._run(cmd, str(cd / f'phase{j}_{ep}.stderr.txt'), env=_env(a.nothreads_shim),
                                timeout=m61.JOB_TIMEOUT_S)
        finally:
            m61.SLOTS.release()
        ok = rc == 0 and lp.exists()
        used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        if ok:
            (cd / f'phase{j}_{ep}.stderr.txt').unlink()
        else:
            lp.unlink(missing_ok=True)
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(one, sorted(by.items())))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    if not chk['all_pass']:
        sys.exit('checks did not pass')
    for p in PARENTS:
        ok, _ = m61.rebuild_ok(a.work_dir, p)
        if not ok:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    rate = json.loads((out / 'checks' / 'rate.json').read_text())
    if not rate['projection']['within_limit']:
        sys.exit('wall-time projection exceeds 3.5 h')
    m61.SLOTS = m61.Slots(a.nproc)
    meta = {'charged': {}, 'reserved': {}, 'jobs': [], 'checks_decisions': chk['decisions_total'],
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'nproc': a.nproc,
            'provenance': {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
                           'python': sys.version.split()[0], 'm61_driver_sha256': M61_SHA256}}
    import torch
    meta['provenance']['torch'] = torch.__version__
    bud = m61.Budget(meta, out / 'run_meta.json')
    t0 = time.time()
    ths = [threading.Thread(target=_primary_child, args=(a, bud, out, p)) for p in PARENTS]
    ths += [threading.Thread(target=_primary_parent, args=(a, bud, out, p)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['primary_finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    bud._write()
    deadline = t0 + REPORT_ONLY_DEADLINE_S
    rs = [threading.Thread(target=_report_only, args=(a, bud, out, p, deadline)) for p in PARENTS]
    for t in rs:
        t.start()
    for t in rs:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t0, 1)
    bud._write()
    return finalize(out)


def cmd_resume(a):
    """Resume after an infrastructure interruption (added after the preregistration; orchestration only, as M61's
    resume-report): the session container restarted during the primary evaluation (all training finished). Jobs in
    flight are charged their reserved worst case; their partial files are removed; then every missing primary
    evaluation episode runs through the unchanged _eval_job (deterministic: a rerun is the episode it would have
    been), then the report-only jobs under the original rules (deadline = original run start + 3.0 h), then finalize."""
    import calendar
    out = pathlib.Path(a.out_dir)
    meta = json.loads((out / 'run_meta.json').read_text())
    meta.setdefault('interruptions', []).append(
        {'detected_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         'what': 'session container restarted during the primary evaluation; run parent and children killed',
         'reserved_charged_as_used': dict(meta['reserved'])})
    for k, v in meta['reserved'].items():
        meta['charged'][k] = meta['charged'].get(k, 0) + v
    meta['reserved'] = {}
    m61.SLOTS = m61.Slots(a.nproc)
    bud = m61.Budget(meta, out / 'run_meta.json')
    removed = []
    for d in list(out.glob('e29_*/eval_s1*')) + list(out.glob('parents/*/eval_s1n')):
        for q in d.glob('*.stderr.txt'):
            stem = q.name[:-len('.stderr.txt')]
            if not (d / f'{stem}.difficulty.json').exists():
                for r in d.glob(stem + '.*'):
                    removed.append(str(r.relative_to(out)))
                    r.unlink()
    meta['interruptions'][-1]['partial_files_removed'] = removed
    bud._write()
    t_start = calendar.timegm(time.strptime(meta['started_utc'], '%Y-%m-%dT%H:%M:%SZ'))

    def missing(d):
        return [s for s in EVAL_SEEDS if not (d / f's1_{s}.difficulty.json').exists()]
    ts = []
    for p in PARENTS:
        name, cdir = cand(p), out / cand(p)
        if (cdir / 'model.pt').exists() and len((cdir / 'phases.jsonl').read_text().splitlines()) == m61.N_PHASES:
            model = cdir / 'model.pt'
            sha = sha256(model)
            for dd, sub in ((NORMAL, 'eval_s1n'), (EASY, 'eval_s1')):
                ts += [threading.Thread(target=_eval_job, args=(a, bud, name, model, sha, dd, s, cdir / sub, 1))
                       for s in missing(cdir / sub)]
        pdir = out / 'parents' / f'e28r_{p}' / 'eval_s1n'
        ts += [threading.Thread(target=_eval_job, args=(a, bud, f'parent_{p}', parent_model(p), parent_sha(p), NORMAL,
                                                        s, pdir, 2)) for s in missing(pdir)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    meta['primary_finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    bud._write()
    deadline = t_start + REPORT_ONLY_DEADLINE_S
    rs = [threading.Thread(target=_report_only, args=(a, bud, out, p, deadline)) for p in PARENTS]
    for t in rs:
        t.start()
    for t in rs:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t_start, 1)
    meta['wall_s_note'] = 'run start to resume end, interruption included'
    bud._write()
    return finalize(out)


# ------------------------------------------------------------------ aggregation
def _episodes(d, seeds=EVAL_SEEDS, difficulty=None):
    import m54_stage3_curriculum as m54
    if not d.exists():
        return {'complete': False}
    e = m54._episodes(d, 1, seeds)
    diffs, hits = {}, {}
    for r in e['per_seed']:
        if 'alive' not in r:
            continue
        pre = d / f's1_{r["seed"]}'
        dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
        diffs[str(r['seed'])] = dj['reported_difficulty_values']
        hits[str(r['seed'])] = hit_decisions(read_gz(f'{pre}.trace.jsonl.gz'))
        r['hit_decisions'] = hits[str(r['seed'])]
    ok_diff = all(v == [difficulty] for v in diffs.values()) if difficulty else None
    if difficulty and not ok_diff:
        e['complete'] = False
    e['reported_difficulty_ok'] = ok_diff
    e['S'] = float(s_n(e['per_seed'], seeds)) if e['complete'] else None
    e['clear_as_cap_mean'] = e['S']
    e['window_hits'] = {k: sum(any(lo <= h <= hi for h in v) for v in hits.values()) for k, (lo, hi) in HIT_WINDOWS.items()}
    e['passed_window'] = {k: sum(bool(r['frames'] > hi and not any(lo <= h <= hi for h in r['hit_decisions']))
                                 for r in e['per_seed'] if 'alive' in r)
                          for k, (lo, hi) in HIT_WINDOWS.items()}
    e['window_note'] = ('report only: decision windows of the v3-m3 teacher\'s Normal death points (M62); passed = the '
                        'episode ran beyond the window without a hit inside it')
    return e


def _rollout_by_difficulty(cdir):
    flat = rollout_flat(cdir)
    out = {}
    for d in (NORMAL, EASY):
        rows = [r for j, r in flat if phase_difficulty(j) == d]
        vul = [r for r in rows if r['alive'] and not r['invulnerable']]
        deaths = sum(r['post_deaths'] > r['pre_deaths'] for r in rows)
        out[{NORMAL: 'normal', EASY: 'easy'}[d]] = {
            'states': len(rows), 'episodes': len({(r['ep']) for r in rows}), 'deaths': deaths,
            'executed_equals_v3m3_label_share': (sum(r['move'] == r['v31'] for r in rows) / len(rows)) if rows else None,
            'executed_equals_v3m3_label_share_vulnerable': (sum(r['move'] == r['v31'] for r in vul) / len(vul)) if vul else None,
            'note': 'rollout actions are sampled (PPO), not the deterministic policy'}
    return out


def _train_by_difficulty(cdir):
    rows = [json.loads(l) for l in (cdir / 'train.jsonl').read_text().splitlines()]
    out = {}
    for d in (NORMAL, EASY):
        ppo = [r for r in rows if not r.get('critic_only') and phase_difficulty(r['phase']) == d]
        ep = [x for r in ppo for x in (r.get('finished_episode_alive_frames') or [])]
        acc = [(r.get('aux') or {}).get('accuracy') for r in ppo]
        acc = [x for x in acc if x is not None]
        cf = [(r.get('grad_telemetry') or {}).get('clip_factor_mean') for r in ppo]
        cf = [x for x in cf if x is not None]
        pg = [(r.get('after_update') or {}).get('pg_surrogate_grad_norm_preclip') for r in ppo]
        pg = [x for x in pg if x is not None]
        ax = [(r.get('after_update') or {}).get('aux_ce_grad_norm_preclip_mean') for r in ppo]
        ax = [x for x in ax if x is not None]
        out[{NORMAL: 'normal', EASY: 'easy'}[d]] = {
            'ppo_updates': len(ppo), 'finished_episodes': len(ep), 'mean_finished_episode_alive': mean(ep),
            'aux_accuracy_mean': mean(acc), 'clip_factor_mean': mean(cf), 'pg_grad_norm_preclip_mean': mean(pg),
            'aux_grad_norm_preclip_mean': mean(ax)}
    warm = [r for r in rows if r.get('critic_only')]
    out['warmup_phase0_difficulty'] = 'normal'
    out['warmup_updates'] = len(warm)
    return out


def _card(cdir, p):
    import numpy as np
    flat = rollout_flat(cdir)
    labs = [np.load(cdir / 'labels' / f'phase{j}.npz') for j in range(m61.N_PHASES)]
    lab = np.concatenate([l['v31'] for l in labs]).astype(int)
    top2 = np.concatenate([l['top2'] for l in labs])
    col = np.concatenate([l['collapsed_17'] for l in labs])
    if len(flat) != len(lab) or any(r['v31'] != lab[g] for g, (_, r) in enumerate(flat)):
        raise RuntimeError('labels / step logs disagree')
    dif = [phase_difficulty(j) for j, _ in flat]
    sample, card_dec, missing = {'normal': [], 'easy': []}, 0, 0
    cd = cdir / 'card_sample'
    if (cd / 'sample.json').exists():
        smp = json.loads((cd / 'sample.json').read_text())
        sn, se = card_sample(dif, [r['alive'] and not r['invulnerable'] for _, r in flat])
        if smp != {'normal': sn, 'easy': se}:
            raise RuntimeError('card sample does not reproduce')
        gidx = {(j, r['ep'], r['k']): g for g, (j, r) in enumerate(flat)}
        stratum = {g: 'normal' for g in sn} | {g: 'easy' for g in se}
        for j, ep in sorted({(flat[g][0], flat[g][1]['ep']) for g in sn + se}):
            lp = cd / f'phase{j}_{ep}.labels.jsonl.gz'
            if not lp.exists():
                missing += 1
                continue
            card_dec += len(read_gz(cd / f'phase{j}_{ep}.replay.jsonl.gz'))
            for r in read_gz(lp):
                g = gidx[(j, ep, r['k'])]
                sample[stratum[g]].append({'label': int(lab[g]), 'q': r['query']})
                card_dec += r['frames']

    def fatal(rows):
        den = [r for r in rows if r['q']['nonempty']]
        x = sum(not r['q']['alive'][str(r['label'])] for r in den)
        return {'sampled': len(rows), 'nonempty_safe_set': len(den), 'fatal': x, 'rate': x / len(den) if den else None}
    hist = np.bincount(lab, minlength=18).tolist()
    n = len(lab)
    phases = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()]
    card = {
        'name': f'{cdir.name}_rollouts_and_aux_buffer', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'files': ['steps/', 'labels/', 'train.jsonl', 'phases.jsonl', 'telemetry/', 'difficulty/', 'torch_seeds.jsonl'],
        'features_saved': False,
        'features_note': 'TSKILL3 v1 features are reproducible by replaying steps/ (digests logged; difficulty = '
                         'Normal on even phase indices, Easy on odd ones); not saved',
        'source_policy': f'E28r child {p} (M63; TSKILL3 v1, 612 inputs) -> E29 anchored-PPO student; on-policy PPO '
                         'rollouts (sampled actions, wall mask on, skills NONE), critic warm-up 25,088 (Stage 1 '
                         'Normal) then 12 x 25,088 decisions, Stage 1 difficulties Normal, Easy, Normal, ...',
        'source_checkpoint_sha256': parent_sha(p),
        'labels': 'aux label = teacher v3-m3 (risk_aware_scores_geom margin 3; m58.v3m3) on the pre-step snapshot of '
                  'every rollout state, both difficulties (stored in the M61 field name "v31"; on Stage 1 v3.1 = '
                  'v3-m3, M49)',
        'aux_buffer': {'cap': m61.BUFFER_CAP, 'initial': 'the lineage M54 aggregate (150,000 Easy states incl. Stage '
                       '3; rebuilt by replay, committed aggregate labels)',
                       'final_composition_before_last_phase_states': phases[-1]['aux_buffer'] if phases else None,
                       'note': 'FIFO: after the run the buffer holds the most recent 200,000 states'},
        'game_seeds': {'train': sorted({r['ep'] for _, r in flat}),
                       'train_normal': sorted({r['ep'] for j, r in flat if phase_difficulty(j) == NORMAL}),
                       'train_easy': sorted({r['ep'] for j, r in flat if phase_difficulty(j) == EASY}),
                       'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({(j, r['ep']) for j, r in flat}), 'states': n,
        'states_by_difficulty': {'normal': dif.count(NORMAL), 'easy': dif.count(EASY)},
        'action_histogram_v3m3_labels': hist, 'stay_share_v3m3_labels': (hist[0] + hist[9]) / n,
        'executed_equals_label_share': sum(r['move'] == r['v31'] for _, r in flat) / n,
        'labels_mask_invalid': sum(not r['label_mask_valid'] for _, r in flat),
        'share_within_120_before_a_death_of_the_rollout_policy': m61._pre_death_share(flat),
        'near_tie_share_top2_margin_lt_1': float(np.mean(top2 < 1)),
        'teacher_near_tie_gap_lt_1_collapsed_17': float(np.mean(col < 1.0)),
        'teacher_near_tie_gap_lt_0.01_collapsed_17': float(np.mean(col < 0.01)),
        'near_tie_note': 'QA-12: collapsed fields drop the duplicate stay (action 9); v3-m3 scores',
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'label_jobs_missing': missing,
            'normal': fatal(sample['normal']), 'easy': fatal(sample['easy']),
            'sampling': f'50 Normal + 50 Easy uniform pre-step-alive vulnerable rollout states, seed {CARD_SEED}; '
                        'e13b_bestof_relabel.py lazy query of the v3-m3 label + non-empty safe-set scan (H = 120, '
                        'K_HOLD = 8, continuations {E2 teacher, E13 ORACLE-48500 student}), the state\'s difficulty, '
                        'Stage 1, 20k cap'},
        'known_defects': [
            'v3-m3 extrapolates bullets linearly; lasers scored as points (no lasers on Stage 1).',
            'Rollout actions are sampled (PPO), so the states are on-policy for the stochastic policy, not the '
            'deterministic evaluation policy.',
            'A phase boundary ends the running episode (the remainder is never played).',
            'Non-alive (respawn) and invulnerable states are labelled and trained on (as E8-E28).',
            'The aux buffer mixes Easy (M54 aggregate, odd phases) and Normal (even phases) states.'],
    }
    return card, card_dec


def _m56_teacher():
    pol = json.loads((M56_DIR / 'result.json').read_text())['policies']['v3m3']
    per = []
    for s in EVAL_SEEDS:
        rep = read_gz(M56_DIR / 'eval' / 'v3m3' / f'eval_{s}.report.jsonl.gz')[0]
        per.append({'seed': s, 'won': bool(rep.get('won')), 'alive': rep['alive_frames'], 'deaths': rep['deaths']})
    return {'source': 'M56 committed v3-m3 Normal reports (evidence/m56_normal_gate_20261201/eval/v3m3)',
            'clears_m56': pol['clears'], 'deaths_m56': pol['deaths'],
            'won': sum(r['won'] for r in per), 'deaths': sum(r['deaths'] for r in per),
            'S_N_recomputed': float(s_n(per)), 'S_N_m56_clear_as_cap_mean': pol['clear_as_cap_mean']}


def aggregate(out):
    out = pathlib.Path(out)
    run = json.loads((out / 'run_meta.json').read_text())
    m63res = json.loads((M63_DIR / 'result.json').read_text())
    res = {'schema': 'm64_e29_normal_ppo_v1', 'brief_task': TASK_ID, 'experiment': EXPERIMENT,
           'preregistration': PREREGISTRATION, 'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0,
           'difficulty_of_phase': DIFF_OF_PHASE, 'training_seed_blocks': {str(p): BLOCK[p] for p in PARENTS},
           'torch_seed_offset': TORCH_SEED_OFFSET, 'm61_driver_sha256': M61_SHA256, 'candidates': {}, 'parents': {},
           'run_meta': run}
    SNc, SNp, CNc, CNp, CE, DE = {}, {}, {}, {}, {}, {}
    guard = {'bombs': 0, 'fatal_outward': 0}
    complete, total = True, 0
    for p in PARENTS:
        pdir = out / 'parents' / f'e28r_{p}'
        pe = _episodes(pdir / 'eval_s1n', difficulty=NORMAL)
        pname = f'parent_{p}'
        pc = {'model': str(parent_model(p).relative_to(ROOT)), 'model_sha256': parent_sha(p), 'eval_normal': pe,
              'easy_m63_report_only': {'C': M63_EASY_C[p], 'D': M63_EASY_D[p]},
              'decisions_charged': run['charged'].get(pname, 0)}
        if pe['complete']:
            SNp[p], CNp[p] = s_n(pe['per_seed']), pe['clears']
            guard['bombs'] += pe['bombs']
            guard['fatal_outward'] += pe['fatal_outward'] or 0
        else:
            complete = False
        total += pc['decisions_charged']
        res['parents'][pname] = pc
        name, cdir = cand(p), out / cand(p)
        c = {'parent': p, 'parent_sha256': parent_sha(p)}
        ok = (cdir / 'model.pt').exists() and (cdir / 'phases.jsonl').exists() and len(
            (cdir / 'phases.jsonl').read_text().splitlines()) == m61.N_PHASES
        if (cdir / 'train.jsonl').exists():
            c['training'] = m61._train_summary(cdir)
            c['training'].pop('training_rollout_episodes_by_stage', None)
            c['training_by_difficulty'] = _train_by_difficulty(cdir)
            dd = {}
            for j in range(m61.N_PHASES):
                q = cdir / 'difficulty' / f'phase{j}.json'
                dd[str(j)] = json.loads(q.read_text()) if q.exists() else None
            c['training_difficulty_check'] = dd
            ok = ok and all(v is not None and v['reported'] == [phase_difficulty(int(j))] and v['stage_ids'] == [1]
                            for j, v in dd.items())
        if ok:
            c['model_sha256'] = sha256(cdir / 'model.pt')
            en = _episodes(cdir / 'eval_s1n', difficulty=NORMAL)
            ee = _episodes(cdir / 'eval_s1', difficulty=EASY)
            c['eval_normal'], c['eval_easy'] = en, ee
            if en['complete'] and ee['complete']:
                SNc[p], CNc[p] = s_n(en['per_seed']), en['clears']
                CE[p], DE[p] = ee['clears'], ee['deaths']
                for e in (en, ee):
                    guard['bombs'] += e['bombs']
                    guard['fatal_outward'] += e['fatal_outward'] or 0
                c.update(S_N=float(SNc[p]), C_N=CNc[p], D_N=en['deaths'], C_E=CE[p], D_E=DE[p],
                         S_E=ee['S'])
                if pe['complete']:
                    ps = {r['seed']: r for r in pe['per_seed']}
                    c['per_seed_normal_report_only'] = [
                        {'seed': r['seed'], 'child_S': clear_as_cap(r), 'parent_S': clear_as_cap(ps[r['seed']]),
                         'child_first_hit': r['first_hit_decision'], 'parent_first_hit': ps[r['seed']]['first_hit_decision'],
                         'child_hits': r['hit_decisions'], 'parent_hits': ps[r['seed']]['hit_decisions']}
                        for r in en['per_seed']]
                    c['child_longer_than_parent_normal_seeds'] = sum(clear_as_cap(r) > clear_as_cap(ps[r['seed']])
                                                                     for r in en['per_seed'])
            else:
                ok = False
            lcd = cdir / f'lc_phase{LC_PHASE}'
            if lcd.exists() and all(pathlib.Path(lcd / f's1_{s}.difficulty.json').exists() for s in LC_SEEDS):
                lc = _episodes(lcd, LC_SEEDS, difficulty=NORMAL)
                fin = {r['seed']: clear_as_cap(r) for r in en.get('per_seed', []) if 'alive' in r}
                par = {r['seed']: clear_as_cap(r) for r in pe.get('per_seed', []) if 'alive' in r}
                c['learning_curve_report_only'] = {
                    'after_phase_index': LC_PHASE, 'seeds': LC_SEEDS, 'S_N_after_phase5': lc['S'],
                    'per_seed': {str(r['seed']): clear_as_cap(r) for r in lc['per_seed'] if 'alive' in r},
                    'deaths_after_phase5': lc['deaths'], 'clears_after_phase5': lc['clears'],
                    'final_S_N_same_seeds': mean(fin[s] for s in LC_SEEDS) if all(s in fin for s in LC_SEEDS) else None,
                    'parent_S_N_same_seeds': mean(par[s] for s in LC_SEEDS) if all(s in par for s in LC_SEEDS) else None}
            if (cdir / 'steps').exists():
                c['rollout_by_difficulty_report_only'] = _rollout_by_difficulty(cdir)
            if (cdir / 'card_sample' / 'sample.json').exists():
                card, card_dec = _card(cdir, p)
                (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                c['dataset_card'] = f'{name}/DATASET_CARD.json'
                c['card_decisions'] = card_dec
            ts = cdir / 'torch_seeds.jsonl'
            c['torch_seeds'] = [json.loads(l) for l in ts.read_text().splitlines()] if ts.exists() else None
        complete &= ok
        c['complete'] = ok
        c['decisions_charged'] = run['charged'].get(name, 0)
        total += c['decisions_charged']
        res['candidates'][name] = c
    v, ev = verdict_h64(SNc, SNp, CNc, CNp, CE, DE, guard, complete)
    m63c = {str(p): {'C_E': m63res['candidates'][f'e28r_s3ppo_of_{p}']['stage1_clears'],
                     'D_E': m63res['candidates'][f'e28r_s3ppo_of_{p}']['stage1_deaths']} for p in PARENTS}
    res.update(verdict_h64=v, verdict_h64_evidence=ev, teacher_v3m3_normal_report_only=_m56_teacher(),
               parents_easy_m63_report_only=m63c, decisions_run=total, decisions_checks=run['checks_decisions'],
               decisions_total=total + run['checks_decisions'], hard_stop_total=HARD_STOP_TOTAL,
               skipped_jobs=[j for j in run['jobs'] if 'skipped' in j],
               failed_jobs=[j for j in run['jobs'] if j.get('rc') not in (0, None)])
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + '\n')
    m61.write_manifest(out)
    print(json.dumps({'verdict_h64': res['verdict_h64'], 'evidence': res['verdict_h64_evidence']}, indent=2,
                     default=float))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    for q, t in cards.items():
        q.write_text(t)
    com = json.loads((out / 'result.json').read_text())
    same = json.loads(json.dumps(again, sort_keys=True, default=float)) == com
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict_h64': again['verdict_h64']}))
    return 0 if (same and same_cards and not bad) else 1


# ------------------------------------------------------------------ checks (before the preregistration)
def _same_gz(x, y):
    return read_gz(x) == read_gz(y)


def cmd_checks(a):
    """(a) eval-path identity: Easy 42152 for each parent through the M64 episode child (D = 1) vs M63's committed eval
    rows (trace / report / observer / lasers); v3-m3 Normal 42152 through M56's own episode child vs M56's committed
    trace + report, State.difficulty == 2 on every step; parent 48500 Normal 42152 through the M64 child, first 600
    decisions, twice: identical, State.difficulty == 2, enemy-bullet counts differ from the Easy check (M56 c4);
    (b) aux-buffer rebuild of all three lineages with M61's unchanged rebuild child (needed by the run);
    (c) 2,048-decision smoke from parent 48500 (seeds 47900+): process 0 = Normal, 1,024 critic warm-up + 1,024 PPO,
    fresh Adam; process 1 = Easy, 2,048 PPO, Adam restored; run twice -> identical step / train logs, final model;
    reported difficulty 2 / 1; (e) seed audit: training blocks vs every forbidden range and every seed stored in the
    evidence."""
    import m58_oracle_relabel as m58
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work_dir)
    m61.SLOTS = m61.Slots(a.nproc)
    res = {'task': TASK_ID, 'decisions': {}, 'seed_audit': seed_audit(), 'evidence_seed_audit': evidence_seed_audit()}
    jobs = [('easy', p) for p in PARENTS] + [('teacher', None), ('normal600', 'A'), ('normal600', 'B')]
    jobs += [('rebuild', (p, it)) for p in PARENTS for it in range(m61.M54_ITERS)]

    def one(job):
        kind, x = job
        if kind == 'easy':
            pre = out / f'evalpath_{x}_easy_42152'
            rc, wall = m61._run(_episode_cmd(a, parent_model(x), parent_sha(x), EASY, 42152, pre), str(pre) + '.stderr.txt')
            ref = M63_DIR / f'e28r_s3ppo_of_{x}' / 'eval_s1'
            r = {'rc': rc, 'wall_s': wall}
            if rc == 0:
                same = {k: _same_gz(f'{pre}.{k}.jsonl.gz', ref / f's1_42152.{k}.jsonl.gz')
                        for k in ('trace', 'report', 'obs', 'lasers')}
                rep = read_gz(f'{pre}.report.jsonl.gz')[0]
                dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
                r.update(identical_vs_m63=same, frames=rep['frames'], won=rep.get('won'), deaths=rep['deaths'],
                         reported_difficulty=dj['reported_difficulty_values'])
                r['pass'] = bool(all(same.values()) and dj['reported_difficulty_values'] == [EASY])
                pathlib.Path(str(pre) + '.stderr.txt').unlink()
                pathlib.Path(str(pre) + '.tsr').unlink(missing_ok=True)
            else:
                r['pass'] = False
            return f'evalpath_{x}_easy', r
        if kind == 'teacher':
            pre = out / 'teacher_v3m3_normal_42152'
            cmd = [sys.executable, str(HERE / 'm56_normal_gate.py'), 'episode', *_lib(a), '--policy', 'v3m3',
                   '--difficulty', '2', '--seed', '42152', '--max-frames', str(CAP), '--out-prefix', str(pre),
                   '--work-dir', str(work / 'm56_work')]
            rc, wall = m61._run(cmd, str(pre) + '.stderr.txt')
            ref = M56_DIR / 'eval' / 'v3m3' / 'eval_42152'
            r = {'rc': rc, 'wall_s': wall}
            if rc == 0:
                same = {k: _same_gz(f'{pre}.{k}.jsonl.gz', f'{ref}.{k}.jsonl.gz') for k in ('trace', 'report', 'm56obs')}
                dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
                rep = read_gz(f'{pre}.report.jsonl.gz')[0]
                r.update(identical_vs_m56=same, frames=rep['frames'], won=rep.get('won'), deaths=rep['deaths'],
                         reported_difficulty=dj['reported_difficulty_values'])
                r['pass'] = bool(all(same.values()) and dj['reported_difficulty_values'] == [NORMAL])
                pathlib.Path(str(pre) + '.stderr.txt').unlink()
            else:
                r['pass'] = False
            return 'teacher_v3m3_normal', r
        if kind == 'normal600':
            pre = out / f'normal600_{x}_48500_42152'
            rc, wall = m61._run(_episode_cmd(a, parent_model(48500), parent_sha(48500), NORMAL, 42152, pre,
                                             stop_after=600), str(pre) + '.stderr.txt')
            r = {'rc': rc, 'wall_s': wall, 'frames': 600 if rc == 0 else None}
            if rc == 0:
                dj = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
                r['reported_difficulty'] = dj['reported_difficulty_values']
                pathlib.Path(str(pre) + '.stderr.txt').unlink()
            return f'normal600_{x}', r
        p, it = x
        d = work / 'rebuild' / str(p)
        d.mkdir(parents=True, exist_ok=True)
        if (d / f'it{it}.summary.json').exists():
            return f'rebuild_{p}_it{it}', {'rc': 0, 'reused': True}
        rc, wall = m61._run(ME + ['rebuild', *_lib(a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
                            str(d / f'it{it}.log'))
        return f'rebuild_{p}_it{it}', {'rc': rc, 'wall_s': wall}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        results = dict(ex.map(one, jobs))
    res['eval_path_identity'] = {k: v for k, v in results.items() if k.startswith('evalpath') or k.startswith('teacher')}
    for k, v in res['eval_path_identity'].items():
        if v.get('frames'):
            res['decisions'][k] = v['frames']
    # Normal 600-decision check: twice identical, difficulty 2, enemy-bullet counts differ from the Easy check
    nA, nB = out / 'normal600_A_48500_42152', out / 'normal600_B_48500_42152'
    n6 = {'A': results['normal600_A'], 'B': results['normal600_B']}
    try:
        same_ab = all(_same_gz(f'{nA}.{k}.jsonl.gz', f'{nB}.{k}.jsonl.gz') for k in ('trace', 'obs', 'm56obs'))
        cn = [r[3] for r in read_gz(f'{nA}.m56obs.jsonl.gz')]
        ce = [r[3] for r in read_gz(out / 'evalpath_48500_easy_42152.m56obs.jsonl.gz')]
        n6.update(identical_twice=same_ab, rows=len(cn), counts_differ_from_easy_first_600=cn[:600] != ce[:600]
                  and len(cn) == 600, enemy_bullets_mean_first_600={'normal': mean(cn[:600]), 'easy': mean(ce[:600])})
        n6['pass'] = bool(same_ab and n6['counts_differ_from_easy_first_600'] and
                          results['normal600_A'].get('reported_difficulty') == [NORMAL] and
                          results['normal600_B'].get('reported_difficulty') == [NORMAL])
    except (FileNotFoundError, IndexError) as exc:
        n6.update({'pass': False, 'error': str(exc)})
    res['normal600'] = n6
    res['decisions']['normal600'] = 1200
    res['rebuild'] = {}
    for p in PARENTS:
        okp, sums = m61.rebuild_ok(work, p)
        res['rebuild'][str(p)] = {
            'pass': okp, 'states': sum(s['states'] for s in sums),
            'digest_mismatches': sum(s['digest_mismatches'] for s in sums),
            'v31_label_mismatches': sum(s['v31_label_mismatches'] for s in sums),
            'per_iteration': [{k: s[k] for k in ('it', 'stage', 'states', 'episodes', 'v31_label_mismatches', 'wall_s',
                                                 'features_sha256', 'labels_sha256')} for s in sums]}
        res['decisions'][f'rebuild_{p}'] = sum(s['states'] for s in sums)
    m63chk = json.loads((M63_DIR / 'checks' / 'checks.json').read_text())
    res['rebuild_vs_m63_committed_checks'] = {
        str(p): [x['features_sha256'] for x in res['rebuild'][str(p)]['per_iteration']]
        == [x['features_sha256'] for x in m63chk['rebuild'][str(p)]['per_iteration']]
        and [x['labels_sha256'] for x in res['rebuild'][str(p)]['per_iteration']]
        == [x['labels_sha256'] for x in m63chk['rebuild'][str(p)]['per_iteration']] for p in PARENTS}
    # (c) smoke twice
    smoke = {}
    if res['rebuild']['48500']['pass']:
        for tag in ('A', 'B'):
            sw, sc = work / f'smoke_{tag}', out / f'smoke_{tag}'
            for dd in (sw, sc):
                if dd.exists():
                    shutil.rmtree(dd)
            sw.mkdir(parents=True)
            r = {}
            for j, steps, warm in ((0, SMOKE_STEPS, SMOKE_WARMUP), (1, SMOKE_STEPS, 0)):
                rc, wall = m61._run(m61._phase_cmd(a, 48500, j, sw, sc, smoke=(1, steps, warm)), str(sw / f'phase{j}.log'))
                r[f'phase{j}'] = {'rc': rc, 'wall_s': wall}
                res['decisions'][f'smoke_{tag}_phase{j}'] = steps
            smoke[tag] = r
        try:
            def rows(tag, j, kind):
                if kind == 'steps':
                    return read_gz(out / f'smoke_{tag}' / 'steps' / f'phase{j}.steps.jsonl.gz')
                return [json.loads(l) for l in (work / f'smoke_{tag}' / f'train_phase{j}.jsonl').read_text().splitlines()]
            ph = [json.loads(l) for l in (out / 'smoke_A' / 'phases.jsonl').read_text().splitlines()]
            dif = {tag: [json.loads((out / f'smoke_{tag}' / 'difficulty' / f'phase{j}.json').read_text()) for j in (0, 1)]
                   for tag in ('A', 'B')}
            seeds = [json.loads(l) for l in (out / 'smoke_A' / 'torch_seeds.jsonl').read_text().splitlines()]
            trA = [rows('A', j, 'train') for j in (0, 1)]
            stA = [rows('A', j, 'steps') for j in (0, 1)]
            smoke['identical_step_logs'] = {f'phase{j}': rows('A', j, 'steps') == rows('B', j, 'steps') for j in (0, 1)}
            smoke['identical_train_logs'] = {f'phase{j}': rows('A', j, 'train') == rows('B', j, 'train') for j in (0, 1)}
            smoke['identical_final_model'] = sha256(work / 'smoke_A' / 'model_phase1.pt') == sha256(
                work / 'smoke_B' / 'model_phase1.pt')
            smoke['difficulty'] = dif['A']
            smoke['torch_seeds'] = seeds
            smoke['game_seeds'] = [sorted({r['ep'] for r in s}) for s in stA]
            smoke['phase0_critic_only_updates'] = sum(bool(r.get('critic_only')) for r in trA[0])
            smoke['phase0_ppo_updates'] = sum(not r.get('critic_only') for r in trA[0])
            smoke['phase1_adam'] = ph[1]['adam']
            smoke['phase0_init_sha256_is_parent'] = ph[0]['init_sha256'] == parent_sha(48500)
            smoke['decisions_per_s'] = {f'phase{j}': ph[j]['decisions_per_s'] for j in (0, 1)}
            smoke['tskill3_cache_misses'] = [x['tskill3_cache_misses'] for x in ph]
            smoke['labels_mask_invalid'] = [x['labels_mask_invalid'] for x in ph]
            smoke['pass'] = bool(
                all(smoke['identical_step_logs'].values()) and all(smoke['identical_train_logs'].values())
                and smoke['identical_final_model']
                and [d['reported'] for d in dif['A']] == [[NORMAL], [EASY]]
                and [d['reported'] for d in dif['B']] == [[NORMAL], [EASY]]
                and all(d['pre_step_states_checked'] == SMOKE_STEPS for d in dif['A'])
                and all(m61.SMOKE_BLOCK[0] <= s <= m61.SMOKE_BLOCK[1] for g in smoke['game_seeds'] for s in g)
                and smoke['phase0_critic_only_updates'] == SMOKE_WARMUP // m61.ROLLOUT
                and smoke['phase0_init_sha256_is_parent'] and smoke['phase1_adam'] == 'restored from the previous phase'
                and [s['torch_seed'] for s in seeds] == [actual_torch_seed(48500, 0), actual_torch_seed(48500, 1)]
                and all(m == 0 for m in smoke['tskill3_cache_misses']))
        except (FileNotFoundError, IndexError, KeyError) as exc:
            smoke['pass'], smoke['error'] = False, str(exc)
    else:
        smoke['pass'] = False
    res['smoke'] = smoke
    res['m61_driver_sha256'] = {'pinned': M61_SHA256, 'pass': m61_file_ok()}
    res['decisions_total'] = sum(res['decisions'].values())
    res['all_pass'] = bool(all(v.get('pass') for v in res['eval_path_identity'].values()) and n6.get('pass')
                           and all(v['pass'] for v in res['rebuild'].values()) and smoke.get('pass')
                           and res['evidence_seed_audit']['pass'] and m61_file_ok())
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'all_pass': res['all_pass'], 'decisions': res['decisions_total']}))
    return 0 if res['all_pass'] else 1


def cmd_rate(a):
    """(d) throughput probe: one Normal PPO process of rate-steps decisions (phase index 0 = Normal, parent 48500,
    smoke seeds 47900+, fresh Adam, no warm-up); the Easy rate is the smoke's phase-1 (Easy, 2,048) rate."""
    out = pathlib.Path(a.out_dir) / 'checks'
    work = pathlib.Path(a.work_dir)
    chk = json.loads((out / 'checks.json').read_text())
    if not a.projection_only:
        m61.SLOTS = None
        sw, sc = work / 'rate_normal', out / 'rate_normal'
        for d in (sw, sc):
            if d.exists():
                shutil.rmtree(d)
        sw.mkdir(parents=True)
        rc, wall = m61._run(m61._phase_cmd(a, 48500, 0, sw, sc, smoke=(1, a.rate_steps, 0)), str(sw / 'phase0.log'))
        ph = json.loads((sc / 'phases.jsonl').read_text().splitlines()[0]) if rc == 0 else None
        r = {'normal': {'rc': rc, 'process_wall_s': wall, 'decisions': a.rate_steps,
                        'decisions_per_s': ph['decisions_per_s'] if ph else None}}
    else:
        r = json.loads((out / 'rate.json').read_text())
    rates = {'normal_dps': r['normal']['decisions_per_s'], 'easy_dps': chk['smoke']['decisions_per_s']['phase1']}
    r['projection'] = projection(rates)
    (out / 'rate.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    chk['decisions']['rate_normal'] = a.rate_steps
    chk['decisions_total'] = sum(chk['decisions'].values())
    (out / 'checks.json').write_text(json.dumps(chk, indent=1, sort_keys=True) + '\n')
    print(json.dumps(r['projection'], default=float))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    apply()
    mode = argv[0]
    if mode == 'phase':
        return cmd_phase_child(argv)
    if mode == 'rebuild':
        return m61.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    for name in ('checks', 'run', 'rate', 'resume'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
        s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--rate-steps', type=int, default=5120)
        s.add_argument('--projection-only', action='store_true')
    s = sub.add_parser('episode-d')
    lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--stage', type=int, choices=[1], required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--cap', type=int, required=True); s.add_argument('--difficulty', type=int, required=True)
    s.add_argument('--stop-after', type=int, default=None)
    s = sub.add_parser('card-label-d')
    lib(s)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--difficulty', type=int, required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'run': cmd_run, 'rate': cmd_rate, 'resume': cmd_resume, 'episode-d': cmd_episode_d,
            'card-label-d': cmd_card_label_d, 'recompute': cmd_recompute,
            'finalize': lambda x: finalize(x.evidence_dir)}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
