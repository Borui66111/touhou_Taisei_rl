#!/usr/bin/env python3
"""M60 / E27: second Stage 3 DAgger round, targeted hindsight-oracle relabel (ORACLE) vs an identical teacher-label
continuation (CONTROL) on the three M54 E24 children; replicates M58's relabel factor on Stage 3
(claude/taisei-rsi-worker-brief-20261201-d.md task M60; strategy claude/taisei-rsi-strategy-ppo-v2.md; QA-16).

Preregistration: ledger PREREGISTRATION below (committed and pushed before the native run).

H60  (relabel factor): ORACLE survives Stage 3 Easy longer than CONTROL.
H60b (round effect, scoreboard): the better arm improves Stage 3 over the M54 parents while keeping Stage 1.

Parents: the committed M54 children evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/model.pt
  (612-input TSKILL3 v1, sha256 checked against that dir's SHA256SUMS, loaded through e23_tskill3_aux.install_tskill3
  exactly as M54 evaluated them); their saved Adam state is continued (lr 1e-3 checked), as in M54 / M58.
Arms (same parent, same seed sequence, same RNG streams):
  CONTROL  the M54 driver's iteration path, 4 iterations x 25,000 decisions in the order Stage 3, Stage 1, Stage 3,
           Stage 1 (iteration index 0..3); beta = 0 (student-driven); wall mask ON in the rollouts (the student
           executes the argmax of its wall-masked movement logits); labels = teacher v3.1 on Stage 3 (first argmax of
           risk_aware_scores_geom(obs, raw, margin 3, velocity_mode='fd_nomove') with M49's raw plumbing, the M54
           rule, m54.v31_label) and teacher v3-m3 on Stage 1 (first argmax of risk_aware_scores_geom margin 3, the M58
           rule, m58.v3m3); training episode caps Stage 3 10k (as M54) and Stage 1 20k (as M58); aggregate = these 4
           iterations only, refit after every iteration with e7_dagger.fit unchanged (4 epochs, batch 512, lr 1e-3,
           hard CE + 0.1 x CE(skill NONE)).
  ORACLE   identical, plus M58's relabel step before the fit of the two Stage 3 iterations only (index 0 and 2):
           hits = decisions with pre alive -> post not alive (the alive-flag rule, b33a766 / M58 / M59) in that
           iteration's rollout; if the iteration has more than 10 hits, a fixed random subset of 10 hits is relabelled
           (random.Random(60 + iteration index).sample of the hits sorted by (episode seed, decision), i.e. seeds 60
           and 62) and the rest are counted; for each relabelled hit the decision states k = 1..15 before it (M58 /
           M57 skip rules: s < 0, or s before the previous hit's respawn end). Oracle on each state = M58's code path
           (m58.oracle_state): for each of the 18 moves hold it K = 8 frames, then follow a continuation for H = 120
           frames (m25.continuation_policy, hit rule alive_drop); continuation set {v3.1 teacher (unmasked first
           argmax, the M59 path), the current student = the model that produced the rollout (mask on, argmax)}; the
           student continuation runs only for teacher-fatal moves (exact for the safe set). Label: the v3.1 label if
           oracle-safe, else the highest-v3.1-scoring oracle-safe action (first maximum); empty safe set -> keep the
           v3.1 label and count. Relabelled states (non-empty safe set) weight 5, all other states 1 (Stage 1 states
           included); per minibatch the weights are normalised to mean 1 and multiply the per-sample movement CE
           (m58.fit_weighted; the skill CE term unweighted). Window 15, weight 5 and the 10-hit cap are fixed a priori.
  One process per rollout, relabel episode (episodes of an iteration in parallel) and fit (native Taisei is initialised once per process); the model, Adam
  state, torch / numpy / python RNG states, the fit generator and the next seed are carried in work-dir files.
  Relabel / anatomy / card processes run single-threaded Taisei (oracle_nothreads shim, TAISEI_LOG_ASYNC=0).
Training seeds: 73600+ (48500), 74700+ (48600), 75800+ (48700), block width 800; Stage 3 and Stage 1 iterations
  draw from the same block in order (one seed counter per parent); disjoint from dev 42152-42167, sealed 43000-43099,
  47000-47999, 50500-58799, 60500-69699 and M58's 70500-73499 (fail closed).
Primary evaluation (the M54 episode child, unchanged except that its Stage 3 seed list is the 16 dev seeds):
  Stage 3 Easy, 16 dev seeds 42152-42167, 10k cap, wall mask on, deterministic argmax, skills NONE;
  S = mean over the 16 episodes of the episode value (alive frames; an episode truncated at the 10k cap counts
  10,000). Also Stage 1 Easy, 16 dev seeds, 20k cap (M51 / M54 path): clears C and deaths D.
Criteria (brief M60 verbatim; per candidate p):
  H60 SUPPORTED   all of: sum_p S(ORACLE) >= 1.10 x sum_p S(CONTROL); S(ORACLE) > S(CONTROL) on >= 2/3 candidates;
                  Stage 1 C(ORACLE) >= C(CONTROL) - 1 on every candidate; Bombs 0; fatal outward-wall 0 (both over
                  all primary episodes, Stage 3 and Stage 1, of both arms).
  H60 FALSIFIED   sum_p S(ORACLE) <= sum_p S(CONTROL).
  otherwise INDETERMINATE; any incomplete candidate (failed / missing training or eval episode, budget stop) ->
  INDETERMINATE.
  H60b (per arm): SUPPORTED iff the arm's mean of S over 42152-42159 (24 episodes, 3 candidates) >= 1.10 x 6,638.1
                  (= 7,301.91; the M54 parents' 8-seed arm mean, brief rounds to 7,301.9) AND Stage 1 clears >=
                  parent - 2 on every candidate (parents 16 / 13 / 14); FALSIFIED iff the arm's 8-seed mean <= 6,638.1;
                  else INDETERMINATE; an incomplete arm -> INDETERMINATE.
Report only (decided now): ORACLE vs parent and CONTROL vs parent (S on 42152-42159, Stage 1 C and D); first divergent
  decision between the arms per eval seed (both stages) and per training iteration; distinct first-hit decisions per
  candidate (F2); relabel counts per iteration (states, labels changed, empty safe sets, hits capped by the 10-hit
  rule, skipped offsets); post hoc (labelled): the M58 (Stage 1 sum D) and M60 (Stage 3 sum S) relabel contrasts side
  by side as two independent single-run replications; mechanism: M59 avoidable-error rate at k = 1 and 15 on a fixed
  sample of 30 Stage 3 eval hits per arm (random.Random(60).sample of the arm's (candidate, seed, hit) list),
  continuations {v3.1, that candidate's final model}, cap 500,000 oracle frames for both arms together (jobs alternate
  arms; a job whose worst case does not fit is skipped and counted); laser-proximate share of Stage 3 eval hits
  (M54: committed m7.classify_fatal class) and NOMOVE / laser within 48 px at the hit decision's pre-step state (M59
  definition, measured natively on the anatomy sample); DATASET_CARD per arm and candidate (QA-12 collapsed near-tie
  field on the training-label teacher's scores, relabel counts, oracle-fatal sample n = 100 = 50 states inside the
  k = 1..15 windows of the (capped) Stage 3 hits + 50 other pre-step-alive vulnerable states, seed 6060,
  M25_BESTOF_H120 lazy query of the training label and the teacher label (v3.1 on Stage 3 states, v3-m3 on Stage 1)
  via e13b with the state's stage and training cap).
Budget: CONTROL <= 600,000 decisions per candidate incl. eval; ORACLE <= 2,000,000 per candidate (rollouts + relabel
  replays and oracle frames + eval + card); hard stop 8,000,000 total including the pre-registration checks. A job
  starts only if spent + its worst case stays within the hard stops. After ORACLE iteration index 0 the projection
  spent + 3 x 25,000 + (iteration-0 relabel cost) + 480,480 (worst eval) must be <= 2,000,000, else that candidate
  stops (INDETERMINATE by rule). Every process <= 2 h.

Modes: checks (before the preregistration) / run (parent) / rollout / relabel / fit / fresh / episode / anatomy /
  card-label (children) / finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m58_oracle_relabel as m58  # noqa: E402  (pure helpers + native helpers reused unchanged)
from m58_oracle_relabel import (by_episode, hits, window_plan, relabel_decision, sha256, write_gz, read_gz,  # noqa
                                committed_sha, _lib, _env, _last_json)

PREREGISTRATION = 'T-20261128-189'
TASK_ID = 'M60'
PARENTS = [48500, 48600, 48700]
ARMS = ('control', 'oracle')
M54_DIR = HERE / 'evidence' / 'm54_stage3_curriculum_20261201'
M58_DIR = HERE / 'evidence' / 'm58_oracle_relabel_20261201'
STAGE_OF_IT = [3, 1, 3, 1]
ITERATIONS, STEPS, BETA = 4, 25_000, 0.0
LR, BATCH, EPOCHS = 1e-3, 512, 4
WINDOW, WEIGHT, HIT_CAP, HIT_CAP_SEED = 15, 5.0, 10, 60
TRAIN_CAP = {3: 10_000, 1: 20_000}
BLOCK = {48500: 73600, 48600: 74700, 48700: 75800}
BLOCK_WIDTH = 800
S3_EVAL, S3_CAP = list(range(42152, 42168)), 10_000
S1_EVAL, S1_CAP = list(range(42152, 42168)), 20_000
H60B_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
FORBIDDEN_RANGES = [(42152, 42167), (43000, 43099), (47000, 47999), (50500, 58799), (60500, 69699), (70500, 73499)]
HARD_STOP = {'control': 600_000, 'oracle': 2_000_000}
HARD_STOP_TOTAL = 8_000_000          # including the pre-registration checks
SUPPORT_RATIO = 1.10
H60B_REF = 6638.1                    # M54 parents' Stage 3 42152-42159 arm mean (6,638.083)
H60B_RATIO = 1.10
PARENT_S1_CLEARS = {48500: 16, 48600: 13, 48700: 14}   # M54 committed eval_stage1
K_HOLD, H = 8, 120
MARGIN = 3.0
PER_STATE_WORST = 18 * 2 * (K_HOLD + H)       # 4,608 lookahead frames per oracle state
EP_SLACK = 15
EVAL_WORST = 16 * (S3_CAP + EP_SLACK) + 16 * (S1_CAP + EP_SLACK)   # 480,480
ANATOMY_OFFSETS = (1, 15)
ANATOMY_FRAME_CAP, ANATOMY_SAMPLE, ANATOMY_SEED = 500_000, 30, 60
NEAR_PX = 48.0
CARD_N_WINDOW, CARD_N_OTHER, CARD_SEED = 50, 50, 6060
CARD_WORST_PER_STATE = 2 * 2 * 120
JOB_TIMEOUT_S = 2 * 3600
CHECK_EVAL_SEED = 42152
N_FIDELITY, N_FIDELITY_LASER, FIDELITY_SEED, N_FULL = 20, 5, 6060, 5
FIDELITY_KEYS = m58.FIDELITY_KEYS
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(arm, parent):
    return f'{arm}_{parent}'


def parent_model(parent):
    return M54_DIR / f'e24_s3cur_of_{parent}' / 'model.pt'


def parent_sha(parent):
    return committed_sha(M54_DIR, f'e24_s3cur_of_{parent}/model.pt')


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


# ------------------------------------------------------------------ pure helpers (tested)
def forbidden(seed):
    return any(lo <= seed <= hi for lo, hi in FORBIDDEN_RANGES)


def seed_ok(parent, seed):
    base = BLOCK[parent]
    return base <= seed < base + BLOCK_WIDTH and not forbidden(seed)


def seed_ok_any(seed):
    return any(seed_ok(p, seed) for p in PARENTS)


def all_hits(log):
    """[(ep, hit decision)] of an iteration's step log, sorted (alive-flag rule)."""
    return sorted((ep, h) for ep, rows in by_episode(log).items() for h in hits(rows))


def select_hits(log, it):
    """(selected hits, capped hits): all hits if <= 10, else random.Random(60 + it).sample(sorted hits, 10)."""
    hs = all_hits(log)
    if len(hs) <= HIT_CAP:
        return hs, []
    sel = sorted(random.Random(HIT_CAP_SEED + it).sample(hs, HIT_CAP))
    return sel, sorted(set(hs) - set(sel))


def window_targets(log, selected):
    """{ep: sorted window states} for the selected hits only."""
    sel = set(map(tuple, selected))
    out = {}
    for ep, rows in by_episode(log).items():
        ss = sorted({p['s'] for p in window_plan(rows) if p['s'] is not None and (ep, p['hit']) in sel})
        if ss:
            out[ep] = ss
    return out


def merge_relabel(log, lab, rows_by_state, selected, capped):
    """log: the iteration's step log; lab: teacher labels (aligned); rows_by_state: {(ep, k): oracle row};
    selected / capped: hit lists. -> (final labels, weights, window records, stats). Pure; fails closed."""
    final, weight = [int(x) for x in lab], [1.0] * len(lab)
    gidx = {(r['ep'], r['k']): g for g, r in enumerate(log)}
    sel = set(map(tuple, selected))
    stats = {'hits': len(selected) + len(capped), 'hits_relabelled': len(selected), 'hits_capped': len(capped),
             'window_offsets': 0, 'skipped': 0, 'skipped_by_reason': {}, 'window_states': 0, 'relabelled_states': 0,
             'kept': 0, 'changed': 0, 'empty': 0}
    if sorted(sel | set(map(tuple, capped))) != all_hits(log):
        raise RuntimeError('selected + capped hits != the rollout hits')
    recs = []
    for ep, rows in by_episode(log).items():
        for p in window_plan(rows):
            if (ep, p['hit']) not in sel:
                continue
            stats['window_offsets'] += 1
            if p['s'] is None:
                stats['skipped'] += 1
                stats['skipped_by_reason'][p['skip']] = stats['skipped_by_reason'].get(p['skip'], 0) + 1
                continue
            key = (ep, p['s'])
            if key not in rows_by_state:
                raise KeyError(f'relabel row missing for {key}')
            row = rows_by_state[key]
            g = gidx[key]
            if int(row['lab']) != int(lab[g]):
                raise RuntimeError(f'relabel teacher label differs from the rollout at {key}')
            new, kind = relabel_decision(int(lab[g]), row['scores'], row['safe'])
            stats['window_states'] += 1
            stats[kind] += 1
            final[g] = new
            if kind != 'empty':
                weight[g] = WEIGHT
                stats['relabelled_states'] += 1
            recs.append({'g': g, 'ep': ep, 'k': p['s'], 'hit': p['hit'], 'offset': p['k'], 'kind': kind,
                         'lab': int(lab[g]), 'label': new, 'safe_n': len(row['safe'])})
    n = len(lab)
    stats['states'] = n
    stats['relabelled_share'] = stats['relabelled_states'] / n if n else None
    stats['label_change_rate_in_windows'] = stats['changed'] / stats['window_states'] if stats['window_states'] else None
    return final, weight, recs, stats


def oracle_projection(spent, relabel_it0):
    return spent + (ITERATIONS - 1) * STEPS + relabel_it0 + EVAL_WORST


def episode_value(rec):
    """S per episode: alive frames; a truncation at the 10k cap counts 10,000."""
    return S3_CAP if rec.get('truncated') else rec['alive']


def s_score(per_seed, seeds):
    vals = {r['seed']: episode_value(r) for r in per_seed if 'alive' in r}
    if any(s not in vals for s in seeds):
        return None
    return mean(vals[s] for s in seeds)


def verdict_h60(S, C, guard, complete):
    """S: {arm: {parent: 16-seed Stage 3 S}}; C: {arm: {parent: Stage 1 clears}}; guard: {'bombs', 'fatal_outward'}
    over all primary episodes of both arms; complete: every candidate trained and evaluated in full."""
    ev = {'evaluation_complete': bool(complete)}
    if not complete or any(len(S.get(a, {})) != len(PARENTS) or len(C.get(a, {})) != len(PARENTS) for a in ARMS):
        return 'INDETERMINATE', dict(ev, reason='incomplete candidate (infrastructure failure or budget stop)')
    so, sc = math.fsum(S['oracle'].values()), math.fsum(S['control'].values())   # exact: multiples of 1/16
    longer = sum(S['oracle'][p] > S['control'][p] for p in PARENTS)
    clears_ok = all(C['oracle'][p] >= C['control'][p] - 1 for p in PARENTS)
    ev.update({'sum_S_oracle': so, 'sum_S_control': sc, 'ratio': so / sc if sc else None,
               'candidates_oracle_longer': longer, 'stage1_clears_within_1_every_candidate': clears_ok,
               'S': {a: {str(p): S[a][p] for p in PARENTS} for a in ARMS},
               'stage1_clears': {a: {str(p): C[a][p] for p in PARENTS} for a in ARMS}, 'guard': guard})
    if so <= sc:
        return 'FALSIFIED', ev
    if (Fraction(so) >= Fraction(11, 10) * Fraction(sc) and longer >= 2 and clears_ok and guard['bombs'] == 0
            and guard['fatal_outward'] == 0):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def verdict_h60b(S8, C, complete):
    """Per arm. S8: {parent: S over 42152-42159}; C: {parent: Stage 1 clears}."""
    ev = {'evaluation_complete': bool(complete), 'reference': H60B_REF, 'threshold': 7301.91,
          'parent_stage1_clears': {str(p): PARENT_S1_CLEARS[p] for p in PARENTS}}
    if not complete or len(S8) != len(PARENTS) or len(C) != len(PARENTS):
        return 'INDETERMINATE', dict(ev, reason='incomplete arm')
    m = mean(S8[p] for p in PARENTS)
    tot = sum(Fraction(S8[p]) for p in PARENTS)          # exact (S values are multiples of 1/8)
    keep = all(C[p] >= PARENT_S1_CLEARS[p] - 2 for p in PARENTS)
    ev.update(arm_mean_s_42152_42159=m, stage1_clears={str(p): C[p] for p in PARENTS},
              stage1_clears_ge_parent_minus_2=keep)
    if tot >= 3 * Fraction(11, 10) * Fraction('6638.1') and keep:
        return 'SUPPORTED', ev
    if tot <= 3 * Fraction('6638.1'):
        return 'FALSIFIED', ev
    return 'INDETERMINATE', ev


def anatomy_select(hit_lists):
    """hit_lists: {arm: [(cand, seed, hit)]} -> fixed sample of 30 per arm (random.Random(60))."""
    return {a: sorted(random.Random(ANATOMY_SEED).sample(sorted(v), min(ANATOMY_SAMPLE, len(v))))
            for a, v in hit_lists.items()}


def interleave(jobs_by_arm):
    """Alternate arms: control, oracle, control, ... (anatomy job order under the shared frame cap)."""
    out, lists = [], [list(jobs_by_arm.get(a, [])) for a in ARMS]
    while any(lists):
        for l in lists:
            if l:
                out.append(l.pop(0))
    return out


def card_sample(window_mask, alive_vul, seed=CARD_SEED):
    rng = random.Random(seed)
    win = [i for i, (w, ok) in enumerate(zip(window_mask, alive_vul)) if ok and w]
    oth = [i for i, (w, ok) in enumerate(zip(window_mask, alive_vul)) if ok and not w]
    return sorted(rng.sample(win, min(CARD_N_WINDOW, len(win)))), sorted(rng.sample(oth, min(CARD_N_OTHER, len(oth))))


def window_mask(logs):
    """Per aggregate state: inside a k = 1..15 window of a selected (capped) hit of a Stage 3 iteration."""
    m = []
    for it, lg in enumerate(logs):
        inside = set()
        if STAGE_OF_IT[it] == 3:
            sel, _ = select_hits(lg, it)
            for ep, ss in window_targets(lg, sel).items():
                inside |= {(ep, s) for s in ss}
        m += [(r['ep'], r['k']) in inside for r in lg]
    return m


def first_divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


# ------------------------------------------------------------------ native helpers
def _install():
    import m54_stage3_curriculum as m54
    m54._install()


def _train_cfg(a, stage):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=1,
                     practice=False, max_frames=TRAIN_CAP[stage], frames_per_action=1)


def _eval_cfg(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1,
                     practice=False, max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])   # = m54 episode child, Stage 3


def teacher_label(env, obs, stage):
    """(label, scores, v31 label or None, v3-m3 label, nomove slots, overridden slots)."""
    if stage == 3:
        import m54_stage3_curriculum as m54
        a31, s31, a3, n_nm, n_ov = m54.v31_label(env, obs)
        return a31, s31, a31, a3, n_nm, n_ov
    a3, s3 = m58.v3m3(env, obs)
    return a3, s3, None, a3, None, None


def _policies(env, model_path, model_sha):
    """{'teacher': v3.1 (unmasked first argmax, M59 path), 'student': model, mask on, argmax}."""
    import m36_teacher_geom as m36
    import m49_teacher_v31 as m49
    from risk_aware_teacher import risk_aware_scores_geom
    pols = m58._policies(env, model_path, model_sha)   # sha / 612-input checks + student (mask on)

    def teacher(obs):
        raw = m49.raw_enemy_bullets_v31(env, obs)
        sc = risk_aware_scores_geom(obs, [r[:6] for r in raw], MARGIN, velocity_mode='fd_nomove')
        return m36.label_of([float(x) for x in sc])
    pols['teacher'] = teacher
    return pols


def _active_lasers(env):
    st, arr = env.prev
    return sum(1 for l in arr['lasers'] if l.collision_active) if st.laser_count else 0


# ------------------------------------------------------------------ child: rollout of one iteration
def cmd_rollout(a):
    import numpy as np
    import torch
    _install()
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    from risk_aware_teacher import risk_aware_action
    import e13_oracle_relabel as e13
    torch.set_num_threads(1)
    p, it = a.parent, a.it
    stage = STAGE_OF_IT[it]
    steps_n = a.steps or STEPS
    if a.steps and not a.check:
        sys.exit('--steps is for checks only')
    work, cdir = pathlib.Path(a.work_dir), pathlib.Path(a.cdir)
    (cdir / 'steps').mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if it == 0:
        src = parent_model(p)
        if sha256(src) != parent_sha(p):
            sys.exit('parent sha256 mismatch')
        s0 = BLOCK[p]
        torch.manual_seed(s0)
        np.random.seed(s0)
        rng = random.Random(s0)
        gen = torch.Generator().manual_seed(s0)
        nxt = BLOCK[p]
    else:
        st = torch.load(work / f'state_it{it - 1}.pt', map_location='cpu', weights_only=False)
        src = work / f'model_it{it - 1}.pt'
        torch.set_rng_state(st['torch_rng'])
        np.random.set_state(st['numpy_rng'])
        rng = random.Random()
        rng.setstate(st['python_rng'])
        gen = torch.Generator()
        gen.set_state(st['fit_gen'])
        nxt = int(st['next_seed'])
    model, meta = torch_ppo.load_policy(str(src), 'cpu')
    if int(meta['input_dim']) != 612:
        sys.exit('not a 612-input TSKILL3 checkpoint')
    model.eval()
    cfg = _train_cfg(a, stage)
    seed = nxt
    X, Y, S, extra, episodes = [], [], [], [], []
    t0 = time.time()
    with torch_ppo.TaiseiEnv(cfg) as raw:
        env = e13.LoggingEnv(raw)
        if not seed_ok(p, seed):
            sys.exit(f'training seed {seed} outside its block / forbidden')
        obs, _ = env.reset(seed=seed)
        ep_alive = 0
        for _ in range(steps_n):
            x = torch_ppo.skill_features(obs)
            if x.shape[0] != 612:
                raise RuntimeError('feature width mismatch')
            lab, sc, a31, a3, n_nm, n_ov = teacher_label(raw, obs, stage)
            a_e2 = risk_aware_action(obs)
            mask = movement_action_mask(obs)
            with torch.no_grad():
                logits = model(torch.as_tensor(x).unsqueeze(0))[0]
                raw_arg = int(logits.argmax(-1).item())
                a_exec = int(apply_movement_mask(logits, [mask]).argmax(-1).item())
            if BETA >= 1.0 or rng.random() < BETA:   # beta = 0: never; same call order as e7_dagger.collect / M54
                a_exec = lab
            X.append(x)
            Y.append(lab)
            S.append(sc)
            extra.append({'lab': lab, 'v31': a31, 'm3': a3, 'teacher': a_e2, 'raw_argmax': raw_arg,
                          'mask_intervened': raw_arg != a_exec, 'label_mask_valid': bool(mask[lab]),
                          'nomove': n_nm, 'override': n_ov, 'stage': stage})
            obs, _, term, trunc, info = env.step(a_exec)
            ep_alive += int(info.get('alive', obs['skill_state'][0] > 0))
            if term or trunc:
                episodes.append({'seed': seed, 'stage': stage, 'alive_frames': ep_alive, 'deaths': obs['deaths'],
                                 'status': info['status'], 'truncated': bool(trunc)})
                seed += 1
                if not seed_ok(p, seed):
                    raise RuntimeError(f'training seed walked out of its block: {seed}')
                ep_alive = 0
                obs, _ = env.reset(seed=seed)
    nxt = seed + 1
    if len(env.log) != len(Y):
        sys.exit('step log / label length mismatch')
    for r, e in zip(env.log, extra):
        r.update(e)
    write_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz', env.log)
    np.save(work / f'X_it{it}.npy', np.asarray(X, np.float32))
    np.savez(work / f'labels_it{it}.npz', lab=np.asarray(Y, np.int64), lab_scores=np.asarray(S, np.float32))
    torch.save({'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(), 'python_rng': rng.getstate(),
                'fit_gen': gen.get_state(), 'next_seed': nxt, 'model_src': str(src), 'model_src_sha256': sha256(src)},
               work / f'roll_it{it}.pt')
    log = env.log
    rec = {'iteration': it, 'arm': a.arm, 'stage': stage, 'beta': BETA,
           'labeller': 'v3.1' if stage == 3 else 'v3-m3', 'steps': steps_n,
           'rollout_model_sha256': sha256(src), 'rollout_completed_episodes': len(episodes),
           'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in episodes])) if episodes else None,
           'rollout_hits': sum(1 for r in log if r['alive'] and not r['post_alive']),
           'executed_label_agreement': sum(r['move'] == r['lab'] for r in log) / steps_n,
           'mask_intervened': sum(r['mask_intervened'] for r in log),
           'labels_mask_invalid': sum(not r['label_mask_valid'] for r in log),
           'v31_vs_m3_label_changes': sum(r['v31'] != r['m3'] for r in log) if stage == 3 else None,
           'episodes': episodes, 'next_seed': nxt, 'rollout_elapsed_s': round(time.time() - t0, 1)}
    (work / f'roll_it{it}.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k != 'episodes'}), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: relabel one Stage 3 rollout episode
def cmd_relabel(a):
    _install()
    m58._single_thread_torch()
    from native_rl import torch_ppo
    rows = read_gz(a.replay)
    targets = {int(x) for x in a.states.split(',')}
    full = {int(x) for x in a.full_states.split(',')} if a.full_states else set()
    if not seed_ok_any(a.seed):
        sys.exit('relabel seed is not a training seed of this task')
    env = torch_ppo.TaiseiEnv(_train_cfg(a, 3))
    pols = _policies(env, pathlib.Path(a.model), a.model_sha256)
    out, frames = [], 0
    t0 = time.time()
    with env:
        obs, _ = env.reset(seed=a.seed)
        last = max(targets | full)
        for r in rows:
            k = r['k']
            if k > last:
                break
            if k in targets or k in full:
                lab, sc, _, _, _, _ = teacher_label(env, obs, 3)
                if lab != r['lab']:
                    raise RuntimeError(f'v3.1 label differs from the rollout at {k}')
                lasers = _active_lasers(env)
                safe, wit, teach, stud, fr = m58.oracle_state(env, obs, pols, full=k in full)
                frames += fr
                row = {'ep': a.seed, 'k': k, 'lab': lab, 'scores': sc, 'safe': safe, 'active_lasers': lasers,
                       'witness': {str(x): v for x, v in wit.items()}, 'frames': fr, 'full': k in full,
                       'teacher': {x: m58._slim(o) for x, o in teach.items()},
                       'student': {x: m58._slim(o) for x, o in stud.items()}}
                row['label'], row['kind'] = relabel_decision(lab, sc, safe)
                out.append(row)
            obs, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                raise RuntimeError(f'replay digest mismatch after decision {k}')
    write_gz(a.out, out)
    print(json.dumps({'seed': a.seed, 'states': len(out), 'replay': last + 1, 'oracle_frames': frames,
                      'wall_s': round(time.time() - t0, 1)}), flush=True)
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: a normal (multi-threaded, no shim, no fork) process replays to state s and runs one continuation."""
    _install()
    import m25_best_of_continuation as m25
    from native_rl import torch_ppo
    rows = read_gz(a.replay)
    env = torch_ppo.TaiseiEnv(_train_cfg(a, 3))
    pols = _policies(env, pathlib.Path(a.model), a.model_sha256)
    with env:
        obs, _ = env.reset(seed=a.seed)
        for r in rows[:a.s]:
            obs, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                raise RuntimeError('replay digest mismatch')
        o = m25.continuation_policy(env, obs, int(a.action), int(obs['deaths']), pols[a.policy])
    print(json.dumps({k: o[k] for k in FIDELITY_KEYS}), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: fit after the (relabelled) rollout
def cmd_fit(a):
    import numpy as np
    import torch
    _install()
    import e7_dagger
    from native_rl import torch_ppo
    from native_rl.torch_ppo import SKILL_ACTION_MASK_VERSION
    torch.set_num_threads(1)
    p, it, arm = a.parent, a.it, a.arm
    work, cdir = pathlib.Path(a.work_dir), pathlib.Path(a.cdir)
    rs = torch.load(work / f'roll_it{it}.pt', map_location='cpu', weights_only=False)
    src = pathlib.Path(rs['model_src'])
    if sha256(src) != rs['model_src_sha256']:
        sys.exit('rollout model changed')
    model, _ = torch_ppo.load_policy(str(src), 'cpu')
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    opt.load_state_dict(blob['optimizer'])
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'optimizer lr {g["lr"]} != {LR}')
    torch.set_rng_state(rs['torch_rng'])
    np.random.set_state(rs['numpy_rng'])
    gen = torch.Generator()
    gen.set_state(rs['fit_gen'])
    Xs = np.concatenate([np.load(work / f'X_it{i}.npy') for i in range(it + 1)])
    LAB = np.concatenate([np.load(work / f'labels_it{i}.npz')['lab'] for i in range(it + 1)])
    st_of = np.concatenate([np.full(len(np.load(work / f'labels_it{i}.npz')['lab']), STAGE_OF_IT[i])
                            for i in range(it + 1)])
    if arm == 'oracle':
        rl = [np.load(work / f'relabel_it{i}.npz') for i in range(it + 1)]
        Ys = np.concatenate([r['final'] for r in rl]).astype(np.int64)
        Ws = np.concatenate([r['weight'] for r in rl]).astype(np.float32)
        loss, acc = m58.fit_weighted(model, opt, Xs, Ys, Ws, EPOCHS, BATCH, gen)
    else:
        Ys, Ws = LAB, None
        loss, acc = e7_dagger.fit(model, opt, Xs, Ys, EPOCHS, BATCH, gen)
    with torch.no_grad():
        pred = model(torch.as_tensor(Xs))[0].argmax(-1).numpy()
    rec = json.loads((work / f'roll_it{it}.json').read_text())
    rec.update(dataset=int(len(Ys)), train_loss=loss, train_accuracy=acc,
               train_accuracy_vs_teacher=float((pred == LAB).mean()),
               train_accuracy_by_stage={str(s): float((pred[st_of == s] == Ys[st_of == s]).mean())
                                        for s in (3, 1) if (st_of == s).any()})
    if Ws is not None:
        win = Ws > 1
        rec.update(weighted_states=int(win.sum()),
                   train_accuracy_relabelled_states=float((pred[win] == Ys[win]).mean()) if win.any() else None)
        sp = cdir / 'relabel' / f'it{it}.summary.json'
        rec['relabel'] = json.loads(sp.read_text())['stats'] if sp.exists() else None
    torch_ppo.checkpoint(model, opt, work / f'model_it{it}.pt', _train_cfg(a, STAGE_OF_IT[it]), updates=it + 1,
                         steps=(it + 1) * STEPS,
                         training_state={'algorithm': f'dagger_beta0_s3s1_{arm}', 'task': TASK_ID, 'iteration': it})
    torch.save({'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(), 'python_rng': rs['python_rng'],
                'fit_gen': gen.get_state(), 'next_seed': rs['next_seed']}, work / f'state_it{it}.pt')
    with open(cdir / 'train.jsonl', 'a', encoding='utf-8') as lf:
        lf.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes',)}), flush=True)
    if it == ITERATIONS - 1:
        torch_ppo.checkpoint(model, opt, cdir / 'model.pt', _train_cfg(a, 3), updates=ITERATIONS,
                             steps=ITERATIONS * STEPS,
                             training_state={'algorithm': f'dagger_beta0_s3s1_{arm}', 'task': TASK_ID,
                                             'preregistration': PREREGISTRATION, 'arm': arm,
                                             'parent_checkpoint': str(parent_model(p).relative_to(ROOT)),
                                             'parent_sha256': parent_sha(p), 'iterations': ITERATIONS,
                                             'steps_per_iteration': STEPS, 'stage_of_iteration': STAGE_OF_IT,
                                             'beta': BETA, 'wall_mask_in_rollouts': True,
                                             'window': WINDOW if arm == 'oracle' else None,
                                             'relabel_weight': WEIGHT if arm == 'oracle' else None,
                                             'hit_cap': HIT_CAP if arm == 'oracle' else None,
                                             'labeller': 'v3.1 on Stage 3, v3-m3 on Stage 1'},
                             skill_action_mask_version=SKILL_ACTION_MASK_VERSION)
        logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
        flat = [r for lg in logs for r in lg]
        np.savez_compressed(cdir / 'aggregate_labels.npz', lab=LAB.astype(np.int8), final=Ys.astype(np.int8),
                            weight=(Ws if Ws is not None else np.ones(len(LAB), np.float32)),
                            lab_scores=np.concatenate([np.load(work / f'labels_it{i}.npz')['lab_scores']
                                                       for i in range(ITERATIONS)]),
                            m3=np.asarray([r['m3'] for r in flat], np.int8),
                            e2=np.asarray([r['teacher'] for r in flat], np.int8),
                            stage=np.asarray([r['stage'] for r in flat], np.int8),
                            iteration=np.concatenate([np.full(len(lg), i) for i, lg in enumerate(logs)]).astype(np.int8),
                            episode_seed_and_step=np.asarray([[r['ep'], r['k']] for r in flat], np.int64))
    return 0


# ------------------------------------------------------------------ child: one evaluation episode (M54 child)
def cmd_episode(a):
    import m54_stage3_curriculum as m54
    m54.S3_EVAL = list(S3_EVAL)       # M60 primary: 16 Stage 3 dev seeds (M54 evaluated 8); nothing else changes
    if a.seed in SEALED or a.seed not in (S3_EVAL if a.stage == 3 else S1_EVAL):
        sys.exit('development evaluation seeds 42152-42167 only')
    return m54.cmd_episode(a)


# ------------------------------------------------------------------ child: anatomy of one Stage 3 eval episode
def cmd_anatomy(a):
    _install()
    m58._single_thread_torch()
    import m57_death_anatomy as m57
    import m59_stage3_death_anatomy as m59
    from native_rl import torch_ppo
    if a.seed in SEALED or a.seed not in S3_EVAL:
        sys.exit('development evaluation seeds 42152-42167 only (replay)')
    rows = read_gz(a.trace)
    states = sorted(int(x) for x in a.states.split(',') if x)
    prox = sorted(int(x) for x in a.prox_states.split(',')) if a.prox_states else []
    env = torch_ppo.TaiseiEnv(_eval_cfg(a))
    pols = _policies(env, pathlib.Path(a.model), a.model_sha256)
    out, px, frames = [], [], 0

    def on_state(i, obs):
        nonlocal frames
        if i in prox:
            px.append(dict(m59.proximity(env), s=i))
        if i not in states:
            return
        safe, wit, teach, stud, fr = m58.oracle_state(env, obs, pols)
        frames += fr
        out.append({'s': i, 'executed': int(rows[i]['movement_action']), 'safe': safe,
                    'witness': {str(x): v for x, v in wit.items()}, 'frames': fr})
    upto = max(states + prox)
    with env:
        m57.replay(env, a.seed, rows, upto, on_state)
    write_gz(a.out, out + [{'proximity': px}])
    print(json.dumps({'seed': a.seed, 'states': len(out), 'replay': upto + 1, 'oracle_frames': frames}), flush=True)
    sys.stdout.flush()
    os._exit(0)


def cmd_card_label(a):
    """e13b lazy-query label job on a training rollout episode, with that iteration's stage and training cap."""
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    ol.TASK = dict(ol.TASK, stage_id=int(a.stage), max_frames=TRAIN_CAP[int(a.stage)])
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


# ------------------------------------------------------------------ orchestration
class Slots:
    """At most n native child processes at once (the machine's cores); ORACLE work (priority 0) before CONTROL /
    report-only work (priority 1), FIFO within a priority. Scheduling only: no effect on any result."""
    def __init__(self, n):
        self.n, self.busy, self.cv, self.queue, self.tick = n, 0, threading.Condition(), [], 0

    def __enter__(self):
        return self

    def acquire(self, prio):
        import heapq
        with self.cv:
            self.tick += 1
            me = (prio, self.tick)
            heapq.heappush(self.queue, me)
            while not (self.busy < self.n and self.queue[0] == me):
                self.cv.wait()
            heapq.heappop(self.queue)
            self.busy += 1
            self.cv.notify_all()

    def release(self):
        with self.cv:
            self.busy -= 1
            self.cv.notify_all()


SLOTS = None


def _run(cmd, log_path, env=None, timeout=JOB_TIMEOUT_S, prio=1):
    if SLOTS is not None:
        SLOTS.acquire(prio)
    try:
        return m58._run(cmd, log_path, env=env, timeout=timeout)
    finally:
        if SLOTS is not None:
            SLOTS.release()


def _prio(name):
    return 0 if name.startswith('oracle') else 1


def _episode_cmd(a, model, sha, stage, seed, prefix):
    cap = S3_CAP if stage == 3 else S1_CAP
    return ME + ['episode', *_lib(a), '--model', str(model), '--model-sha256', sha, '--stage', str(stage),
                 '--seed', str(seed), '--cap', str(cap), '--out-prefix', str(prefix)]


class Budget:
    def __init__(self, meta, path, total_cap):
        self.meta, self.path, self.lock, self.total_cap = meta, path, threading.Lock(), total_cap

    def _total(self):
        return sum(self.meta['charged'].values()) + sum(self.meta['reserved'].values())

    def reserve(self, name, worst, cap):
        with self.lock:
            spent = self.meta['charged'].get(name, 0) + self.meta['reserved'].get(name, 0)
            if spent + worst > cap or self._total() + worst > self.total_cap:
                return False
            self.meta['reserved'][name] = self.meta['reserved'].get(name, 0) + worst
            return True

    def settle(self, name, worst, used, job):
        with self.lock:
            self.meta['reserved'][name] -= worst
            self.meta['charged'][name] = self.meta['charged'].get(name, 0) + used
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')

    def note(self, job):
        with self.lock:
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')

    def spent(self, name):
        with self.lock:
            return self.meta['charged'].get(name, 0)


def hit_targets(log, selected):
    """[(ep, hit, sorted window states)] for the selected hits (one relabel process per hit window)."""
    out = []
    for ep, rows in sorted(by_episode(log).items()):
        plan = window_plan(rows)
        for h in sorted({p['hit'] for p in plan if (ep, p['hit']) in set(map(tuple, selected))}):
            ss = sorted(p['s'] for p in plan if p['hit'] == h and p['s'] is not None)
            if ss:
                out.append((ep, h, ss))
    return out


def _relabel_iteration(a, bud, name, it, work, cdir, shim):
    import numpy as np
    import torch
    log = read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz')
    lab = np.load(work / f'labels_it{it}.npz')['lab'].tolist()
    rs_meta = json.loads((work / f'roll_it{it}.json').read_text())
    rs = torch.load(work / f'roll_it{it}.pt', map_location='cpu', weights_only=False)
    model_src, msha = rs['model_src'], rs['model_src_sha256']
    rd = cdir / 'relabel'
    rd.mkdir(exist_ok=True)
    selected, capped = select_hits(log, it)
    jobs = sorted(window_targets(log, selected).items())      # one relabel process per episode (as M58)
    eps = by_episode(log)

    def one(job):
        ep, ss = job
        worst = ss[-1] + 1 + len(ss) * PER_STATE_WORST
        jn = f'relabel_{name}_it{it}_{ep}'
        if not bud.reserve(name, worst, HARD_STOP['oracle']):
            bud.note({'job': jn, 'candidate': name, 'skipped': 'hard_stop'})
            return None
        rp, lp = rd / f'it{it}_{ep}.replay.jsonl.gz', rd / f'it{it}_{ep}.labels.jsonl.gz'
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'lab': r['lab'],
                       'teacher': r['teacher']} for r in eps[ep][:ss[-1] + 1]])
        cmd = ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states', ','.join(map(str, ss)),
                    '--model', model_src, '--model-sha256', msha, '--out', str(lp)]
        rc, wall = _run(cmd, str(rd / f'it{it}_{ep}.log'), env=_env(shim), prio=0)
        ok = rc == 0 and lp.exists()
        used = (ss[-1] + 1 + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        bud.settle(name, worst, used, {'job': jn, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})
        if not ok:
            return None
        (rd / f'it{it}_{ep}.log').unlink()
        return used, read_gz(lp)
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        res = list(ex.map(one, jobs))
    if any(r is None for r in res):
        return None
    rows_by_state, cost = {}, 0
    for (ep, _), (used, rows) in zip(jobs, res):
        cost += used
        for r in rows:
            rows_by_state[(ep, r['k'])] = r
    final, weight, recs, stats = merge_relabel(log, lab, rows_by_state, selected, capped)
    stats['relabel_decisions'] = cost
    np.savez(work / f'relabel_it{it}.npz', final=np.asarray(final, np.int64), weight=np.asarray(weight, np.float32))
    (rd / f'it{it}.summary.json').write_text(json.dumps({'stats': stats, 'windows': recs,
                                                          'selected_hits': selected, 'capped_hits': capped,
                                                          'rollout_model_sha256': rs_meta['rollout_model_sha256']},
                                                         sort_keys=True) + '\n')
    return cost


def _plain_relabel_npz(work, it):
    import numpy as np
    lab = np.load(work / f'labels_it{it}.npz')['lab']
    np.savez(work / f'relabel_it{it}.npz', final=lab.astype(np.int64), weight=np.ones(len(lab), np.float32))


def _eval_job(a, bud, name, cap, model, sha, stage, seed, d):
    job = f'{name}_eval_s{stage}_{seed}'
    worst = (S3_CAP if stage == 3 else S1_CAP) + EP_SLACK
    if not bud.reserve(name, worst, cap):
        bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
        return
    prefix = d / f's{stage}_{seed}'
    rc, wall = _run(_episode_cmd(a, model, sha, stage, seed, prefix), str(prefix) + '.stderr.txt', prio=_prio(name))
    rep = read_gz(str(prefix) + '.report.jsonl.gz')[0] if rc == 0 else None
    if rc == 0:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for suf in ('trace', 'report', 'obs', 'lasers'):
            pathlib.Path(f'{prefix}.{suf}.jsonl.gz').unlink(missing_ok=True)
    bud.settle(name, worst, rep['frames'] if rep else worst,
               {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'frames': rep['frames'] if rep else None})


def _chain(a, bud, out, work, arm, p):
    """Train one candidate (4 iterations), then its primary evaluation (Stage 3 then Stage 1, 16 seeds each)."""
    name = cand(arm, p)
    cdir, wdir = out / name, work / name
    cdir.mkdir(parents=True, exist_ok=True)
    cap = HARD_STOP[arm]
    for it in range(ITERATIONS):
        if not bud.reserve(name, STEPS, cap):
            bud.note({'job': f'rollout_{name}_it{it}', 'candidate': name, 'skipped': 'hard_stop'})
            return False
        rc, wall = _run(ME + ['rollout', *_lib(a), '--arm', arm, '--parent', str(p), '--it', str(it),
                              '--work-dir', str(wdir), '--cdir', str(cdir)], str(cdir / f'rollout_it{it}.log'),
                        prio=_prio(name))
        bud.settle(name, STEPS, STEPS, {'job': f'rollout_{name}_it{it}', 'candidate': name, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            return False
        (cdir / f'rollout_it{it}.log').unlink()
        if arm == 'oracle':
            if STAGE_OF_IT[it] == 3:
                cost = _relabel_iteration(a, bud, name, it, wdir, cdir, a.nothreads_shim)
                if cost is None:
                    return False
                if it == 0:
                    proj = oracle_projection(bud.spent(name), cost)
                    bud.note({'job': f'projection_{name}', 'candidate': name, 'spent_after_it0': bud.spent(name),
                              'relabel_it0': cost, 'projection': proj, 'limit': HARD_STOP['oracle'],
                              'stop': proj > HARD_STOP['oracle']})
                    if proj > HARD_STOP['oracle']:
                        return False
            else:
                _plain_relabel_npz(wdir, it)
        rc, wall = _run(ME + ['fit', *_lib(a), '--arm', arm, '--parent', str(p), '--it', str(it), '--work-dir',
                              str(wdir), '--cdir', str(cdir)], str(cdir / f'fit_it{it}.log'), prio=_prio(name))
        bud.note({'job': f'fit_{name}_it{it}', 'candidate': name, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            return False
        (cdir / f'fit_it{it}.log').unlink()
    ck = cdir / 'model.pt'
    sha = sha256(ck)
    ev = []
    for stage, seeds in ((3, S3_EVAL), (1, S1_EVAL)):
        d = cdir / f'eval_s{stage}'
        d.mkdir(exist_ok=True)
        ev += [(stage, s, d) for s in seeds]
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda j: _eval_job(a, bud, name, cap, ck, sha, *j), ev))
    return True


def _card_jobs(a, bud, out, arm, p):
    import numpy as np
    name = cand(arm, p)
    cdir = out / name
    logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
    flat = [(i, r) for i, lg in enumerate(logs) for r in lg]
    win, oth = card_sample(window_mask(logs), [r['alive'] and not r['invulnerable'] for _, r in flat])
    agg = np.load(cdir / 'aggregate_labels.npz')
    final, lab = agg['final'].astype(int).tolist(), agg['lab'].astype(int).tolist()
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    (cd / 'sample.json').write_text(json.dumps({'window': win, 'other': oth}) + '\n')
    by = {}
    for g in win + oth:
        it, r = flat[g]
        by.setdefault((it, r['ep']), []).append((r['k'], g))
    def one(item):
        (it, ep), ks = item
        rows = [r for r in logs[it] if r['ep'] == ep]
        upto = max(k for k, _ in ks) + 1
        worst = upto + len(ks) * CARD_WORST_PER_STATE
        job = f'card_{name}_it{it}_{ep}'
        if not bud.reserve(name, worst, HARD_STOP[arm]):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return
        rp, tf, lp = (cd / f'it{it}_{ep}.replay.jsonl.gz', cd / f'it{it}_{ep}.targets.json',
                      cd / f'it{it}_{ep}.labels.jsonl.gz')
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'teacher': r['teacher']}
                      for r in rows[:upto]])
        tf.write_text(json.dumps({str(k): {'query': sorted({final[g], lab[g]})} for k, g in ks}))
        cmd = ME + ['card-label', *_lib(a), '--stage', str(STAGE_OF_IT[it]), '--seed', str(ep), '--replay', str(rp),
                    '--targets', str(tf), '--out', str(lp)]
        rc, wall = _run(cmd, str(cd / f'it{it}_{ep}.stderr.txt'), env=_env(a.nothreads_shim))
        ok = rc == 0 and lp.exists()
        used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        if ok:
            (cd / f'it{it}_{ep}.stderr.txt').unlink()
        else:
            lp.unlink(missing_ok=True)
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(one, sorted(by.items())))


def eval_hits(cdir):
    """[(seed, hit, [(k, s or None)])] on the candidate's Stage 3 eval traces (offsets 1 and 15)."""
    out = []
    for s in S3_EVAL:
        tp = cdir / 'eval_s3' / f's3_{s}.trace.jsonl.gz'
        if not tp.exists():
            continue
        rows = read_gz(tp)
        plan = window_plan(rows, ANATOMY_OFFSETS, alive=lambda r: r['pre']['alive'],
                           post_alive=lambda r: r['post']['alive'], inv=lambda r: r['pre']['invulnerable'])
        for h in sorted({q['hit'] for q in plan}):
            out.append((s, h, [(q['k'], q['s']) for q in plan if q['hit'] == h]))
    return out


def anatomy_jobs(out):
    hl = {arm: [(cand(arm, p), s, h) for p in PARENTS for s, h, _ in eval_hits(out / cand(arm, p))] for arm in ARMS}
    sel = anatomy_select(hl)
    jobs = {}
    for arm in ARMS:
        for c, s, h in sel[arm]:
            jobs.setdefault(arm, {}).setdefault((c, s), set()).add(h)
    return sel, interleave({arm: sorted(jobs.get(arm, {}).items()) for arm in ARMS})


def _anatomy(a, bud, out):
    sel, jobs = anatomy_jobs(out)
    ad = out / 'anatomy'
    ad.mkdir(exist_ok=True)
    (ad / 'selection.json').write_text(json.dumps({'selected': sel, 'sample_per_arm': ANATOMY_SAMPLE,
                                                   'seed': ANATOMY_SEED, 'oracle_frame_cap': ANATOMY_FRAME_CAP},
                                                  sort_keys=True) + '\n')
    lock, acc = threading.Lock(), {'reserved_frames': 0}

    def one(job_):
        (c, s), hs = job_
        tp = out / c / 'eval_s3' / f's3_{s}.trace.jsonl.gz'
        tr = read_gz(tp)
        plan = window_plan(tr, ANATOMY_OFFSETS, alive=lambda r: r['pre']['alive'],
                           post_alive=lambda r: r['post']['alive'], inv=lambda r: r['pre']['invulnerable'])
        states = sorted({q['s'] for q in plan if q['hit'] in hs and q['s'] is not None})
        prox = sorted(hs)
        worst_frames = len(states) * PER_STATE_WORST
        worst_j = max(states + prox) + 1 + worst_frames
        job = f'anatomy_{c}_{s}'
        with lock:
            fits = acc['reserved_frames'] + worst_frames <= ANATOMY_FRAME_CAP
            if fits:
                acc['reserved_frames'] += worst_frames
        if not fits or not bud.reserve('anatomy', worst_j, bud.total_cap):
            if fits:
                with lock:
                    acc['reserved_frames'] -= worst_frames
            bud.note({'job': job, 'candidate': 'anatomy', 'skipped': 'anatomy_frame_cap_or_hard_stop',
                      'hits': sorted(hs)})
            return
        model = out / c / 'model.pt'
        lp = ad / f'{c}_{s}.jsonl.gz'
        cmd = ME + ['anatomy', *_lib(a), '--seed', str(s), '--trace', str(tp), '--states', ','.join(map(str, states)),
                    '--prox-states', ','.join(map(str, prox)), '--model', str(model),
                    '--model-sha256', sha256(model), '--out', str(lp)]
        rc, wall = _run(cmd, str(ad / f'{c}_{s}.log'), env=_env(a.nothreads_shim))
        ok = rc == 0 and lp.exists()
        fr = sum(r.get('frames', 0) for r in read_gz(lp)) if ok else worst_frames
        with lock:
            acc['reserved_frames'] += fr - worst_frames
        used = (max(states + prox) + 1 + fr) if ok else worst_j
        if ok:
            (ad / f'{c}_{s}.log').unlink()
        bud.settle('anatomy', worst_j, used, {'job': job, 'candidate': 'anatomy', 'rc': rc, 'wall_s': wall,
                                              'decisions': used, 'oracle_frames': fr if ok else None})
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(one, jobs))


def cmd_run(a):
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    if not checks.get('all_pass'):
        sys.exit('pre-registration checks did not pass')
    mp = out / 'run_meta.json'
    if mp.exists():
        sys.exit('run_meta.json exists: refusing to restart over a partial run')
    checks_dec = int(checks['decisions']['total'])
    meta = {'jobs': [], 'charged': {}, 'reserved': {}, 'parallel_jobs': a.nproc, 'checks_decisions': checks_dec,
            'run_total_cap': HARD_STOP_TOTAL - checks_dec,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim)}
    bud = Budget(meta, mp, HARD_STOP_TOTAL - checks_dec)
    for p in PARENTS:
        if sha256(parent_model(p)) != parent_sha(p):
            sys.exit('parent sha256 mismatch')
    global SLOTS
    SLOTS = Slots(a.nproc)
    order = [('oracle', p) for p in PARENTS] + [('control', p) for p in PARENTS]
    with ThreadPoolExecutor(max_workers=len(order)) as ex:   # all chains concurrently; Slots caps processes
        trained = dict(zip(order, ex.map(lambda ap: _chain(a, bud, out, work, *ap), order)))
    meta['trained'] = {cand(*k): v for k, v in trained.items()}
    with ThreadPoolExecutor(max_workers=len(order)) as ex:     # report only, budget-gated
        list(ex.map(lambda ap: _card_jobs(a, bud, out, *ap) if trained[ap] else None, order))
    if all(trained.values()):
        _anatomy(a, bud, out)
    meta['jobs'].sort(key=lambda j: j['job'])
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.pop('reserved', None)
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _card(cdir, arm, p):
    import numpy as np
    import e22b_v3m3_aux as e22b
    agg = np.load(cdir / 'aggregate_labels.npz')
    final, lab, e2, stg = (agg[k].astype(int).tolist() for k in ('final', 'lab', 'e2', 'stage'))
    wt = agg['weight'].tolist()
    sc = agg['lab_scores']
    logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
    flat = [(i, r) for i, lg in enumerate(logs) for r in lg]
    if len(flat) != len(lab) or any(r['lab'] != lab[g] for g, (_, r) in enumerate(flat)):
        raise RuntimeError('aggregate / step logs disagree')
    wmask = window_mask(logs)
    sample_rows, card_dec, missing = {'window': [], 'other': []}, 0, 0
    cd = cdir / 'card_sample'
    if (cd / 'sample.json').exists():
        smp = json.loads((cd / 'sample.json').read_text())
        win, oth = card_sample(wmask, [r['alive'] and not r['invulnerable'] for _, r in flat])
        if smp != {'window': win, 'other': oth}:
            raise RuntimeError('card sample does not reproduce')
        gidx = {(it, r['ep'], r['k']): g for g, (it, r) in enumerate(flat)}
        stratum = {g: 'window' for g in win} | {g: 'other' for g in oth}
        for it, ep in sorted({(flat[g][0], flat[g][1]['ep']) for g in win + oth}):
            lp = cd / f'it{it}_{ep}.labels.jsonl.gz'
            if not lp.exists():
                missing += 1
                continue
            card_dec += len(read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))
            for r in read_gz(lp):
                g = gidx[(it, ep, r['k'])]
                if r['teacher'] != e2[g]:
                    raise RuntimeError('card E2 label != aggregate E2 label')
                sample_rows[stratum[g]].append({'final': final[g], 'lab': lab[g], 'q': r['query'], 'stage': stg[g]})
                card_dec += r['frames']

    def fatal(who, rows):
        den = [r for r in rows if r['q']['nonempty']]
        x = sum(not r['q']['alive'][str(r[who])] for r in den)
        return {'nonempty_safe_set': len(den), 'fatal': x, 'rate': x / len(den) if den else None}
    hist = [0] * 18
    for v in final:
        hist[v] += 1
    gaps = [e22b.collapsed_gap([float(x) for x in s]) for s in sc]
    srt = np.sort(sc, 1)
    n = len(final)
    rl = []
    for i in range(ITERATIONS):
        sp = cdir / 'relabel' / f'it{i}.summary.json'
        rl.append(json.loads(sp.read_text())['stats'] if sp.exists() else None)
    card = {
        'name': f'{cdir.name}_final_aggregate', 'task': TASK_ID, 'preregistration': PREREGISTRATION, 'arm': arm,
        'files': ['aggregate_labels.npz', 'steps/'] + (['relabel/'] if arm == 'oracle' else []),
        'features_saved': False,
        'features_note': 'TSKILL3 v1 features are reproducible by replaying steps/ (digests checked); not saved',
        'source_policy': f'E24 child {p} (M54; TSKILL3 v1, 612 inputs) -> E27 {arm} student; on-policy DAgger '
                         'rollouts, beta = 0, wall mask on, iterations Stage 3, Stage 1, Stage 3, Stage 1 (Easy)',
        'source_checkpoint_sha256': parent_sha(p),
        'labels': ('training label = teacher v3.1 on Stage 3 states, v3-m3 on Stage 1 states' if arm == 'control'
                   else 'training label = teacher v3.1 on Stage 3 / v3-m3 on Stage 1, except inside the k = 1..15 '
                        'pre-hit windows of the (<= 10 per iteration) relabelled Stage 3 hits with a non-empty '
                        'best-of safe set ({v3.1, rollout student}, K 8 + H 120): the v3.1 label if safe, else the '
                        'best-scoring safe v3.1 action; those states weight 5'),
        'game_seeds': {'train': sorted({r['ep'] for _, r in flat}),
                       'train_stage3': sorted({r['ep'] for _, r in flat if r['stage'] == 3}),
                       'train_stage1': sorted({r['ep'] for _, r in flat if r['stage'] == 1}),
                       'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({r['ep'] for _, r in flat}), 'states': n,
        'states_by_stage': {'3': stg.count(3), '1': stg.count(1)}, 'action_histogram': hist,
        'stay_share': sum(hist[x] for x in (0, 9)) / n,
        'label_change_rate_vs_teacher': sum(x != y for x, y in zip(final, lab)) / n,
        'window_states_k1_15_capped_hits': sum(wmask), 'weighted_states': sum(w > 1 for w in wt),
        'label_change_rate_vs_teacher_in_windows': (sum(x != y for x, y, w in zip(final, lab, wmask) if w) / sum(wmask)
                                                    if sum(wmask) else None),
        'relabel_per_iteration': rl,
        'labels_mask_invalid': sum(not r['label_mask_valid'] for _, r in flat),
        'near_tie_share_top2_margin_lt_1': float(np.mean(srt[:, -1] - srt[:, -2] < 1)),
        'teacher_near_tie_gap_lt_1_collapsed_17': sum(g < 1.0 for g in gaps) / n,
        'teacher_near_tie_gap_lt_0.01_collapsed_17': sum(g < 0.01 for g in gaps) / n,
        'near_tie_note': 'QA-12: collapsed fields drop the duplicate stay (action 9); scores are the training-label '
                         "teacher's (v3.1 on Stage 3, v3-m3 on Stage 1)",
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'label_jobs_missing': missing,
            'window': {'sampled': len(sample_rows['window']), 'final_label': fatal('final', sample_rows['window']),
                       'teacher_label': fatal('lab', sample_rows['window'])},
            'other': {'sampled': len(sample_rows['other']), 'final_label': fatal('final', sample_rows['other']),
                      'teacher_label': fatal('lab', sample_rows['other']),
                      'stage3_states': sum(r['stage'] == 3 for r in sample_rows['other'])},
            'sampling': f'50 uniform window states (k = 1..15 before a selected Stage 3 rollout hit, not skipped) + '
                        f'50 uniform other states among pre-step-alive vulnerable aggregate states, seed {CARD_SEED}; '
                        'e13b_bestof_relabel.py lazy query of the training and teacher labels + non-empty safe-set '
                        'scan (H = 120, K_HOLD = 8, continuations {E2 teacher, E13 ORACLE-48500 student}), each '
                        "state's stage and training cap"},
        'known_defects': [
            'v3.1 extrapolates non-NOMOVE bullets linearly and NOMOVE bullets by finite difference (M49); lasers '
            'scored as points.',
            'Relabel safe sets are lower bounds (two continuations); the relabel oracle {v3.1, student} differs from '
            'the card oracle M25_BESTOF_H120 {E2, E13 student}, so a relabelled label can be card-fatal.',
            'At most 10 hits per Stage 3 iteration are relabelled (fixed random subset); the rest keep v3.1 labels.',
            'Non-alive (respawn) and invulnerable states are labelled and trained on (as E8-E26).'],
    }
    return card, card_dec


def _anatomy_result(out):
    ad = out / 'anatomy'
    if not (ad / 'selection.json').exists():
        return None
    sel = json.loads((ad / 'selection.json').read_text())
    res = {'sample_per_arm': sel['sample_per_arm'], 'seed': sel['seed'], 'oracle_frame_cap': sel['oracle_frame_cap'],
           'arms': {}}
    for arm in ARMS:
        rows = []
        for c, s, h in sel['selected'][arm]:
            fp = ad / f'{c}_{s}.jsonl.gz'
            raw = read_gz(fp) if fp.exists() else []
            got = {r['s']: r for r in raw if 's' in r}
            prox = {q['s']: q for r in raw if 'proximity' in r for q in r['proximity']}
            tr = read_gz(out / c / 'eval_s3' / f's3_{s}.trace.jsonl.gz')
            plan = window_plan(tr, ANATOMY_OFFSETS, alive=lambda r: r['pre']['alive'],
                               post_alive=lambda r: r['post']['alive'], inv=lambda r: r['pre']['invulnerable'])
            r = {'cand': c, 'seed': s, 'hit': h, 'job_done': fp.exists(), 'proximity': prox.get(h)}
            for q in (q for q in plan if q['hit'] == h):
                k = str(q['k'])
                if q['s'] is None or q['s'] not in got:
                    r[k] = None if q['s'] is None else 'missing'
                    continue
                st = got[q['s']]
                r[k] = {'safe_n': len(st['safe']), 'avoidable': bool(st['safe']) and st['executed'] not in st['safe']}
            rows.append(r)
        arm_res = {'hits': len(rows), 'jobs_done': sum(r['job_done'] for r in rows)}
        for k in map(str, ANATOMY_OFFSETS):
            ev = [r[k] for r in rows if isinstance(r.get(k), dict)]
            arm_res[k] = {'evaluable': len(ev), 'avoidable_error': sum(e['avoidable'] for e in ev),
                          'trap': sum(e['safe_n'] == 0 for e in ev),
                          'avoidable_rate': sum(e['avoidable'] for e in ev) / len(ev) if ev else None,
                          'missing': sum(1 for r in rows if r.get(k) == 'missing')}
        px = [r['proximity'] for r in rows if r['proximity']]
        arm_res['proximity_at_hit_decision'] = {
            'measured': len(px), 'nomove_within_48': sum(q['nomove_within_48'] for q in px),
            'laser_within_48': sum(q['laser_within_48'] for q in px),
            'nomove_within_48_share': sum(q['nomove_within_48'] for q in px) / len(px) if px else None,
            'laser_within_48_share': sum(q['laser_within_48'] for q in px) / len(px) if px else None}
        arm_res['per_hit'] = rows
        res['arms'][arm] = arm_res
    return res


def arm_divergence(out):
    """Per parent: first decision at which the ORACLE rollout / eval episode differs from CONTROL's."""
    res = {}
    for p in PARENTS:
        r = {'training_iterations': {}, 'eval_stage3': {}, 'eval_stage1': {}}
        for it in range(ITERATIONS):
            fa, fb = (out / cand(a, p) / 'steps' / f'it{it}.steps.jsonl.gz' for a in ARMS)
            if fa.exists() and fb.exists():
                r['training_iterations'][str(it)] = first_divergence(*([x['move'] for x in read_gz(f)] for f in (fa, fb)))
        for stage, seeds in ((3, S3_EVAL), (1, S1_EVAL)):
            for s in seeds:
                fa, fb = (out / cand(a, p) / f'eval_s{stage}' / f's{stage}_{s}.trace.jsonl.gz' for a in ARMS)
                if fa.exists() and fb.exists():
                    r[f'eval_stage{stage}'][str(s)] = first_divergence(
                        *([x['movement_action'] for x in read_gz(f)] for f in (fa, fb)))
        res[str(p)] = r
    return res


def aggregate(out):
    import m54_stage3_curriculum as m54
    out = pathlib.Path(out)
    run = json.loads((out / 'run_meta.json').read_text())
    res = {'schema': 'm60_stage3_relabel_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage3_eval_seeds': S3_EVAL, 'stage1_eval_seeds': S1_EVAL, 'sealed_final_seeds_used': 0,
           'window': WINDOW, 'weight': WEIGHT, 'hit_cap': HIT_CAP, 'candidates': {}, 'run_meta': run}
    S, S8, C, D = ({a: {} for a in ARMS} for _ in range(4))
    complete, total = {a: True for a in ARMS}, 0
    guard = {'bombs': 0, 'fatal_outward': 0}
    m54res = json.loads((M54_DIR / 'result.json').read_text())
    for arm in ARMS:
        for p in PARENTS:
            name = cand(arm, p)
            cdir = out / name
            tl = cdir / 'train.jsonl'
            train = [json.loads(l) for l in tl.read_text().splitlines()] if tl.exists() else []
            pr = m54res['candidates'][f'e24_s3cur_of_{p}']
            c = {'arm': arm, 'parent': p, 'parent_sha256': parent_sha(p),
                 'train_log': [{k: v for k, v in r.items() if k != 'episodes'} for r in train],
                 'training_episodes': [e for r in train for e in r['episodes']],
                 'parent_m54': {'stage3_S_42152_42159': pr['eval_stage3']['mean_alive'],
                                'stage1_clears': pr['eval_stage1']['clears'],
                                'stage1_deaths': pr['eval_stage1']['deaths']}}
            ok = len(train) == ITERATIONS and (cdir / 'model.pt').exists()
            if ok:
                c['model_sha256'] = sha256(cdir / 'model.pt')
                e3 = m54._episodes(cdir / 'eval_s3', 3, S3_EVAL)
                e1 = m54._episodes(cdir / 'eval_s1', 1, S1_EVAL)
                c['eval_stage3'], c['eval_stage1'] = e3, e1
                if not (e3['complete'] and e1['complete']):
                    ok = False
                else:
                    S[arm][p] = s_score(e3['per_seed'], S3_EVAL)
                    S8[arm][p] = s_score(e3['per_seed'], H60B_SEEDS)
                    C[arm][p], D[arm][p] = e1['clears'], e1['deaths']
                    guard['bombs'] += e3['bombs'] + e1['bombs']
                    guard['fatal_outward'] += (e3['fatal_outward'] or 0) + (e1['fatal_outward'] or 0)
                    c['S_stage3_16'], c['S_stage3_42152_42159'] = S[arm][p], S8[arm][p]
                    c['stage1_clear_as_cap_mean'] = mean(S1_CAP if r['won'] else r['alive'] for r in e1['per_seed'])
                    c['vs_parent'] = {'stage3_S_42152_42159_ratio': S8[arm][p] / c['parent_m54']['stage3_S_42152_42159'],
                                      'stage3_S_42152_42159_diff': S8[arm][p] - c['parent_m54']['stage3_S_42152_42159'],
                                      'stage1_clears_diff': C[arm][p] - c['parent_m54']['stage1_clears'],
                                      'stage1_deaths_diff': D[arm][p] - c['parent_m54']['stage1_deaths']}
                if (cdir / 'card_sample').exists():
                    card, card_dec = _card(cdir, arm, p)
                    (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                    c['dataset_card'] = f'{name}/DATASET_CARD.json'
                    c['card_decisions'] = card_dec
            complete[arm] &= ok
            c['complete'] = ok
            c['decisions_charged'] = run['charged'].get(name, 0)
            total += c['decisions_charged']
            res['candidates'][name] = c
    total += run['charged'].get('anatomy', 0)
    v, ev = verdict_h60(S, C, guard, complete['oracle'] and complete['control'])
    vb = {arm: dict(zip(('verdict', 'evidence'), verdict_h60b(S8[arm], C[arm], complete[arm]))) for arm in ARMS}
    m58res = json.loads((M58_DIR / 'result.json').read_text())['verdict_evidence']
    res.update(decisions_run=total, decisions_checks=run['checks_decisions'],
               decisions_total=total + run['checks_decisions'], decisions_anatomy=run['charged'].get('anatomy', 0),
               hard_stop_total=HARD_STOP_TOTAL, verdict_h60=v, verdict_h60_evidence=ev, verdict_h60b=vb,
               anatomy=_anatomy_result(out), first_divergent_decision=arm_divergence(out),
               post_hoc_pooled_relabel_contrast={
                   'label': 'post hoc (preregistered as a report item): two independent single-run replications',
                   'm58_stage1_sum_deaths': {'oracle': m58res['sum_deaths_oracle'],
                                             'control': m58res['sum_deaths_control'], 'ratio': m58res['ratio'],
                                             'favours_oracle': m58res['sum_deaths_oracle'] < m58res['sum_deaths_control']},
                   'm60_stage3_sum_S': ({'oracle': ev['sum_S_oracle'], 'control': ev['sum_S_control'],
                                         'ratio': ev['ratio'], 'favours_oracle': ev['sum_S_oracle'] > ev['sum_S_control']}
                                        if 'sum_S_oracle' in ev else None)})
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    write_manifest(out)
    print(json.dumps({'verdict_h60': res['verdict_h60'], 'evidence': res['verdict_h60_evidence'],
                      'verdict_h60b': {a: v['verdict'] for a, v in res['verdict_h60b'].items()}}, indent=2))
    return 0


def write_manifest(out, name='SHA256SUMS', sub=None):
    m58.write_manifest(out, name, sub)


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    for q, t in cards.items():
        q.write_text(t)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    import numpy as np
    relabel_ok = True
    for p in PARENTS:
        cdir = out / cand('oracle', p)
        if not (cdir / 'aggregate_labels.npz').exists():
            continue
        agg = np.load(cdir / 'aggregate_labels.npz')
        off = 0
        for it in range(ITERATIONS):
            log = read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz')
            lab = [r['lab'] for r in log]
            n = len(log)
            if STAGE_OF_IT[it] == 3:
                rows = {}
                for f in sorted((cdir / 'relabel').glob(f'it{it}_*.labels.jsonl.gz')):
                    for r in read_gz(f):
                        rows[(r['ep'], r['k'])] = r
                sel, capd = select_hits(log, it)
                fin, w, _, _ = merge_relabel(log, lab, rows, sel, capd)
            else:
                fin, w = lab, [1.0] * n
            relabel_ok &= agg['final'][off:off + n].astype(int).tolist() == fin
            relabel_ok &= agg['weight'][off:off + n].tolist() == w
            off += n
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'relabel_reproduced': bool(relabel_ok), 'verdict_h60': again['verdict_h60'],
                      'verdict_h60b': {k: v['verdict'] for k, v in again['verdict_h60b'].items()}}, indent=2))
    return 0 if (same and same_cards and not bad and relabel_ok) else 1


# ------------------------------------------------------------------ checks before the preregistration
def cmd_checks(a):
    """(a) each parent reproduces its committed M54 Stage 3 eval on 42152 (10k) and Stage 1 eval on 42152 (20k) row
    for row through this driver's episode child; (b) CONTROL iteration 0 run twice (1,000 decisions, 48500, Stage 3)
    -> identical step logs, then fit + iteration 1 (Stage 1) chained; (c) on an ORACLE iteration-0 Stage 3 rollout
    (25,000 decisions, training seeds) of the first parent in (48500, 48600, 48700) with a hit, the relabel step runs
    on the first selected hit's window; fork-vs-fresh fidelity on 20 (state, move, policy) pairs, >= 5 of them on states with
    a collision-active laser if the relabelled states have any; the short-circuit safe set equals an independent full
    18 x 2 evaluation on 5 window states; an anatomy replay of a committed M54 Stage 3 eval trace to its first hit.
    Engineering only."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    work = pathlib.Path(a.work_dir) / 'checks'
    res = {'decisions': {}}
    # (a)
    res['eval_path_identity'] = {}

    def evalpath(job):
        p, stage = job
        pre = out / f'evalpath_{p}_s{stage}_{CHECK_EVAL_SEED}'
        rc, wall = _run(_episode_cmd(a, parent_model(p), parent_sha(p), stage, CHECK_EVAL_SEED, pre),
                        str(pre) + '.stderr.txt')
        ref = M54_DIR / f'e24_s3cur_of_{p}' / f'eval_s{stage}'
        r = {'rc': rc, 'wall_s': wall}
        if rc == 0:
            nm = f's{stage}_{CHECK_EVAL_SEED}'
            mine, rr = read_gz(f'{pre}.trace.jsonl.gz'), read_gz(ref / f'{nm}.trace.jsonl.gz')
            rep, rref = read_gz(f'{pre}.report.jsonl.gz'), read_gz(ref / f'{nm}.report.jsonl.gz')
            ob, obr = read_gz(f'{pre}.obs.jsonl.gz'), read_gz(ref / f'{nm}.obs.jsonl.gz')
            r.update(rows=len(mine), m54_rows=len(rr), trace_identical=mine == rr, report_identical=rep == rref,
                     observer_identical=ob == obr, first_difference=first_divergence(mine, rr) if mine != rr else None,
                     alive=rep[0]['alive_frames'], deaths=rep[0]['deaths'], won=rep[0].get('won'),
                     frames=rep[0]['frames'])
            pathlib.Path(str(pre) + '.stderr.txt').unlink()
            pathlib.Path(str(pre) + '.tsr').unlink(missing_ok=True)
        return f'{p}_s{stage}', r
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        for k, r in ex.map(evalpath, [(p, st) for p in PARENTS for st in (3, 1)]):
            res['eval_path_identity'][k] = r
            if 'frames' in r:
                res['decisions'][f'evalpath_{k}'] = r['frames']
    # (b)
    runs = {}
    for tag, it in (('det_a', 0), ('det_b', 0), ('chain', 0), ('chain', 1)):
        cdir = out / f'iter_{tag}'
        cmd = ME + ['rollout', *_lib(a), '--arm', 'control', '--parent', '48500', '--it', str(it),
                    '--work-dir', str(work / tag), '--cdir', str(cdir), '--steps', '1000', '--check']
        rc, wall = _run(cmd, str(out / f'rollout_{tag}_it{it}.log'))
        runs[f'rollout_{tag}_it{it}'] = {'rc': rc, 'wall_s': wall}
        res['decisions'][f'rollout_{tag}_it{it}'] = 1000
        if tag == 'chain':
            rc, wall = _run(ME + ['fit', *_lib(a), '--arm', 'control', '--parent', '48500', '--it', str(it),
                                  '--work-dir', str(work / tag), '--cdir', str(cdir)], str(out / f'fit_{tag}_it{it}.log'))
            runs[f'fit_{tag}_it{it}'] = {'rc': rc, 'wall_s': wall}
    la = read_gz(out / 'iter_det_a' / 'steps' / 'it0.steps.jsonl.gz')
    lb = read_gz(out / 'iter_det_b' / 'steps' / 'it0.steps.jsonl.gz')
    lc0 = read_gz(out / 'iter_chain' / 'steps' / 'it0.steps.jsonl.gz')
    lc1 = read_gz(out / 'iter_chain' / 'steps' / 'it1.steps.jsonl.gz')
    res['iterate'] = {'runs': runs, 'determinism_it0_identical': la == lb, 'chain_it0_equals_det': lc0 == la,
                      'it0_stage': sorted({r['stage'] for r in lc0}), 'it1_stage': sorted({r['stage'] for r in lc1}),
                      'chain_it0_first_seed': lc0[0]['ep'], 'chain_it1_first_seed': lc1[0]['ep'],
                      'train_log': [json.loads(l) for l in (out / 'iter_chain' / 'train.jsonl').read_text().splitlines()]}
    # (c)
    tg, q, rc, log, selected, capped = {}, None, None, [], [], []
    for q in PARENTS:
        cdir = out / f'relabel_check_{q}'
        rc, wall = _run(ME + ['rollout', *_lib(a), '--arm', 'oracle', '--parent', str(q), '--it', '0',
                              '--work-dir', str(work / f'relabel_{q}'), '--cdir', str(cdir), '--steps', str(STEPS),
                              '--check'], str(out / f'rollout_relabel_{q}_it0.log'))
        res['decisions'][f'rollout_relabel_{q}_it0'] = STEPS
        log = read_gz(cdir / 'steps' / 'it0.steps.jsonl.gz') if rc == 0 else []
        selected, capped = select_hits(log, 0)
        tg = window_targets(log, selected)
        if tg:
            break
    rc_info = {'parent': q, 'rollout_rc': rc, 'hits': len(selected) + len(capped), 'hits_selected': len(selected),
               'hits_capped': len(capped), 'window_episodes': len(tg),
               'window_states_all_selected': sum(len(v) for v in tg.values())}
    if tg:
        ep, h0, ss = hit_targets(log, selected)[0]      # the first selected hit's window
        rc_info['check_hit'] = [ep, h0]
        full = ss[-N_FULL:]
        eps = by_episode(log)
        rp, lp, lf = (cdir / f'it0_{ep}.replay.jsonl.gz', cdir / f'it0_{ep}.labels.jsonl.gz',
                      cdir / f'it0_{ep}.full.jsonl.gz')
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'lab': r['lab'],
                       'teacher': r['teacher']} for r in eps[ep][:ss[-1] + 1]])
        msrc, msha = str(parent_model(q)), parent_sha(q)
        jobs_ = [(ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states', ','.join(map(str, ss)),
                        '--model', msrc, '--model-sha256', msha, '--out', str(lp)], str(cdir / 'relabel.log')),
                 (ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states', ','.join(map(str, full)),
                        '--full-states', ','.join(map(str, full)), '--model', msrc, '--model-sha256', msha,
                        '--out', str(lf)], str(cdir / 'relabel_full.log'))]
        with ThreadPoolExecutor(max_workers=2) as ex:
            (rc2, wall2), (rc4, _) = ex.map(lambda j: _run(j[0], j[1], env=_env(a.nothreads_shim)), jobs_)
        rows = read_gz(lp) if rc2 == 0 else []
        frows = {r['k']: r for r in read_gz(lf)} if rc4 == 0 else {}
        summ = _last_json(cdir / 'relabel.log') if rc2 == 0 else None
        sf = _last_json(cdir / 'relabel_full.log') if rc4 == 0 else None
        res['decisions']['relabel'] = (summ['replay'] + summ['oracle_frames']) if summ else 0
        res['decisions']['relabel_full'] = (sf['replay'] + sf['oracle_frames']) if sf else 0
        full_ok = []
        for r in rows:
            if r['k'] in frows:
                f = frows[r['k']]
                safe_full = sorted(x for x in range(18) if f['teacher'][str(x)]['alive'] or f['student'][str(x)]['alive'])
                full_ok.append({'k': r['k'], 'safe_full_independent': safe_full, 'safe_production': r['safe'],
                                'equal': safe_full == sorted(r['safe'])})
        rng = random.Random(FIDELITY_SEED)
        laser_k = {r['k'] for r in rows if r['active_lasers'] > 0}
        t_pairs = sorted((r['k'], int(x), 'teacher') for r in rows for x in r['teacher'])
        s_pairs = sorted((r['k'], int(x), 'student') for r in rows for x in r['student'])
        lz = [x for x in t_pairs + s_pairs if x[0] in laser_k]
        pick = rng.sample(lz, min(N_FIDELITY_LASER, len(lz)))
        rest_s = [x for x in s_pairs if x not in pick]
        rest_t = [x for x in t_pairs if x not in pick]
        ns = min(len(rest_s), (N_FIDELITY - len(pick)) // 3)
        pairs = sorted(pick + rng.sample(rest_s, ns) + rng.sample(rest_t, N_FIDELITY - len(pick) - ns))
        by = {r['k']: r for r in rows}
        def fresh_one(pair):
            st_k, act, pol = pair
            lg = cdir / f'fresh_{st_k}_{act}_{pol}.log'
            frc, _ = _run(ME + ['fresh', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--s', str(st_k),
                                '--action', str(act), '--policy', pol, '--model', msrc, '--model-sha256', msha],
                          str(lg))
            fresh = _last_json(lg) if frc == 0 else None
            lg.unlink(missing_ok=True)
            forked = by[st_k][pol][str(act)]
            return ({'s': st_k, 'action': act, 'policy': pol, 'rc': frc, 'laser_state': st_k in laser_k,
                     'equal': fresh is not None and all(fresh[k] == forked[k] for k in FIDELITY_KEYS)},
                    st_k + (fresh['frames'] if fresh else 0))
        with ThreadPoolExecutor(max_workers=a.nproc) as ex:
            fr_ = list(ex.map(fresh_one, pairs))
        fid, fdec = [f for f, _ in fr_], sum(d for _, d in fr_)
        (cdir / 'fresh.log').unlink(missing_ok=True)
        res['decisions']['fidelity'] = fdec
        rc_info.update(episode=ep, window_states=len(ss), relabel_rc=rc2, relabel_full_rc=rc4, relabel_wall_s=wall2,
                       kinds={k: sum(r['kind'] == k for r in rows) for k in ('kept', 'changed', 'empty')},
                       states_with_active_laser=len(laser_k),
                       full_equal=sum(f['equal'] for f in full_ok), full_states=len(full_ok), full=full_ok,
                       fidelity={'pairs': len(fid), 'equal': sum(f['equal'] for f in fid),
                                 'student_pairs': sum(f['policy'] == 'student' for f in fid),
                                 'laser_pairs': sum(f['laser_state'] for f in fid), 'rows': fid})
    res['relabel_check'] = rc_info
    # anatomy replay of a committed M54 Stage 3 eval trace up to its first hit (48500 / 42152)
    tp = M54_DIR / 'e24_s3cur_of_48500' / 'eval_s3' / f's3_{CHECK_EVAL_SEED}.trace.jsonl.gz'
    tr = read_gz(tp)
    hs = hits(tr, lambda r: r['pre']['alive'], lambda r: r['post']['alive'])
    if hs:
        st_ = hs[0] - 1
        rc3, wall3 = _run(ME + ['anatomy', *_lib(a), '--seed', str(CHECK_EVAL_SEED), '--trace', str(tp), '--states',
                                str(st_), '--prox-states', str(hs[0]), '--model', str(parent_model(48500)),
                                '--model-sha256', parent_sha(48500), '--out', str(out / 'anatomy_check.jsonl.gz')],
                          str(out / 'anatomy_check.log'), env=_env(a.nothreads_shim))
        sm = _last_json(out / 'anatomy_check.log') if rc3 == 0 else None
        res['anatomy_replay'] = {'rc': rc3, 'state': st_, 'first_hit': hs[0], 'summary': sm}
        res['decisions']['anatomy_check'] = (sm['replay'] + sm['oracle_frames']) if sm else 0
    res['decisions']['total'] = sum(v for k, v in res['decisions'].items())
    epi = res['eval_path_identity']
    rcx = res['relabel_check']
    fidl = rcx.get('fidelity', {})
    res['all_pass'] = bool(
        all(epi[k].get('trace_identical') and epi[k].get('report_identical') and epi[k].get('observer_identical')
            for k in epi)
        and res['iterate']['determinism_it0_identical'] and res['iterate']['chain_it0_equals_det']
        and res['iterate']['it0_stage'] == [3] and res['iterate']['it1_stage'] == [1]
        and all(r['rc'] == 0 for r in runs.values())
        and rcx.get('relabel_rc') == 0 and rcx.get('full_equal') == rcx.get('full_states') == N_FULL
        and fidl.get('equal') == N_FIDELITY == fidl.get('pairs')
        and (fidl.get('laser_pairs', 0) >= N_FIDELITY_LASER or rcx.get('states_with_active_laser') == 0)
        and res.get('anatomy_replay', {}).get('rc') == 0)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    write_manifest(pathlib.Path(a.out_dir), 'SHA256SUMS.prereg', 'checks')
    print(json.dumps({k: v for k, v in res.items() if k not in ('relabel_check', 'iterate')} |
                     {'relabel_check': {k: v for k, v in rcx.items() if k not in ('fidelity', 'full')},
                      'fidelity': {k: v for k, v in fidl.items() if k != 'rows'},
                      'iterate': {k: v for k, v in res['iterate'].items() if k != 'train_log'}}, indent=1))
    return 0 if res['all_pass'] else 1


def cmd_checks_laser(a):
    """(c, laser part) The first check window (hit at decision 872) has no collision-active laser. Relabel later
    selected hit windows of the same iteration-0 check rollout (in hit order, at most 3 windows) until one has states
    with a collision-active laser, then fork-vs-fresh fidelity on 5 (state, move, policy) pairs on those states."""
    out = pathlib.Path(a.out_dir) / 'checks'
    res = json.loads((out / 'checks.json').read_text())
    q = res['relabel_check']['parent']
    cdir = out / f'relabel_check_{q}'
    log = read_gz(cdir / 'steps' / 'it0.steps.jsonl.gz')
    sel, _ = select_hits(log, 0)
    eps = by_episode(log)
    msrc, msha = str(parent_model(q)), parent_sha(q)
    tried, dec, found = [], 0, None
    for ep, h, ss in hit_targets(log, sel)[1:4]:
        rp, lp = cdir / f'laser_{ep}_{h}.replay.jsonl.gz', cdir / f'laser_{ep}_{h}.labels.jsonl.gz'
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'lab': r['lab'],
                       'teacher': r['teacher']} for r in eps[ep][:ss[-1] + 1]])
        rc, wall = _run(ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states',
                              ','.join(map(str, ss)), '--model', msrc, '--model-sha256', msha, '--out', str(lp)],
                        str(cdir / f'laser_{ep}_{h}.log'), env=_env(a.nothreads_shim))
        sm = _last_json(cdir / f'laser_{ep}_{h}.log') if rc == 0 else None
        dec += (sm['replay'] + sm['oracle_frames']) if sm else 0
        rows = read_gz(lp) if rc == 0 else []
        lz = [r for r in rows if r['active_lasers'] > 0]
        tried.append({'episode': ep, 'hit': h, 'rc': rc, 'wall_s': wall, 'states': len(rows),
                      'states_with_active_laser': len(lz), 'max_active_lasers': max((r['active_lasers'] for r in rows),
                                                                                   default=0)})
        if lz:
            found = (ep, h, rp, rows, lz)
            break
    lf = {'windows_tried': tried}
    if found:
        ep, h, rp, rows, lz = found
        rng = random.Random(FIDELITY_SEED + 1)
        cand_pairs = sorted([(r['k'], int(x), 'teacher') for r in lz for x in r['teacher']] +
                            [(r['k'], int(x), 'student') for r in lz for x in r['student']])
        pairs = sorted(rng.sample(cand_pairs, min(N_FIDELITY_LASER, len(cand_pairs))))
        by = {r['k']: r for r in rows}

        def fresh_one(pair):
            st_k, act, pol = pair
            lg = cdir / f'laser_fresh_{st_k}_{act}_{pol}.log'
            frc, _ = _run(ME + ['fresh', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--s', str(st_k),
                                '--action', str(act), '--policy', pol, '--model', msrc, '--model-sha256', msha], str(lg))
            fresh = _last_json(lg) if frc == 0 else None
            lg.unlink(missing_ok=True)
            forked = by[st_k][pol][str(act)]
            return ({'s': st_k, 'action': act, 'policy': pol, 'rc': frc, 'active_lasers': by[st_k]['active_lasers'],
                     'equal': fresh is not None and all(fresh[k] == forked[k] for k in FIDELITY_KEYS)},
                    st_k + (fresh['frames'] if fresh else 0))
        with ThreadPoolExecutor(max_workers=a.nproc) as ex:
            fr_ = list(ex.map(fresh_one, pairs))
        dec += sum(d for _, d in fr_)
        lf.update(episode=ep, hit=h, pairs=len(fr_), equal=sum(f['equal'] for f, _ in fr_),
                  student_pairs=sum(f['policy'] == 'student' for f, _ in fr_), rows=[f for f, _ in fr_])
    res['laser_fidelity'] = lf
    res['decisions']['laser_fidelity'] = dec
    res['decisions']['total'] = sum(v for k, v in res['decisions'].items() if k != 'total')
    base = res['all_pass']
    res['all_pass_before_laser_check'] = base
    res['all_pass'] = bool(base and (found is None or lf['equal'] == lf['pairs'] == N_FIDELITY_LASER))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    write_manifest(pathlib.Path(a.out_dir), 'SHA256SUMS.prereg', 'checks')
    print(json.dumps({'laser_fidelity': {k: v for k, v in lf.items() if k != 'rows'}, 'all_pass': res['all_pass'],
                      'decisions_total': res['decisions']['total']}, indent=1))
    return 0 if res['all_pass'] else 1


def cmd_laser_scan(a):
    """Child: replay a training episode (digests checked) and report the collision-active laser count at given states."""
    _install()
    from native_rl import torch_ppo
    rows = read_gz(a.replay)
    states = {int(x) for x in a.states.split(',')}
    if not seed_ok_any(a.seed):
        sys.exit('scan seed is not a training seed of this task')
    out = {}
    with torch_ppo.TaiseiEnv(_train_cfg(a, 3)) as env:
        env.reset(seed=a.seed)
        for r in rows:
            if r['k'] in states:
                out[str(r['k'])] = _active_lasers(env)
            if r['k'] >= max(states):
                break
            _, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                raise RuntimeError('replay digest mismatch')
    print(json.dumps({'seed': a.seed, 'active_lasers': out, 'replay': max(states) + 1}), flush=True)
    sys.stdout.flush()
    os._exit(0)


def cmd_checks_laser2(a):
    """(c, laser part, continued) Scan every selected hit window of the check rollout for collision-active lasers
    (replay only), relabel the first window not yet tried that has them, and run fork-vs-fresh fidelity on 5 pairs."""
    out = pathlib.Path(a.out_dir) / 'checks'
    res = json.loads((out / 'checks.json').read_text())
    q = res['relabel_check']['parent']
    cdir = out / f'relabel_check_{q}'
    log = read_gz(cdir / 'steps' / 'it0.steps.jsonl.gz')
    sel, _ = select_hits(log, 0)
    eps = by_episode(log)
    msrc, msha = str(parent_model(q)), parent_sha(q)
    windows = hit_targets(log, sel)
    by_ep = {}
    for ep, h, ss in windows:
        by_ep.setdefault(ep, []).extend(ss)

    def scan(ep):
        rp = cdir / f'scan_{ep}.replay.jsonl.gz'
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after']}
                      for r in eps[ep][:max(by_ep[ep]) + 1]])
        lg = cdir / f'scan_{ep}.log'
        rc, _ = _run(ME + ['laser-scan', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states',
                           ','.join(map(str, by_ep[ep]))], str(lg))
        sm = _last_json(lg) if rc == 0 else None
        lg.unlink(missing_ok=True)
        rp.unlink()
        return ep, rc, sm
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        scans = list(ex.map(scan, sorted(by_ep)))
    dec = sum(sm['replay'] for _, _, sm in scans if sm)
    act = {(ep, int(k)): v for ep, _, sm in scans if sm for k, v in sm['active_lasers'].items()}
    scan_rows = [{'episode': ep, 'hit': h, 'states_with_active_laser': sum(act.get((ep, s), 0) > 0 for s in ss),
                  'max_active_lasers': max(act.get((ep, s), 0) for s in ss)} for ep, h, ss in windows]
    lf = res['laser_fidelity']
    tried = {(t['episode'], t['hit']) for t in lf['windows_tried']} | {tuple(res['relabel_check']['check_hit'])}
    pick = next(((ep, h, ss) for (ep, h, ss), r in zip(windows, scan_rows)
                 if r['states_with_active_laser'] and (ep, h) not in tried), None)
    lf2 = {'scan_rc': [rc for _, rc, _ in scans], 'scan': scan_rows}
    found = None
    if pick:
        ep, h, ss = pick
        rp, lp = cdir / f'laser_{ep}_{h}.replay.jsonl.gz', cdir / f'laser_{ep}_{h}.labels.jsonl.gz'
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'lab': r['lab'],
                       'teacher': r['teacher']} for r in eps[ep][:ss[-1] + 1]])
        rc, wall = _run(ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states',
                              ','.join(map(str, ss)), '--model', msrc, '--model-sha256', msha, '--out', str(lp)],
                        str(cdir / f'laser_{ep}_{h}.log'), env=_env(a.nothreads_shim))
        sm = _last_json(cdir / f'laser_{ep}_{h}.log') if rc == 0 else None
        dec += (sm['replay'] + sm['oracle_frames']) if sm else 0
        rows = read_gz(lp) if rc == 0 else []
        lz = [r for r in rows if r['active_lasers'] > 0]
        lf2['window'] = {'episode': ep, 'hit': h, 'rc': rc, 'wall_s': wall, 'states': len(rows),
                         'states_with_active_laser': len(lz),
                         'max_active_lasers': max((r['active_lasers'] for r in rows), default=0)}
        if lz:
            found = (ep, rp, rows, lz)
    if found:
        ep, rp, rows, lz = found
        rng = random.Random(FIDELITY_SEED + 1)
        cand_pairs = sorted([(r['k'], int(x), 'teacher') for r in lz for x in r['teacher']] +
                            [(r['k'], int(x), 'student') for r in lz for x in r['student']])
        pairs = sorted(rng.sample(cand_pairs, min(N_FIDELITY_LASER, len(cand_pairs))))
        by = {r['k']: r for r in rows}

        def fresh_one(pair):
            st_k, act_, pol = pair
            lg = cdir / f'laser_fresh_{st_k}_{act_}_{pol}.log'
            frc, _ = _run(ME + ['fresh', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--s', str(st_k),
                                '--action', str(act_), '--policy', pol, '--model', msrc, '--model-sha256', msha], str(lg))
            fresh = _last_json(lg) if frc == 0 else None
            lg.unlink(missing_ok=True)
            forked = by[st_k][pol][str(act_)]
            return ({'s': st_k, 'action': act_, 'policy': pol, 'rc': frc, 'active_lasers': by[st_k]['active_lasers'],
                     'equal': fresh is not None and all(fresh[k] == forked[k] for k in FIDELITY_KEYS)},
                    st_k + (fresh['frames'] if fresh else 0))
        with ThreadPoolExecutor(max_workers=a.nproc) as ex:
            fr_ = list(ex.map(fresh_one, pairs))
        dec += sum(d for _, d in fr_)
        lf2.update(pairs=len(fr_), equal=sum(f['equal'] for f, _ in fr_),
                   student_pairs=sum(f['policy'] == 'student' for f, _ in fr_), rows=[f for f, _ in fr_])
    lf['continued'] = lf2
    res['decisions']['laser_fidelity'] += dec
    res['decisions']['total'] = sum(v for k, v in res['decisions'].items() if k != 'total')
    ok_scan = all(rc == 0 for rc in lf2['scan_rc'])
    res['all_pass'] = bool(res['all_pass_before_laser_check'] and ok_scan and
                           (found is None or lf2['equal'] == lf2['pairs'] == N_FIDELITY_LASER))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    write_manifest(pathlib.Path(a.out_dir), 'SHA256SUMS.prereg', 'checks')
    print(json.dumps({'laser': {k: v for k, v in lf2.items() if k != 'rows'}, 'all_pass': res['all_pass'],
                      'decisions_total': res['decisions']['total']}, indent=1))
    return 0 if res['all_pass'] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    for name in ('checks', 'checks-laser', 'checks-laser2', 'run'):
        s = sub.add_parser(name); lib(s); s.add_argument('--out-dir', required=True)
        s.add_argument('--work-dir', required=True); s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=2)
    for name in ('rollout', 'fit'):
        s = sub.add_parser(name); lib(s)
        s.add_argument('--arm', choices=ARMS, required=True)
        s.add_argument('--parent', type=int, choices=PARENTS, required=True)
        s.add_argument('--it', type=int, choices=range(ITERATIONS), required=True)
        s.add_argument('--work-dir', required=True); s.add_argument('--cdir', required=True)
        if name == 'rollout':
            s.add_argument('--steps', type=int, default=0); s.add_argument('--check', action='store_true')
    s = sub.add_parser('relabel'); lib(s)
    for k in ('--replay', '--states', '--model', '--model-sha256', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--full-states', default='')
    s = sub.add_parser('fresh'); lib(s)
    for k in ('--replay', '--model', '--model-sha256'):
        s.add_argument(k, required=True)
    for k in ('--seed', '--s', '--action'):
        s.add_argument(k, type=int, required=True)
    s.add_argument('--policy', choices=['teacher', 'student'], required=True)
    s = sub.add_parser('episode'); lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--stage', type=int, choices=[1, 3], required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--cap', type=int, required=True); s.add_argument('--stop-after', type=int, default=None)
    s = sub.add_parser('laser-scan'); lib(s)
    for k in ('--replay', '--states'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('anatomy'); lib(s)
    for k in ('--trace', '--states', '--model', '--model-sha256', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--prox-states', default=''); s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('card-label'); lib(s)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--stage', type=int, choices=[1, 3], required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'checks': cmd_checks, 'checks-laser': cmd_checks_laser, 'checks-laser2': cmd_checks_laser2,
            'laser-scan': cmd_laser_scan, 'run': cmd_run, 'rollout': cmd_rollout, 'fit': cmd_fit, 'relabel': cmd_relabel,
            'fresh': cmd_fresh, 'episode': cmd_episode, 'anatomy': cmd_anatomy, 'card-label': cmd_card_label,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
