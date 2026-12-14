#!/usr/bin/env python3
"""M69 (G6 LONG): teacher-v4 recovery segments from the students' own pre-hit states (on-policy v4 labels, k = 60)
-> anchored-PPO ARM vs M68's committed phase-5 CONTROL children (Stage 3 Easy + Stage 1 Normal).

claude/taisei-rsi-worker-brief-20261204-c.md task M69 (rank 1; supervisor Cycle 33 / dispatch Cycle 34). M68 was
stopped at its CP2 (ledger T-20261128-210, kind pivot): whole-episode v4 demos (off-policy states + demo starts) made
the students worse although the filtered v4 labels passed the label-quality gate.

H69 (brief): v4 labels help when they start from the states the student actually reaches before its own hits
  (on-policy, DAgger-style), not from v4's own trajectory. Adding v4 recovery segments from each training-rollout hit
  to the aux buffer raises Stage 3 Easy survival and Stage 1 Normal clears above the paired CONTROL without hurting
  Stage 1 Easy.

THIN WRAPPER, like M67 / M68: m68_filtered_demo_ppo.py (sha256 pinned, M68_SHA256), and through it the byte-identical
m67_v4_demo_ppo.py, m61_stage3_ppo.py and m65_teacher_v4.py, are imported unchanged (pins checked in every process).
  * Training = M68's CONTROL phase process (m67.cmd_phase_child --arm ctrl -> m61.cmd_phase): parents = the three
    verified E28r children (M63 model.pt), phases 0-5 alternating Stage 3 Easy (even) / Stage 1 Normal (odd),
    difficulty passed explicitly and checked at every reset / pre-step state, rollout seeds 97000+ / 90000+ / 91000+,
    torch seeds 100 p + j + 3,000,000, aux RNG default_rng([p, j]), Adam, recipe constants = T-20261128-207 CONTROL.
    No demo starts, no v4 whole-episode demos.
  * CONTROL = M68's committed phase-5 CONTROL children (evidence/m68_filtered_demo_ppo_20261204/m68_ctrl_of_<p>/
    cp2_model_phase5.pt, sha256 as cp2.json) -- not retrained; their validation numbers are the committed ones.
  * The one change (ARM): after each ARM training phase j (0-4; a phase-5 relabel would only feed a phase 6, which
    M69 does not run), for each hit at decision h of that process's rollouts (M57 rule: pre-step alive and post-step
    not alive; warm-up rollouts of phase 0 included; Stage 3 only h < 10,000; at most 12 hits per phase per chain,
    earliest first in rollout order):
      1. the student state at s0 = max(0, h - 60) is reached by replaying the rollout's committed action prefix from
         reset in a fresh process (training env stack: TSKILL3, the phase's stage / difficulty / training cap; every
         post-step digest checked against the committed step log, fail closed) -- one replay per episode, forked at
         each s0;
      2. teacher v4 = m65.play_v4 UNCHANGED (base planner by stage: v3.1 on Stage 3, v3-m3 on Stage 1; K = 15 / 30 /
         60; hold 8; H = 120; safe-set / probe children forked as in m65) runs on a SegmentEpisode (new class): its
         decision index 0 is the student state s0 (so m65's 'before_frame0' rule keeps every rewind inside the
         segment: the student's prefix is never changed), the probe stops at the segment end, the episode is "done"
         after 180 decisions (or at the episode end), and a hit on the committed segment path (a trapped hit) ends the
         search (the segment is then discarded). A rewind re-simulates the student's prefix from reset (m65's rule);
      3. re-simulation from scratch: a clean fork of the replay process (reset + committed prefix, digests checked)
         steps only the 180 committed v4 actions -- no probe, no safe set, no rewind -- recording the TSKILL3 features,
         the wall mask, the pre-step alive / invulnerable flags and the post views; the segment is ACCEPTED iff every
         post view (logical frame, x, y, alive, deaths) equals the search's and no hit occurs in it (m65.hits_of);
      4. accepted segments: their (state, v4 action) pairs enter the ARM aux buffer with sample weight 5 (M58
         convention: per-minibatch weights normalised to mean 1 over the valid labels; mask-invalid labels excluded,
         e17 rule) from the next phase on, as a buffer part directly after phase j's rollout part (FIFO 200k, m61
         buffer_plan unchanged); discarded segments are counted. A minibatch without relabelled states is computed
         exactly as e17.aux_loss_factory (same RNG draws, unweighted CE).
  * All replay / v4 / re-simulation frames (incl. oracle frames) are charged as decisions.
  * Mechanism check (determinism): ARM phase 0 must equal M68 CONTROL phase 0 (step log, train log, phase-0 model sha
    = M68 CONTROL phase-1 init_sha256), because relabels enter only from phase 1. Mismatch -> stop before phase 1.

Checkpoints (preregistered in one experiment_plan event citing M69):
  CP1: ARM phase 0 (3 chains) + its relabel. PASS iff phase-0 identity with M68 CONTROL 3/3; >= 70% of attempted hits
    give a hit-free replay-verified segment (pooled over the 3 chains); oracle-fatal (M25 oracle, M67 card rule) on a
    100-state sample of the new labels <= 8/100 per stage. Stage 3 sample = phase-0 labels (CP1); the Stage 1 Normal
    sample = phase-1 labels, checked right after the phase-1 relabels of all 3 chains, before any phase 2 starts
    (same threshold; FAIL -> stop).
  CP2: ARM phases 1-5 + validation of the 3 ARM phase-5 children on 96200-96203 / 96300-96303 (M68 CP2 child). PASS
    iff (ARM val score >= 1.03 x CONTROL arm mean 10,562.17 = 10,879.03, or ARM Normal val clears >= 11/12) and no
    ARM lineage with val S3 mean < 0.80 x its parent (parents' committed M68 val).
  CP3: dev evaluation (separate run; final criteria verbatim from the brief, see README).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m68_filtered_demo_ppo as m68  # noqa: E402
from m58_oracle_relabel import sha256, write_gz, read_gz, _lib, _env  # noqa: E402

m67, m61, m65 = m68.m67, m68.m61, m68.m65
M68_SHA256 = '7211568b5f55832ad8939ad1c4f0e74d4aa65d6766331cc1feec62ceb2c61139'   # m68_filtered_demo_ppo.py @ d5c7d2a4
PREREGISTRATION = 'T-20261128-211'
PREREG_MARK = 'M69 preregistration'
TASK_ID, EXPERIMENT = 'M69', 'E31r'
PARENTS = m67.PARENTS
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
M68_DIR = m68.OUT_DIR
OUT_DIR = EVIDENCE / 'm69_v4_recovery_ppo_20261205'
K_BACK, SEG_LEN, MAX_HITS, RELABEL_WEIGHT = 60, 180, 12, 5.0
S3_HIT_WINDOW = 10_000
LAST_PHASE = 5
RELABEL_PHASES = (0, 1, 2, 3, 4)
SEG_PHASE = {3: 's3e', 1: 's1n'}         # m65.PHASES entries: stage, difficulty, base planner
CP1_MIN_ACCEPT = Fraction(70, 100)
CARD_N, CARD_SEGS, CARD_PER_SEG, CARD_SEED, CARD_FATAL_MAX = 100, 10, 10, 6969, 8
CP2_SCORE_FACTOR, CP2_NORMAL_CLEARS_MIN, COLLAPSE = Fraction(103, 100), 11, Fraction(8, 10)
# Budget (preregistered): brief CP1 0.8M + the aux-buffer rebuild 0.45M (pipeline precondition, outside the brief's
# CP lines as in M68); CP2 1.7M; M69 total 5.0M incl. checks.
CHECKS_HARD_STOP, CP1_HARD_STOP, CP2_HARD_STOP, TOTAL_BUDGET = 650_000, 800_000, 1_700_000, 5_000_000
REBUILD_DECISIONS = 3 * m61.M54_ITERS * m61.M54_STEPS     # 450,000
RELABEL_RESERVE = 150_000          # cap of one relabel job (the child stops starting new segments before it)
SEG_WORST = 20_000                 # per-segment allowance used by that stop rule (replay to s0 charged on top)
CARD_WORST_PER_STATE = 2 * 120
WALL_LIMIT_S = int(3.5 * 3600)
SMOKE_PARENT = 48500
SMOKE_CHAIN = ((0, 3, 6144, 1024), (1, 1, 2048, 0))      # (process j, stage, steps, warm-up) -- pipeline check
SMOKE_MAX_HITS = 2
CHECK_LOG = EVIDENCE / 'm54_stage3_curriculum_20261201' / 'e24_s3cur_of_48500' / 'steps' / 'it0.steps.jsonl.gz'
CHECK_BLOCK, CHECK_MAX_HITS = (60500, 65799), 4      # M54's committed Stage 3 Easy training log (old student)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p):
    return f'm69_arm_of_{p}'


def m68_file_ok():
    return sha256(HERE / 'm68_filtered_demo_ppo.py') == M68_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan' and \
                PREREG_MARK in json.dumps(e.get('intervention', '')):
            return True
    return False


# ------------------------------------------------------------------ pure helpers (tested)
def is_hit(r):
    return bool(r['alive']) and not bool(r['post_alive'])


def select_hits(rows, stage, max_hits=MAX_HITS):
    """Hits of one training process's step log (rows in rollout order): pre alive and post not alive; Stage 3 only
    k < 10,000; the first max_hits in rollout order -> [{'g', 'ep', 'k', 's0'}]."""
    out = []
    for g, r in enumerate(rows):
        if not is_hit(r):
            continue
        if stage == 3 and r['k'] >= S3_HIT_WINDOW:
            continue
        out.append({'g': g, 'ep': int(r['ep']), 'k': int(r['k']), 's0': max(0, int(r['k']) - K_BACK)})
        if len(out) >= max_hits:
            break
    return out


def episode_rows(rows):
    """{ep: [rows with k = 0..n-1]} (each episode contiguous and starting at k = 0, else ValueError)."""
    out, cur = {}, None
    for r in rows:
        if r['ep'] != cur:
            if r['ep'] in out or r['k'] != 0:
                raise ValueError('episode not contiguous or not starting at k = 0')
            cur = r['ep']
            out[cur] = []
        if r['k'] != len(out[cur]):
            raise ValueError('k not consecutive')
        out[cur].append(r)
    return out


def weights_for_plan(plan, part_weights):
    """plan: m61.buffer_plan output [(part, start, stop)]; part_weights: [None (all 1) or list] -> flat weights."""
    w = []
    for i, s0, s1 in plan:
        pw = part_weights[i]
        w.extend([1.0] * (s1 - s0) if pw is None else [float(x) for x in pw[s0:s1]])
    return w


def normalised(w):
    m = math.fsum(w) / len(w)
    return [x / m for x in w]


def accept_segment(search_views, resim_views, first_alive, n_expected, ended):
    """(accepted, reason): the re-simulation reproduces every post view of the search and has no hit; the segment
    has SEG_LEN decisions unless the episode ended inside it."""
    if len(resim_views) != len(search_views):
        return False, 'length_mismatch'
    for a, b in zip(search_views, resim_views):
        if any(a[k] != b[k] for k in m65.ROW_KEYS):
            return False, 'resim_mismatch'
    if m65.hits_of(resim_views, first_alive):
        return False, 'hit_in_segment'
    if len(resim_views) < n_expected and not ended:
        return False, 'short_segment'
    return True, None


def card_pick(segments, seed, n=CARD_N, per_seg=CARD_PER_SEG):
    """segments: [{'id', 'eligible': [offsets]}] (accepted segments of one stage) -> [(id, offset)] (<= n): segments
    in a random.Random(seed) shuffled order of their sorted ids, <= per_seg random eligible offsets each, until n."""
    rng = random.Random(seed)
    segs = sorted(segments, key=lambda s: s['id'])
    order = list(range(len(segs)))
    rng.shuffle(order)
    out = []
    for i in order:
        el = sorted(segs[i]['eligible'])
        take = sorted(rng.sample(el, min(per_seg, len(el), n - len(out))))
        out.extend((segs[i]['id'], k) for k in take)
        if len(out) >= n:
            break
    return out


def fatal_count(rows):
    return m68.fatal_count(rows)


def cp1_pass(identity, attempted, accepted, fatal3):
    """identity: {p: bool}; fatal3 = (fatal, nonempty, labelled) for the Stage 3 card."""
    frac = Fraction(accepted, attempted) if attempted else Fraction(0)
    r = {'identity': {str(k): bool(v) for k, v in identity.items()}, 'identity_ok': len(identity) == 3 and all(identity.values()),
         'attempted': attempted, 'accepted': accepted, 'accept_fraction': float(frac),
         'accept_ok': attempted > 0 and frac >= CP1_MIN_ACCEPT,
         'stage3_card': list(fatal3) if fatal3 else None,
         'stage3_card_ok': bool(fatal3 and fatal3[2] == CARD_N and fatal3[0] <= CARD_FATAL_MAX)}
    r['pass'] = bool(r['identity_ok'] and r['accept_ok'] and r['stage3_card_ok'])
    return r


def card_ok(fatal):
    return bool(fatal and fatal[2] == CARD_N and fatal[0] <= CARD_FATAL_MAX)


def cp2_pass(arm_scores, arm_clears, arm_s3, parent_s3, ctrl_mean):
    """arm_scores / arm_clears / arm_s3 / parent_s3: {p: value}; ctrl_mean: CONTROL arm-mean val score (committed)."""
    am = sum((Fraction(v) for v in arm_scores.values()), Fraction(0)) / len(arm_scores)
    thr = CP2_SCORE_FACTOR * Fraction(ctrl_mean)
    clears = sum(arm_clears.values())
    collapsed = sorted(str(p) for p in arm_s3 if Fraction(arm_s3[p]) < COLLAPSE * Fraction(parent_s3[p]))
    signal = am >= thr or clears >= CP2_NORMAL_CLEARS_MIN
    return {'arm_mean_val_score': float(am), 'ctrl_mean_val_score': float(ctrl_mean), 'threshold': float(thr),
            'ratio': float(am / Fraction(ctrl_mean)), 'arm_normal_val_clears': clears,
            'normal_clears_min': CP2_NORMAL_CLEARS_MIN, 'signal_ok': bool(signal), 'collapsed': collapsed,
            'pass': bool(signal and not collapsed)}


def m68_ctrl_reference():
    """Committed M68 CP2 numbers: CONTROL children (val score, model sha) and parents' val Stage 3 mean S."""
    c2 = json.loads((M68_DIR / 'cp2' / 'cp2.json').read_text())
    ctrl = {p: c2['val'][m68.cand(p, 'ctrl')]['val_score'] for p in PARENTS}
    return {'ctrl_val_score': ctrl,
            'ctrl_mean': sum((Fraction(str(v)) for v in ctrl.values()), Fraction(0)) / 3,
            'ctrl_normal_clears': {p: c2['val'][m68.cand(p, 'ctrl')]['N_clears'] for p in PARENTS},
            'ctrl_model_sha256': {p: c2['training'][m68.cand(p, 'ctrl')]['model_phase5_sha256'] for p in PARENTS},
            'parent_val_s3': {p: c2['val'][f'parent_{p}']['S3_mean_S'] for p in PARENTS}}


# ------------------------------------------------------------------ v4 on a segment (new class; m65 logic unchanged)
class SegmentEpisode(m65.Episode):
    """m65.Episode whose decision 0 is the student's state s0 (reached by the caller); done after n decisions, at the
    episode end, or at a hit on the committed segment path (= a trapped hit: the segment will be discarded)."""

    def __init__(self, env, phase, seed, scorer, prefix_rows, obs0, n=SEG_LEN):
        self.env, self.phase, self.seed, self.scorer = env, phase, int(seed), scorer
        self.cost = {'parent_forward': 0, 'rewind': 0, 'probe': 0, 'eval_advance': 0, 'oracle_frames': 0}
        self.prefix_rows, self.n = prefix_rows, int(n)
        self.obs = self.first = obs0
        self.first_alive = bool(obs0['skill_state'][0])
        self.path, self.views, self.done, self.end, self.segment_hit = [], [], False, None, None

    def reset(self):
        """Rewind to s0: reset + re-simulation of the student's committed prefix (digests checked; m65's rule)."""
        obs, _ = self.env.reset(seed=self.seed)
        m65.check_difficulty(self.env, self.phase)
        for r in self.prefix_rows:
            m65.check_difficulty(self.env, self.phase)
            obs, _, term, trunc, info = self.env.step((int(r['move']), 0))
            self.cost['rewind'] += 1
            if int(info['digest']) != int(r['digest_after']) or term or trunc:
                raise RuntimeError('rewind: student prefix replay mismatch')
        self.obs, self.path, self.views, self.done, self.end, self.segment_hit = obs, [], [], False, None, None

    def step(self, a, counter='parent_forward'):
        prev_alive = self.views[-1]['alive'] if self.views else self.first_alive
        super().step(a, counter)
        if prev_alive and not self.views[-1]['alive']:
            self.segment_hit = len(self.views) - 1
            self.done = True
            self.end = dict(self.end or {}, segment_hit=self.segment_hit)
        elif not self.done and self.pos >= self.n:
            self.done = True
            self.end = {'segment_end': True}

    def probe(self):
        """Forked: base planner from here until the next hit, the episode end or the segment end."""
        env, phase, obs0, remaining = self.env, self.phase, self.obs, self.n - self.pos

        def run():
            obs, acts, hit = obs0, [], None
            while len(acts) < remaining:
                m65.check_difficulty(env, phase)
                a = self.planner(obs)
                pre_alive = bool(obs['skill_state'][0])
                obs, _, term, trunc, info = env.step((int(a), 0))
                acts.append(int(a))
                post_alive = bool(info.get('player_alive_after', obs['skill_state'][0]))
                if pre_alive and not post_alive:
                    hit = len(acts) - 1
                    break
                if term or trunc:
                    break
            return {'actions': acts, 'hit': hit}
        out = m65.fork_call(run)
        self.cost['probe'] += len(out['actions'])
        return out


def post_view(obs, info):
    v = m65.view(obs)
    v['alive'] = bool(info.get('player_alive_after', v['alive']))
    return v


# ------------------------------------------------------------------ child: relabel one training process's hits
def cmd_relabel(a):
    import numpy as np
    m61._install()
    m61._single_thread()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    from native_rl.ppo_v2 import movement_action_mask
    cdir, work = pathlib.Path(a.cdir), pathlib.Path(a.work_dir)
    j, p, smoke, chk = int(a.phase), int(a.parent), bool(a.smoke), bool(a.check_m54)
    smoke = smoke or chk
    log = read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
    stage = int(log[0]['stage'])
    if any(int(r['stage']) != stage for r in log) or (not smoke and stage != m61.phase_stage(j)):
        sys.exit('stage mismatch')
    if not smoke and not preregistered():
        sys.exit('M69 relabels need the M69 preregistration in the ledger')
    if chk:
        smoke = True
        block = CHECK_BLOCK
    else:
        block = m61.SMOKE_BLOCK if smoke else (m67.BLOCK[p], m67.BLOCK[p] + m61.BLOCK_WIDTH - 1)
    for r in log:
        s = int(r['ep'])
        if not block[0] <= s <= block[1] or s in m61.SEALED or (not smoke and m61.forbidden(s)):
            sys.exit(f'game seed {s} outside the training block')
    ph = SEG_PHASE[stage]
    d = m67.stage_difficulty(stage)
    if m65.PHASES[ph]['difficulty'] != d or m65.PHASES[ph]['stage'] != stage:
        sys.exit('v4 phase / difficulty mismatch')
    hits = select_hits(log, stage, CHECK_MAX_HITS if chk else (SMOKE_MAX_HITS if smoke else MAX_HITS))
    eps = episode_rows(log)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=d,
                    practice=False, max_frames=m61.TRAIN_CAP[stage], **REWARD_PRESETS['v2.1'])
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(str(out) + '.tmp')
    tmp.mkdir(exist_ok=True)
    cost = {'replay': 0, 'search': 0, 'resim': 0}
    segs, Xs, Ms, Ys = [], [], [], []
    inconsistent, skipped_budget = 0, []
    cap = int(a.max_decisions)
    t0 = time.time()
    by_ep = {}
    for h in hits:
        by_ep.setdefault(h['ep'], []).append(h)
    env = torch_ppo.TaiseiEnv(cfg)
    scorer = m65.make_scorer(env, ph)
    with env:
        for ep, hs in by_ep.items():
            rows = eps[ep]
            obs, _ = env.reset(seed=ep)
            st = env.prev[0]
            if int(st.difficulty) != d or int(st.stage_id) != stage:
                raise RuntimeError('reset difficulty / stage mismatch')
            k = 0
            for h in sorted(hs, key=lambda x: (x['s0'], x['k'])):
                if sum(cost.values()) + max(0, h['s0'] - k) + SEG_WORST > cap:
                    skipped_budget.append({'ep': ep, 'k': h['k']})
                    continue
                while k < h['s0']:
                    m65.check_difficulty(env, ph)
                    r = rows[k]
                    obs, _, term, trunc, info = env.step((int(r['move']), 0))
                    cost['replay'] += 1
                    if int(info['digest']) != int(r['digest_after']):
                        raise RuntimeError(f'replay digest mismatch ep {ep} k {k}')
                    k += 1
                s0 = h['s0']
                first_alive = bool(obs['skill_state'][0])
                if first_alive != bool(rows[s0]['alive']):
                    raise RuntimeError('pre-step alive flag differs from the step log at s0')
                obs0 = obs
                ts = time.time()

                def search():
                    ep_ = SegmentEpisode(env, ph, ep, scorer, rows[:s0], obs0, SEG_LEN)
                    res = m65.play_v4(ep_)
                    return {'actions': ep_.path, 'views': ep_.views, 'events': res['events'],
                            'backtracks': res['backtracks'], 'search_stop': res['search_stop'], 'cost': ep_.cost,
                            'charged': ep_.charged(), 'end': ep_.end, 'segment_hit': ep_.segment_hit}
                sr = m65.fork_call(search)
                cost['search'] += sr['charged']
                fpath = tmp / f'{ep}_{s0}_{h["k"]}.npz'

                def resim():
                    o = obs0
                    X, M, views, pre, dig, ended = [], [], [], [], [], False
                    for i, act in enumerate(sr['actions']):
                        m65.check_difficulty(env, ph)
                        X.append(torch_ppo.skill_features(o))
                        M.append(movement_action_mask(o))
                        pre.append([bool(o['skill_state'][0]), bool(o['player'][7])])
                        o, _, term, trunc, info = env.step((int(act), 0))
                        views.append(post_view(o, info))
                        dig.append(int(info['digest']))
                        if term or trunc:
                            ended = True
                            if i != len(sr['actions']) - 1:
                                raise RuntimeError('episode ended inside the re-simulated segment')
                    np.savez(fpath, X=np.asarray(X, np.float32).reshape(-1, 612), M=np.asarray(M, bool).reshape(-1, 18))
                    return {'views': views, 'pre': pre, 'digests': dig, 'ended': ended}
                vr = m65.fork_call(resim)
                cost['resim'] += len(sr['actions'])
                ended = bool(vr['ended'] or (sr['end'] or {}).get('term') or (sr['end'] or {}).get('trunc'))
                ok, why = accept_segment(sr['views'], vr['views'], first_alive, SEG_LEN, ended)
                if sr['segment_hit'] is not None:
                    inconsistent += int(ok)
                    ok, why = False, 'trapped_hit'
                z = np.load(fpath)
                lab = [int(x) for x in sr['actions']]
                valid = [bool(z['M'][i][lab[i]]) for i in range(len(lab))]
                student = [int(rows[s0 + i]['move']) for i in range(min(K_BACK, len(lab), len(rows) - s0))]
                seg = {'id': f'{p}_{j}_{ep}_{h["k"]}', 'parent': p, 'phase': j, 'stage': stage, 'ep': ep, 'h': h['k'],
                       'g': h['g'], 's0': s0, 'n': len(lab), 'accepted': ok, 'reason': why,
                       'actions': lab, 'pre': vr['pre'], 'digests': vr['digests'], 'first_alive': first_alive,
                       'trapped': sr['segment_hit'] is not None, 'backtracks': sr['backtracks'],
                       'search_stop': sr['search_stop'], 'events': sr['events'], 'cost': sr['cost'],
                       'charged_search': sr['charged'], 'ended': ended, 'labels_mask_invalid': valid.count(False),
                       'disagree_first60': sum(int(x != y) for x, y in zip(lab[:len(student)], student)),
                       'compared_first60': len(student), 'wall_s': round(time.time() - ts, 2)}
                segs.append(seg)
                if ok:
                    Xs.append(np.asarray(z['X'], np.float32))
                    Ms.append(np.asarray(z['M'], bool))
                    Ys.append(np.asarray(lab, np.int64))
                fpath.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    X = np.concatenate(Xs) if Xs else np.zeros((0, 612), np.float32)
    M = np.concatenate(Ms) if Ms else np.zeros((0, 18), bool)
    Y = np.concatenate(Ys) if Ys else np.zeros(0, np.int64)
    np.save(str(out) + '.X.npy', X)
    np.save(str(out) + '.M.npy', M)
    np.save(str(out) + '.Y.npy', Y)
    summ = {'task': TASK_ID, 'parent': p, 'phase': j, 'stage': stage, 'smoke': smoke, 'hits_in_log': sum(map(is_hit, log)),
            'hits_selected': len(hits), 'hits_attempted': len(segs), 'skipped_budget': skipped_budget,
            'search_trapped_but_resim_clean': inconsistent, 'max_decisions': cap, 'accepted': sum(s['accepted'] for s in segs),
            'discarded': {r: sum(s['reason'] == r for s in segs) for r in sorted({s['reason'] for s in segs if s['reason']})},
            'labels_added': int(len(Y)), 'labels_mask_invalid': int(sum(s['labels_mask_invalid'] for s in segs if s['accepted'])),
            'cost': cost, 'decisions': sum(cost.values()), 'wall_s': round(time.time() - t0, 1),
            'features_sha256': hashlib.sha256(X.tobytes()).hexdigest(), 'masks_sha256': hashlib.sha256(M.tobytes()).hexdigest(),
            'labels_sha256': hashlib.sha256(Y.tobytes()).hexdigest(), 'tskill3_cache_misses': _t3_misses()}
    write_gz(str(out) + '.segments.jsonl.gz', segs)
    pathlib.Path(str(out) + '.summary.json').write_text(json.dumps(summ, sort_keys=True) + '\n')
    print(json.dumps(summ, sort_keys=True), flush=True)
    sys.stdout.flush()
    os._exit(0)


def _t3_misses():
    import e23_tskill3_aux as e23
    return e23._T3.misses


def install_relabel_part(work, j, rel_prefix):
    """Work dir: phase{j}.{X,M,Y}.npy (m61 rollout part) -> phase{j}.roll.*.npy kept; phase{j}.* = rollout + accepted
    relabel states (appended), phase{j}.W.npy = 1 / RELABEL_WEIGHT. Idempotent (fails closed on a mismatch)."""
    import numpy as np
    work = pathlib.Path(work)
    for k in 'XMY':
        roll = work / f'phase{j}.roll.{k}.npy'
        if not roll.exists():
            shutil.copyfile(work / f'phase{j}.{k}.npy', roll)
    R = {k: np.load(work / f'phase{j}.roll.{k}.npy') for k in 'XMY'}
    L = {k: np.load(f'{rel_prefix}.{k}.npy') for k in 'XMY'}
    for k in 'XMY':
        np.save(work / f'phase{j}.{k}.npy', np.concatenate([R[k], L[k].astype(R[k].dtype)]))
    W = np.concatenate([np.ones(len(R['Y']), np.float32), np.full(len(L['Y']), RELABEL_WEIGHT, np.float32)])
    np.save(work / f'phase{j}.W.npy', W)
    meta = {'phase': j, 'rollout_states': int(len(R['Y'])), 'relabel_states': int(len(L['Y'])),
            'weight': RELABEL_WEIGHT, 'W_sha256': hashlib.sha256(W.tobytes()).hexdigest()}
    (work / f'phase{j}.relabel.json').write_text(json.dumps(meta, sort_keys=True) + '\n')
    return meta


def install_weighted(work, j, bdir, cdir):
    """Inside an ARM phase process j >= 1: e17.AuxBuffer -> WeightedAuxBuffer (weights of the initial buffer from
    the same m61 buffer_plan over the same parts, checked against the labels), e17.aux_loss_factory -> weighted CE
    (M58 convention). Telemetry written at exit."""
    import numpy as np
    import e17_ppo_aux_oracle as e17
    work, bdir = pathlib.Path(work), pathlib.Path(bdir)
    names = [bdir / f'it{i}' for i in range(m61.M54_ITERS)] + [work / f'phase{i}' for i in range(j)]
    sizes = [len(np.load(str(n) + '.Y.npy', mmap_mode='r')) for n in names]
    pw = [None] * m61.M54_ITERS
    for i in range(j):
        rel = json.loads((work / f'phase{i}.relabel.json').read_text())
        W = np.load(work / f'phase{i}.W.npy')
        if len(W) != sizes[m61.M54_ITERS + i] or rel['rollout_states'] + rel['relabel_states'] != len(W):
            raise SystemExit(f'relabel part phase{i} inconsistent')
        pw.append(W)
    plan = m61.buffer_plan(sizes)
    W0 = np.asarray(weights_for_plan(plan, pw), np.float32)
    Y0 = np.concatenate([np.load(str(names[i]) + '.Y.npy', mmap_mode='r')[s0:s1] for i, s0, s1 in plan])
    tel = {'phase': j, 'initial_buffer': int(len(W0)), 'initial_relabel_rows': int((W0 != 1).sum()),
           'calls': 0, 'relabel_drawn': 0, 'weighted_calls': 0, 'drawn': 0,
           'plan': [[names[i].name, int(s0), int(s1)] for i, s0, s1 in plan]}
    base = e17.AuxBuffer

    class WeightedAuxBuffer(base):
        def __init__(self, cap=e17.BUFFER_CAP):
            super().__init__(cap)
            self.W, self._first = np.zeros(0, np.float32), True

        def add(self, g, X, M, Y):
            Ya = np.asarray(Y, np.int64)
            if self._first:
                if len(Ya) != len(W0) or not np.array_equal(Ya, Y0):
                    raise RuntimeError('weighted buffer: initial labels differ from the plan')
                w, self._first = W0, False
            else:
                w = np.ones(len(Ya), np.float32)
            super().add(g, X, M, Y)
            W = np.concatenate([self.W, w])
            self.W = W[len(W) - len(self.Y):] if len(W) > len(self.Y) else W
            if len(self.W) != len(self.Y):
                raise RuntimeError('weights / buffer length mismatch')

    def factory(buf, rng, lam=1.0, batch=64):
        import torch
        import torch.nn.functional as F
        from native_rl.ppo_v2 import apply_movement_mask

        def fn(model):
            n = len(buf)
            if n == 0:
                return None, {'n': 0, 'excluded_masked_label': 0}
            ix = rng.choice(n, size=min(batch, n), replace=False)
            y = buf.Y[ix]
            m = buf.M[ix]
            valid = m[np.arange(len(ix)), y]
            excl = int((~valid).sum())
            if not valid.any():
                return None, {'n': 0, 'excluded_masked_label': excl}
            x = torch.as_tensor(buf.X[ix][valid])
            logits = apply_movement_mask(model(x)[0], m[valid].tolist())
            yt = torch.as_tensor(y[valid])
            w = buf.W[ix][valid]
            tel['calls'] += 1
            tel['drawn'] += int(valid.sum())
            nr = int((w != 1).sum())
            tel['relabel_drawn'] += nr
            if nr == 0:
                loss = F.cross_entropy(logits, yt)                      # = e17.aux_loss_factory
            else:
                tel['weighted_calls'] += 1
                wt = torch.as_tensor(np.asarray(normalised(w.tolist()), np.float32))
                loss = (F.cross_entropy(logits, yt, reduction='none') * wt).mean()
            acc = float((logits.argmax(dim=1) == yt).float().mean())
            return lam * loss, {'n': int(valid.sum()), 'loss': float(loss.detach()), 'accuracy': acc,
                                'excluded_masked_label': excl, 'n_relabel': nr}
        return fn
    e17.AuxBuffer = WeightedAuxBuffer
    e17.aux_loss_factory = factory
    m67.EXIT_HOOKS.append(lambda: m67._write_json(pathlib.Path(cdir) / 'relabel_aux' / f'phase{j}.json', tel))


def cmd_phase_child(argv):
    argv = list(argv)
    weighted = m67._pop(argv, '--m69-weighted', flag=True) or False
    smoke = '--smoke-stage' in argv
    if not smoke and not preregistered():
        sys.exit('M69 training phases need the M69 preregistration in the ledger')
    if '--arm' in argv:
        sys.exit('the M69 phase child runs M68 CONTROL (m67 --arm ctrl) itself')
    j = int(argv[argv.index('--phase') + 1])
    if weighted:
        if j < 1:
            sys.exit('relabels enter from phase 1 on')
        install_weighted(argv[argv.index('--work-dir') + 1], j, argv[argv.index('--buffer-dir') + 1],
                         argv[argv.index('--cdir') + 1])
    elif not smoke and j >= 1:
        sys.exit('ARM phases >= 1 must use the weighted relabel buffer')
    return m67.cmd_phase_child(argv + ['--arm', 'ctrl'])


def cmd_card_label(a):
    """e13b lazy query (M25_BESTOF_H120) of the v4 label at segment states, with the stage, its difficulty and the
    training cap (M61 / M67 card path)."""
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    st = int(a.stage)
    ol.TASK = dict(ol.TASK, stage_id=st, difficulty=m67.stage_difficulty(st), max_frames=m61.TRAIN_CAP[st])
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


def apply():
    if not m68_file_ok():
        raise SystemExit('m68_filtered_demo_ppo.py differs from the pinned M68 driver (sha256) -- refusing to run')
    m68.apply()
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.ME = list(ME)


# ------------------------------------------------------------------ orchestration
class Run:
    def __init__(self, a):
        self.a = a
        self.slots = m61.Slots(a.nproc)

    def run(self, cmd, log, env=None, prio=1):
        self.slots.acquire(prio)
        try:
            return m67._run(cmd, log, env=env)
        finally:
            self.slots.release()


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def rebuild_job(R, bud, p, it):
    d = pathlib.Path(R.a.work_dir) / 'rebuild' / str(p)
    d.mkdir(parents=True, exist_ok=True)
    key = f'rebuild_{p}_it{it}'
    if (d / f'it{it}.summary.json').exists():
        return
    if not bud.reserve(key, m61.M54_STEPS):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rc, wall = R.run(m67.ME + ['rebuild', *_lib(R.a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
                     d / f'it{it}.log', env=_env(R.a.nothreads_shim), prio=2)
    bud.settle(key, m61.M54_STEPS, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': m61.M54_STEPS})


def phase_job(R, bud, p, j, work, cdir, smoke=None, weighted=False):
    a = R.a
    key = f'train_{cdir.name}_phase{j}'
    total = smoke[1] if smoke else m61.phase_total(j)
    if (work / f'state_phase{j}.json').exists():
        return True
    if not bud.reserve(key, total):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return False
    cmd = m61._phase_cmd(a, p, j, work, cdir, smoke=smoke) + (['--m69-weighted'] if weighted else [])
    rc, wall = R.run(cmd, str(work / f'phase{j}.log'), env=_env(a.nothreads_shim), prio=0)
    ok = rc == 0 and (work / f'state_phase{j}.json').exists()
    bud.settle(key, total, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': total})
    print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} total {bud.total()}', flush=True)
    return ok


def relabel_job(R, bud, p, j, work, cdir, smoke=False):
    a = R.a
    key = f'relabel_{cdir.name}_phase{j}'
    pre = cdir / 'relabel' / f'phase{j}'
    if pathlib.Path(str(pre) + '.summary.json').exists():
        install_relabel_part(work, j, pre)
        return True
    if not bud.reserve(key, RELABEL_RESERVE):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return False
    cmd = ME + ['relabel', *_lib(a), '--parent', str(p), '--phase', str(j), '--cdir', str(cdir), '--work-dir', str(work),
                '--out-prefix', str(pre), '--max-decisions', str(RELABEL_RESERVE)] + (['--smoke'] if smoke else [])
    pre.parent.mkdir(parents=True, exist_ok=True)
    rc, wall = R.run(cmd, str(work / f'relabel{j}.log'), env=_env(a.nothreads_shim), prio=0)
    sp = pathlib.Path(str(pre) + '.summary.json')
    ok = rc == 0 and sp.exists()
    used = json.loads(sp.read_text())['decisions'] if ok else RELABEL_RESERVE
    bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
    print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}', flush=True)
    if ok:
        for k in 'XMY':        # relabel arrays live in the work dir (sha256 in the summary)
            shutil.move(f'{pre}.{k}.npy', work / f'relabel{j}.{k}.npy')
        install_relabel_part(work, j, work / f'relabel{j}')
    return ok


def segments_of(cdirs, phases):
    out = []
    for cdir in cdirs:
        for j in phases:
            f = cdir / 'relabel' / f'phase{j}.segments.jsonl.gz'
            if f.exists():
                out.extend(dict(s, _cdir=str(cdir)) for s in read_gz(f))
    return out


def eligible(seg):
    return [i for i, (alive, inv) in enumerate(seg['pre']) if alive and not inv]


def card_jobs(R, bud, cdirs, phases, stage, card_dir, n=CARD_N):
    """Oracle-fatal card of the new labels of one stage: card_pick over the accepted segments; one e13b card-label
    process per segment (replay of the student's committed prefix + the segment, digests checked)."""
    a = R.a
    segs = [s for s in segments_of(cdirs, phases) if s['accepted'] and s['stage'] == stage]
    pick = card_pick([{'id': s['id'], 'eligible': eligible(s)} for s in segs], CARD_SEED + stage, n=n)
    card_dir.mkdir(parents=True, exist_ok=True)
    _w(card_dir / 'sample.json', {'stage': stage, 'pick': pick, 'segments_in_pool': len(segs), 'seed': CARD_SEED + stage})
    by = {}
    for sid, i in pick:
        by.setdefault(sid, []).append(i)
    segd = {s['id']: s for s in segs}

    def one(sid):
        s = segd[sid]
        lp = card_dir / f'{sid}.labels.jsonl.gz'
        if lp.exists():
            return
        rows = read_gz(pathlib.Path(s['_cdir']) / 'steps' / f'phase{s["phase"]}.steps.jsonl.gz')
        eprow = [r for r in rows if r['ep'] == s['ep']]
        upto = max(by[sid])
        rp = [{'k': r['k'], 'move': int(r['move']), 'digest_after': int(r['digest_after'])} for r in eprow[:s['s0']]]
        rp += [{'k': s['s0'] + i, 'move': int(s['actions'][i]), 'digest_after': int(s['digests'][i])} for i in range(upto + 1)]
        tg = {str(s['s0'] + i): {'query': [int(s['actions'][i])]} for i in by[sid]}
        worst = len(rp) + len(tg) * CARD_WORST_PER_STATE
        key = f'card_{sid}'
        if not bud.reserve(key, worst):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return
        rpf, tf = card_dir / f'{sid}.replay.jsonl.gz', card_dir / f'{sid}.targets.json'
        write_gz(rpf, rp)
        tf.write_text(json.dumps(tg) + '\n')
        rc, wall = R.run(ME + ['card-label', *_lib(a), '--stage', str(stage), '--seed', str(s['ep']), '--replay', str(rpf),
                               '--targets', str(tf), '--out', str(lp)], card_dir / f'{sid}.log',
                         env=_env(a.nothreads_shim), prio=0)
        ok = rc == 0 and lp.exists()
        used = (len(rp) + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        if ok:
            (card_dir / f'{sid}.log').unlink()
            rpf.unlink()
        else:
            lp.unlink(missing_ok=True)
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
    ts = [threading.Thread(target=one, args=(sid,)) for sid in by]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return card_rows(cdirs, card_dir)


def card_rows(cdirs, card_dir):
    smp = json.loads((card_dir / 'sample.json').read_text())
    segd = {s['id']: s for s in segments_of(cdirs, range(LAST_PHASE))}
    rows, missing = [], 0
    by = {}
    for sid, i in smp['pick']:
        by.setdefault(sid, []).append(i)
    for sid, ii in by.items():
        lp = card_dir / f'{sid}.labels.jsonl.gz'
        if not lp.exists():
            missing += 1
            continue
        s = segd[sid]
        got = {int(r['k']): r for r in read_gz(lp)}
        for i in ii:
            k = s['s0'] + i
            if k in got:
                rows.append({'id': sid, 'k': k, 'i': i, 'label': int(s['actions'][i]), 'q': got[k]['query']})
    return rows, missing


def identity_check(out, p, work):
    """ARM phase 0 vs M68 CONTROL phase 0: step log, train log (phase 0 rows), model sha (= M68 phase-1 init)."""
    a_dir, c_dir = pathlib.Path(out) / cand(p), M68_DIR / m68.cand(p, 'ctrl')
    r = {}
    try:
        r['step_log'] = read_gz(a_dir / 'steps' / 'phase0.steps.jsonl.gz') == read_gz(c_dir / 'steps' / 'phase0.steps.jsonl.gz')
        tr = [json.loads(l) for l in (a_dir / 'train.jsonl').read_text().splitlines()]
        tc = [json.loads(l) for l in (c_dir / 'train.jsonl').read_text().splitlines()]
        r['train_log'] = [x for x in tr if x['phase'] == 0] == [x for x in tc if x['phase'] == 0]
        pc = [json.loads(l) for l in (c_dir / 'phases.jsonl').read_text().splitlines()]
        pa = [json.loads(l) for l in (a_dir / 'phases.jsonl').read_text().splitlines()]
        r['m68_phase1_init_sha256'] = [x for x in pc if x['phase'] == 1][0]['init_sha256']
        st = json.loads((pathlib.Path(work) / 'state_phase0.json').read_text())
        r['arm_phase0_model_sha256'] = st['model_sha256']
        if sha256(pathlib.Path(work) / 'model_phase0.pt') != st['model_sha256']:
            raise ValueError('model_phase0.pt sha256 differs from state_phase0.json')
        r['model'] = r['arm_phase0_model_sha256'] == r['m68_phase1_init_sha256']
        r['pass'] = bool(r['step_log'] and r['train_log'] and r['model'])
    except (FileNotFoundError, IndexError, KeyError, ValueError) as exc:
        r['pass'], r['error'] = False, repr(exc)
    return r


def _provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
            'python': sys.version.split()[0], 'torch': torch.__version__, 'm68_sha256': M68_SHA256,
            'm67_sha256': m68.M67_SHA256, 'm61_sha256': m67.M61_SHA256, 'm65_sha256': m67.M65_SHA256}


def cmd_checks(a):
    """Before the preregistration: pins, parents, M68 CONTROL references, the aux-buffer rebuild of the 3 lineages
    (pipeline precondition, 450,000) and a pipeline smoke on seeds 47900+ (parent 48500: Stage 3 Easy 6,144 decisions
    incl. 1,024 warm-up -> relabel of <= 2 hits -> Stage 1 Normal 2,048 with the weighted buffer -> card-label of the
    first accepted segment's eligible states (<= 5)). No training-block, validation, dev or sealed seed is played."""
    apply()
    out = pathlib.Path(a.out_dir)
    ck = out / 'checks'
    ck.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work_dir)
    R = Run(a)
    bud = m67.Budget(ck / 'budget.json', 0, CHECKS_HARD_STOP)
    ref = m68_ctrl_reference()
    res = {'m68_sha256_ok': m68_file_ok(), 'm67_sha256_ok': m68.m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(),
           'm65_sha256_ok': m67.m65_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'ctrl_models_sha256_ok': {str(p): sha256(M68_DIR / m68.cand(p, 'ctrl') / 'cp2_model_phase5.pt')
                                     == ref['ctrl_model_sha256'][p] for p in PARENTS},
           'm68_reference': {'ctrl_val_score': {str(k): v for k, v in ref['ctrl_val_score'].items()},
                             'ctrl_mean': float(ref['ctrl_mean']), 'cp2_threshold': float(CP2_SCORE_FACTOR * ref['ctrl_mean']),
                             'parent_val_s3': {str(k): v for k, v in ref['parent_val_s3'].items()},
                             'ctrl_normal_clears': {str(k): v for k, v in ref['ctrl_normal_clears'].items()}},
           'seed_audit': m67.seed_audit(), 'provenance': _provenance(a)}
    t0 = time.time()
    ths = [threading.Thread(target=rebuild_job, args=(R, bud, p, it)) for p in PARENTS for it in range(m61.M54_ITERS)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    res['rebuild'] = {str(p): m61.rebuild_ok(a.work_dir, p)[0] for p in PARENTS}
    sw, sc = work / 'smoke', out / 'checks' / 'smoke'
    sw.mkdir(parents=True, exist_ok=True)
    sc.mkdir(parents=True, exist_ok=True)
    sm = {}
    if all(res['rebuild'].values()):
        j0, st0, n0, w0 = SMOKE_CHAIN[0]
        sm['phase0'] = phase_job(R, bud, SMOKE_PARENT, j0, sw, sc, smoke=(st0, n0, w0))
        if sm['phase0']:
            sm['relabel0'] = relabel_job(R, bud, SMOKE_PARENT, 0, sw, sc, smoke=True)
        if sm.get('relabel0'):
            j1, st1, n1, w1 = SMOKE_CHAIN[1]
            sm['phase1'] = phase_job(R, bud, SMOKE_PARENT, j1, sw, sc, smoke=(st1, n1, w1), weighted=True)
            segs = read_gz(sc / 'relabel' / 'phase0.segments.jsonl.gz')
            acc = [s for s in segs if s['accepted']]
            if acc:
                rows, missing = card_jobs(R, bud, [sc], [0], 3, sc / 'card', n=5)
                sm['card_rows'] = len(rows)
                sm['card_missing'] = missing
        sm['relabel_summary'] = json.loads((sc / 'relabel' / 'phase0.summary.json').read_text()) \
            if (sc / 'relabel' / 'phase0.summary.json').exists() else None
        sm['relabel_aux'] = json.loads((sc / 'relabel_aux' / 'phase1.json').read_text()) \
            if (sc / 'relabel_aux' / 'phase1.json').exists() else None
        if (sw / 'phase0.relabel.json').exists():
            sm['part'] = json.loads((sw / 'phase0.relabel.json').read_text())
    res['smoke'] = sm
    res['budget'] = json.loads((ck / 'budget.json').read_text())
    res['decisions'] = sum(res['budget']['charged'].values())
    res['wall_s'] = round(time.time() - t0, 1)
    res['pass'] = bool(res['m68_sha256_ok'] and res['m67_sha256_ok'] and res['m61_sha256_ok'] and res['m65_sha256_ok']
                       and all(res['parent_sha256_ok'].values()) and all(res['ctrl_models_sha256_ok'].values())
                       and all(res['rebuild'].values()) and sm.get('phase1') and res['seed_audit']['pass'])
    _w(ck / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('budget',)}, indent=1, default=float))
    return 0 if res['pass'] else 1


def cmd_check_relabel(a):
    """Pipeline check before the preregistration (the smoke rollout had no hit): relabel the first 4 hits of M54's
    committed Stage 3 Easy log (e24_s3cur_of_48500 it0, seeds 60500+, an old student; no M69 seed), then a Stage 1
    Normal smoke phase 1 (2,048, seeds 47900+) whose buffer holds those relabel rows (weighted path), then the card
    path on <= 5 of their states."""
    apply()
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    ck = out / 'checks'
    R = Run(a)
    bud = m67.Budget(ck / 'budget.json', 0, CHECKS_HARD_STOP)
    cdir = ck / 'relabel_m54'
    (cdir / 'steps').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CHECK_LOG, cdir / 'steps' / 'phase0.steps.jsonl.gz')
    w1 = work / 'relabel_m54'
    w1.mkdir(parents=True, exist_ok=True)
    pre = cdir / 'relabel' / 'phase0'
    pre.parent.mkdir(parents=True, exist_ok=True)
    key = 'check_relabel_m54'
    res = {}
    if not pathlib.Path(str(pre) + '.summary.json').exists():
        if not bud.reserve(key, RELABEL_RESERVE):
            sys.exit('checks budget')
        rc, wall = R.run(ME + ['relabel', *_lib(a), '--parent', str(SMOKE_PARENT), '--phase', '0', '--cdir', str(cdir),
                               '--work-dir', str(w1), '--out-prefix', str(pre), '--check-m54'],
                         str(w1 / 'relabel0.log'), env=_env(a.nothreads_shim), prio=0)
        sp = pathlib.Path(str(pre) + '.summary.json')
        used = json.loads(sp.read_text())['decisions'] if rc == 0 and sp.exists() else RELABEL_RESERVE
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
        if rc != 0:
            sys.exit('check relabel failed')
        for k in 'XMY':
            shutil.move(f'{pre}.{k}.npy', w1 / f'relabel0.{k}.npy')
    res['relabel'] = json.loads(pathlib.Path(str(pre) + '.summary.json').read_text())
    segs = read_gz(str(pre) + '.segments.jsonl.gz')
    res['segments'] = [{k: s[k] for k in ('id', 'h', 's0', 'n', 'accepted', 'reason', 'backtracks', 'charged_search',
                                          'disagree_first60', 'labels_mask_invalid', 'wall_s')} for s in segs]
    # weighted smoke phase 1: smoke phase-0 rollout part + these relabel rows
    sw, sw2, sc2 = work / 'smoke', work / 'smoke2', ck / 'smoke2'
    sw2.mkdir(parents=True, exist_ok=True)
    for f in ('model_phase0.pt', 'state_phase0.json'):
        shutil.copyfile(sw / f, sw2 / f)
    for k in 'XMY':
        shutil.copyfile(sw / f'phase0.roll.{k}.npy', sw2 / f'phase0.{k}.npy')
    res['part'] = install_relabel_part(sw2, 0, w1 / 'relabel0')
    j1, st1, n1, w1_ = SMOKE_CHAIN[1]
    res['phase1_ok'] = phase_job(R, bud, SMOKE_PARENT, j1, sw2, sc2, smoke=(st1, n1, w1_), weighted=True)
    res['relabel_aux'] = json.loads((sc2 / 'relabel_aux' / 'phase1.json').read_text()) \
        if (sc2 / 'relabel_aux' / 'phase1.json').exists() else None
    if any(s['accepted'] for s in segs):
        rows, missing = card_jobs(R, bud, [cdir], [0], 3, ck / 'card_m54', n=5)
        res['card'] = {'rows': len(rows), 'missing': missing, 'fatal': list(fatal_count(rows)) if rows else None}
    res['budget_charged_total'] = sum(json.loads((ck / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res['phase1_ok'] and res['relabel']['hits_attempted'] > 0 and res.get('card', {}).get('rows', 0) > 0
                       and res['relabel_aux'] and res['relabel_aux']['initial_relabel_rows'] == res['part']['relabel_states'])
    _w(ck / 'check_relabel.json', res)
    print(json.dumps(res, indent=1, default=float))
    return 0 if res['pass'] else 1


def _budget(out, name, limit):
    return m67.Budget(pathlib.Path(out) / name / 'budget.json', 0, limit)


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M69 preregistration in the ledger')
    apply()
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    for p in PARENTS:
        if not m61.rebuild_ok(a.work_dir, p)[0]:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    (out / 'cp1').mkdir(parents=True, exist_ok=True)
    R = Run(a)
    bud = _budget(out, 'cp1', CP1_HARD_STOP)
    meta = {'starts_utc': [time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())], 'provenance': _provenance(a)}
    t0 = time.time()

    def chain0(p):
        cdir, work = out / cand(p), work0 / cand(p)
        cdir.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        if phase_job(R, bud, p, 0, work, cdir):
            idn = identity_check(out, p, work)
            _w(cdir / 'identity_phase0.json', idn)
            if idn['pass']:
                relabel_job(R, bud, p, 0, work, cdir)
    ths = [threading.Thread(target=chain0, args=(p,)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    cdirs = [out / cand(p) for p in PARENTS]
    if all((c / 'relabel' / 'phase0.summary.json').exists() for c in cdirs):
        card_jobs(R, bud, cdirs, [0], 3, out / 'cp1' / 'card_stage3')
    meta['wall_s'] = round(time.time() - t0, 1)
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _w(out / 'cp1' / 'run_meta.json', meta)
    return cp1_finalize(out)


def relabel_stats(cdirs, phases):
    segs = segments_of(cdirs, phases)
    att = len(segs)
    acc = sum(s['accepted'] for s in segs)
    by = {}
    for s in segs:
        k = f"{s['parent']}_phase{s['phase']}"
        b = by.setdefault(k, {'attempted': 0, 'accepted': 0, 'discarded': {}, 'labels_added': 0, 'trapped': 0,
                              'disagree_first60': 0, 'compared_first60': 0, 'labels_mask_invalid': 0})
        b['attempted'] += 1
        b['accepted'] += int(s['accepted'])
        b['trapped'] += int(s['trapped'])
        if s['accepted']:
            b['labels_added'] += s['n']
            b['labels_mask_invalid'] += s['labels_mask_invalid']
        else:
            b['discarded'][s['reason']] = b['discarded'].get(s['reason'], 0) + 1
        b['disagree_first60'] += s['disagree_first60']
        b['compared_first60'] += s['compared_first60']
    return {'attempted': att, 'accepted': acc, 'by_chain_phase': by}


def cp1_finalize(out):
    out = pathlib.Path(out)
    cdirs = [out / cand(p) for p in PARENTS]
    idn = {}
    for p in PARENTS:
        f = out / cand(p) / 'identity_phase0.json'
        idn[p] = json.loads(f.read_text())['pass'] if f.exists() else False
    st = relabel_stats(cdirs, [0])
    cd = out / 'cp1' / 'card_stage3'
    fat = None
    if (cd / 'sample.json').exists():
        rows, missing = card_rows(cdirs, cd)
        fat = fatal_count(rows)
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION,
           'cp1': cp1_pass(idn, st['attempted'], st['accepted'], fat), 'relabel': st,
           'identity_detail': {str(p): json.loads((out / cand(p) / 'identity_phase0.json').read_text())
                               if (out / cand(p) / 'identity_phase0.json').exists() else None for p in PARENTS}}
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res['decisions_cp1'] = sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('train_', 'relabel_', 'card_')}
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['hard_stop'] = CP1_HARD_STOP
    _w(out / 'cp1' / 'cp1.json', res)
    write_manifest(out)
    print(json.dumps({k: res[k] for k in ('cp1', 'decisions_cp1', 'decisions_by_kind')}, indent=1, default=float))
    return 0


def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M69 preregistration in the ledger')
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
    if not c1['cp1']['pass']:
        sys.exit('CP1 did not pass: no phase 1')
    apply()
    R = Run(a)
    bud = _budget(out, 'cp2', CP2_HARD_STOP)
    mp = out / 'cp2' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = _provenance(a)
    _w(mp, meta)
    t0 = time.time()
    status = {p: True for p in PARENTS}

    def seg(p, phases):
        cdir, work = out / cand(p), work0 / cand(p)
        for j in phases:
            if not status[p]:
                return
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
                status[p] = False
                return
            if not phase_job(R, bud, p, j, work, cdir, weighted=True):
                status[p] = False
                return
            if j in RELABEL_PHASES and not relabel_job(R, bud, p, j, work, cdir):
                status[p] = False
                return

    def all_run(phases):
        ths = [threading.Thread(target=seg, args=(p, phases)) for p in PARENTS]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    all_run([1])                       # phase 1 + its relabel, then the Stage 1 card (CP1 threshold, per stage)
    cdirs = [out / cand(p) for p in PARENTS]
    s1 = None
    if all(status.values()):
        rows, missing = card_jobs(R, bud, cdirs, [1], 1, out / 'cp2' / 'card_stage1')
        s1 = fatal_count(rows)
    meta['stage1_card'] = list(s1) if s1 else None
    meta['stage1_card_ok'] = card_ok(s1)
    _w(mp, meta)
    if meta['stage1_card_ok']:
        all_run([2, 3, 4, 5])
        ths = []
        for p in PARENTS:
            work, cdir = work0 / cand(p), out / cand(p)
            if not (status[p] and (work / f'state_phase{LAST_PHASE}.json').exists()):
                continue
            model = work / f'model_phase{LAST_PHASE}.pt'
            shutil.copyfile(model, cdir / f'cp2_model_phase{LAST_PHASE}.pt')
            shutil.copyfile(work / f'state_phase{LAST_PHASE}.json', cdir / f'cp2_state_phase{LAST_PHASE}.json')
            sha = sha256(model)
            for st in (3, 1):
                for s in m67.VAL_SEEDS[st]:
                    ths.append(threading.Thread(target=m68.val_job, args=(R, bud, cand(p), model, sha, st, s,
                                                                         cdir / f'val_phase{LAST_PHASE}', 1)))
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return cp2_finalize(out)


def cp2_finalize(out):
    out = pathlib.Path(out)
    ref = m68_ctrl_reference()
    meta = json.loads((out / 'cp2' / 'run_meta.json').read_text())
    vals = {p: m68.val_summary(out / cand(p) / f'val_phase{LAST_PHASE}') for p in PARENTS}
    complete = all(v is not None for v in vals.values())
    res = {'task': TASK_ID, 'checkpoint': 'CP2', 'preregistration': PREREGISTRATION, 'complete': complete,
           'stage1_card': meta.get('stage1_card'), 'stage1_card_ok': meta.get('stage1_card_ok'),
           'm68_reference': {'ctrl_val_score': {str(k): v for k, v in ref['ctrl_val_score'].items()},
                             'ctrl_mean': float(ref['ctrl_mean']),
                             'parent_val_s3': {str(k): v for k, v in ref['parent_val_s3'].items()},
                             'ctrl_normal_clears': {str(k): v for k, v in ref['ctrl_normal_clears'].items()}}}
    score = {p: (m67.val_score(v['s3']['mean_S'], v['s1']['clears']) if v else None) for p, v in vals.items()}
    if complete and meta.get('stage1_card_ok'):
        res['cp2'] = cp2_pass(score, {p: vals[p]['s1']['clears'] for p in PARENTS},
                              {p: vals[p]['s3']['mean_S'] for p in PARENTS},
                              {p: Fraction(str(ref['parent_val_s3'][p])) for p in PARENTS}, ref['ctrl_mean'])
    else:
        res['cp2'] = {'pass': False, 'reason': 'Stage 1 card failed' if meta.get('stage1_card_ok') is False
                      else 'incomplete (infrastructure failure, budget or wall stop)'}
    res['val'] = {cand(p): ({'S3_mean_S': float(v['s3']['mean_S']),
                             'S3_per_seed': [m61.episode_value(r) for r in v['s3']['per_seed']],
                             'S3_deaths': v['s3']['deaths'], 'N_clears': v['s1']['clears'], 'N_deaths': v['s1']['deaths'],
                             'bombs': v['s3']['bombs'] + v['s1']['bombs'],
                             'fatal_outward': (v['s3']['fatal_outward'] or 0) + (v['s1']['fatal_outward'] or 0),
                             'difficulty_ok': v['s3']['difficulty_ok'] and v['s1']['difficulty_ok'],
                             'val_score': float(score[p])} if v else None) for p, v in vals.items()}
    cdirs = [out / cand(p) for p in PARENTS]
    res['relabel'] = relabel_stats(cdirs, RELABEL_PHASES)
    res['training'] = {}
    for p in PARENTS:
        cdir = out / cand(p)
        ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] if (cdir / 'phases.jsonl').exists() else []
        aux = [json.loads((cdir / 'relabel_aux' / f'phase{j}.json').read_text()) for j in range(1, LAST_PHASE + 1)
               if (cdir / 'relabel_aux' / f'phase{j}.json').exists()]
        dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(LAST_PHASE + 1)
               if (cdir / 'difficulty' / f'phase{j}.json').exists()]
        res['training'][cand(p)] = {
            'phases_done': len(ph), 'decisions_per_s': [x['decisions_per_s'] for x in ph],
            'episodes_started': [x['episodes_started'] for x in ph],
            'relabel_rows_in_buffer_at_start': [x['initial_relabel_rows'] for x in aux],
            'relabel_drawn': [x['relabel_drawn'] for x in aux], 'aux_drawn': [x['drawn'] for x in aux],
            'difficulty_reported': [x['reported'] for x in dif],
            'model_phase5_sha256': sha256(cdir / f'cp2_model_phase{LAST_PHASE}.pt')
            if (cdir / f'cp2_model_phase{LAST_PHASE}.pt').exists() else None}
    bud = json.loads((out / 'cp2' / 'budget.json').read_text())
    res['decisions_cp2'] = sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('train_', 'relabel_', 'card_', 'val_')}
    c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
    ck = json.loads((out / 'checks' / 'checks.json').read_text())
    res['decisions_m69_so_far'] = res['decisions_cp2'] + c1['decisions_cp1'] + ck['decisions']
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP2_HARD_STOP
    _w(out / 'cp2' / 'cp2.json', res)
    write_manifest(out)
    print(json.dumps({k: res[k] for k in ('cp2', 'decisions_cp2', 'val', 'stage1_card')}, indent=1, default=float))
    return 0


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_recompute(a):
    """Recompute CP1 (and CP2 if present) from the committed files."""
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if sha256(out / n) != d]
    res = {'manifest_mismatches': bad}
    cdirs = [out / cand(p) for p in PARENTS]
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        idn = {p: json.loads((out / cand(p) / 'identity_phase0.json').read_text())['pass'] for p in PARENTS}
        st = relabel_stats(cdirs, [0])
        rows, _ = card_rows(cdirs, out / 'cp1' / 'card_stage3')
        again = cp1_pass(idn, st['attempted'], st['accepted'], fatal_count(rows))
        res['cp1_reproduced'] = json.loads(json.dumps(again, default=float)) == com['cp1']
        res['cp1_pass'] = again['pass']
    if (out / 'cp2' / 'cp2.json').exists():
        com = json.loads((out / 'cp2' / 'cp2.json').read_text())
        ref = m68_ctrl_reference()
        vals = {p: m68.val_summary(out / cand(p) / f'val_phase{LAST_PHASE}') for p in PARENTS}
        if all(v is not None for v in vals.values()) and com.get('stage1_card_ok'):
            rows, _ = card_rows(cdirs, out / 'cp2' / 'card_stage1')
            score = {p: m67.val_score(v['s3']['mean_S'], v['s1']['clears']) for p, v in vals.items()}
            again = cp2_pass(score, {p: vals[p]['s1']['clears'] for p in PARENTS},
                             {p: vals[p]['s3']['mean_S'] for p in PARENTS},
                             {p: Fraction(str(ref['parent_val_s3'][p])) for p in PARENTS}, ref['ctrl_mean'])
            res['cp2_reproduced'] = (json.loads(json.dumps(again, default=float)) == com['cp2']
                                     and list(fatal_count(rows)) == com['stage1_card'])
            res['cp2_pass'] = again['pass']
        else:
            res['cp2_reproduced'] = com['cp2'].get('pass') is False
    print(json.dumps(res))
    ok = not bad and res.get('cp1_reproduced', True) and res.get('cp2_reproduced', True)
    return 0 if ok else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply()
        return cmd_phase_child(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
    for name in ('checks', 'check-relabel', 'cp1', 'cp2'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=float, default=WALL_LIMIT_S)
    s = sub.add_parser('relabel')
    lib(s)
    for k in ('--cdir', '--work-dir', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--parent', type=int, required=True)
    s.add_argument('--phase', type=int, required=True)
    s.add_argument('--smoke', action='store_true')
    s.add_argument('--max-decisions', type=int, default=RELABEL_RESERVE)
    s.add_argument('--check-m54', action='store_true', help='pipeline check on CHECK_LOG (seeds 60500-65799)')
    s = sub.add_parser('card-label')
    lib(s)
    s.add_argument('--stage', type=int, choices=(1, 3), required=True)
    s.add_argument('--seed', type=int, required=True)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    for name in ('cp1-finalize', 'cp2-finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    if a.mode in ('relabel', 'card-label'):
        apply()
    if hasattr(a, 'out_dir'):
        a.out_dir = pathlib.Path(a.out_dir)
    return {'checks': cmd_checks, 'check-relabel': cmd_check_relabel, 'cp1': cmd_cp1, 'cp2': cmd_cp2, 'relabel': cmd_relabel, 'card-label': cmd_card_label,
            'cp1-finalize': lambda x: cp1_finalize(x.evidence_dir), 'cp2-finalize': lambda x: cp2_finalize(x.evidence_dir),
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
