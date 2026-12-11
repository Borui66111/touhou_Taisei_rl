#!/usr/bin/env python3
"""M106 (LONG, lane A): learned Bomb -- distil the fixed M98 Bomb rule into the policy's skill head.

Brief claude/taisei-rsi-worker-brief-20261211-c.md task M106 (rank 1, lane A; supervisor Cycle 65).
H106: supervised skill labels from the fixed M98 Bomb rule, added to the M87 shield-distillation recipe, give a
LEARNED-ONLY policy (no shield, no rule at test time; the policy's own skill head decides Bombs, stock-masked) that
survives Stage 3 Easy better than the same recipe without Bomb labels.

THIN WRAPPER over research/rsi/m90_scale_distill.py (sha256 pinned; through it the pinned M87 / M75 / M68 / M67 / M61
phase process = the M87 ARM recipe: lr 1e-4 with the saved Adam restored, gamma .999, GAE .95, entropy .01, aux CE
lambda 1 / batch 64 / FIFO 200k, labels v3.1 (Stage 3 Easy, even index, 10k cap) / v3-m3 (Stage 1 Normal, odd index,
20k cap), wall mask on, torch seed 100 p + j + 8,700,000). Pinned and never edited: tti_shield_bomb.py (c3c14a5b...),
tti_shield_ext.py (4690b012...), m98_shield_bomb.py (f40ef906..., recorded; its rule lives in tti_shield_bomb).
  * Parent per lineage = M87 ARM index-71 chain state (m90.index71: file == committed state == runner manifest); FIFO
    window of indices 64..71 restored by m90.prepare (digest-checked replay of M87 ARM's committed steps logs).
  * Two arms, indices 72..89, same rollout seeds (lane-A blocks 136000-136249 / 136250-136499 / 136500-136749, episode
    counter restarted at 0), same torch seeds, everything else the M87 ARM recipe; one factor differs:
      CONTROL ('ctrl'): every rollout decision goes through S30F (tti_shield_ext.shield_action_ext(h = 30, fallback =
        True), wrapped by tti_shield_bomb.BombGuard with BombState(enabled = False) and executed through the pinned
        tti_shield_bomb.make_bomb_env -- the M98 CONTROL stack); the policy's movement action is sampled first, the
        shield's action is executed, PPO stores it with its log-probability under the policy's distribution and the
        decision's aux movement label is the shield's action when it overrides (as M87); skill forced NONE (as M87).
      ARM-B ('bomb'): identical stack with BombState(enabled = True) = the M98 rule (S30F fallback AND t_new <= 10 AND
        stock > 0 AND no Bomb active -> Bomb on the same step, executed by the pinned Bomb env); the skill head is
        unforced: native skill mask only (torch_ppo.skill_action_mask, force_skill_none = False). The policy's skill
        is sampled first (RNG as CONTROL), then the executed skill is the rule's: 1 on a rule-Bomb decision (rule
        request AND Bomb valid under the native skill mask), else 0 -- i.e. rule-overridden skill actions are treated
        exactly as M87 treats shield-overridden movement: the EXECUTED skill is stored with its log-probability under
        the policy's masked skill distribution (post-posed update). Aux skill label = the executed skill (1 on rule-Bomb
        decisions, 0 on all other decisions); skill aux CE (lambda 1) per PPO minibatch on 64 states drawn uniformly
        from the arm's own labelled decisions of indices 72..j-1 (FIFO 200k) plus 8 label-1 states drawn uniformly with
        replacement from those decisions (positive oversampling = the class weight; none while the buffer holds no
        label-1 state), masked by the decision's native skill mask, own RNG (default_rng([p, j, 106])).
  * CP1 at index 80, CP2 at index 89 (brief, verbatim; see cp1_rule / cp2_rule). Validation / dev episodes are
    LEARNED-ONLY (no shield, no rule): M87 CP2's dev child (m54 episode child = torch_ppo.evaluate, deterministic
    argmax, wall mask on, M56 difficulty observer, every cap 20,000) with force_skill_none = False for 'unforced'
    episodes (skill = argmax of the native-masked skill logits) and True for 'forced'; a read-only observer records
    per decision the S30F reason the shield would have given (report: Bomb precision), the masked P(Bomb) and
    fails closed on a non-finite valid skill logit.
Execution: GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded): one job per lineage = window restore ->
both chains 72 -> 89 in parallel (CP1 validation of the index-80 models on spare slots) -> outputs committed back and
collected with manifests. Training 81..89 runs in the same job (as M90: the FIFO window is not committed); index-89
models are evaluated only after an unambiguous CP1 pass in the ledger.

Modes: phase / restore / val-episode (children), m106-cp1 / m106-cp2 (runner entries), checks / seed-scan / collect /
  cp1-compute / cp2-compute (worker side).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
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

TASK_ID, EXPERIMENT = 'M106', 'E39learnedbomb'
PREREG_MARK = 'M106 preregistration'
CP1_MARK = 'M106 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm106_learned_bomb_20261211'
M90_SHA256 = '9ec04264a3d7f3863bd82bf6712e40367e3b7bdda57c90c2b87f0eaa6e2c2610'   # m90_scale_distill.py @ 6d71ac40
TSB_SHA256 = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'   # tti_shield_bomb.py (M98)
TTI_EXT_SHA256 = '4690b0129d02af1f6cce4ee45f5e4e71bb39df3a1f2a46b9c301cc256938f2ab'  # tti_shield_ext.py (M93)
M98_SHA256 = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'   # m98_shield_bomb.py (recorded)
PARENTS = [48500, 48600, 48700]
ARMS = ('ctrl', 'bomb')
START, LO, CP1_INDEX, HI = 71, 72, 80, 89
H_STAR, FALLBACK = 30, True
BLOCK106 = {48500: 136000, 48600: 136250, 48700: 136500}
BLOCK_WIDTH106 = 250
LANE_A106 = (136000, 136999)
SCAN_BLOCKS = [(136000, 136999)]
RESERVED = (136750, 136999)                     # pipeline + validation: never a rollout seed
PIPELINE_SEEDS = list(range(136790, 136800))    # step 0 / checks only (never counted)
VAL106 = {'s3e': (3, 1, list(range(136800, 136808))),
          's1h': (1, 3, list(range(136850, 136858))),
          's1e': (1, 1, list(range(136900, 136904)))}
DEV_SEEDS = list(range(42152, 42168))
DEV106 = {'s3e': (3, 1, DEV_SEEDS), 's1h': (1, 3, DEV_SEEDS), 's1n': (1, 2, DEV_SEEDS), 's1e': (1, 1, DEV_SEEDS)}
SEALED = range(43000, 43100)
# skill aux (ARM-B)
SKILL_LAMBDA, SKILL_BATCH, SKILL_POS, SKILL_BUFFER_CAP = 1.0, 64, 8, 200_000
# CP1 validation design: (who, skill mode) -> role
VAL_MODELS = (('bomb', 'unforced', 'primary'), ('ctrl', 'forced', 'primary'), ('ctrl', 'unforced', 'report'))
# CP2 dev design, queue order = priority (report entries are cut first)
CP2_PRIMARY = [('bomb', 'unforced', 's3e'), ('ctrl', 'forced', 's3e'), ('bomb', 'unforced', 's1n'),
               ('bomb', 'unforced', 's1e')]
CP2_REPORT = [('bomb', 'unforced', 's1h'), ('ctrl', 'forced', 's1h'), ('ctrl', 'forced', 's1n'),
              ('ctrl', 'forced', 's1e')]
# budgets (decisions)
PHASE_DECISIONS = 25_088
CAP20 = 20_000
EP_WORST = CAP20 + 15
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                                       # 200,704
TRAIN_JOB = 2 * (HI - LO + 1) * PHASE_DECISIONS                              # 903,168
VAL_JOB_WORST = 3 * 20 * EP_WORST                                            # 1,200,900
JOB_HARD_STOP = 2_305_000          # 200,704 + 903,168 + 1,200,900 = 2,304,772
CP1_HARD_STOP = 3 * JOB_HARD_STOP  # 6,915,000
CP2_JOB_HARD_STOP = 1_580_000      # primary worst 64 x 20,015 = 1,280,960; report fills the rest (cut first)
CHECKS_HARD_STOP = 330_000
PLUMB_SHIFT = 30.0                 # checks (c2) only: Bomb-logit bias shift of the plumbing model
BUDGET, TOTAL_HARD_STOP = 10_000_000, 12_000_000
JOB_WALL_S = 5.0 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP1_JOB = 'm106-cp1-20261211'
CP2_JOB = 'm106-cp2-20261211'

# criteria (brief 2026-12-11-c, verbatim)
CP1_RATIO = Fraction(105, 100)
CP1_BOMBS_LO, CP1_BOMBS_HI = Fraction(3, 10), Fraction(4)
CP1_EASY_MIN = 10
UNAMBIGUOUS_REL = Fraction(2, 100)
M87_ARM71_DEV = Fraction(141781, 16)            # 8,861.3125 = M87 ARM-71 dev S3 20k arm mean (M87 cp2.json)
CP2_RATIO, CP2_FALSIFY_RATIO = Fraction(110, 100), Fraction(102, 100)
CP2_NORMAL_MIN, CP2_EASY_MIN = 42, 46


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, arm):
    return f'm106_{arm}_of_{p}'


# ------------------------------------------------------------------ pure rules
def value20(rep):
    """Stage 3 value at the 20k cap (QA-15): 20,000 if cleared, else alive frames."""
    return CAP20 if rep.get('cleared') else int(rep['alive_frames'])


def arm_mean(values_by_lineage):
    """Mean of the per-lineage means (equal seed counts per lineage)."""
    return sum(Fraction(sum(v), len(v)) for v in values_by_lineage.values()) / len(values_by_lineage)


def skill_label(arm, rule_request, bomb_valid):
    """Executed / stored skill of a rollout decision = its aux skill label: 1 iff ARM-B AND the M98 rule requested a
    Bomb at this decision AND the native skill mask allows a Bomb; else 0 (CONTROL: always 0)."""
    return int(arm == 'bomb' and bool(rule_request) and bool(bomb_valid))


def cp1_rule(v):
    """v = {'bomb': {p: {'s3_values': [8 x value20], 's3_bombs': [8 x confirmed Bombs], 'e_clears': int}},
            'ctrl': {p: {'s3_values': [8 x value20]}}}   (ARM-B unforced, CONTROL forced; index 80, val)
    PASS iff ARM-B S3 val 20k arm mean >= 1.05 x CONTROL's AND ARM-B learned (natively confirmed) Bombs per S3
    episode in [0.3, 4.0] AND ARM-B Easy guard >= 10/12. Unambiguous (self-continue): > 2 % relative margin over the
    ratio threshold, Bombs per episode inside [0.3 x 1.02, 4.0 x 0.98], Easy >= 11/12."""
    mb = arm_mean({p: v['bomb'][p]['s3_values'] for p in PARENTS})
    mc = arm_mean({p: v['ctrl'][p]['s3_values'] for p in PARENTS})
    n_ep = sum(len(v['bomb'][p]['s3_bombs']) for p in PARENTS)
    bpe = Fraction(sum(sum(int(b) for b in v['bomb'][p]['s3_bombs']) for p in PARENTS), n_ep)
    ec = sum(int(v['bomb'][p]['e_clears']) for p in PARENTS)
    t = CP1_RATIO * mc
    c = {'s3_ratio': mb >= t, 'bombs_band': CP1_BOMBS_LO <= bpe <= CP1_BOMBS_HI, 'easy': ec >= CP1_EASY_MIN}
    un = {'s3_ratio': mb > t * (1 + UNAMBIGUOUS_REL),
          'bombs_band': CP1_BOMBS_LO * (1 + UNAMBIGUOUS_REL) <= bpe <= CP1_BOMBS_HI * (1 - UNAMBIGUOUS_REL),
          'easy': ec >= CP1_EASY_MIN + 1}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 's3_arm_mean_20k': {'bomb': mb, 'ctrl': mc},
            'ratio_bomb_ctrl': mb / mc if mc else None, 's3_threshold': t, 'bombs_per_s3_episode': bpe,
            'easy_clears': ec, 'verdict_if_fail': 'FALSIFIED'}


def cp2_rule(v):
    """v = {'bomb': {p: {'s3_values': [16], 'n_clears': int, 'e_clears': int}}, 'ctrl': {p: {'s3_values': [16]}}}
    (index 89, dev, learned-only). SUPPORTED iff ARM-B S3 dev 20k arm mean >= 1.10 x CONTROL's AND >= 8,861.31 (M87
    ARM-71) AND ARM-B Normal >= 42/48 AND Easy >= 46/48. FALSIFIED iff S3 ratio < 1.02. Else INDETERMINATE."""
    mb = arm_mean({p: v['bomb'][p]['s3_values'] for p in PARENTS})
    mc = arm_mean({p: v['ctrl'][p]['s3_values'] for p in PARENTS})
    nc = sum(int(v['bomb'][p]['n_clears']) for p in PARENTS)
    ec = sum(int(v['bomb'][p]['e_clears']) for p in PARENTS)
    r = mb / mc
    c = {'s3_ratio': mb >= CP2_RATIO * mc, 's3_abs': mb >= M87_ARM71_DEV, 'normal': nc >= CP2_NORMAL_MIN,
         'easy': ec >= CP2_EASY_MIN}
    verdict = 'SUPPORTED' if all(c.values()) else 'FALSIFIED' if r < CP2_FALSIFY_RATIO else 'INDETERMINATE'
    return {'conditions': c, 'verdict': verdict, 's3_arm_mean_20k': {'bomb': mb, 'ctrl': mc}, 'ratio_bomb_ctrl': r,
            'normal_clears': nc, 'easy_clears': ec}


def bomb_precision(rows, window=30):
    """Report: of the decisions where an unforced policy issued a Bomb (row[2] == 1), the share taken within `window`
    decisions before (inclusive) a decision whose read-only S30F reason is 'fallback' (row[3] == 3). rows = val
    observer rows [k, move, skill, reason, ...] of one episode."""
    fb = [i for i, r in enumerate(rows) if int(r[3]) == 3]
    bombs = [i for i, r in enumerate(rows) if int(r[2]) == 1]
    hit = 0
    j = 0
    for i in bombs:
        while j < len(fb) and fb[j] < i:
            j += 1
        hit += int(j < len(fb) and fb[j] - i <= window)
    return {'bomb_decisions': len(bombs), 'within_window_of_fallback': hit, 'window': window}


def _ledger_events():
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def prereg_id():
    for e in _ledger_events():
        if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and \
                str(e.get('intervention', '')).startswith(TASK_ID):
            return e['event_id']
    return None


def cp2_gate(events):
    """Gate for every dev episode: the M106 CP1 measurement event, if it records an unambiguous pass."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and \
                e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True:
            return e['event_id']
    return None


def cp2_gate_id():
    return cp2_gate(_ledger_events())


# ------------------------------------------------------------------ wiring
def m90mod():
    if sha256(HERE / 'm90_scale_distill.py') != M90_SHA256:
        raise SystemExit('m90_scale_distill.py differs from the pinned M90 driver (sha256)')
    import m90_scale_distill as m90
    return m90


def check_pins():
    for f, h in (('tti_shield_bomb.py', TSB_SHA256), ('tti_shield_ext.py', TTI_EXT_SHA256),
                 ('m98_shield_bomb.py', M98_SHA256)):
        if sha256(HERE / f) != h:
            raise SystemExit(f'{f} differs from its pin (sha256)')


def bind():
    """M90's bind() (M87 rebound to the M90 recipe), then M106's names, blocks, index range and budget; M90's own
    bind / ME are rebound so that m90.prepare re-enters here."""
    m90 = m90mod()
    check_pins()
    if not hasattr(m90, '_m106_orig_bind'):
        m90._m106_orig_bind = m90.bind
    m87 = m90._m106_orig_bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    m87.BLOCK87 = dict(BLOCK106)
    m87.BLOCK_WIDTH87 = BLOCK_WIDTH106
    m87.LANE_B = LANE_A106
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    if not hasattr(m87, '_m106_orig_apply87'):
        m87._m106_orig_apply87 = m87.apply87
    m87.apply87 = apply106
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply106():
    """M87's apply87 (M75 recipe, rebound constants), plus the M106 pipeline / validation range as forbidden for
    rollouts."""
    import m87_shield_distill as m87
    m75 = m87._m106_orig_apply87()
    m61 = m75.m61
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ phase child (training), both arms
class _S:
    x = None            # input vector of the last batch-1 policy forward (the decision forward)
    fwd = 0
    used_fwd = -1
    obs = None          # decision-state observation (innermost env layer)
    cur = None          # movement part of the current decision's row
    pending_label = None
    pending_skill = None
    rows = []           # [chosen, executed, over, t_chosen, t_new, fallback, request, drawn_skill, stored_skill,
    #                      mask_none, mask_bomb, mask_special]


def skill_buffer_parts(work, j):
    """[(phase index, n)] of the arm's own labelled phases 72..j-1 kept by a FIFO of SKILL_BUFFER_CAP decisions."""
    import numpy as np
    sizes = [(i, len(np.load(pathlib.Path(work) / f'phase{i}.S.npy', mmap_mode='r'))) for i in range(LO, j)]
    keep, out = SKILL_BUFFER_CAP, []
    for i, n in reversed(sizes):
        if keep <= 0:
            break
        take = min(n, keep)
        out.append((i, n - take, n))
        keep -= take
    return list(reversed(out))


class SkillBuffer:
    """ARM-B skill aux data: X (policy inputs, phase<i>.X.npy), S (labels), K (native skill masks) of phases 72..j-1."""
    def __init__(self, work, j):
        import numpy as np
        self.parts = skill_buffer_parts(work, j)
        X, S, K = [], [], []
        for i, s0, s1 in self.parts:
            X.append(np.load(pathlib.Path(work) / f'phase{i}.X.npy', mmap_mode='r')[s0:s1])
            S.append(np.load(pathlib.Path(work) / f'phase{i}.S.npy')[s0:s1].astype(np.int64))
            K.append(np.load(pathlib.Path(work) / f'phase{i}.K.npy')[s0:s1].astype(bool))
        self.X = X
        self.offsets = np.cumsum([0] + [len(s) for s in S])
        self.S = np.concatenate(S) if S else np.zeros(0, np.int64)
        self.K = np.concatenate(K) if K else np.zeros((0, 3), bool)
        self.pos = np.flatnonzero(self.S == 1)

    def __len__(self):
        return len(self.S)

    def rows(self, idx):
        import numpy as np
        part = np.searchsorted(self.offsets, idx, side='right') - 1
        return np.stack([self.X[q][i - self.offsets[q]] for q, i in zip(part, idx)]).astype(np.float32)


def skill_aux_factory(buf, rng, lam=SKILL_LAMBDA, batch=SKILL_BATCH, n_pos=SKILL_POS):
    """aux_loss_fn(model) -> (loss or None, stats): masked CE of the skill head on `batch` uniform + `n_pos`
    label-1 states (with replacement; none if the buffer holds no label-1 state). Own RNG only."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from native_rl import torch_ppo

    def fn(model):
        if len(buf) == 0:
            return None, {'skill_n': 0}
        idx = rng.integers(0, len(buf), size=batch)
        if len(buf.pos):
            idx = np.concatenate([idx, rng.choice(buf.pos, size=n_pos, replace=True)])
        x = torch.as_tensor(buf.rows(idx))
        y = torch.as_tensor(buf.S[idx])
        k = buf.K[idx]
        if not k[np.arange(len(idx)), buf.S[idx]].all():
            raise RuntimeError('skill label not valid under its native skill mask (fail closed)')
        sl = torch_ppo.apply_skill_action_mask(model(x)[1], k)
        ce = F.cross_entropy(sl, y)
        return lam * ce, {'skill_n': int(len(idx)), 'skill_ce': float(ce.detach()),
                          'skill_pos_drawn': int((buf.S[idx] == 1).sum()), 'skill_buffer': int(len(buf)),
                          'skill_buffer_pos': int(len(buf.pos))}
    return fn


def combine_aux(move_fn, skill_fn):
    def fn(model):
        loss, st = move_fn(model)
        sl, sst = skill_fn(model)
        if sl is not None:
            loss = sl if loss is None else loss + sl
        st = dict(st or {})
        st.update(sst)
        return loss, st
    return fn


def check_phase_rows(steps, rows, bomb_rec, arm):
    """Fail-closed consistency of one phase: every decision has a row; executed movement / stored skill == the steps
    log; stored skill == skill_label(arm, request, Bomb mask-valid); the Bomb env's injected steps == the rule-request
    decisions; CONTROL: no request, no Bomb."""
    out = {'decisions': len(steps), 'rows': len(rows)}
    ok = len(rows) == len(steps)
    mism = [i for i, (r, s) in enumerate(zip(rows, steps)) if int(r[1]) != int(s['move']) or int(r[8]) != int(s['skill'])]
    lab = [i for i, r in enumerate(rows) if int(r[8]) != skill_label(arm, r[6], r[10])]
    req = [i for i, r in enumerate(rows) if int(r[6])]
    out.update(row_mismatches=len(mism), label_mismatches=len(lab), requests=len(req),
               bomb_env_steps=len(bomb_rec.get('bomb_steps', [])),
               bomb_env_steps_equal_requests=list(bomb_rec.get('bomb_steps', [])) == req,
               rule_bomb_labels=sum(int(r[8]) for r in rows),
               requests_bomb_masked=sum(1 for r in rows if int(r[6]) and not int(r[10])),
               confirmed=int(bomb_rec.get('confirmed', 0)),
               drawn_nonzero=sum(1 for r in rows if int(r[7]) != 0),
               overrides=sum(int(r[2]) for r in rows), fallbacks=sum(int(r[5]) for r in rows))
    ok = ok and not mism and not lab and out['bomb_env_steps_equal_requests']
    if arm == 'ctrl':
        ok = ok and not req and out['rule_bomb_labels'] == 0
    out['ok'] = bool(ok)
    return out


def install106(arm, p, j, work, cdir):
    """Rollout + update patch of one phase process (both arms; see the module docstring)."""
    import numpy as np
    import torch
    import m61_stage3_ppo as m61
    import m67_v4_demo_ppo as m67
    import tti_shield_ext
    import tti_shield_bomb as tsb
    from native_rl import torch_ppo
    m61._install()                     # TSKILL3 first: it requires the unpatched env class
    work, cdir = pathlib.Path(work), pathlib.Path(cdir)
    (cdir / 'bomb').mkdir(parents=True, exist_ok=True)
    st = tsb.BombState(enabled=(arm == 'bomb'))

    class ObsRec(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            _S.obs = obs
            return obs, info

        def step(self, action):
            out = super().step(action)
            _S.obs = out[0]
            return out

    BombEnv = tsb.make_bomb_env(ObsRec, st, str(cdir / 'bomb' / f'phase{j}.json'))

    class Executed(BombEnv):
        """The harness passes (executed move, stored skill); the pinned Bomb env receives skill 0 and issues the
        rule's Bomb itself (st.pending), exactly as in M98."""
        def step(self, action):
            want, _S.pending_skill = _S.pending_skill, None
            if want is None or int(action[1]) != int(want):
                raise RuntimeError('executed skill != the decision row (fail closed)')
            if bool(want) and not st.pending:
                raise RuntimeError('stored Bomb without a pending rule Bomb (fail closed)')
            return super().step((int(action[0]), tsb.SKILL_NONE))
    torch_ppo.TaiseiEnv = Executed

    class TrainExt:
        """M93 ExtGuard semantics on the training decision: rows [move, a, over, t_chosen, t_new, fallback]."""
        def __init__(self):
            self.rows = []

        def __call__(self, obs, move):
            a, over, info = tti_shield_ext.shield_action_ext(_S.x, _S.lg, int(move), H_STAR, FALLBACK)
            self.rows.append([int(move), int(a), int(over), info.get('t_chosen'), info.get('t_new'),
                              int(info.get('reason') == 'fallback')])
            return int(a)
    inner = TrainExt()
    guard = tsb.BombGuard(inner, st)

    def hook(mod, inp, out):
        if isinstance(out, tuple) and len(out) == 3 and out[0].dim() == 2 and out[0].shape == (1, 18) \
                and inp and inp[0].dim() == 2 and inp[0].shape[0] == 1:
            _S.x = inp[0].detach()[0].tolist()
            _S.fwd += 1
    torch.nn.modules.module.register_module_forward_hook(hook)
    base = torch_ppo.Categorical

    class Cat(base):
        def sample(self, sample_shape=torch.Size()):
            a = super().sample(sample_shape)
            shp = tuple(self.logits.shape)
            if shp == (1, 18):
                if _S.fwd == _S.used_fwd or _S.x is None or _S.obs is None:
                    raise RuntimeError('no fresh policy forward / observation for this decision (fail closed)')
                if _S.cur is not None or _S.pending_label is not None or _S.pending_skill is not None:
                    raise RuntimeError('previous decision not consumed (fail closed)')
                _S.used_fwd = _S.fwd
                _S.lg = self.logits[0].tolist()
                chosen = int(a.item())
                n_req = len(st.requests)
                act = guard(_S.obs, chosen)
                r = inner.rows[-1]
                _S.pending_label = (bool(r[2]), int(act))
                _S.cur = [chosen, int(act), int(r[2]), r[3], r[4], int(r[5]), int(len(st.requests) > n_req)]
                return torch.as_tensor([int(act)], dtype=a.dtype)
            if shp == (1, 3):
                if _S.cur is None:
                    raise RuntimeError('skill sampled without a movement decision (fail closed)')
                lg = self.logits[0].tolist()
                mask = [int(math.isfinite(v)) for v in lg]
                stored = skill_label(arm, _S.cur[6], mask[1])
                _S.pending_skill = stored
                _S.rows.append(_S.cur + [int(a.item()), stored] + mask)
                _S.cur = None
                return torch.as_tensor([stored], dtype=a.dtype)
            return a
    torch_ppo.Categorical = Cat
    orig_label = m61.teacher_label

    def teacher_label(env, obs, stage):
        a31, s31, a3, n_nm, n_ov = orig_label(env, obs, stage)
        if _S.pending_label is None:
            raise RuntimeError('env step without a shielded decision (fail closed)')
        over, act = _S.pending_label
        _S.pending_label = None
        return (act if over else a31), s31, a3, n_nm, n_ov
    m61.teacher_label = teacher_label
    orig_train = torch_ppo.train
    meta = {'phase': j, 'arm': arm, 'parent': p}

    def train(cfg, **kw):
        if kw.get('force_skill_none') is not True or kw.get('skill_action_mask') is not True:
            raise RuntimeError('unexpected recipe skill settings (fail closed)')
        meta.update(stage=int(cfg.stage_id), max_frames=int(cfg.max_frames), difficulty=int(cfg.difficulty))
        if arm == 'bomb':
            kw['force_skill_none'] = False
            buf = SkillBuffer(work, j) if j > LO else None
            meta.update(skill_buffer_parts=buf.parts if buf else [], skill_buffer=len(buf) if buf else 0,
                        skill_buffer_pos=int(len(buf.pos)) if buf else 0)
            if buf is not None:
                kw['aux_loss_fn'] = combine_aux(kw['aux_loss_fn'],
                                                skill_aux_factory(buf, np.random.default_rng([p, j, 106])))
        meta['force_skill_none'] = kw['force_skill_none']
        return orig_train(cfg, **kw)
    torch_ppo.train = train

    def finish():
        import m57_death_anatomy as m57
        steps = m57.read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
        bp = cdir / 'bomb' / f'phase{j}.json'
        brec = json.loads(bp.read_text()) if bp.exists() else {}
        chk = check_phase_rows(steps, _S.rows, brec, arm)
        d = cdir / 'skill'
        d.mkdir(parents=True, exist_ok=True)
        m57.write_gz(d / f'phase{j}.rows.jsonl.gz', _S.rows)
        S = np.asarray([r[8] for r in _S.rows], np.int8)
        K = np.asarray([r[9:12] for r in _S.rows], bool)
        np.save(work / f'phase{j}.S.npy', S)
        np.save(work / f'phase{j}.K.npy', K)
        np.savez_compressed(d / f'phase{j}.labels.npz', skill=S, mask=K)
        alive = sum(1 for s in steps if s['alive'])
        rec = dict(chk, **meta, h=H_STAR, fallback=FALLBACK, alive_decisions=alive,
                   override_rate_alive=(sum(int(r[2]) for r, s in zip(_S.rows, steps) if s['alive']) / alive
                                        if alive else None))
        (d / f'phase{j}.json').write_text(json.dumps(rec, sort_keys=True, default=str) + '\n')
        if not chk['ok']:
            (work / f'state_phase{j}.json').unlink(missing_ok=True)   # the chain sees a failed phase
    m67.EXIT_HOOKS.append(finish)


def cmd_phase(argv):
    argv = list(argv)
    k = argv.index('--arm')
    arm = argv[k + 1]
    del argv[k:k + 2]
    if arm not in ARMS:
        sys.exit('--arm ctrl|bomb')
    m87 = bind()
    j = int(argv[argv.index('--phase') + 1])
    if '--smoke-stage' not in argv and not LO <= j <= HI:
        sys.exit('M106 trains indices 72-89 only')
    p = int(argv[argv.index('--parent') + 1])
    install106(arm, p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])      # M87's own S30 shield is NOT installed ('ctrl' path)


def cmd_restore(argv):
    """Window replay child = m90.cmd_restore unchanged (M87 ARM's committed steps logs, digest-checked)."""
    return m90mod().cmd_restore(argv)


# ------------------------------------------------------------------ models (fail-closed gates)
def parent_model(p):
    mf, h, _ = m90mod().index71(p)
    return mf, h


def job_model(model, arm, index):
    """A model inside a runner job / local work tree: file == the <tag>_state_phase<index>.json next to it, in an
    m106_<arm>_of_<p> directory."""
    mf = pathlib.Path(model)
    tag = mf.name.split('_model_phase')[0]
    st = json.loads((mf.parent / f'{tag}_state_phase{index}.json').read_text())
    h = sha256(mf)
    if mf.name != f'{tag}_model_phase{index}.pt' or st.get('phase') != index or h != st['model_sha256'] or \
            not mf.parent.name.startswith(f'm106_{arm}_of_'):
        raise SystemExit(f'M106 {arm} index-{index} gate failed (job-local model)')
    return mf, h


def committed_model(p, arm, index, results=None):
    """Index-80 (tag cp1) / index-89 (tag cp2) model from the committed CP1 runner outputs: file == state == manifest."""
    tag = 'cp1' if index == CP1_INDEX else 'cp2'
    d = pathlib.Path(results or HERE / 'fanout' / 'results' / CP1_JOB) / f'cp1-{p}'
    mf = d / cand(p, arm) / f'{tag}_model_phase{index}.pt'
    st = json.loads((d / cand(p, arm) / f'{tag}_state_phase{index}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != index or h != st['model_sha256'] or \
            man.get(f'{cand(p, arm)}/{tag}_model_phase{index}.pt') != h:
        raise SystemExit(f'M106 {arm} index-{index} sha256 gate failed for {p}')
    return mf, h


# ------------------------------------------------------------------ validation / dev child (learned-only)
IDENTITY106 = ('s1e', 122940)   # M92's committed PARENT (= M87 ARM index-71) CP1 val episode of 48500 (20k cap)
M92_PARENT_VAL = HERE / 'fanout' / 'results' / 'm92-cp1-20261210' / 'cp1-48500' / 'm87parent_of_48500' / 'val_phase89'


def install_val_observer(prefix, mode):
    """Read-only observer under the episode child: per decision [k, move, skill, S30F reason code (0 safe, 1
    no_escape, 2 override, 3 fallback), t_chosen, t_new, masked P(Bomb), Bomb mask-valid, stock]; fails closed on a
    non-finite skill logit of a valid skill or a decision without its fresh policy forward."""
    import torch
    import m54_stage3_curriculum as m54
    import tti_shield_ext
    import tti_shield_bomb as tsb
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    m54._install()
    cap = {'fwd': 0, 'used': -1}
    rows = []
    summ = {'mode': mode, 'nonfinite_valid_skill_logits': 0, 'decisions': 0}

    def hook(mod, inp, out):
        if isinstance(out, tuple) and len(out) == 3 and out[0].dim() == 2 and out[0].shape == (1, 18) \
                and inp and inp[0].dim() == 2 and inp[0].shape[0] == 1:
            cap.update(x=inp[0].detach()[0].tolist(), lg=out[0].detach(), sk=out[1].detach()[0].tolist())
            cap['fwd'] += 1
    torch.nn.modules.module.register_module_forward_hook(hook)
    codes = {'safe': 0, 'no_escape': 1, 'override': 2, 'fallback': 3}

    class Obs(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._m106_obs = obs
            return obs, info

        def step(self, action):
            obs = self._m106_obs
            if cap['fwd'] == cap['used'] or 'x' not in cap:
                raise RuntimeError('val observer: no fresh policy forward (fail closed)')
            cap['used'] = cap['fwd']
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            skill = int(action[1]) if isinstance(action, (tuple, list)) else 0
            lg = apply_movement_mask(cap['lg'], [movement_action_mask(obs)])[0].tolist()
            _, _, info = tti_shield_ext.shield_action_ext(cap['x'], lg, move, H_STAR, FALLBACK)
            km = torch_ppo.skill_action_mask(obs)
            sk = cap['sk']
            if any(v and not math.isfinite(s) for v, s in zip(km, sk)):
                summ['nonfinite_valid_skill_logits'] += 1
                raise RuntimeError('val observer: non-finite valid skill logit (fail closed)')
            vals = [s for v, s in zip(km, sk) if v]
            mx = max(vals)
            z = sum(math.exp(s - mx) for s in vals)
            pb = math.exp(sk[1] - mx) / z if km[1] else 0.0
            rows.append([len(rows), move, skill, codes[info['reason']], info.get('t_chosen'), info.get('t_new'),
                         round(pb, 6), int(km[1]), tsb.obs_stock(obs)])
            out = super().step(action)
            self._m106_obs = out[0]
            return out

        def __exit__(self, *exc):
            import m57_death_anatomy as m57
            summ['decisions'] = len(rows)
            summ['skill_requests'] = sum(1 for r in rows if r[2] == 1)
            summ['fallback_decisions'] = sum(1 for r in rows if r[3] == 3)
            summ['bomb_precision'] = bomb_precision(rows)
            summ['max_p_bomb'] = max((r[6] for r in rows), default=None)
            m57.write_gz(f'{prefix}.tti.jsonl.gz', rows)
            pathlib.Path(f'{prefix}.skill.json').write_text(json.dumps(summ, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Obs
    orig = torch_ppo.evaluate

    def evaluate(cfg, checkpoint_path, **kw):
        if kw.get('force_skill_none') is not True:
            raise RuntimeError('unexpected episode child (fail closed)')
        kw['force_skill_none'] = (mode == 'forced')
        return orig(cfg, checkpoint_path, **kw)
    torch_ppo.evaluate = evaluate


DIFFICULTY_NAME = {1: 'Easy', 2: 'Normal', 3: 'Hard', 4: 'Lunatic'}


def stamp_report(prefix, d):
    """m56._stamp_report with the difficulty name table extended to Hard / Lunatic (the pinned M56 table has only Easy /
    Normal and raised KeyError 3 after every completed Hard episode of CP1 run 48755084613); otherwise identical:
    configured + reported difficulty into <prefix>.difficulty.json, fail closed on a reported mismatch."""
    meta = json.loads(pathlib.Path(str(prefix) + '.m56meta.json').read_text())
    out = {'configured_difficulty': d, 'difficulty_name': DIFFICULTY_NAME[d],
           'reported_difficulty_values': meta['reported_difficulty_values'],
           'reported_field': 'taisei_ffi.State.difficulty (pre-step snapshot env.prev[0], every decision)',
           'stage_id_reported': meta['stage_id']}
    if out['reported_difficulty_values'] != [d]:
        raise RuntimeError('reported difficulty mismatch')
    pathlib.Path(str(prefix) + '.difficulty.json').write_text(json.dumps(out, sort_keys=True) + '\n')


def cmd_val_episode(argv):
    """One learned-only episode = M87 CP2's dev child (m87.cmd_dev_episode unchanged) with the skill mode set and the
    read-only observer underneath; gates: val (CP1; index-80 job-local models, after the preregistration), dev (CP2;
    committed index-89 models, after an unambiguous CP1 pass in the ledger), identity (checks: PARENT 48500 forced on
    M92's committed PARENT val episode), pipeline (step 0: seeds 136790-136799 only)."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'parent', 'who', 'skill', 'block', 'seed',
              'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--set', choices=['val', 'dev', 'identity', 'pipeline'], default='val')
    ap.add_argument('--stage', type=int, default=None)
    a = ap.parse_args(argv[1:])
    p, who, mode, blk, seed = int(a.parent), a.who, a.skill, a.block, int(a.seed)
    if p not in PARENTS or who not in ('bomb', 'ctrl', 'parent') or mode not in ('forced', 'unforced') or \
            seed in SEALED:
        sys.exit('lineage / model / mode / seed not allowed')
    if a.set == 'val':
        if prereg_id() is None:
            sys.exit('M106 validation episodes need the M106 preregistration in the ledger')
        if blk not in VAL106 or seed not in VAL106[blk][2] or (who, mode) not in [(w, m) for w, m, _ in VAL_MODELS]:
            sys.exit('M106 validation: val seeds and the preregistered (arm, skill mode) pairs only')
        stage, d, _ = VAL106[blk]
        mf, h = job_model(a.model, who, CP1_INDEX)
    elif a.set == 'dev':
        if prereg_id() is None or cp2_gate_id() is None:
            sys.exit('M106 dev episodes need the preregistration and an unambiguous CP1 pass in the ledger')
        if blk not in DEV106 or seed not in DEV_SEEDS or (who, mode, blk) not in CP2_PRIMARY + CP2_REPORT:
            sys.exit('M106 dev: the preregistered (arm, mode, block) entries on 42152-42167 only')
        stage, d, _ = DEV106[blk]
        mf, h = committed_model(p, who, HI)
    elif a.set == 'identity':
        if (p, who, mode) != (48500, 'parent', 'forced') or (blk, seed) != IDENTITY106:
            sys.exit('identity: PARENT 48500, skill forced, on M92 committed PARENT val episode s1e 122940 only')
        stage, d = 1, 1
        mf, h = parent_model(p)
    else:
        if seed not in PIPELINE_SEEDS or a.stage not in (1, 3):
            sys.exit('pipeline: seeds 136790-136799 only')
        stage, d = a.stage, 1
        if who == 'parent':
            mf, h = parent_model(p)
        else:
            mf, h = job_model(a.model, who, int(pathlib.Path(a.model).name.split('phase')[-1].split('.')[0]))
            if not str(pathlib.Path(mf).resolve()).startswith(str((OUT_DIR / 'checks').resolve())) and \
                    '/m106_checks_work/' not in str(pathlib.Path(mf).resolve()):
                sys.exit('pipeline: parent or a local checks model only')
    if a.model_sha256 != h or sha256(a.model) != h or pathlib.Path(a.model).resolve() != pathlib.Path(mf).resolve():
        sys.exit('model gate failed')
    m87 = bind()
    if a.set in ('identity', 'pipeline'):
        m87.prereg_id = lambda: a.set
    m87.addendum_id = lambda: 'M106'
    m87.ARMS = (who,)
    m87.CP2_BLOCKS = {who: (blk,)}
    m87.DEV_SEEDS = [seed]
    m87.DEV87 = {blk: (stage, d, [seed])}
    m87.index71_model = lambda q, arm, results=None: (mf, h)
    install_val_observer(a.out_prefix, mode)
    import m56_normal_gate as m56
    m56._stamp_report = stamp_report          # infra fix (CP1 run 48755084613): M56's stamp names only Easy / Normal
    return m87.cmd_dev_episode(['dev-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--model', str(mf), '--model-sha256', h, '--parent', str(p), '--arm', who,
                                '--block', blk, '--seed', str(seed), '--out-prefix', a.out_prefix])


def ep_prefix(out, p, who, mode, blk, seed, what, index):
    stage = 3 if blk == 's3e' else 1
    return pathlib.Path(out) / cand(p, who) / f'{what}_phase{index}' / mode / blk / f's{stage}_{seed}'


def _ep_done(prefix):
    return all(pathlib.Path(f'{prefix}.{s}').exists() for s in ('report.jsonl.gz', 'difficulty.json', 'fatal.json',
                                                                 'skill.json'))


def _ep_used(m75, prefix, rc):
    if rc == 0 and _ep_done(prefix):
        pathlib.Path(f'{prefix}.stderr.txt').unlink(missing_ok=True)
        return int(m75.read_gz(f'{prefix}.report.jsonl.gz')[0]['frames'])
    return EP_WORST


def episode_cmd(a, model, sha, p, who, mode, blk, seed, prefix, what):
    return ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path, '--model', str(model),
                 '--model-sha256', sha, '--parent', str(p), '--who', who, '--skill', mode, '--block', blk,
                 '--seed', str(seed), '--out-prefix', str(prefix), '--set', what]


def val_jobs(R, bud, a, p, who, mode, model, sha, out, prio):
    """[(fn, args)] of one (model, mode)'s 20 CP1 validation episodes (each reserves 20,015 once it holds a slot)."""
    m75 = bind().m75mod()
    jobs = []
    for blk, (stage, d, seeds) in VAL106.items():
        for s in seeds:
            prefix = ep_prefix(out, p, who, mode, blk, s, 'val', CP1_INDEX)
            if _ep_done(prefix):
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            cmd = episode_cmd(a, model, sha, p, who, mode, blk, s, prefix, 'val')
            jobs.append((R.job, (bud, f'val_{who}_{mode}_{p}_{blk}_{s}', EP_WORST, cmd, str(prefix) + '.stderr.txt',
                                 prio, None, (lambda pr: (lambda rc: _ep_used(m75, pr, rc)))(prefix))))
    return jobs


# ------------------------------------------------------------------ runner: window + 2 chains 72..89 + CP1 val at 80
def _save_ckpt(w, cdir, j, tag):
    return m90mod()._save_ckpt(w, cdir, j, tag)


def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M106 training needs the M106 preregistration in the ledger')
    m90 = m90mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    out, t0 = pathlib.Path(a.out_dir), time.time()
    rec = {'task': TASK_ID, 'parent_lineage': p, 'cpu': m75.cpu_record(), 'prereg': prereg_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'block': list(m61.block_of(p)),
           'pins': {'m90': M90_SHA256, 'tti_shield_bomb': TSB_SHA256, 'tti_shield_ext': TTI_EXT_SHA256,
                    'm98': M98_SHA256}}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    ws = {}
    orig_cand = m90.cand
    try:
        for arm in ARMS:
            m90.cand = (lambda arm_: (lambda q: cand(q, arm_)))(arm)
            ws[arm] = m90.prepare(a, R, bud, p, rec)
            if ws[arm] is None:
                m87._wj(out / 'train' / f'runner_{p}.json', rec)
                sys.exit('window restore failed')
    finally:
        m90.cand = orig_cand
    res, val_threads, lock = {}, [], threading.Lock()

    def chain(arm):
        w, cdir = ws[arm], out / cand(p, arm)
        cdir.mkdir(parents=True, exist_ok=True)
        last = START
        for j in range(LO, HI + 1):
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p, arm)}_phase{j}', 'skipped': 'wall_limit'})
                break
            if not (w / f'state_phase{j}.json').exists():
                cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                            '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                            str(w / 'rebuild'), '--arm', arm]
                rc, _ = R.job(bud, f'train_{cand(p, arm)}_phase{j}', m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
                if rc != 0 or not (w / f'state_phase{j}.json').exists():
                    bud.note({'job': f'{cand(p, arm)}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
                    if (w / f'phase{j}.log').exists():
                        shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log')
                    break
            last = j
            if j == CP1_INDEX:
                st = _save_ckpt(w, cdir, j, 'cp1')
                for who, mode, role in VAL_MODELS:
                    if who != arm:
                        continue
                    th = threading.Thread(target=m75._threads, args=(val_jobs(
                        R, bud, a, p, who, mode, cdir / f'cp1_model_phase{j}.pt', st['model_sha256'], out,
                        1 if role == 'primary' else 3),))
                    th.start()
                    with lock:
                        val_threads.append(th)
        r = {'last_completed_index': last, 'complete': last == HI}
        if last >= LO:
            tag = 'cp2' if last == HI else 'resume'
            if not (tag == 'cp1' and last == CP1_INDEX):
                _save_ckpt(w, cdir, last, tag)
            r['checkpoint'] = f'{tag}_model_phase{last}.pt'
        with lock:
            res[arm] = r

    ths = [threading.Thread(target=chain, args=(arm,)) for arm in ARMS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    for th in list(val_threads):
        th.join()
    rec.update(chains=res, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if all(r['complete'] for r in res.values()) else 1


# ------------------------------------------------------------------ runner: CP2 dev (index 89, learned-only)
def cp2_episodes(report=True):
    """Queue order = priority: primary entries (criteria) first, report entries last (cut first)."""
    return [(who, mode, blk, s) for who, mode, blk in CP2_PRIMARY + (CP2_REPORT if report else []) for s in DEV_SEEDS]


def cmd_runner_cp2(a):
    import queue
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M106 CP2 needs the preregistration and an unambiguous CP1 pass in the ledger')
    m75 = bind().m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    hard = int(a.hard_stop)
    if hard > CP2_JOB_HARD_STOP:
        sys.exit('per-job hard stop above the preregistered CP2 line')
    (out / 'cp2').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'cp2' / f'budget_{p}.json', 0, hard)
    bud.write()
    models = {arm: committed_model(p, arm, HI) for arm in ARMS}
    rec = {'task': TASK_ID, 'checkpoint': 'CP2', 'parent_lineage': p, 'cpu': m75.cpu_record(), 'hard_stop': hard,
           'models': {k: v[1] for k, v in models.items()}, 'cp1_event': cp2_gate_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    q = queue.Queue()
    for e in cp2_episodes(report=not a.no_report):
        q.put(e)
    cut, failed, lock = [], [], threading.Lock()

    def worker():
        while True:
            try:
                who, mode, blk, sd = q.get_nowait()
            except queue.Empty:
                return
            prefix = ep_prefix(out, p, who, mode, blk, sd, 'dev', HI)
            if _ep_done(prefix):
                continue
            key = f'dev_{who}_{mode}_{p}_{blk}_{sd}'
            while not bud.reserve(key, EP_WORST):
                with bud.lock:
                    running = bool(bud.meta['reserved'])
                if not running:
                    with lock:
                        cut.append(key)
                    bud.note({'job': key, 'skipped': 'hard_stop'})
                    break
                time.sleep(3)
            else:
                prefix.parent.mkdir(parents=True, exist_ok=True)
                mf, h = models[who]
                rc, wall = m75.m67._run(episode_cmd(a, mf, h, p, who, mode, blk, sd, prefix, 'dev'),
                                        str(prefix) + '.stderr.txt')
                used = _ep_used(m75, prefix, rc)
                if used == EP_WORST and rc != 0:
                    with lock:
                        failed.append(key)
                bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
                print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}',
                      flush=True)
    ths = [threading.Thread(target=worker) for _ in range(max(1, int(a.nproc)))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec.update(cut=sorted(cut), failed=sorted(failed), wall_s=round(time.time() - t0, 1),
               finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    bind()._wj(out / 'cp2' / f'runner_{p}.json', rec)
    primary = {f'dev_{w}_{m}_{p}_{b}_' for w, m, b in CP2_PRIMARY}
    return 0 if not [k for k in cut + failed if any(k.startswith(x) for x in primary)] else 1


# ------------------------------------------------------------------ worker side: scan, checks (step 0), compute
def seed_scan():
    """Collision scan for 136000-136999 before the preregistration: M75's evidence scanner (seed-keyed integers in
    every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, and a raw text search of every
    6-digit number in the ledger lines (M106's own events excluded)."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m106_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [int(x) for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if SCAN_BLOCKS[0][0] <= int(x) <= SCAN_BLOCKS[0][1]]
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0 and not txt
    return {'blocks': SCAN_BLOCKS,
            'rollout_blocks': {str(p): [BLOCK106[p], BLOCK106[p] + BLOCK_WIDTH106 - 1] for p in PARENTS},
            'val': {k: [v[2][0], v[2][-1]] for k, v in VAL106.items()}, 'pipeline': [PIPELINE_SEEDS[0],
                                                                                      PIPELINE_SEEDS[-1]],
            'evidence': ev, 'fanout_results': fr, 'ledger_text_hits': txt, 'pass': bool(ok)}


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local, fail closed): pins, seed scan, seed audit, PARENT sha256
    gates; window restore of lineage 48500 (indices 64-71, digest-checked) for both arms; (a) the parent's skill head:
    finite skill logits on the restored window states, masked check inside the pipeline episodes; (b) label pipeline:
    one full-length ARM-B smoke phase (Stage 3, 25,088 decisions, M61 smoke block) from the restored state -> rule
    Bombs -> label 1 at exactly those decisions (row / steps / Bomb-env consistency), one short CONTROL smoke phase
    (Stage 3) and one short ARM-B smoke phase of the next index (Stage 1) that trains with the skill aux from the
    first; (c) learned-only unforced pipeline episodes (parent + the ARM-B smoke model, S3 Easy 20k, seeds
    136790-136791): their Bombs are confirmed natively (bombs_used == confirmed skill events); identity: PARENT 48500
    forced through the val child == M92's committed PARENT val episode s1e 122940 (report + actions)."""
    import numpy as np
    import torch
    m90 = m90mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    import m57_death_anatomy as m57
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    rec = {'pins': {'m90': sha256(HERE / 'm90_scale_distill.py'), 'm87': sha256(HERE / 'm87_shield_distill.py'),
                    'm75': sha256(HERE / 'm75_scale_ppo.py'), 'tti_shield_bomb': sha256(HERE / 'tti_shield_bomb.py'),
                    'tti_shield_ext': sha256(HERE / 'tti_shield_ext.py'), 'm98': sha256(HERE / 'm98_shield_bomb.py')},
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'train_cap': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'parent_index71': {str(q): parent_model(q)[1] for q in PARENTS}, 'seed_scan': seed_scan()}
    p = PARENTS[0]
    work0 = pathlib.Path(a.work_dir)
    ws = {}
    orig_cand = m90.cand
    for arm in ARMS:
        m90.cand = (lambda arm_: (lambda q: cand(q, arm_)))(arm)
        ws[arm] = m90.prepare(a, R, bud, p, rec)
        if ws[arm] is None:
            m87._wj(out / 'checks.json', rec)
            sys.exit('window restore failed')
    m90.cand = orig_cand
    # (a) parent skill head on the restored window inputs
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    m54._install()
    mf, h = parent_model(p)
    model, meta = torch_ppo.load_policy(str(mf), 'cpu')
    xs = np.concatenate([np.load(ws['bomb'] / f'phase{i}.X.npy', mmap_mode='r')[::25] for i in range(64, 72)])
    with torch.no_grad():
        sk = model(torch.as_tensor(np.asarray(xs, np.float32)))[1]
    pr = torch.softmax(sk, dim=1)
    rec['parent_skill_head'] = {'states': int(len(xs)), 'all_finite': bool(torch.isfinite(sk).all()),
                                'skill_action_mask_version': meta.get('skill_action_mask_version'),
                                'p_bomb_unmasked': {'mean': float(pr[:, 1].mean()), 'max': float(pr[:, 1].max()),
                                                    'min': float(pr[:, 1].min())},
                                'argmax_counts': [int((sk.argmax(1) == k).sum()) for k in range(3)]}
    # (b) label pipeline: smoke phases
    smoke = {}
    plan = [('bomb', LO, 3, PHASE_DECISIONS), ('ctrl', LO, 3, 2_560), ('bomb', LO + 1, 1, 2_560)]
    for arm, j, stage, n in plan:
        w = ws[arm]
        cdir = out / 'smoke' / cand(p, arm)
        if not (w / f'state_phase{j}.json').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                        '--arm', arm, '--smoke-stage', str(stage), '--smoke-steps', str(n), '--smoke-warmup', '0']
            rc, _ = R.job(bud, f'smoke_{arm}_{j}', n, cmd, str(out / f'smoke_{arm}_{j}.log'), 0)
            smoke[f'{arm}_{j}_rc'] = rc
        sj = cdir / 'skill' / f'phase{j}.json'
        smoke[f'{arm}_{j}'] = json.loads(sj.read_text()) if sj.exists() else None
        if (w / f'state_phase{j}.json').exists():
            _save_ckpt(w, cdir, j, 'smoke')
    rows = m57.read_gz(out / 'smoke' / cand(p, 'bomb') / 'skill' / f'phase{LO}.rows.jsonl.gz')
    brec = json.loads((out / 'smoke' / cand(p, 'bomb') / 'bomb' / f'phase{LO}.json').read_text())
    lab = np.load(out / 'smoke' / cand(p, 'bomb') / 'skill' / f'phase{LO}.labels.npz')['skill']
    req_steps = [i for i, r in enumerate(rows) if r[6]]
    one_steps = [i for i, r in enumerate(rows) if r[8] == 1]
    rec['label_pipeline'] = {
        'requests': len(req_steps), 'label_1_decisions': one_steps[:50], 'n_label_1': len(one_steps),
        'bomb_env_steps_equal_requests': brec.get('bomb_steps') == req_steps,
        'labels_npz_equal_rows': lab.tolist() == [r[8] for r in rows],
        'label_1_iff_request_and_bomb_valid': all((r[8] == 1) == bool(r[6] and r[10]) for r in rows),
        'confirmed_bombs': brec.get('confirmed'), 'bomb_records': brec.get('bombs', [])[:20]}
    s73 = smoke.get(f'bomb_{LO + 1}') or {}
    rec['smoke'] = smoke
    # (c) learned-only unforced pipeline episodes + identity
    eps = {}
    smoke_model = out / 'smoke' / cand(p, 'bomb') / f'smoke_model_phase{LO + 1}.pt'
    # (c2) plumbing only, never counted: the smoke model with its Bomb logit bias shifted by PLUMB_SHIFT, so that the
    # unforced child's argmax issues Bombs -> each must be confirmed natively (bombs_used, stock decrement)
    plumb = out / 'smoke' / cand(p, 'bomb') / f'plumb_model_phase{LO + 1}.pt'
    if smoke_model.exists() and not plumb.exists():
        obj = torch.load(smoke_model, map_location='cpu', weights_only=False)
        obj['model']['skill_actor.bias'][1] += PLUMB_SHIFT
        torch.save(obj, plumb)
        m87._wj(plumb.parent / f'plumb_state_phase{LO + 1}.json',
                {'phase': LO + 1, 'model_sha256': sha256(plumb), 'source': smoke_model.name,
                 'source_sha256': sha256(smoke_model), 'skill_bias_shift': [0, PLUMB_SHIFT, 0],
                 'note': 'M106 checks (c2): plumbing model, never evaluated on a counted seed'})
    todo = [('parent', parent_model(p)[0], 136790), ('bomb', smoke_model, 136791), ('bomb', plumb, 136792)]
    for who, model_f, seed in todo:
        if not pathlib.Path(model_f).exists():
            eps[f'{who}_{seed}'] = {'missing_model': True}
            continue
        prefix = out / 'pipeline' / f'{"plumb" if model_f == plumb else who}_unforced_s3_{seed}'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if not _ep_done(prefix):
            cmd = ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path, '--model',
                        str(model_f), '--model-sha256', sha256(model_f), '--parent', str(p), '--who', who,
                        '--skill', 'unforced', '--block', 's3e', '--seed', str(seed), '--out-prefix', str(prefix),
                        '--set', 'pipeline', '--stage', '3']
            R.job(bud, f'pipeline_{who}_{seed}', EP_WORST, cmd, str(prefix) + '.stderr.txt', 0)
        if _ep_done(prefix):
            rep = m75.read_gz(f'{prefix}.report.jsonl.gz')[0]
            sj = json.loads(pathlib.Path(f'{prefix}.skill.json').read_text())
            ev = rep.get('skill_events', [])
            eps[f'{who}_{seed}'] = {
                'model': pathlib.Path(model_f).name, 'frames': rep['frames'], 'alive_frames': rep['alive_frames'], 'cleared': rep.get('cleared'),
                'deaths': rep['deaths'], 'bombs_used': rep['bombs_used'], 'bomb_attempts': rep['bomb_attempts'],
                'bomb_uses_confirmed': rep['bomb_uses_confirmed'],
                'confirmed_events': sum(1 for e in ev if e.get('bomb_use_confirmed')),
                'stock_decrements': sum(1 for e in ev if e.get('bomb_use_confirmed') and e.get('bombs_before') is not None
                                        and e.get('bombs_after') is not None and e['bombs_after'] < e['bombs_before']),
                'native_confirmed': rep['bombs_used'] == rep['bomb_uses_confirmed'] ==
                sum(1 for e in ev if e.get('bomb_use_confirmed')),
                'observer': sj}
        else:
            eps[f'{who}_{seed}'] = {'failed': True}
    rec['pipeline_episodes'] = eps
    prefix = out / 'identity' / 's1_122940'
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if not _ep_done(prefix):
        pm, ph = parent_model(p)
        cmd = ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path, '--model', str(pm),
                    '--model-sha256', ph, '--parent', str(p), '--who', 'parent', '--skill', 'forced', '--block',
                    's1e', '--seed', '122940', '--out-prefix', str(prefix), '--set', 'identity']
        R.job(bud, 'identity_parent_122940', EP_WORST, cmd, str(prefix) + '.stderr.txt', 0)
    ident = {'done': _ep_done(prefix)}
    if ident['done']:
        mine = m75.read_gz(f'{prefix}.report.jsonl.gz')[0]
        theirs = m75.read_gz(M92_PARENT_VAL / 's1e' / 's1_122940.report.jsonl.gz')[0]
        tr = [r['movement_action'] for r in m75.read_gz(f'{prefix}.trace.jsonl.gz')]
        tr0 = [r['movement_action'] for r in m75.read_gz(M92_PARENT_VAL / 's1e' / 's1_122940.trace.jsonl.gz')]
        keys = ('frames', 'alive_frames', 'deaths', 'cleared', 'digest', 'bombs_used')
        ident.update(actions_identical=tr == tr0, report_identical={k: mine[k] for k in keys} ==
                     {k: theirs[k] for k in keys}, frames=mine['frames'])
    rec['identity'] = ident
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    b72 = smoke.get(f'bomb_{LO}') or {}
    c72 = smoke.get(f'ctrl_{LO}') or {}
    pe = [v for v in eps.values() if 'native_confirmed' in v]
    rec['step0'] = {
        'a_parent_skill_logits_finite': rec['parent_skill_head']['all_finite'] and all(
            v['observer']['nonfinite_valid_skill_logits'] == 0 for v in pe),
        'b_label_pipeline': bool(b72.get('ok') and c72.get('ok') and s73.get('ok') and
                                 rec['label_pipeline']['bomb_env_steps_equal_requests'] and
                                 rec['label_pipeline']['labels_npz_equal_rows'] and
                                 rec['label_pipeline']['label_1_iff_request_and_bomb_valid'] and
                                 rec['label_pipeline']['n_label_1'] >= 1 and
                                 (s73.get('skill_buffer_pos') or 0) >= 1),
        'c_unforced_bombs_native': bool(len(pe) == len(todo) and all(v['native_confirmed'] for v in pe) and
                                        eps.get('bomb_136792', {}).get('bombs_used', 0) >= 1 and
                                        eps['bomb_136792']['stock_decrements'] == eps['bomb_136792']['bombs_used']),
        'c_any_learned_bomb': sum(v['bombs_used'] for v in pe)}
    rec['pass'] = bool(rec['window']['ok'] and rec['seed_scan']['pass'] and ident.get('actions_identical') and
                       ident.get('report_identical') and rec['step0']['a_parent_skill_logits_finite'] and
                       rec['step0']['b_label_pipeline'] and rec['step0']['c_unforced_bombs_native'])
    m87._wj(out / 'checks.json', rec)
    print(json.dumps({'pass': rec['pass'], 'step0': rec['step0'], 'decisions': rec['decisions'],
                      'label_pipeline': {k: v for k, v in rec['label_pipeline'].items() if k != 'bomb_records'}},
                     default=str))
    return 0 if rec['pass'] else 1


def collect(job_id, results=HERE / 'fanout' / 'results'):
    return m90mod().collect(job_id, results)


def _recoverable(prefix):
    """A completed episode whose only missing file is the difficulty stamp (CP1 Hard block, KeyError 3 in M56's
    stamp after the episode): report, fatal, skill and m56meta present."""
    return not pathlib.Path(f'{prefix}.difficulty.json').exists() and all(
        pathlib.Path(f'{prefix}.{s}').exists() for s in ('report.jsonl.gz', 'fatal.json', 'skill.json', 'm56meta.json'))


def _episode(m75, prefix):
    rep = m75.read_gz(f'{prefix}.report.jsonl.gz')[0]
    sk = json.loads(pathlib.Path(f'{prefix}.skill.json').read_text())
    recovered = _recoverable(prefix)
    diff = json.loads(pathlib.Path(f'{prefix}.m56meta.json' if recovered else
                                   f'{prefix}.difficulty.json').read_text())['reported_difficulty_values']
    fat = json.loads(pathlib.Path(f'{prefix}.fatal.json').read_text())
    ev = rep.get('skill_events', [])
    return {'frames': int(rep['frames']), 'alive_frames': int(rep['alive_frames']), 'cleared': bool(rep.get('cleared')),
            'deaths': int(rep['deaths']), 'bombs_used': int(rep['bombs_used']),
            'bombs_confirmed': sum(1 for e in ev if e.get('bomb_use_confirmed')), 'value20': value20(rep),
            'difficulty': diff, 'bomb_precision': sk.get('bomb_precision'), 'skill_requests': sk.get('skill_requests'),
            'fallback_decisions': sk.get('fallback_decisions'), 'nonfinite': sk.get('nonfinite_valid_skill_logits'),
            'deaths_by_class': [e['class'] for e in fat['events']], 'stamp_recovered': recovered}


REPORT_ONLY_BLOCKS = ('s1h',)


def _blocks(m75, d, p, who, mode, what, index, design):
    r = {}
    for blk, (stage, dd, seeds) in design.items():
        eps = {}
        for s in seeds:
            pre = ep_prefix(d, p, who, mode, blk, s, what, index)
            if _ep_done(pre) or (blk in REPORT_ONLY_BLOCKS and _recoverable(pre)):
                eps[s] = _episode(m75, pre)
        r[blk] = eps
    return r


def phase_mechanism(d, p, arm):
    """Report: per index the skill-row summary (requests, rule-Bomb labels, confirmed Bombs, overrides, fallbacks,
    override rate) of the arm's training phases."""
    out = {}
    for j in range(LO, HI + 1):
        f = d / cand(p, arm) / 'skill' / f'phase{j}.json'
        if f.exists():
            s = json.loads(f.read_text())
            out[j] = {k: s.get(k) for k in ('ok', 'stage', 'decisions', 'requests', 'rule_bomb_labels',
                                            'requests_bomb_masked', 'confirmed', 'overrides', 'fallbacks',
                                            'override_rate_alive', 'skill_buffer', 'skill_buffer_pos',
                                            'force_skill_none')}
    return out


def cp1_compute(results):
    m75 = bind().m75mod()
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp1-{p}'
        per[p] = {f'{w}_{m}': _blocks(m75, d, p, w, m, 'val', CP1_INDEX, VAL106) for w, m, _ in VAL_MODELS}
        per[p]['runner'] = json.loads((d / 'train' / f'runner_{p}.json').read_text())
        per[p]['mechanism'] = {arm: phase_mechanism(d, p, arm) for arm in ARMS}
    complete = all(len(per[p]['bomb_unforced'][b]) == len(VAL106[b][2]) and
                   len(per[p]['ctrl_forced'][b]) == len(VAL106[b][2]) for p in PARENTS for b in VAL106)
    out = {'per_lineage': per, 'complete': complete}
    integ = {'difficulty_ok': all(e['difficulty'] == [VAL106[b][1]] for p in PARENTS for k in ('bomb_unforced',
                                                                                              'ctrl_forced',
                                                                                              'ctrl_unforced')
                                  for b in VAL106 for e in per[p][k][b].values()),
             'forced_no_bombs': all(e['bombs_used'] == 0 for p in PARENTS for b in VAL106
                                    for e in per[p]['ctrl_forced'][b].values()),
             'bombs_native': all(e['bombs_used'] == e['bombs_confirmed'] for p in PARENTS for k in
                                 ('bomb_unforced', 'ctrl_unforced') for b in VAL106 for e in per[p][k][b].values()),
             'training_rows_ok': all(v.get('ok') for p in PARENTS for arm in ARMS
                                     for v in per[p]['mechanism'][arm].values()),
             'stamp_recovered_episodes': {b: sum(e['stamp_recovered'] for p in PARENTS for k in
                                                 ('bomb_unforced', 'ctrl_forced', 'ctrl_unforced')
                                                 for e in per[p][k][b].values()) for b in VAL106}}
    out['integrity'] = integ
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {'bomb': {p: {'s3_values': [e['value20'] for _, e in sorted(per[p]['bomb_unforced']['s3e'].items())],
                      's3_bombs': [e['bombs_confirmed'] for _, e in sorted(per[p]['bomb_unforced']['s3e'].items())],
                      'e_clears': sum(e['cleared'] for e in per[p]['bomb_unforced']['s1e'].values())}
                  for p in PARENTS},
         'ctrl': {p: {'s3_values': [e['value20'] for _, e in sorted(per[p]['ctrl_forced']['s3e'].items())]}
                  for p in PARENTS}}
    out['rule'] = cp1_rule(v)
    out['verdict'] = 'PASS' if out['rule']['pass'] else 'FAIL'
    rep = {}
    for k in ('bomb_unforced', 'ctrl_forced', 'ctrl_unforced'):
        rep[k] = {}
        for b in VAL106:
            eps = [e for p in PARENTS for e in per[p][k][b].values()]
            rep[k][b] = {'n': len(eps), 'clears': sum(e['cleared'] for e in eps),
                         'mean_value20': Fraction(sum(e['value20'] for e in eps), len(eps)) if eps else None,
                         'deaths': sum(e['deaths'] for e in eps), 'bombs': sum(e['bombs_used'] for e in eps),
                         'bomb_decisions_within_30_of_fallback': sum(
                             (e['bomb_precision'] or {}).get('within_window_of_fallback', 0) for e in eps),
                         'bomb_decisions': sum((e['bomb_precision'] or {}).get('bomb_decisions', 0) for e in eps)}
    out['report'] = rep
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    return out


def cp2_compute(results):
    m75 = bind().m75mod()
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp2-{p}'
        per[p] = {}
        for who, mode, blk in CP2_PRIMARY + CP2_REPORT:
            per[p].setdefault(f'{who}_{mode}', {})[blk] = _blocks(m75, d, p, who, mode, 'dev', HI,
                                                                  {blk: DEV106[blk]})[blk]
        per[p]['runner'] = json.loads((d / 'cp2' / f'runner_{p}.json').read_text())
    complete = all(len(per[p][f'{w}_{m}'][b]) == 16 for p in PARENTS for w, m, b in CP2_PRIMARY)
    out = {'per_lineage': per, 'complete': complete}
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    b, c = per, per
    v = {'bomb': {p: {'s3_values': [e['value20'] for _, e in sorted(b[p]['bomb_unforced']['s3e'].items())],
                      'n_clears': sum(e['cleared'] for e in b[p]['bomb_unforced']['s1n'].values()),
                      'e_clears': sum(e['cleared'] for e in b[p]['bomb_unforced']['s1e'].values())} for p in PARENTS},
         'ctrl': {p: {'s3_values': [e['value20'] for _, e in sorted(c[p]['ctrl_forced']['s3e'].items())]}
                  for p in PARENTS}}
    out['rule'] = cp2_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    keys = sorted({k for p in PARENTS for k in per[p] if k != 'runner'})
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [DEV106[b][1]] for p in PARENTS for k in keys for b, eps in
                             per[p][k].items() for e in eps.values()),
        'forced_no_bombs': all(e['bombs_used'] == 0 for p in PARENTS for eps in per[p].get('ctrl_forced', {}).values()
                               for e in eps.values()),
        'bombs_native': all(e['bombs_used'] == e['bombs_confirmed'] for p in PARENTS for k in keys
                            for eps in per[p][k].values() for e in eps.values()),
        'stamp_recovered': sum(e['stamp_recovered'] for p in PARENTS for k in keys for eps in per[p][k].values()
                               for e in eps.values()),
        'cut': [x for p in PARENTS for x in per[p]['runner']['cut']],
        'failed': [x for p in PARENTS for x in per[p]['runner']['failed']]}
    rep = {}
    for k in keys:
        for b in DEV106:
            eps = [e for p in PARENTS for e in per[p][k].get(b, {}).values()]
            if not eps:
                continue
            rep[f'{k}_{b}'] = {
                'n': len(eps), 'clears': sum(e['cleared'] for e in eps),
                'mean_value20': Fraction(sum(e['value20'] for e in eps), len(eps)),
                'per_lineage_mean_value20': {p: Fraction(sum(e['value20'] for e in per[p][k][b].values()),
                                                         len(per[p][k][b])) for p in PARENTS if per[p][k].get(b)},
                'per_lineage_clears': {p: sum(e['cleared'] for e in per[p][k][b].values()) for p in PARENTS
                                       if per[p][k].get(b)},
                'deaths': sum(e['deaths'] for e in eps), 'bombs': sum(e['bombs_used'] for e in eps),
                'bomb_decisions_within_30_of_fallback': sum((e['bomb_precision'] or {}).get(
                    'within_window_of_fallback', 0) for e in eps),
                'bomb_decisions': sum((e['bomb_precision'] or {}).get('bomb_decisions', 0) for e in eps)}
    out['report'] = rep
    return out


def dataset_card(results):
    """DATASET_CARD.json (strategy section 6) of the training rollouts / labels of both arms."""
    results = pathlib.Path(results)
    files = sorted(str(f.relative_to(HERE)) for f in results.rglob('*.labels.npz'))
    return {'name': 'M106 learned-Bomb training rollouts and labels', 'task': TASK_ID, 'created_by': 'lane A worker',
            'source': 'GitHub-hosted runner jobs ' + CP1_JOB, 'parents': 'M87 ARM index-71 (3 lineages)',
            'seeds': {'rollouts': {str(p): [BLOCK106[p], BLOCK106[p] + BLOCK_WIDTH106 - 1] for p in PARENTS},
                      'smoke': [47900, 47999]},
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stage 1), replaced by the S30F action on overrides',
                       'skill': '1 = M98 rule Bomb with the Bomb valid under the native skill mask (ARM-B), else 0'},
            'excluded': 'dev 42152-42167, sealed 43000-43099, val / pipeline 136750-136999',
            'files_labels_npz': files, 'licence': 'project-internal research data'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    if argv and argv[0] == 'val-episode':
        return cmd_val_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m106-cp1', 'm106-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP if name == 'm106-cp1' else CP2_JOB_HARD_STOP)
        if name == 'm106-cp1':
            s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
        else:
            s.add_argument('--no-report', action='store_true')
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--work-dir', default='/tmp/m106_checks_work')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--label-procs', type=int, default=1)
    sub.add_parser('seed-scan')
    for name, job in (('cp1-compute', CP1_JOB), ('cp2-compute', CP2_JOB)):
        s = sub.add_parser(name)
        s.add_argument('--job-id', default=job)
        s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm106-cp1':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line / 3')
        return cmd_runner_cp1(a)
    if a.mode == 'm106-cp2':
        return cmd_runner_cp2(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: r[k] for k in ('pass', 'ledger_text_hits')} | {
            'evidence_files': r['evidence']['files_scanned'], 'results_files': r['fanout_results']['files_scanned'],
            'played': r['evidence']['played_overlaps'] + r['fanout_results']['played_overlaps']}))
        return 0 if r['pass'] else 1
    if a.mode in ('cp1-compute', 'cp2-compute'):
        runners = collect(a.job_id)
        r = (cp1_compute if a.mode == 'cp1-compute' else cp2_compute)(HERE / 'fanout' / 'results' / a.job_id)
        r['runners'] = runners
        name = 'cp1' if a.mode == 'cp1-compute' else 'cp2'
        bind()._wj(pathlib.Path(a.out_dir) / name / f'{name}.json', r)
        if name == 'cp1' and r.get('verdict') != 'INCOMPLETE':
            bind()._wj(pathlib.Path(a.out_dir) / 'DATASET_CARD.json', dataset_card(HERE / 'fanout' / 'results' /
                                                                                   a.job_id))
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 'integrity', 'complete')}, default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
