#!/usr/bin/env python3
"""M112 (lane B): ARM-B-89 (M106, learned Bombs) vs M75 index-107 as the base of the BOMB stack -- eval only.

Brief claude/taisei-rsi-worker-brief-20261212.md task M112 (rank 3, lane B; supervisor Cycle 72).
H112: on the frontier stages, the best learned policy (M106 ARM-B-89, learned Bombs) is a better base for the verified
BOMB stack (S30F shield + fixed M98 Bomb rule) than M75 index-107. No training.

THIN WRAPPER, no pinned file edited, no copy of the rule / shield / episode child:
  * Episode child = the pinned M98 driver's (m98_shield_bomb.py f40ef906...): M93's pinned child (3e2b8383...;
    torch_ppo.evaluate deterministic argmax, wall mask on, skills forced NONE by the harness, TSKILL3 v1, M56
    difficulty observer fail closed) + M97's read-only observer (dfb0df97...) + tti_shield_bomb.make_bomb_env and
    BombGuard(M93 ExtGuard(h 30, fallback on)) (c3c14a5b...). Only module constants are rebound (task, out dir, child
    path, stage / difficulty / group, seeds, cap, candidate list and model gate) -- the M100 / M102 / M104 / M105
    binding pattern. The stage observer is the pinned M104 one (m104_s56_easy_bomb.py 3dac7351...,
    install_stage_obs); the 30k cap rebinds are M105's (m105_s56_cap30.py: value_cap, genuine30; pinned, imported
    read-only).
  * Arms (per lineage 48500 / 48600 / 48700), both through the identical BOMB stack:
      REF = M75 index-107 (cand m75_arm_of_<p>, sha-gated by M85's committed manifest) + S30F + M98 rule, skill head
        forced 0 = exactly the M102 / M104 / M105 BOMB episodes.
      B89 = M106 ARM-B index-89 (cand m106_bomb_of_<p> = fanout/results/m106-cp1-20261211/cp1-<p>/m106_bomb_of_<p>/
        cp2_model_phase89.pt; sha256 pinned below AND equal to the M106 runner manifest) + the same S30F + the same
        M98 rule; its own skill head UNFORCED: at every decision the policy's deterministic skill = argmax of its
        skill logits under the native skill mask (torch_ppo.skill_action_mask, as evaluate computes it). Executed
        Bomb = rule request OR learned Bomb (the learned one is handed to the pinned Bomb env through the shared
        BombState.pending flag, so the pinned env executes, confirms and records it exactly as a rule Bomb). The
        source of every executed Bomb is logged (rule / learned / both); a learned 'special' (skill 2) is NOT executed
        (the BOMB stack executes Bombs only) and is counted (report). Dead-state requests are no-ops and are reported.
        Read-only layers only: a forward hook that also keeps the skill logits of the decision forward (CaptureSkill,
        subclass of m81.Capture), a guard subclass of tti_shield_bomb.BombGuard (calls it unchanged, then adds the
        learned request), a check of the checkpoint's skill-mask version at load, and a trace-callback check that
        evaluate's own masked skill argmax equals the learned decision at every decision (fail closed).
Seeds (lane B 129000-129999, scanned before the preregistration): val S5 Easy 129000-129007, S6 Easy 129100-129107
  (30k cap, value = 30k on clear), S3 Normal 129200-129207 (20k cap), each x 3 lineages x 2 arms; pipeline
  129990-129999 (step 0 / checks only, never counted); dev 42152-42167 only in CP2, only after a succeeded CP1
  measurement event with cp1_unambiguous true. Sealed never; lane A's 137000-137999 never.
Value = cap if cleared else alive frames (QA-15; 30,000 on S5 / S6, 20,000 on S3N).
Genuine clear = the pinned m98.genuine (M97's checks, Bombs allowed, difficulty values == [d]); at the 30k cap M105's
  genuine30 (only 'before_cap' moved to < 30,000); AND M104's stage check (stage values == [stage] at reset and every
  step, final stage_id == stage).
Criteria (brief 2026-12-12, verbatim; see cp_rule / final_rule):
  CP1 (val x 3 lineages, B89 vs REF, 24 eps per stage per arm): score = mean of the three per-stage mean ratios
    (S5, S6, S3N; ratio = B89 pooled mean value / REF pooled mean value) >= 1.10 AND no stage < 0.95. Unambiguous iff
    >= 1.15 AND no stage < 1.00. A non-unambiguous pass stops for the supervisor.
  CP2 (dev 42152-42167 x 3, both arms, same three stages, 48 eps per stage per arm).
  SUPPORTED iff CP2 score >= 1.10 AND no stage < 0.95 AND every reported clear genuine. FALSIFIED iff CP1 or CP2 score
    < 1.00. Else INDETERMINATE.
  A first Stage 5 (or 6) capability is claimed only with >= 3/48 genuine dev clears on that stage AND the lowest-seed
    clear replayed digest-equal.
Budget: <= 6.0M expected, hard stop 7.0M = step 0 <= 200,000; CP1 3 jobs x 1,281,000 (48 eps worst 1,280,720);
  CP2 launched only if decisions so far + 3 x CP2 per-job stop + 2 x 30,015 (replays) <= 7,000,000, with the per-job
  stop = min(2,561,440, (7,000,000 - so far - 60,030) // 3) AND the per-lineage projection 2 x (that lineage's CP1
  decisions) x 1.10 <= the per-job stop; otherwise stop for the supervisor.

Modes: episode / replay (children), step0, m112-cp1 / m112-cp2 (runner entries), collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import m105_s56_cap30 as m105  # noqa: E402  (pinned below; imports the pinned m104 / m98 / m97 / m89)

m104, m98, m97 = m105.m104, m105.m98, m105.m97
import tti_shield_bomb as tsb  # noqa: E402  (pinned below)

M98_SHA = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'
TSB_SHA = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'
M97_SHA = 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'
M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
M104_SHA = '3dac73515c14c7ea32edb440b00aad9be39491b156e14fd753118b4a8803392f'
M105_SHA = 'acf74bbcd680c5b75893d0452ff74aa121655d7f65c1f47bae1934532e374333'
TASK_ID, PREREG_MARK, CP1_MARK = 'M112', 'M112 preregistration', 'M112 CP1'
AMEND_A_MARK = 'M112 Amendment A'   # supervisor Cycle 73 (brief 2026-12-12-b rank 3): CP2 after a non-unambiguous CP1 pass
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm112_b89_combo_20261212'
RESULTS = HERE / 'fanout' / 'results'
M106_RESULTS = RESULTS / 'm106-cp1-20261211'
PARENTS = [48500, 48600, 48700]
REF, B89 = 'ref', 'b89'
WHO = (REF, B89)
BOMB = 'bomb'                                       # m98 arm name (rule on) for both bases
EASY, NORMAL = 1, 2
CAP30, CAP20, EP_SLACK = 30_000, 20_000, 15
B89_SHA = {48500: 'a64701f3b7aafb3be3b2c80afb3f7da273f214cf77fbc013d0e5b02f1240e08d',
           48600: '49891ff2a5fede53699e4c7460ffffd5b6ef0eb2b917c29a266a03ae5b9f148a',
           48700: 'e1cdcdd751df0e25222c671242b9d62e034dd65207f9fcb1448b1536946f6ad3'}
# group -> (stage, difficulty, cap, val seeds)
STAGES = {'s5e': (5, EASY, CAP30, list(range(129000, 129008))),
          's6e': (6, EASY, CAP30, list(range(129100, 129108))),
          's3n': (3, NORMAL, CAP20, list(range(129200, 129208)))}
GROUPS = ('s5e', 's6e', 's3n')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(129990, 130000))
SCAN_BLOCK = (129000, 129999)
LANE_B = (120000, 129999)
SEALED = set(range(43000, 43100))
USED = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125899),
        (126000, 126399), (127000, 127999), (128000, 128999), (42152, 42167), (43000, 43099), (104000, 109999),
        (130000, 139999)]
# identity: committed M105 CP1 S5 BOMB episode (Intel 6975P-C runner; 1 rule Bomb) and M102 CP1 S3N BOMB episode
# (Intel 6975P-C runner; 2 rule Bombs), re-simulated through this binding as REF
IDENTITIES = {
    's5e': ('m75_arm_of_48600', 5, EASY, 126000,
            RESULTS / 'm105-cp1-20261211' / 'cp1-48600' / 'cp1' / 's5e' / 'm75_arm_of_48600' / 'bomb' / '126000'),
    's3n': ('m75_arm_of_48600', 3, NORMAL, 125607,
            RESULTS / 'm102-cp1-20261211' / 'cp1-48600' / 'cp1' / 's3n' / 'm75_arm_of_48600' / 'bomb' / '125607')}
# budgets (decisions)
STEP0_LIMIT = 200_000
EP_WORST = {CAP30: CAP30 + EP_SLACK, CAP20: CAP20 + EP_SLACK}
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST[v[2]] for v in STAGES.values())          # 1,280,720
CP1_JOB_STOP = 1_281_000
CP2_JOB_WORST = 2 * sum(len(DEV_SEEDS) * EP_WORST[v[2]] for v in STAGES.values())     # 2,561,440
REPLAY_RESERVE = 2 * (CAP30 + EP_SLACK)
BUDGET, TOTAL_HARD_STOP = 6_000_000, 7_000_000
CP2_PROJECTION_MARGIN = Fraction(110, 100)
CP2_JOB_STOP_A = 1_600_000          # Amendment A: per-job stop 1.6M (CP2 <= 4.8M; M112 total hard stop 7.0M unchanged)
JOBS = {'cp1': 'm112-cp1-20261212', 'cp2': 'm112-cp2-20261212'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-12, verbatim)
CP1_SCORE, CP1_STAGE_MIN = Fraction(110, 100), Fraction(95, 100)
UN_SCORE, UN_STAGE_MIN = Fraction(115, 100), Fraction(1)
CP2_SCORE, CP2_STAGE_MIN = Fraction(110, 100), Fraction(95, 100)
FALSIFY_SCORE = Fraction(1)
CAPABILITY_MIN = 3


def sha256(p):
    return m98.sha256(p)


def _m85():
    import m85_combo_shield as m85
    return m85


def cand(p, who):
    return f'm75_arm_of_{p}' if who == REF else f'm106_bomb_of_{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of(c):
    return B89 if str(c).startswith('m106_bomb_of_') else REF


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def check_pins():
    bad = [f for f, h in (('m98_shield_bomb.py', M98_SHA), ('tti_shield_bomb.py', TSB_SHA),
                          ('m97_s3_clear_confirm.py', M97_SHA), ('m93_shield_sweep.py', M93_SHA),
                          ('m104_s56_easy_bomb.py', M104_SHA), ('m105_s56_cap30.py', M105_SHA))
           if sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'pinned files changed: {bad}')
    m105.check_pins()


# ------------------------------------------------------------------ pure rules (tested)
def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def score_of(v):
    """v = {group: {'b89': [values], 'ref': [values]}} -> per-stage ratios (pooled means) and their mean (score)."""
    ratios = {g: mean(v[g][B89]) / mean(v[g][REF]) for g in GROUPS}
    return ratios, sum(ratios.values()) / len(ratios)


def cp1_rule(v):
    """CP1 (val): PASS iff score >= 1.10 AND no stage ratio < 0.95; unambiguous iff score >= 1.15 AND no stage < 1.00;
    FALSIFIED iff score < 1.00; a non-pass otherwise is INDETERMINATE (stop for the supervisor); a non-unambiguous
    pass stops for the supervisor."""
    ratios, s = score_of(v)
    lo = min(ratios.values())
    ok = s >= CP1_SCORE and lo >= CP1_STAGE_MIN
    un = bool(ok and s >= UN_SCORE and lo >= UN_STAGE_MIN)
    verdict = ('PASS_UNAMBIGUOUS' if un else 'PASS_STOP') if ok else ('FALSIFIED' if s < FALSIFY_SCORE
                                                                       else 'INDETERMINATE')
    return {'stage_ratios': ratios, 'score': s, 'min_stage_ratio': lo, 'pass': bool(ok), 'unambiguous_pass': un,
            'verdict': verdict, 'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS},
            'thresholds': {'score': CP1_SCORE, 'stage_min': CP1_STAGE_MIN, 'unambiguous_score': UN_SCORE,
                           'unambiguous_stage_min': UN_STAGE_MIN, 'falsify_score': FALSIFY_SCORE}}


def final_rule(v, all_clears_genuine):
    """CP2 (dev): SUPPORTED iff score >= 1.10 AND no stage < 0.95 AND every reported clear genuine; FALSIFIED iff
    score < 1.00; else INDETERMINATE."""
    ratios, s = score_of(v)
    lo = min(ratios.values())
    cond = {'score': s >= CP2_SCORE, 'stage_min': lo >= CP2_STAGE_MIN, 'all_clears_genuine': bool(all_clears_genuine)}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if s < FALSIFY_SCORE else 'INDETERMINATE'
    return {'stage_ratios': ratios, 'score': s, 'min_stage_ratio': lo, 'conditions': cond, 'verdict': verdict,
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS}}


def capability(genuine_by_stage, replay_ok_by_stage):
    """First Stage 5 / 6 capability claim per (arm, stage): >= 3/48 genuine dev clears AND the lowest-seed clear
    replayed digest-equal."""
    return {k: bool(n >= CAPABILITY_MIN and replay_ok_by_stage.get(k)) for k, n in genuine_by_stage.items()}


def cp2_launch(used_so_far, cp1_per_job):
    """-> (ok, per-job stop): stop = min(CP2_JOB_WORST, (7.0M - used - replays) // 3); ok iff the stop is positive and
    every lineage's projection 2 x CP1 decisions x 1.10 fits under it."""
    stop = min(CP2_JOB_WORST, (TOTAL_HARD_STOP - int(used_so_far) - REPLAY_RESERVE) // 3)
    proj = {p: 2 * int(n) * CP2_PROJECTION_MARGIN for p, n in cp1_per_job.items()}
    ok = stop > 0 and all(x <= stop for x in proj.values()) and \
        used_so_far + 3 * stop + REPLAY_RESERVE <= TOTAL_HARD_STOP
    return bool(ok), int(stop), proj


def bomb_sources(bomb_rec, learned_rec):
    """Executed Bomb steps by source; confirmed = native bombs_used delta > 0; dead = player not alive before."""
    rule = set(int(x[0]) for x in bomb_rec.get('requests', []))
    learned = set(int(i) for i in (learned_rec or {}).get('learned_bomb_decisions', []))
    out = {k: {'steps': 0, 'confirmed': 0, 'dead_state': 0} for k in ('rule', 'learned', 'both')}
    for b in bomb_rec.get('bombs', []):
        i = int(b['step'])
        k = 'both' if i in rule and i in learned else 'rule' if i in rule else 'learned' if i in learned else None
        if k is None:
            raise RuntimeError(f'Bomb step {i} with no source (fail closed)')
        out[k]['steps'] += 1
        out[k]['confirmed'] += int(int(b.get('bombs_used_delta', 0)) > 0)
        out[k]['dead_state'] += int(not (b.get('alive') or [True])[0])
    return out


# ------------------------------------------------------------------ ledger gates
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def prereg_id(events=None):
    for e in (_events() if events is None else events):
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp2_gate(events):
    """The M112 CP1 measurement event id if it records an unambiguous pass (status succeeded) -- the preregistered
    self-continue rule -- or (Amendment A, supervisor Cycle 73) an M112 CP1 measurement event recording a pass
    (metrics.cp1_pass true) followed in the ledger by an experiment_plan whose intervention starts with
    'M112 Amendment A' and that cites it (parent_ids or metrics.cites); else None."""
    cp1 = None
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK):
            if e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True:
                return e['event_id']
            if cp1 is None and m.get('cp1_pass') is True:
                cp1 = (i, e['event_id'])
    if cp1 is None:
        return None
    for e in events[cp1[0] + 1:]:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(AMEND_A_MARK) and \
                cp1[1] in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites') or []):
            return cp1[1]
    return None


# ------------------------------------------------------------------ model gates
def model_path(c):
    if who_of(c) == REF:
        return _m85().model_path(c)
    p = lineage_of(c)
    return M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}' / 'cp2_model_phase89.pt'


def committed_model_sha(c):
    """REF: M85's committed manifest. B89: the pinned sha AND the M106 runner manifest line (else None)."""
    if who_of(c) == REF:
        return _m85().committed_model_sha(c)
    p = lineage_of(c)
    rel = f'm106_bomb_of_{p}/cp2_model_phase89.pt'
    man = {r: h for h, _, r in (l.partition('  ') for l in
                                (M106_RESULTS / f'cp1-{p}' / 'SHA256SUMS').read_text().splitlines())}
    return B89_SHA[p] if man.get(rel) == B89_SHA[p] else None


# ------------------------------------------------------------------ seed gate (tested)
def seed_allowed(a, events=None):
    seed, group = int(a.seed), None
    for g, (st, d, _, _) in STAGES.items():
        if (int(a.stage), int(a.difficulty)) == (st, d):
            group = g
    if seed in SEALED or a.arm != BOMB or a.cand not in ALL_CANDS:
        return False
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) \
            and not a.dev and not a.check
    if group is None:
        return False
    if a.check:
        return seed in PIPELINE_SEEDS and not a.dev
    evs = _events() if events is None else events
    if a.dev:
        return seed in DEV_SEEDS and prereg_id(evs) is not None and cp2_gate(evs) is not None
    return seed in STAGES[group][3] and prereg_id(evs) is not None


def apply(group, cp='cp1'):
    """Rebind module constants of the pinned drivers for one stage group (their code is unchanged)."""
    check_pins()
    st, d, cap, seeds = STAGES[group]
    m98.TASK_ID, m98.PREREG_MARK, m98.OUT_DIR, m98.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m98.STAGE, m98.DIFF, m98.GROUP = st, d, group
    m98.SEEDS = list(DEV_SEEDS if cp == 'cp2' else seeds)
    m98.DEV_SEEDS, m98.SCAN_BLOCKS = list(DEV_SEEDS), [SCAN_BLOCK]
    m98.RESULTS, m98.CP = RESULTS, cp
    m98.CANDS = list(ALL_CANDS)
    m98.seed_allowed = seed_allowed
    m98.seed_scan = seed_scan
    m93 = m98.bind()
    m93.model_path, m93.committed_model_sha = model_path, committed_model_sha
    m93.CAP, m98.CAP, m98.EP_WORST = cap, cap, cap + EP_SLACK
    m98.REPLAY_LIMIT = cap + EP_SLACK
    m93.value20 = m105.value_cap if cap == CAP30 else _m85().value20
    return m93


def value_of(rep, cap):
    return cap if rep.get('cleared') else int(rep['alive_frames'])


def genuine(x, group):
    """-> (ok, fails): pinned m98.genuine (20k) / M105 genuine30 (30k), Bombs allowed, difficulty == [d], AND M104's
    stage check."""
    st, d, cap, _ = STAGES[group]
    if cap == CAP30:
        ok, fails = m105.genuine30(x['ep'], x['obs'], BOMB, d)
    else:
        ok, fails = m105._ORIG['m98_genuine'](x['ep'], x['obs'], BOMB, d)
    if not m104.stage_ok(m104._stage_rec(x['prefix']), x['obs'], st):
        fails = sorted(set(fails) | {'stage_values'})
    return not fails, fails


# ------------------------------------------------------------------ B89 learned-skill layer (read-only + request)
def install_learned(prefix):
    """B89 only, inside the episode process, before the pinned M98 child runs."""
    import m81_tti_shield as m81
    import torch
    from native_rl import torch_ppo
    rec = {'learned': [], 'learned_bomb_decisions': [], 'learned_special_decisions': [],
           'learned_only_injected': [], 'both': [], 'trace_checked': 0, 'mask_version': None}

    class CaptureSkill(m81.Capture):
        def _hook(self, module, inputs, output):
            super()._hook(module, inputs, output)
            self.skill_logits = output[1].detach().clone()
    m81.Capture = CaptureSkill

    orig_load = torch_ppo.load_policy

    def load(path, device):
        model, meta = orig_load(path, device)
        v = meta.get('skill_action_mask_version')
        rec['mask_version'] = v
        if v != torch_ppo.SKILL_ACTION_MASK_VERSION:
            raise RuntimeError(f'B89 checkpoint skill-mask version {v} (fail closed)')
        return model, meta
    torch_ppo.load_policy = load

    class LearnedBombGuard(tsb.BombGuard):
        def __call__(self, obs, move):
            st = self.state
            n_req = len(st.requests)
            a = super().__call__(obs, move)
            rule = len(st.requests) > n_req
            cap = self.inner.cap
            sl = torch_ppo.apply_skill_action_mask(cap.skill_logits, [torch_ppo.skill_action_mask(obs)])
            k = int(sl.argmax(dim=1).item())
            i = st.decisions - 1
            rec['learned'].append(k)
            if k == tsb.SKILL_BOMB:
                rec['learned_bomb_decisions'].append(i)
                if rule:
                    rec['both'].append(i)
                else:
                    st.pending = True
                    rec['learned_only_injected'].append(i)
            elif k == 2:
                rec['learned_special_decisions'].append(i)
            return a
    tsb.BombGuard = LearnedBombGuard

    orig_eval = torch_ppo.evaluate

    def evaluate(*args, trace_callback=None, **kw):
        def cb(r):
            i = rec['trace_checked']
            if i >= len(rec['learned']) or int(r['skill_argmax']) != rec['learned'][i] or int(r['skill_action']) != 0:
                raise RuntimeError(f'B89 learned skill != evaluate masked skill argmax at decision {i} (fail closed)')
            rec['trace_checked'] += 1
            return trace_callback(r)
        return orig_eval(*args, trace_callback=cb, **kw)
    torch_ppo.evaluate = evaluate

    orig_mk = tsb.make_bomb_env

    def make_bomb_env(base, state, out_path, force_step=None):
        cls = orig_mk(base, state, out_path, force_step)

        class LearnedRecordEnv(cls):
            def __exit__(self, *exc):
                r = super().__exit__(*exc)
                learned = rec.pop('learned')
                rec['decisions'] = len(learned)
                rec['learned_nonzero'] = [[i, k] for i, k in enumerate(learned) if k]
                pathlib.Path(f'{prefix}.learned.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
                rec['learned'] = learned
                return r
        return LearnedRecordEnv
    tsb.make_bomb_env = make_bomb_env
    return rec


# ------------------------------------------------------------------ children
def _ns(argv):
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        ap.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        ap.add_argument(f'--{k}', action='store_true')
    ap.add_argument('--force-step')
    return ap.parse_args(argv)


def group_of(stage, diff):
    for g, (st, d, _, _) in STAGES.items():
        if (st, d) == (int(stage), int(diff)):
            return g
    raise SystemExit('M112: S5 Easy, S6 Easy, S3 Normal only')


def cmd_episode(argv):
    a = _ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M112: no forced Bomb steps')
    g = group_of(a.stage, a.difficulty)
    apply(g, 'cp2' if a.dev else 'cp1')
    if not seed_allowed(a):
        sys.exit('M112 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    if who_of(a.cand) == B89:
        install_learned(a.out_prefix)
    return m98.cmd_episode(argv)


def cmd_replay(a):
    ep = json.loads(pathlib.Path(f'{a.episode_prefix}.json').read_text())
    apply(group_of(ep['stage'], ep['difficulty']), 'cp1')
    m104.install_stage_obs(int(ep['stage']))
    return m98.cmd_replay(a)


# ------------------------------------------------------------------ seed scan
def seed_scan(block=SCAN_BLOCK):
    """M105's scan rule on M112's block (own dirs / events skipped)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m112_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m112-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, resv = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        txt += [(e['event_id'], int(x)) for x in re.findall(pat, json.dumps(body)) if lo <= int(x) <= hi]
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'reservation_mentions_next_action': resv,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


# ------------------------------------------------------------------ runner
def specs(cp, p):
    """[(group, cand, stage, diff, seed, dev, worst)], seed-major: for each seed index, for each stage, REF then B89."""
    out = []
    n = len(DEV_SEEDS) if cp == 'cp2' else 8
    for i in range(n):
        for g in GROUPS:
            st, d, cap, seeds = STAGES[g]
            x = DEV_SEEDS[i] if cp == 'cp2' else seeds[i]
            out += [(g, cand(p, w), st, d, x, cp == 'cp2', EP_WORST[cap]) for w in WHO]
    return out


def cmd_runner(a, cp):
    m93 = apply('s5e', cp)
    if prereg_id() is None:
        sys.exit('M112 needs its preregistration in the ledger')
    if cp == 'cp2' and cp2_gate(_events()) is None:
        sys.exit('M112 CP2 needs an unambiguous CP1 pass measurement event or Amendment A')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else CP2_JOB_STOP_A
    if int(a.hard_stop) > line:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', int(a.hard_stop))
    cut = []

    def job(g, c, st, d, x, dev, worst):
        key = f'{g}_{c}_{x}'
        prefix = out / g / c / BOMB / str(x)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(m93.episode_cmd(a, c, st, d, x, BOMB, prefix, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = m93.pool_run([lambda s=s: job(*s) for s in specs(cp, p)], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop)},
        default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collect / compute
def load(out_dir, cp):
    """{group: [episode dicts]} for every (group, cand, seed) of the checkpoint, or None if any is missing."""
    run = pathlib.Path(out_dir) / cp
    res = {}
    for g in GROUPS:
        st, d, cap, seeds = STAGES[g]
        eps = []
        for c in ALL_CANDS:
            for s in (DEV_SEEDS if cp == 'cp2' else seeds):
                pre = run / g / c / BOMB / str(s)
                if not pathlib.Path(f'{pre}.json').exists():
                    return None
                e = json.loads(pathlib.Path(f'{pre}.json').read_text())
                if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != BOMB \
                        or e['stage'] != st or e['difficulty'] != d or e['difficulty_values'] != [d] \
                        or int(e['cap']) != cap or e['value20'] != value_of(e['report'], cap) \
                        or e['guard_rows']['inconsistent']:
                    raise RuntimeError(f'integrity failure in {pre}')
                bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
                if bomb['forced_step'] is not None or bomb['steps'] != e['decisions']:
                    raise RuntimeError(f'bomb-record integrity failure in {pre}')
                lp = pathlib.Path(f'{pre}.learned.json')
                learned = json.loads(lp.read_text()) if lp.exists() else None
                if (who_of(c) == B89) != (learned is not None) or \
                        (learned and (learned['decisions'] != e['decisions']
                                      or learned['trace_checked'] != e['decisions'])):
                    raise RuntimeError(f'learned-record integrity failure in {pre}')
                eps.append({'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text()),
                            'bomb': bomb, 'learned': learned, 'cand': c, 'who': who_of(c), 'seed': s})
        res[g] = eps
    return res


def _mech_sum(eps, k):
    return sum(int((x['ep'].get('mechanism') or {}).get(k, 0)) for x in eps)


def arm_report(eps, g):
    """Report of one arm on one stage group."""
    st, d, cap, _ = STAGES[g]
    gen = {(x['cand'], x['seed']): genuine(x, g) for x in eps if x['ep']['report'].get('cleared')}
    clears = [x for x in eps if gen.get((x['cand'], x['seed']), (False,))[0]]
    src = {k: {'steps': 0, 'confirmed': 0, 'dead_state': 0} for k in ('rule', 'learned', 'both')}
    for x in eps:
        for k, v in bomb_sources(x['bomb'], x['learned']).items():
            for kk in v:
                src[k][kk] += v[kk]
    dec = sum(int(x['ep']['decisions']) for x in eps)
    alive = sum(int(x['ep']['report']['alive_frames']) for x in eps)
    return {
        'episodes': len(eps), 'mean_value': mean(x['ep']['value20'] for x in eps),
        'per_lineage_mean_value': {str(p): mean(x['ep']['value20'] for x in eps if lineage_of(x['cand']) == p)
                                   for p in PARENTS},
        'reported_clears': sum(1 for x in eps if x['ep']['report'].get('cleared')),
        'genuine_clears': len(clears), 'genuine_fails': {f'{c}/{s}': f for (c, s), (ok, f) in gen.items() if not ok},
        'per_lineage_genuine_clears': {str(p): sum(1 for x in clears if lineage_of(x['cand']) == p) for p in PARENTS},
        'clear_frames': sorted(int(x['ep']['report']['frames']) for x in clears),
        'lowest_clear': m98.lowest_clear([(x['cand'], x['seed'], True) for x in clears]),
        'deaths': sum(int(x['ep']['report']['deaths']) for x in eps),
        'native_bombs_used': sum(int(x['ep']['report'].get('bombs_used', 0)) for x in eps),
        'bombs_by_source': src,
        'learned_bomb_decisions': sum(len((x['learned'] or {}).get('learned_bomb_decisions', [])) for x in eps),
        'learned_special_decisions_not_executed': sum(len((x['learned'] or {}).get('learned_special_decisions', []))
                                                      for x in eps),
        'rule_requests': sum(len(x['bomb']['requests']) for x in eps),
        'override_rate': Fraction(sum(int(x['ep']['overrides']) for x in eps), dec) if dec else None,
        'fallback_decisions': sum(int(x['ep'].get('fallbacks', 0)) for x in eps),
        'stay_share': (Fraction(_mech_sum(eps, 'stay'), _mech_sum(eps, 'alive_decisions'))
                       if _mech_sum(eps, 'alive_decisions') else None),
        'action_change_share': (Fraction(_mech_sum(eps, 'action_changes'), _mech_sum(eps, 'alive_pairs'))
                                if _mech_sum(eps, 'alive_pairs') else None),
        'alive_frames': alive,
        'boss_at_death': m104._boss(eps),
        'boss_max_phase_index': max(int(x['obs'].get('boss_max_phase_index', -1)) for x in eps),
        'all_episodes_stage_ok': all(m104.stage_ok(m104._stage_rec(x['prefix']), x['obs'], st) for x in eps),
        'alive_at_cap': sum(1 for x in eps if not x['ep']['report'].get('cleared')
                            and int(x['ep']['report']['frames']) >= cap)}


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, all_gen = {}, {}, True
    for g in GROUPS:
        apply(g, cp)
        rep[g] = {w: arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
    out = {'report': rep, 'all_reported_clears_genuine': all_gen}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v)
        out['verdict'] = out['rule']['verdict']
    else:
        out['rule'] = final_rule(v, all_gen)
        out['verdict'] = out['rule']['verdict']
        gb = {f'{w}/{g}': rep[g][w]['genuine_clears'] for g in ('s5e', 's6e') for w in WHO}
        rok = {}
        for k in gb:
            rp = pathlib.Path(out_dir) / f'replay_{k.replace("/", "_")}' / 'replay.json'
            w, g = k.split('/')
            low = rep[g][w]['lowest_clear']
            rj = json.loads(rp.read_text()) if rp.exists() else None
            rok[k] = bool(rj and rj.get('pass') and low is not None
                          and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of(rj['cand']) == w)
        out['capability'] = {'genuine_dev_clears': gb, 'replay_ok': rok, 'claim': capability(gb, rok)}
        rp = pathlib.Path(out_dir) / f'replay_{B89}_s3n' / 'replay.json'     # Amendment A: lowest-seed B89 S3N clear
        rj, low = (json.loads(rp.read_text()) if rp.exists() else None), rep['s3n'][B89]['lowest_clear']
        out['s3n_b89_lowest_clear_replay'] = {
            'lowest_clear': low, 'replayed': rj is not None,
            'ok': bool(rj and rj.get('pass') and low is not None and [int(rj['seed']), lineage_of(rj['cand'])] == low
                       and who_of(rj['cand']) == B89),
            'digest_equal': None if rj is None else rj.get('digest_equal'), 'steps': None if rj is None else rj['steps']}
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; for CP2 replay the lowest-seed genuine S5 /
    S6 dev clear per arm with >= 3 genuine clears (fresh process); write <cp>.json."""
    m93 = apply('s5e', a.cp)
    res_root = pathlib.Path(a.results_dir) / JOBS[a.cp]
    out = pathlib.Path(a.out_dir) / a.cp
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / a.cp
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            charged.update(json.loads(b.read_text())['charged'])
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    rdec = 0
    if a.cp == 'cp2':
        r0 = compute(a.out_dir, 'cp2')
        if 'report' in r0:
            for g, w in [(g, w) for g in ('s5e', 's6e') for w in WHO] + [('s3n', B89)]:
                rp = r0['report'][g][w]
                low = rp['lowest_clear']
                rd = pathlib.Path(a.out_dir) / f'replay_{w}_{g}'
                need = 1 if g == 's3n' else CAPABILITY_MIN   # Amendment A: lowest-seed B89 S3N dev clear
                if low is None or rp['genuine_clears'] < need or (rd / 'replay.json').exists():
                    continue
                pre = out / g / cand(low[1], w) / BOMB / str(low[0])
                rd.mkdir(parents=True, exist_ok=True)
                rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                                       '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')],
                                 str(rd / 'replay.log'))
                if rc != 0:
                    sys.exit(f'replay child rc {rc}')
                (rd / 'replay.log').unlink(missing_ok=True)
        for rp in pathlib.Path(a.out_dir).glob('replay_*/replay.json'):
            rdec += json.loads(rp.read_text())['steps']
    res = compute(a.out_dir, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (pathlib.Path(a.out_dir) / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'capability')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    m93 = apply('s5e', 'cp1')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: sha256(HERE / f) for f in ('m98_shield_bomb.py', 'tti_shield_bomb.py', 'm97_s3_clear_confirm.py',
                                                  'm93_shield_sweep.py', 'm104_s56_easy_bomb.py', 'm105_s56_cap30.py')},
           'seed_scan': seed_scan(),
           'models': {c: {'sha256': sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free']):
        (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('step 0: model gates or seed scan failed')
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix, worst):
        if not bud.reserve(key, worst):
            sys.exit(f'step 0 budget at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = worst
        if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
            j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
            used = int(j.get('decisions', j.get('steps', worst)))
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        return rc

    # 1. identities (REF through this binding == committed M105 S5 / M102 S3N BOMB episodes)
    res['identity'] = {}
    for g, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = apply(g, 'cp1')
            cmd = m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True)
            rc = run(f'identity_{g}', cmd, pre, EP_WORST[STAGES[g][2]])
            if rc != 0:
                sys.exit(f'identity {g} rc {rc}')
        mine, theirs = json.loads(pathlib.Path(f'{pre}.json').read_text()), json.loads(
            pathlib.Path(f'{ref}.json').read_text())
        eq = {'report': mine['report'] == theirs['report'], 'decisions': mine['decisions'] == theirs['decisions'],
              'value20': mine['value20'] == theirs['value20'], 'cap': mine['cap'] == theirs['cap'],
              'trace': m98.read_gz(f'{pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz'),
              'shield': m98.read_gz(f'{pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')}
        bm, bt = (json.loads(pathlib.Path(f'{x}.bomb.json').read_text()) for x in (pre, ref))
        eq['bomb_record'] = bm == bt
        eq['m97obs'] = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text()) == json.loads(
            pathlib.Path(f'{ref}.m97obs.json').read_text())
        res['identity'][g] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'digest': mine['report'].get('digest')}
    # 2. B89 plumbing on pipeline seeds (lineage 48600; S5 129990, S3N 129992, S6 129991), + REF on the S5 seed
    res['pipeline'] = {}
    for g, seed, who in (('s5e', 129990, B89), ('s3n', 129992, B89), ('s6e', 129991, B89)):
        st, d, cap, _ = STAGES[g]
        c = cand(48600, who)
        pre = out / 'pipeline' / g / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = apply(g, 'cp1')
            rc = run(f'pipeline_{g}_{who}', m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, check=True), pre,
                     EP_WORST[cap])
            if rc != 0:
                sys.exit(f'pipeline {g} {who} rc {rc}')
        apply(g, 'cp1')
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        lp = pathlib.Path(f'{pre}.learned.json')
        learned = json.loads(lp.read_text()) if lp.exists() else None
        x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
        res['pipeline'][f'{g}/{who}'] = {
            'seed': seed, 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
            'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
            'difficulty_values': e['difficulty_values'], 'stage': m104._stage_rec(pre),
            'stage_ok': m104.stage_ok(m104._stage_rec(pre), x['obs'], st), 'cap': e['cap'],
            'bombs_by_source': bomb_sources(bomb, learned), 'rule_requests': len(bomb['requests']),
            'learned': None if learned is None else {
                k: learned[k] for k in ('decisions', 'trace_checked', 'mask_version', 'learned_bomb_decisions',
                                        'learned_special_decisions', 'learned_only_injected', 'both')},
            'genuine': genuine(x, g) if e['report'].get('cleared') else None}
    # 3. replay (fresh process, open loop) of each B89 pipeline episode
    res['replay'] = {}
    for g, seed in (('s5e', 129990), ('s3n', 129992), ('s6e', 129991)):
        pre = out / 'pipeline' / g / cand(48600, B89) / BOMB / str(seed)
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rc = run(f'replay_{g}', ME + ['replay', *lib, '--episode-prefix', str(pre), '--out-prefix', str(rp)], rp,
                     EP_WORST[STAGES[g][2]])
            if rc != 0:
                sys.exit(f'replay {g} rc {rc}')
        r = json.loads(pathlib.Path(f'{rp}.json').read_text())
        res['replay'][g] = {k: r[k] for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used',
                                               'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['learned_bombs_confirmed'] = sum(v['bombs_by_source']['learned']['confirmed']
                                         + v['bombs_by_source']['both']['confirmed'] for v in pl.values())
    res['rule_bombs_confirmed'] = sum(v['bombs_by_source']['rule']['confirmed'] for v in pl.values())
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['difficulty_values'] == [STAGES[k.split('/')[0]][1]]
                               and v['learned']['trace_checked'] == v['learned']['decisions'] for k, v in pl.items())
                       and all(v['pass'] for v in res['replay'].values()))
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'learned_bombs_confirmed', 'rule_bombs_confirmed')}))
    print(json.dumps({'identity': {g: v['equal'] for g, v in res['identity'].items()},
                      'pipeline': pl, 'replay': res['replay']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m112-cp1', CP1_JOB_STOP), ('m112-cp2', CP2_JOB_STOP_A)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=stop)
    s = sub.add_parser('step0')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    for name in ('collect', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
        if name == 'collect':
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--results-dir', default=str(RESULTS))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return cmd_replay(a)
    if a.mode in ('m112-cp1', 'm112-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'recompute':
        r = compute(a.out_dir, a.cp)
        prev = json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = json.dumps(r.get('rule'), default=str, sort_keys=True) == json.dumps(prev.get('rule'), default=str,
                                                                                   sort_keys=True)
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}, default=str))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return 1


if __name__ == '__main__':
    sys.exit(main())
