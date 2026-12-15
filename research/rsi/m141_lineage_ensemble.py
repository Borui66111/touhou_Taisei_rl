#!/usr/bin/env python3
"""M141 (lane B, LONG, eval only): one agent that averages the action probabilities of the training lineages, inside the
M121 ARM stack, on Stage 3 Hard + Stage 4 Hard (20k, Bombs allowed).

Brief claude/taisei-rsi-worker-brief-20261215-b.md, lane B section 1 (supervisor Cycle 100).
H141: inside the frontier stack, one agent that averages the action probabilities of the three lineages clears S3H + S4H
  more often than the average single-lineage agent.

ARMS (all in the M121 ARM stack: S30F guard + M112 learned Bomb layer + M98 rule + comb fork; only the policy differs):
  REF  = LATE-107, one lineage at a time (48500 / 48600 / 48700), exactly M140's K2. Cands m141_ref_of_<p>.
  ENS3 = the three LATE-107 models averaged. Cand m141_ens3_of_0.
  ENS6 = the three LATE-107 + the three B89 models (B89_SHA in m112), equal weight. Cand m141_ens6_of_0.
  TRI  = three copies of the LATE-107 48600 model through the same averaging code (step-0 identity only).
AVERAGING RULE (fixed). One nn.Module (EnsemblePolicy) whose forward runs every member on the same observation and returns
  log(mean of softmax) for the movement head and for the skill head separately (unmasked, float32, members in fixed order),
  and the mean value. log(mean of softmax) is computed as logsumexp(log_softmax) - log(n), the same quantity, so a tiny
  probability cannot underflow to log(0) = -inf, which the pinned shield reads as "masked". Everything downstream is
  unchanged: evaluate's wall mask and argmax, the shield's use of the masked logits, the skill mask, the learned Bomb
  argmax. Injected by rebinding torch_ppo.load_policy in the episode child before M112's learned layer wraps it (M112's
  own pattern). Every member keeps its sha gate, its skill-mask-version check and an architecture / observation-schema
  equality check; any difference stops the child. No temperature, weights or vote variants.
  Report only: a read-only recorder around evaluate's wall-mask call counts how often each member's own masked argmax
  differs from the averaged one (<prefix>.ens.json).

THIN WRAPPER. Harness = the pinned M137 driver (0312b215...), which pins M112 / M113 / M117 / M115 / M121 / the forks and
  snapshot-restores M112's namespace; this file rebinds M112's names for M141 and calls M112's loader / report / genuine
  check, M121's install_comb + record checks, M137's mechanism report. No pinned file is edited, no episode / replay / fork /
  learned-request code is copied. New code: the averaging module + its gates, arms, seeds, criteria, sharded queue, loader of
  the committed REF episodes, reports.

SEEDS (lane B 169000-169999, scanned first): CP1 S3H = M140's 168100-168131 (REF = the committed M140 K2 episodes, read
  only, never re-run beyond the step-0 identity); CP1 S4H 169000-169031; CP2 S3H 169200-169247, S4H 169300-169347;
  pipelines 169990-169993 (169994-169995 reserved, unused). Dev 42152-42167 only with CP2, chosen arm only, report only.
  Sealed never.
MEASURES. Value = cap if cleared, else alive frames. Pooled over S3H + S4H, each row weighted equally: Delta = ENS genuine
  clear rate - REF genuine clear rate (REF over all three lineages), in percentage points; R = ENS mean value / REF mean
  value (both as equal-weight row means).
CP1 (224 episodes to run: ENS3 + ENS6 on both rows, REF on S4H). Chosen arm = higher Delta (tie -> higher R; tie -> ENS3).
  OPEN -> self-continue: Delta >= +5 pp AND R >= 1.02 for the chosen arm AND every reported clear genuine.
  FALSIFIED (final): both arms have Delta <= 0 or R < 1.00. Anything else: miss, no CP2.
CP2 (chosen arm vs REF, new seeds; 48 per row: ENS 96 episodes, REF 288). CP2 data only; CP1 is not pooled in.
  SUPPORTED iff Delta >= +10 pp AND R >= 1.05 AND every reported clear genuine AND the lowest-seed ENS clear of each row
  with a clear replays digest-equal. FALSIFIED iff Delta <= 0 OR R < 1.00. Else INDETERMINATE.
BUDGET: <= 9.5M decisions, hard 11.4M. Checks <= 350,000; CP1 9 shards x 500,375 (25 eps, = worst); CP2 + dev 9 shards,
  per-shard stop = min(shard worst, (11.4M - used - replay reserve 40,030) // 9), launched only if 1.10 x the CP1 mean
  decisions per episode x the largest shard fits under it; else stop for the supervisor. Jobs <= 330 min.
Modes: episode / replay (children), step0, m141-cp1 / m141-cp2 (runner entries, --shard i), cp2-launch, collect, recompute,
  seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
M137_SHA = '0312b2150b16759e114ced052c5accde6e886f024ce51cb1b530c65315b3bac7'


def check_m137():
    if hashlib.sha256((HERE / 'm137_frontier_b89_rows.py').read_bytes()).hexdigest() != M137_SHA:
        raise SystemExit('M141: the pinned m137_frontier_b89_rows.py differs')


check_m137()
import fresh_eval_common as fec  # noqa: E402
import m137_frontier_b89_rows as m137  # noqa: E402  (pinned; pins every driver and fork below it)

m112, m98, m104, m115, m121 = m137.m112, m137.m98, m137.m104, m137.m115, m137.m121
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M141', 'M141 preregistration', 'M141 CP1', 'M141 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm141_lineage_ensemble_20261215'
RESULTS, PARENTS, BOMB = m137.RESULTS, list(m137.PARENTS), m137.BOMB
HARD, CAP20, EP = m137.HARD, m137.CAP20, m137.EP_WORST                 # 3, 20,000, 20,015
REF, ENS3, ENS6, TRI = 'ref', 'ens3', 'ens6', 'tri'
ENS = (ENS3, ENS6)
GROUPS = ('s3h', 's4h')
SD = {'s3h': (3, HARD), 's4h': (4, HARD)}
DEV_SEEDS = list(range(42152, 42168))
SEEDS = {'cp1': {'s3h': list(range(168100, 168132)), 's4h': list(range(169000, 169032))},
         'cp2': {'s3h': list(range(169200, 169248)), 's4h': list(range(169300, 169348))},
         'dev': {g: DEV_SEEDS for g in GROUPS}}
PIPE = {('s3h', ENS3): 169990, ('s4h', ENS3): 169991, ('s3h', ENS6): 169992, ('s4h', ENS6): 169993}
REPLAY_PIPES = (('s3h', ENS3), ('s4h', ENS6))
SCAN_BLOCK = LANE_B = (169000, 169999)
USED = [(104000, 109999), (120000, 168999), (170000, 179999), (42152, 42167), (43000, 43099)]
SEALED = set(range(43000, 43100))
ID_LINEAGE = 48600


def cands(who):
    return [f'm141_ref_of_{p}' for p in PARENTS] if who == REF else [f'm141_{who}_of_{ID_LINEAGE if who == TRI else 0}']


ALL_CANDS = cands(REF) + cands(ENS3) + cands(ENS6) + cands(TRI)
LINEAGES = {REF: PARENTS, ENS3: [0], ENS6: [0]}


def who_of_arm(c):
    for w in (REF, ENS3, ENS6, TRI):
        if c in cands(w):
            return w
    raise ValueError(f'not an M141 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def members(c):
    """[(M137 candidate name that owns the model file and its sha gate)] in fixed order."""
    w, late = who_of_arm(c), [f'm137_comb_of_{p}' for p in PARENTS]
    return {REF: [f'm137_comb_of_{lineage_of(c)}'], ENS3: late, ENS6: late + [f'm106_bomb_of_{p}' for p in PARENTS],
            TRI: [f'm137_comb_of_{ID_LINEAGE}'] * 3}[w]


def model_path(c):
    """The file named on the episode command line = the first member (the others are gated in load_ensemble)."""
    return m137.model_path(members(c)[0])


def committed_model_sha(c):
    return m137.committed_model_sha(members(c)[0])


# ------------------------------------------------------------------ committed REF episodes (read only)
M140_CP1 = RESULTS / 'm140-cp1-20261215'
REF_SRC = {('cp1', 's3h'): {p: (M140_CP1 / f'cp1-{p}-s3h', 'M140', 'cp1', f'm137_comb_of_{p}') for p in PARENTS},
           ('dev', 's3h'): {p: (RESULTS / 'm137-cp2-20261214' / f'cp2-{p}', 'M137', 'cp2', f'm137_comb_of_{p}')
                            for p in PARENTS},
           ('dev', 's4h'): {p: (RESULTS / 'm136-cp2-20261214' / f'cp2-{p}', 'M136', 'cp2', f'm136_comb_of_{p}')
                            for p in PARENTS}}
REF_KNOWN_CLEARS = {('cp1', 's3h'): 33, ('dev', 's3h'): 12, ('dev', 's4h'): 7}


def committed_prefix(phase, g, p, seed):
    d, _, cp, c = REF_SRC[(phase, g)][p]
    return d / cp / g / c / BOMB / str(seed)


IDENTITIES = {'ref_s3h': ('m141_ref_of_48600', 's3h', 168100, committed_prefix('cp1', 's3h', ID_LINEAGE, 168100)),
              'ref_s4h': ('m141_ref_of_48600', 's4h', 42152, committed_prefix('dev', 's4h', ID_LINEAGE, 42152)),
              'tri_s3h': ('m141_tri_of_48600', 's3h', 168100, committed_prefix('cp1', 's3h', ID_LINEAGE, 168100))}

CHECKS_LIMIT = 350_000
BUDGET, TOTAL_HARD_STOP = 9_500_000, 11_400_000
SHARDS = {'cp1': 9, 'cp2': 9}
CP1_SHARD_STOP = 25 * EP                                             # 500,375 = worst case of the largest shard
REPLAY_RESERVE = len(GROUPS) * EP
PROJECTION_MARGIN = Fraction(110, 100)
JOBS = {'cp1': 'm141-cp1-20261215', 'cp2': 'm141-cp2-20261215'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP1_DELTA, CP1_R = Fraction(5, 100), Fraction(102, 100)
CP2_DELTA, CP2_R = Fraction(10, 100), Fraction(105, 100)


# ------------------------------------------------------------------ ledger gates (tested)
def _cites(e, eid):
    return eid in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites') or [])


def cp2_arm(events):
    """The arm opened for CP2 by the first M141 CP1 measurement event (status succeeded = the preregistered
    self-continue, or a later 'M141 Amendment A' plan citing it). Else None."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            ok = (e.get('status') == 'succeeded' and m.get('cp1_verdict') == 'OPEN') or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and _cites(x, e['event_id']) for x in events[i + 1:])
            return m.get('chosen_arm') if ok and m.get('chosen_arm') in ENS else None
    return None


def group_of_sd(stage, diff):
    for g, sd in SD.items():
        if (int(stage), int(diff)) == sd:
            return g
    return None


def seed_allowed(a, events=None):
    seed, g = int(a.seed), group_of_sd(a.stage, a.difficulty)
    if seed in SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or g is None:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, g, seed) == v[:3] for v in IDENTITIES.values()) and not a.dev and not a.check
    if w == TRI:
        return False
    if a.check:
        return not a.dev and PIPE.get((g, w)) == seed
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if a.dev:
        return w in ENS and seed in DEV_SEEDS and cp2_arm(evs) == w
    if seed in SEEDS['cp1'][g]:
        return w in ENS or g == 's4h'                                # REF S3H = M140's committed episodes
    return seed in SEEDS['cp2'][g] and cp2_arm(evs) is not None and w in (REF, cp2_arm(evs))


def seed_scan(block=SCAN_BLOCK):
    return fec.seed_scan(block, LANE_B, USED, TASK_ID, m112._events(), {})


# ------------------------------------------------------------------ binding
def stages(phase='cp1'):
    return {g: (*SD[g], CAP20, list(SEEDS[phase][g])) for g in GROUPS}


def bind():
    m137._restore()
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=stages(), GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED, JOBS=JOBS,
                     IDENTITIES={}, ME=list(ME), STEP0_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
                     ALL_CANDS=list(ALL_CANDS), who_of=lambda c: m137._PRISTINE['B89'], lineage_of=lineage_of,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                     seed_scan=seed_scan).items():
        setattr(m112, k, v)
    return m112


bind()   # every process (runner, children) rebinds M112 for M141 before use


# ------------------------------------------------------------------ the averaging module
def log_mean_softmax(logits):
    """[n tensors (B, A)] -> log(mean over members of softmax(logits)) = logsumexp(log_softmax) - log(n), float32."""
    import torch
    x = torch.stack([torch.log_softmax(l.float(), dim=-1) for l in logits], dim=0)
    return torch.logsumexp(x, dim=0) - math.log(len(logits))


def make_ensemble(models, base_cls):
    """nn.Module (instance of the installed SkillActorCritic class, so evaluate's feature path is the policy's)."""
    import torch
    from torch import nn

    class EnsemblePolicy(base_cls):
        def __init__(self, ms):
            nn.Module.__init__(self)
            self.members, self.last_moves = nn.ModuleList(ms), None

        def forward(self, obs):
            outs = [m(obs) for m in self.members]
            self.last_moves = [o[0].detach() for o in outs]
            return (log_mean_softmax([o[0] for o in outs]), log_mean_softmax([o[1] for o in outs]),
                    torch.stack([o[2].float() for o in outs], dim=0).mean(dim=0))
    e = EnsemblePolicy(models)
    e.eval()
    return e


SCHEMA_KEYS = ('input_dim', 'actions', 'skills', 'width', 'policy_type', 'architecture', 'skill_action_mask_version')


def schema_of(meta):
    return {**{k: meta.get(k) for k in SCHEMA_KEYS}, 'state': {k: list(v.shape) for k, v in meta['model'].items()}}


def check_schemas(metas, mask_version):
    s = [schema_of(m) for m in metas]
    if any(x != s[0] for x in s) or s[0]['skill_action_mask_version'] != mask_version or s[0]['input_dim'] != 612 \
            or s[0]['policy_type'] != 'skill':
        raise RuntimeError('ensemble members differ in schema / mask version (fail closed)')
    return s[0]


def install_ensemble(c, prefix):
    """Inside the episode child, before M112's learned layer: torch_ppo.load_policy returns the averaged policy."""
    from native_rl import torch_ppo
    names = members(c)
    rec = {'cand': c, 'members': [], 'decisions': 0, 'member_differs': [0] * len(names), 'any_member_differs': 0,
           'no_member_agrees': 0, 'forwards': 0}
    orig, hold = torch_ppo.load_policy, {}

    def load(path, device):
        if pathlib.Path(path).resolve() != pathlib.Path(model_path(c)).resolve():
            raise RuntimeError('ensemble: unexpected first member path (fail closed)')
        ms, metas = [], []
        for n in names:
            q, want = m137.model_path(n), m137.committed_model_sha(n)
            if want is None or fec.sha256(q) != want:
                raise RuntimeError(f'ensemble member {n}: sha gate (fail closed)')
            m, meta = orig(str(q), device)
            ms.append(m)
            metas.append(meta)
            rec['members'].append([n, want])
        check_schemas(metas, torch_ppo.SKILL_ACTION_MASK_VERSION)
        hold['e'] = make_ensemble(ms, torch_ppo.SkillActorCritic)
        return hold['e'], metas[0]
    torch_ppo.load_policy = load
    return rec, hold


def install_ensemble_record(rec, hold, prefix):
    """Report only (read only): evaluate calls torch_ppo.apply_movement_mask once per decision, right after the forward."""
    from native_rl import torch_ppo
    orig = torch_ppo.apply_movement_mask

    def apply_movement_mask(logits, masks):
        out = orig(logits, masks)
        a = int(out.argmax(dim=1).item())
        d = [int(int(orig(l.clone(), masks).argmax(dim=1).item()) != a) for l in hold['e'].last_moves]
        rec['decisions'] += 1
        rec['member_differs'] = [x + y for x, y in zip(rec['member_differs'], d)]
        rec['any_member_differs'] += int(any(d))
        rec['no_member_agrees'] += int(all(d))
        return out
    torch_ppo.apply_movement_mask = apply_movement_mask
    base = torch_ppo.TaiseiEnv

    class EnsRecordEnv(base):
        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.ens.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = EnsRecordEnv


def cmd_episode(argv):
    """M137's ARM child sequence (M112 apply, seed gate, M104 stage observer, M112 learned layer, M121 install_comb, M98
    child); ENS / TRI additionally replace what load_policy returns. REF runs no line of ensemble code."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M141: no forced Bomb steps')
    who = who_of_arm(a.cand)
    bind()
    g = group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M141: S3H / S4H only')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M141 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    if who != REF:
        rec, hold = install_ensemble(a.cand, a.out_prefix)
    m112.install_learned(a.out_prefix)
    m121.install_comb(a.out_prefix, True)
    if who != REF:
        install_ensemble_record(rec, hold, a.out_prefix)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ pure rules (tested)
def measures(ens, ref):
    """ens / ref = {row: {'clears', 'n', 'mean'}} -> Delta (rate difference, equal-weight rows) and R."""
    k = len(GROUPS)
    d = sum(Fraction(ens[g]['clears'], ens[g]['n']) - Fraction(ref[g]['clears'], ref[g]['n']) for g in GROUPS) / k
    return {'delta': d, 'delta_pp': round(float(100 * d), 3),
            'R': sum(Fraction(ens[g]['mean']) for g in GROUPS) / sum(Fraction(ref[g]['mean']) for g in GROUPS)}


def cp1_rule(stats, all_genuine):
    """stats = {arm: {row: {'clears','n','mean'}}} for ref / ens3 / ens6."""
    ms = {w: measures(stats[w], stats[REF]) for w in ENS}
    ch = max(ENS, key=lambda w: (ms[w]['delta'], ms[w]['R'], w == ENS3))
    c = ms[ch]
    if all(ms[w]['delta'] <= 0 or ms[w]['R'] < 1 for w in ENS):
        v = 'FALSIFIED'
    elif c['delta'] >= CP1_DELTA and c['R'] >= CP1_R:
        v = 'OPEN' if all_genuine else 'INTEGRITY_STOP'
    else:
        v = 'MISS'
    return {'arms': ms, 'chosen_arm': ch, 'verdict': v, 'self_continue': v == 'OPEN',
            'all_reported_clears_genuine': bool(all_genuine), 'thresholds': {'delta': CP1_DELTA, 'R': CP1_R}}


def cp2_rule(ens, ref, all_genuine, replays_ok):
    m = measures(ens, ref)
    cond = {'delta': m['delta'] >= CP2_DELTA, 'R': m['R'] >= CP2_R, 'all_reported_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    v = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if m['delta'] <= 0 or m['R'] < 1 else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': v, 'thresholds': {'delta': CP2_DELTA, 'R': CP2_R}}


def run_specs(cp, arm=None):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]. CP1: S3H ENS3 + ENS6, S4H ENS3 + ENS6 + REF x 3. CP2:
    chosen arm + REF x 3 on both rows, then the chosen arm on dev (report only)."""
    out = []

    def add(g, cs, x, dev=False):
        out.extend((g, c, *SD[g], x, dev, EP) for c in cs)
    if cp == 'cp1':
        for i in range(len(SEEDS['cp1']['s3h'])):
            add('s3h', cands(ENS3) + cands(ENS6), SEEDS['cp1']['s3h'][i])
            add('s4h', cands(ENS3) + cands(ENS6) + cands(REF), SEEDS['cp1']['s4h'][i])
        return out
    if arm not in ENS:
        raise SystemExit('M141 CP2 needs the arm chosen at CP1')
    for i in range(len(SEEDS['cp2']['s3h'])):
        for g in GROUPS:
            add(g, cands(arm) + cands(REF), SEEDS['cp2'][g][i])
    for x in DEV_SEEDS:
        for g in GROUPS:
            add(g, cands(arm), x, True)
    return out


def cp2_launch(used, cp1_decisions, cp1_episodes, arm):
    n, specs = SHARDS['cp2'], run_specs('cp2', arm)
    big = max(len(fec.shard_of(specs, i, n)) for i in range(n))
    stop = min(big * EP, (TOTAL_HARD_STOP - int(used) - REPLAY_RESERVE) // n)
    proj = Fraction(int(cp1_decisions), int(cp1_episodes)) * big * PROJECTION_MARGIN
    ok = stop > 0 and proj <= stop and int(used) + n * stop + REPLAY_RESERVE <= TOTAL_HARD_STOP
    return {'ok': bool(ok), 'per_shard_stop': int(stop), 'shards': n, 'largest_shard': big, 'episodes': len(specs),
            'projected_largest_shard': float(proj), 'used': int(used)}


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], 'cp1')
    evs = m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M141 needs its preregistration and passing step-0 checks')
    arm = cp2_arm(evs)
    if cp == 'cp2' and arm is None:
        sys.exit('M141 CP2 needs a succeeded (OPEN) M141 CP1 measurement event or Amendment A')
    specs = fec.shard_of(run_specs(cp, arm), a.shard, SHARDS[cp])
    if int(a.hard_stop) > max(CP1_SHARD_STOP, len(specs) * EP):
        sys.exit('per-shard hard stop above the line')
    return fec.run_shard(a, m93, specs, cp, int(a.shard))


# ------------------------------------------------------------------ load / compute
def _tag(eps, who):
    for x in eps:
        x['who'] = who
        ok, r = m121.comb_record_ok(x)
        if not ok:
            raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
        x['comb'] = r
        f = pathlib.Path(f"{x['prefix']}.ens.json")
        if (who != REF) != f.exists():
            raise RuntimeError(f"ensemble record missing or unexpected in {x['prefix']}")
        if who != REF:
            e = json.loads(f.read_text())
            want = [[n, m137.committed_model_sha(n)] for n in members(x['cand'])]
            if e['decisions'] != x['ep']['decisions'] or e['members'] != want or e['cand'] != x['cand']:
                raise RuntimeError(f"ensemble record integrity failure in {x['prefix']}")
            x['ens'] = e
    return eps


def load_own(out_dir, cp, phase, g, who):
    """Own episodes of one row / arm (None if any is missing). Dev episodes live under <cp2>/ with the CP2 ones."""
    sd = SEEDS[phase][g]
    with m115.rebound(GROUPS=(g,), ALL_CANDS=cands(who), STAGES={g: (*SD[g], CAP20, sd)}, DEV_SEEDS=sd):
        eps = m112.load(out_dir, cp)
    return None if eps is None else _tag(eps[g], who)


def load_ref(phase, g):
    """Committed REF episodes of M140 / M137 / M136: runner manifests checked, then M112's loader under that task id."""
    out, sd = [], SEEDS[phase][g]
    for p in PARENTS:
        d, task, cp, c = REF_SRC[(phase, g)][p]
        bad = m115.check_manifest(d)
        if bad:
            raise RuntimeError(f'{task} manifest mismatch in {d}: {bad[:3]}')
        with m115.rebound(TASK_ID=task, GROUPS=(g,), ALL_CANDS=[c], STAGES={g: (*SD[g], CAP20, sd)}, DEV_SEEDS=sd):
            eps = m112.load(d, cp)
        if eps is None:
            raise RuntimeError(f'{task} REF episodes missing in {d}')
        out += eps[g]
    return _tag(out, REF)


def report(eps, g, who):
    """M112's arm report + M137's mechanism report + Wilson interval + member disagreement."""
    m112.apply(g, 'cp1')
    with m115.rebound(PARENTS=LINEAGES[who]):
        r = m112.arm_report(eps, g)
    n = len(eps)
    r['clear_rate_wilson95'] = fec.wilson(r['genuine_clears'], n)
    if who == REF:
        r['per_lineage_wilson95'] = {p: fec.wilson(k, n // len(PARENTS))
                                     for p, k in r['per_lineage_genuine_clears'].items()}
    mech = m137.mech_group(eps)
    r['mechanism'] = mech if who == REF else {'pooled': mech['pooled']}
    if who != REF:
        dec = sum(x['ens']['decisions'] for x in eps)
        r['ensemble_moves'] = {
            'decisions': dec, 'member_differs_share': {f'{i}:{nm}': Fraction(sum(x['ens']['member_differs'][i] for x in eps),
                                                                             dec) for i, nm in
                                                       enumerate(members(cands(who)[0]))},
            'any_member_differs_share': Fraction(sum(x['ens']['any_member_differs'] for x in eps), dec),
            'no_member_agrees_share': Fraction(sum(x['ens']['no_member_agrees'] for x in eps), dec)}
    return r


def outcomes(eps, g):
    m112.apply(g, 'cp1')
    return {(lineage_of(x['cand']), int(x['ep']['seed'])):
            (bool(x['ep']['report'].get('cleared') and m112.genuine(x, g)[0]), int(x['ep']['value20'])) for x in eps}


def paired(ens, ref):
    """Seed-paired, report only: ENS (one episode per seed) vs each lineage and vs the lineages' mean on that seed."""
    out, seeds = {}, sorted(s for _, s in ens)
    for p in PARENTS:
        pr = [(ens[(0, s)], ref[(p, s)]) for s in seeds]
        out[str(p)] = {'both': sum(a[0] and b[0] for a, b in pr), 'only_ens': sum(a[0] and not b[0] for a, b in pr),
                       'only_ref': sum(b[0] and not a[0] for a, b in pr),
                       'neither': sum(not a[0] and not b[0] for a, b in pr),
                       'ens_value_higher': sum(a[1] > b[1] for a, b in pr),
                       'ref_value_higher': sum(a[1] < b[1] for a, b in pr)}
    mv = [(ens[(0, s)][1], Fraction(sum(ref[(p, s)][1] for p in PARENTS), len(PARENTS))) for s in seeds]
    out['vs_lineage_mean_value'] = {'ens_higher': sum(a > b for a, b in mv), 'ens_lower': sum(a < b for a, b in mv)}
    out['ens_clears_by_n_ref_lineages_clearing'] = {
        str(k): [sum(ens[(0, s)][0] for s in seeds if sum(ref[(p, s)][0] for p in PARENTS) == k),
                 sum(1 for s in seeds if sum(ref[(p, s)][0] for p in PARENTS) == k)] for k in range(4)}
    return out


def _stats(r):
    return {'clears': r['genuine_clears'], 'n': r['episodes'], 'mean': r['mean_value']}


def _block(out_dir, cp, phase, arms):
    """{'report', 'stats', 'paired', 'genuine'} for the arms + REF on one phase, or None."""
    rep, st, pr, gen = {w: {} for w in (REF, *arms)}, {w: {} for w in (REF, *arms)}, {w: {} for w in arms}, True
    best = {}
    for g in GROUPS:
        ref = load_ref(phase, g) if (phase, g) in REF_SRC else load_own(out_dir, cp, phase, g, REF)
        own = {w: load_own(out_dir, cp, phase, g, w) for w in arms}
        if ref is None or any(v is None for v in own.values()):
            return None
        o_ref = outcomes(ref, g)
        for w, eps in {REF: ref, **own}.items():
            rep[w][g] = report(eps, g, w)
            st[w][g] = _stats(rep[w][g])
            gen = gen and rep[w][g]['genuine_clears'] == rep[w][g]['reported_clears']
            if w != REF:
                pr[w][g] = paired(outcomes(eps, g), o_ref)
    pl = {p: sum(rep[REF][g]['per_lineage_genuine_clears'][str(p)] for g in GROUPS) for p in PARENTS}
    n1 = sum(len(SEEDS[phase][g]) for g in GROUPS)
    best = {'ref_lineage_clears_both_rows': pl, 'of': n1, 'best_single_lineage': max(pl, key=lambda p: (pl[p], -p)),
            'best_single_lineage_clears': max(pl.values()),
            'ens_clears_both_rows': {w: sum(st[w][g]['clears'] for g in GROUPS) for w in arms}}
    ov = {w: {g: rep[w][g]['override_rate'] for g in GROUPS} for w in (REF, *arms)}
    return {'report': rep, 'stats': st, 'paired': pr, 'genuine': gen, 'vs_best_lineage': best, 'override_rate': ov}


def _replay(out_dir, arm, g, low):
    f = pathlib.Path(out_dir) / f'replay_{arm}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == arm)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'],
            'ok': ok if low is not None else True}


def compute(out_dir, cp):
    out_dir = pathlib.Path(out_dir)
    arms = ENS
    if cp == 'cp2':
        arms = (json.loads((out_dir / 'cp1.json').read_text())['rule']['chosen_arm'],)
    b = _block(out_dir, cp, cp, arms)
    if b is None:
        return {'verdict': 'INCOMPLETE'}
    out = {k: b[k] for k in ('report', 'stats', 'paired', 'vs_best_lineage', 'override_rate')}
    out['all_reported_clears_genuine'] = b['genuine']
    if cp == 'cp1':
        out['ref_s3h_matches_m140'] = b['stats'][REF]['s3h']['clears'] == REF_KNOWN_CLEARS[('cp1', 's3h')]
        out['rule'] = cp1_rule(b['stats'], b['genuine'])
    else:
        w = arms[0]
        rr = {g: _replay(out_dir, w, g, b['report'][w][g]['lowest_clear']) for g in GROUPS}
        out['replays'] = rr
        out['rule'] = cp2_rule(b['stats'][w], b['stats'][REF], b['genuine'], all(r['ok'] for r in rr.values()))
        dv = _block(out_dir, cp, 'dev', arms)
        out['dev_report_only'] = None if dv is None else {
            **{k: dv[k] for k in ('report', 'stats', 'paired', 'vs_best_lineage')}, 'all_genuine': dv['genuine'],
            'measures': measures(dv['stats'][w], dv['stats'][REF]),
            'ref_matches_committed': {g: dv['stats'][REF][g]['clears'] == REF_KNOWN_CLEARS[('dev', g)] for g in GROUPS}}
    out['verdict'] = out['rule']['verdict']
    f = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(f.read_text())['charged'].values()) if f.exists() else None
    return out


def cmd_collect(a):
    m93 = m112.apply(GROUPS[0], 'cp1')
    od = pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    rdec = 0
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2')
        if 'replays' not in r0:
            sys.exit('CP2 episodes incomplete')
        w = json.loads((od / 'cp1.json').read_text())['rule']['chosen_arm']
        for g, r in r0['replays'].items():
            rd = od / f'replay_{w}_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            pre = od / 'cp2' / g / cands(w)[0] / BOMB / str(r['lowest_clear'][0])
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                                   '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json'))
    res = compute(od, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (od / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'stats', 'vs_best_lineage', 'decisions', 'replays',
                                              'replay_decisions')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def ref_recount():
    """Genuine clears of the committed REF episodes this task reads."""
    out = {}
    for (phase, g) in REF_SRC:
        out[f'{phase}/{g}'] = report(load_ref(phase, g), g, REF)['per_lineage_genuine_clears']
    return out


def ensemble_unit_check():
    """Hand-computed averaging on two members and three actions."""
    import torch
    a, b = torch.tensor([[math.log(1.0), math.log(2.0), math.log(1.0)]]), torch.tensor([[math.log(6.0), 0.0, 0.0]])
    got = log_mean_softmax([a, b]).exp()[0].tolist()
    want = [(1 / 4 + 6 / 8) / 2, (2 / 4 + 1 / 8) / 2, (1 / 4 + 1 / 8) / 2]
    lo = log_mean_softmax([torch.tensor([[0.0, -500.0]])] * 3)
    return {'got': got, 'want': want, 'ok': max(abs(x - y) for x, y in zip(got, want)) < 1e-6
            and bool(torch.isfinite(lo).all()) and int(a.argmax()) == 1 and int(torch.tensor(got).argmax()) == 0}


def identity_compare(pre, ref):
    eq = m137.arm_identity_compare(pre, ref)
    first = {k: fec.first_difference(m98.read_gz(f'{pre}.{k}.jsonl.gz'), m98.read_gz(f'{ref}.{k}.jsonl.gz'))
             for k in ('trace', 'shield')}
    return eq, first


def cmd_step0(a):
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    m54._install()                               # the 612-input TSKILL3 policy class, as in every child
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    f = out / 'checks.json'
    names = members('m141_ens6_of_0')
    metas = [torch_ppo.load_policy(str(m137.model_path(n)), 'cpu')[1] for n in names]
    res = {'pins': {x: fec.sha256(HERE / x) for x in ['m137_frontier_b89_rows.py', *m137.PIN_PREFIX, *m137.FULL_PINS]},
           'driver': {x: fec.sha256(HERE / x) for x in (pathlib.Path(__file__).name, 'fresh_eval_common.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {n: {'sha256': fec.sha256(m137.model_path(n)), 'committed': m137.committed_model_sha(n)} for n in names},
           'member_schema': check_schemas(metas, torch_ppo.SKILL_ACTION_MASK_VERSION),
           'averaging_unit': ensemble_unit_check(), 'ref_recount': ref_recount(), 'seed_scan': seed_scan()}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    res['ref_recount_ok'] = {k: sum(v.values()) for k, v in res['ref_recount'].items()} == \
        {f'{p}/{g}': n for (p, g), n in REF_KNOWN_CLEARS.items()}
    res['static_ok'] = bool(res['models_ok'] and res['ref_recount_ok'] and res['averaging_unit']['ok']
                            and res['seed_scan']['free'])

    def save():
        f.write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    if not res['static_ok']:
        sys.exit('checks: models, REF recount, averaging unit or seed scan failed')
    ck = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT)
    jobs, ident, pipes = [], {}, {}

    def cmd(c, g, seed, pre, **kw):
        m112.apply(g, 'cp1')
        return m93.episode_cmd(a, c, *SD[g], seed, BOMB, pre, **kw)
    for k in ('tri_s3h', 'ref_s3h', 'ref_s4h'):
        c, g, seed, _ = IDENTITIES[k]
        ident[k] = out / 'identity' / k / c / BOMB / str(seed)
        if not pathlib.Path(f'{ident[k]}.json').exists():
            jobs.append(lambda k=k, cm=cmd(c, g, seed, ident[k], identity=True): ck.run(f'identity_{k}', cm, ident[k], EP))
    for (g, w), seed in PIPE.items():
        pre = pipes[(g, w)] = out / 'pipeline' / g / cands(w)[0] / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            jobs.append(lambda g=g, w=w, pre=pre, cm=cmd(cands(w)[0], g, seed, pre, check=True):
                        ck.run(f'pipeline_{g}_{w}', cm, pre, EP))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rj = []
    for g, w in REPLAY_PIPES:
        rp = out / 'replay' / f'{w}_{g}' / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rj.append(lambda g=g, w=w, rp=rp: ck.run(f'replay_{g}_{w}', ME + [
                'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipes[(g, w)]),
                '--out-prefix', str(rp)], rp, EP))
    errs = m93.pool_run(rj, a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for k, (c, g, seed, ref) in IDENTITIES.items():
        eq, first = identity_compare(ident[k], ref)
        e = json.loads(pathlib.Path(f'{ident[k]}.json').read_text())
        res['identity'][k] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'first_differing_decision': first,
                              'pass': all(eq.values()), 'decisions': e['decisions'], 'frames': e['report']['frames'],
                              'cleared': bool(e['report'].get('cleared'))}
        ens = pathlib.Path(f'{ident[k]}.ens.json')
        res['identity'][k]['ensemble_record'] = json.loads(ens.read_text()) if ens.exists() else None
    res['pipeline'] = {}
    for (g, w), seed in PIPE.items():
        with m115.rebound(GROUPS=(g,), ALL_CANDS=cands(w), STAGES={g: (*SD[g], CAP20, [seed])}):
            eps = m112.load(out, 'pipeline')                # M112's integrity checks (stage, difficulty, learned, bomb)
        x = _tag(eps[g], w)[0]
        st, d = SD[g]
        m112.apply(g, 'cp1')
        res['pipeline'][f'{w}/{g}'] = {
            'seed': seed, 'frames': x['ep']['report']['frames'], 'cleared': bool(x['ep']['report'].get('cleared')),
            'deaths': x['ep']['report']['deaths'], 'decisions': x['ep']['decisions'],
            'stage_ok': m104.stage_ok(m104._stage_rec(x['prefix']), x['obs'], st),
            'difficulty_ok': x['ep']['difficulty_values'] == [d], 'ensemble_record': x['ens'],
            'bombs_by_source': m112.bomb_sources(x['bomb'], x['learned']),
            'override_rate': Fraction(int(x['ep']['overrides']), int(x['ep']['decisions'])),
            'genuine': m112.genuine(x, g) if x['ep']['report'].get('cleared') else None}
    res['replay'] = {f'{w}/{g}': {k: v for k, v in json.loads((out / 'replay' / f'{w}_{g}' / 'replay.json').read_text())
                                  .items() if k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
                     for g, w in REPLAY_PIPES}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res['static_ok'] and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['difficulty_ok'] for v in res['pipeline'].values())
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'ref_recount', 'identity', 'pipeline', 'replay')},
                     default=str, indent=1))
    return 0 if res['pass'] else 1


def cmd_cp2_launch(a):
    od = pathlib.Path(a.out_dir)
    used0 = sum(json.loads((od / 'checks' / 'budget.json').read_text())['charged'].values())
    ch = json.loads((od / 'cp1' / 'budget.json').read_text())['charged']
    arm = json.loads((od / 'cp1.json').read_text())['rule']['chosen_arm']
    r = cp2_launch(used0 + sum(ch.values()), sum(ch.values()), len(ch), arm)
    print(json.dumps(dict(r, arm=arm), indent=1))
    return 0 if r['ok'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m141-cp1', 'm141-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'collect':
            s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
            s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('cp2-launch')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('m141-cp1', 'm141-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir, a.cp), json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), sort_keys=True)
                   for k in ('rule', 'stats', 'vs_best_lineage'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'step0': cmd_step0, 'collect': cmd_collect, 'cp2-launch': cmd_cp2_launch}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
