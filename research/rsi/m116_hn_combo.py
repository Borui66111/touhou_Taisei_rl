#!/usr/bin/env python3
"""M116 (lane B): M110 HN-107 vs M106 ARM-B-89 as the base of the BOMB stack on Stage 3 Normal + a first Stage 3 Hard
probe -- eval only.

Brief claude/taisei-rsi-worker-brief-20261212-d.md task M116 (rank 2, lane B; supervisor Cycle 76).
H116: the learned base matters for the BOMB stack (M112, M113, M115 all SUPPORTED / pass for a better base). HN-107
  (M110: learned-only S1 Hard 26/48, first learned-only S3 Normal clears) was trained on Hard and S3 Normal phases, so as
  the BOMB-stack base it should beat B89 on Stage 3 Normal (B89 dev 24/48) and may give the first Stage 3 Hard clears.

THIN WRAPPER over the M113 driver, pinned by sha256 (m113_b89_frontier.py 11552eb2...), and through it the M112 driver
(m112_b89_combo.py 4f580ac7...); no pinned file is edited and no episode / replay / learned-request code is copied:
  * Episode and replay children = M112's: the pinned M98 child (M93's child, M97's read-only observer, tti_shield_bomb
    BombGuard(ExtGuard h 30 fallback) + make_bomb_env), M104's stage observer, and M112's learned-request layer
    (`install_learned`: own skill head unforced, executed Bomb = rule OR learned, evaluate's masked skill argmax checked
    at every decision, fail closed) -- installed for BOTH arms (both are learned-Bomb policies), as M115 does:
    `m112.who_of` is rebound so every M116 candidate is M112's learned arm; `m112.cmd_episode` / `m112.cmd_replay` run
    unchanged.
  * Only M112 / M113 module constants and name bindings are rebound in every process (`bind()`): task id / marks, out
    dir, stage groups, seeds, identity, scan block, job names, budgets, ME = this file, arm naming (cand / WHO /
    ALL_CANDS / model_path / committed_model_sha / who_of) and m113.GROUPS (M113's clears rules are reused).
  * New code here (no episode code): arm split (`who_of_arm`), compute over M112's `load` / `arm_report` with M113's
    clears rules (keys mapped: M113's 'b89' = this task's ARM, M113's 'ref' = this task's REF), the runner (M112's loop and
    seed-major queue), step 0, collect (manifests checked; replays) and the seed scan (M112's rule; own dirs skipped).
Arms (per lineage 48500 / 48600 / 48700), both in the identical BOMB stack (S30F + pinned M98 rule, skill head unforced):
  REF = B89 = M106 ARM-B index-89 (cand m106_bomb_of_<p>; M112's pinned sha AND the M106 runner manifest) -- exactly
    M112's / M113's / M115's B89.
  ARM = HN-107 = M110 HN index-107 (cand m110_hn_of_<p> = fanout/results/m110-cp1-20261212/cp1-<p>/m110_hn_of_<p>/
    cp2_model_phase107.pt; sha256 pinned below AND equal to the M110 runner manifest; read only).
Groups (cap 20k for both; value = 20,000 on a clear else alive frames):
  s3n = Stage 3 Normal (difficulty 2), val 142000-142007;  s3h = Stage 3 Hard (difficulty 3), val 142100-142107.
  Pipeline 142990-142999 (step 0 only, never counted). Dev 42152-42167 only in CP2, only after a succeeded M116 CP1
  measurement with cp1_unambiguous true (M112's gate with M116's marks). Sealed never; lane A's 138000-138999 never.
Genuine clear = M112's genuine (pinned m98.genuine at 20k: M97's native checks, Bombs allowed, difficulty == [d]; AND
  M104's stage check).
Criteria (brief 2026-12-12-d, verbatim):
  CP1 (val x 3 lineages, both arms, both stages; 96 episodes): PASS iff pooled genuine clears ARM - REF >= +5 AND each
    stage ARM >= REF - 1; unambiguous iff pooled >= +8 AND each stage ARM >= REF. FALSIFIED at CP1 iff pooled <= 0.
    Else (pass not unambiguous, or miss with pooled > 0) -> stop, wake the supervisor.
  CP2 (only after an unambiguous CP1) dev x 3 lineages, both arms, both stages (192 episodes). SUPPORTED iff pooled
    genuine ARM - REF >= +8 AND each stage ARM >= REF - 2 AND all reported clears genuine AND the lowest-seed ARM dev
    clear per stage with >= 1 clear replays digest-equal. FALSIFIED iff pooled <= 0. Else INDETERMINATE.
  Report only: 20k means, Bombs by source, override rate, S3 Hard first-capability note (ARM or REF >= 3/48 genuine dev
    S3H clears with replay = candidate first Stage 3 Hard capability; counted only via the auditor). Mechanism check:
    shield override rate, boss-phase death share, learned-Bomb share.
  NOTE on M113's final rule: it requires a replay for EVERY stage; this task's rule requires it only for stages where ARM
    has >= 1 genuine dev clear (brief) -- passed through M113's rule as True for stages with no ARM clear.
Budget: <= 5.5M, hard stop 6.5M = step 0 <= 200,000 + CP1 3 x 640,480 (worst; 32 eps) + CP2 3 x 1,280,960 (worst; 64
  eps) + replays 2 x 20,015 = 6,004,350 worst; per-job stops = worst case, so no episode can be cut.

Modes: episode / replay (children, M112's), step0, m116-cp1 / m116-cp2 (runner entries), collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M113_SHA = '11552eb28471b4231f5ba1f295e649251b9ae0eb2179c98e9ae9b55d26d2906e'
M112_SHA = '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9'


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


for _f, _h in (('m113_b89_frontier.py', M113_SHA), ('m112_b89_combo.py', M112_SHA)):
    if _sha256(HERE / _f) != _h:
        raise SystemExit(f'{_f} differs from the pinned driver (sha256)')
import m113_b89_frontier as m113  # noqa: E402  (pinned above; imports and binds the pinned m112)
import m112_b89_combo as m112  # noqa: E402  (pinned above)

m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M116', 'M116 preregistration', 'M116 CP1'
AMEND_A_MARK = 'M116 Amendment A'      # not issued; M112's gate needs the name
OUT_DIR = HERE / 'evidence' / 'm116_hn_combo_20261212'
RESULTS = m112.RESULTS
M110_RESULTS = RESULTS / 'm110-cp1-20261212'
PARENTS = m112.PARENTS
REF, ARM = 'b89', 'hn'
WHO = (REF, ARM)
BOMB = m112.BOMB
NORMAL, HARD = 2, 3
CAP20 = m112.CAP20
EP_WORST = m112.EP_WORST[CAP20]                                   # 20,015
HN_SHA = {48500: 'f3510b48f4af13061504f7cfa77569a6fbd03ed5cd262a33db86ce6c80bf657a',
          48600: '37059edd9eeddd192f11fc9cdf14d666dbbf50a0c5f166af23723b4a31262370',
          48700: '671de96edb7b78e71691365eab290f482a5b536c5be022afda4b6e606f7a09de'}
# group -> (stage, difficulty, cap, val seeds)
STAGES = {'s3n': (3, NORMAL, CAP20, list(range(142000, 142008))),
          's3h': (3, HARD, CAP20, list(range(142100, 142108)))}
GROUPS = ('s3n', 's3h')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(142990, 143000))
PIPE = {'s3n': 142990, 's3h': 142991}
PIPE_EXTRA_S3H = [142992, 142993]           # only if no learned AND rule Bomb was confirmed on the first pipelines
SCAN_BLOCK = (142000, 142999)
LANE_B = (140000, 149999)
SEALED = set(range(43000, 43100))
USED = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125899),
        (126000, 126399), (127000, 127999), (128000, 128999), (129000, 129999), (140000, 140999), (141000, 141999),
        (42152, 42167), (43000, 43099), (104000, 109999), (130000, 139999)]
# identity: REF (B89) through this binding == the committed M112 CP1 B89 S3 Normal episode (lineage 48600, AMD EPYC 7763
# runner; 1 Bomb) -- the episode M115 step 0 also reproduced exactly; compares the learned record too
_M112_CP1 = RESULTS / 'm112-cp1-20261212' / 'cp1-48600' / 'cp1'
IDENTITIES = {
    's3n': ('m106_bomb_of_48600', 3, NORMAL, 129205, _M112_CP1 / 's3n' / 'm106_bomb_of_48600' / 'bomb' / '129205')}
STEP0_LIMIT = 200_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST for v in STAGES.values())           # 640,480
CP2_JOB_WORST = 2 * len(STAGES) * len(DEV_SEEDS) * EP_WORST                       # 1,280,960
REPLAY_RESERVE = len(STAGES) * EP_WORST                                          # 40,030
BUDGET, TOTAL_HARD_STOP = 5_500_000, 6_500_000
JOBS = {'cp1': 'm116-cp1-20261212', 'cp2': 'm116-cp2-20261212'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# ledger text hits in the block that are not seeds (classified by reading the events; reported, never ignored silently)
NON_SEED_LEDGER_HITS = {('T-20261128-195', 142867): 'metrics.decisions_checks (a decision count)',
                        ('T-20261128-196', 142867): 'metrics.decisions_checks (a decision count)',
                        ('T-20261128-232', 142030): 'digits inside a sha256 hex string (metrics oracle_lookahead_sha256 '
                                                     '558d2791...a142030deb...)'}
CAPABILITY_MIN = 3                         # report only: first Stage 3 Hard capability note
FLAG_KEYS = ('stage_clear', 'game_over', 'episode_status', 'practice_mode', 'continues_used')   # M97 observer final


def cand(p, who):
    return f'm106_bomb_of_{p}' if who == REF else f'm110_hn_of_{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    if c.startswith('m106_bomb_of_'):
        return REF
    if c.startswith('m110_hn_of_'):
        return ARM
    raise ValueError(f'not an M116 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    p = lineage_of(c)
    if who_of_arm(c) == REF:
        return m112.M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}' / 'cp2_model_phase89.pt'
    return M110_RESULTS / f'cp1-{p}' / f'm110_hn_of_{p}' / 'cp2_model_phase107.pt'


def committed_model_sha(c):
    """REF: M112's B89 gate (pinned sha AND M106 runner manifest). ARM: the pinned HN sha AND the M110 runner manifest
    line (else None)."""
    p = lineage_of(c)
    if who_of_arm(c) == REF:
        rel, sha, man_p = f'm106_bomb_of_{p}/cp2_model_phase89.pt', m112.B89_SHA[p], m112.M106_RESULTS
    else:
        rel, sha, man_p = f'm110_hn_of_{p}/cp2_model_phase107.pt', HN_SHA[p], M110_RESULTS
    man = {r: h for h, _, r in (l.partition('  ') for l in
                                (man_p / f'cp1-{p}' / 'SHA256SUMS').read_text().splitlines())}
    return sha if man.get(rel) == sha else None


def _m112_who(c):
    """M112's view: both M116 arms are learned-Bomb arms (learned layer installed, learned record required)."""
    who_of_arm(c)
    return m112.B89


def bind():
    """Rebind M112's (and M113's GROUPS) module constants for M116; their code is unchanged; children re-enter through
    this file."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=STEP0_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_WORST, CP2_JOB_WORST=CP2_JOB_WORST,
                     CP2_JOB_STOP_A=CP2_JOB_WORST, REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of=_m112_who,
                     lineage_of=lineage_of, model_path=model_path, committed_model_sha=committed_model_sha).items():
        setattr(m112, k, v)
    m112.seed_scan = seed_scan
    m113.GROUPS = GROUPS
    return m112


# ------------------------------------------------------------------ pure rules (M113's, keys mapped; tested)
def _to_m113(c):
    """{group: {REF: n, ARM: n}} -> M113's keys (M113's 'b89' = the arm under test = this task's ARM)."""
    return {g: {m112.REF: c[g][REF], m112.B89: c[g][ARM]} for g in GROUPS}


def _from_m113(r, c):
    r = dict(r)
    r['pooled'] = {REF: r['pooled'][m112.REF], ARM: r['pooled'][m112.B89]}
    r['per_stage'] = c
    return r


def cp1_rule(c):
    """PASS iff pooled ARM - REF >= +5 AND each stage ARM >= REF - 1; unambiguous iff >= +8 AND each stage ARM >= REF;
    FALSIFIED iff pooled ARM <= REF; else INDETERMINATE (stop); a non-unambiguous pass stops. (M113's rule.)"""
    return _from_m113(m113.cp1_rule(_to_m113(c)), c)


def final_rule(c, all_clears_genuine, replay_ok):
    """SUPPORTED iff pooled ARM - REF >= +8 AND each stage ARM >= REF - 2 AND every reported clear genuine AND the
    lowest-seed ARM dev clear per stage WITH >= 1 ARM clear replays digest-equal (replay_ok = {group: bool});
    FALSIFIED iff pooled ARM <= REF; else INDETERMINATE. (M113's rule; stages without an ARM clear need no replay.)"""
    rok = {g: (bool(replay_ok.get(g)) if c[g][ARM] > 0 else True) for g in GROUPS}
    r = _from_m113(m113.final_rule(_to_m113(c), all_clears_genuine, rok), c)
    r['replay_required_stages'] = [g for g in GROUPS if c[g][ARM] > 0]
    return r


def s3h_capability(genuine_s3h, replay_ok_s3h):
    """Report only: {who: genuine dev S3H clears}, {who: replay ok} -> {who: candidate first S3 Hard capability}."""
    return {w: bool(genuine_s3h[w] >= CAPABILITY_MIN and replay_ok_s3h.get(w)) for w in WHO}


# ------------------------------------------------------------------ seed scan (M112's rule; own dirs skipped)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m116_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m116-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    raw_txt, resv = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        raw_txt += [(e['event_id'], int(x)) for x in re.findall(pat, json.dumps(body)) if lo <= int(x) <= hi]
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    txt = [h for h in raw_txt if tuple(h) not in NON_SEED_LEDGER_HITS]
    classified = [[i, v, NON_SEED_LEDGER_HITS[(i, v)]] for i, v in raw_txt if (i, v) in NON_SEED_LEDGER_HITS]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'reservation_mentions_next_action': resv,
            'ledger_text_hits_classified_non_seed': classified,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


bind()   # every process (runner, children) rebinds M112 / M113 before use


# ------------------------------------------------------------------ runner (M112's loop and seed-major queue)
def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    if m112.prereg_id() is None:
        sys.exit('M116 needs its preregistration in the ledger')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M116 CP2 needs an unambiguous CP1 pass measurement event')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_WORST if cp == 'cp1' else CP2_JOB_WORST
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
        m93_ = m112.apply(g, cp)
        rc, wall = m93_._run(m93_.episode_cmd(a, c, st, d, x, BOMB, prefix, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = m93.pool_run([lambda s=s: job(*s) for s in m112.specs(cp, p)], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop)},
        default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ compute
def load(out_dir, cp):
    eps = m112.load(out_dir, cp)          # integrity checks incl. a learned record for every episode (both arms)
    if eps is None:
        return None
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
    return eps


def boss_share(boss_at_death):
    """Report (mechanism check): M104's boss_at_death rows {ep: [[decision, boss.active, boss.phase_index], ...]} ->
    life losses, how many with an active boss, and the phase-index histogram of those."""
    rows = [r for v in boss_at_death.values() for r in v]
    act = [r for r in rows if r[1] == 1]
    hist = {}
    for r in act:
        hist[str(r[2])] = hist.get(str(r[2]), 0) + 1
    return {'life_losses': len(rows), 'boss_active': len(act), 'boss_phase_hist': dict(sorted(hist.items()))}


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, c, all_gen = {}, {}, True
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c,
           'mechanism': {g: {w: {'override_rate': rep[g][w]['override_rate'],
                                 'bombs_by_source': rep[g][w]['bombs_by_source'],
                                 'boss_at_death': boss_share(rep[g][w]['boss_at_death'])} for w in WHO} for g in GROUPS}}
    if cp == 'cp1':
        out['rule'] = cp1_rule(c)
    else:
        rok, rr = {}, {}
        for g in GROUPS:
            for w in WHO:
                low = rep[g][w]['lowest_clear']
                rp = pathlib.Path(out_dir) / f'replay_{w}_{g}' / 'replay.json'
                rj = json.loads(rp.read_text()) if rp.exists() else None
                ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
                          and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == w)
                rr[f'{w}/{g}'] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok,
                                  'steps': None if rj is None else rj['steps']}
                if w == ARM:
                    rok[g] = ok
        out['replays'] = rr
        out['rule'] = final_rule(c, all_gen, rok)
        out['s3h_first_capability_report'] = s3h_capability(
            {w: c['s3h'][w] for w in WHO}, {w: rr[f'{w}/s3h']['ok'] for w in WHO})
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def replay_targets(r0):
    """CP2: (who, group) pairs to replay -- ARM's lowest-seed clear per stage (criterion), and on S3 Hard also REF's when
    it has >= CAPABILITY_MIN genuine clears (report: capability note)."""
    out = [(ARM, g) for g in GROUPS if r0['report'][g][ARM]['lowest_clear'] is not None]
    if r0['report']['s3h'][REF]['genuine_clears'] >= CAPABILITY_MIN:
        out.append((REF, 's3h'))
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; for CP2 replay the lowest-seed genuine ARM
    dev clear per stage (fresh process, open loop) (+ REF's S3H, report); write <cp>.json."""
    m93 = m112.apply(GROUPS[0], a.cp)
    res_root = pathlib.Path(a.results_dir) / JOBS[a.cp]
    out = pathlib.Path(a.out_dir) / a.cp
    charged, runners = {}, {}
    for d in sorted(x for x in res_root.iterdir() if x.is_dir() and x.name.startswith(f'{a.cp}-')):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if _sha256(d / rel) != hsh:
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
        for w, g in (replay_targets(r0) if 'report' in r0 else ()):
            low = r0['report'][g][w]['lowest_clear']
            rd = pathlib.Path(a.out_dir) / f'replay_{w}_{g}'
            if (rd / 'replay.json').exists():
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'replays',
                                              's3h_first_capability_report')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    """Disclosed checks before the preregistration: pins, model gates (both arms), seed scan; REF (B89) identity with the
    committed M112 CP1 B89 S3 Normal episode (report, trace, shield, Bomb record, M97 observer, learned record, stage
    record); ARM (HN-107, lineage 48600) on one pipeline seed per stage and REF on the S3 Hard pipeline seed: difficulty
    and stage reported at reset and every step, M97 clear flags present, learned skill == evaluate's masked argmax at
    every decision, Bombs natively confirmed by source (extra S3H pipeline seeds only if no learned AND rule Bomb was
    confirmed); open-loop replay of every pipeline episode."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m113_sha256': _sha256(HERE / 'm113_b89_frontier.py'), 'm112_sha256': _sha256(HERE / 'm112_b89_combo.py'),
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free']):
        (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('step 0: model gates or seed scan failed')
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix, worst):
        if not bud.reserve(key, worst):
            raise RuntimeError(f'step 0 budget at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = worst
        if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
            j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
            used = int(j.get('decisions', j.get('steps', worst)))
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')

    def pipe_pre(g, seed, who):
        return out / 'pipeline' / g / cand(48600, who) / BOMB / str(seed)

    def pipe_job(g, seed, who):
        st, d, _, _ = STAGES[g]
        pre = pipe_pre(g, seed, who)
        if pathlib.Path(f'{pre}.json').exists():
            return []
        m93_ = m112.apply(g, 'cp1')
        return [lambda k=f'pipeline_{g}_{seed}_{who}', cm=m93_.episode_cmd(a, cand(48600, who), st, d, seed, BOMB, pre,
                                                                           check=True), p=pre: run(k, cm, p, EP_WORST)]

    jobs = []
    for g, (c, st, d, seed, _) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{g}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre: run(k, cm, p, EP_WORST))
    pipes = [('s3n', PIPE['s3n'], ARM), ('s3h', PIPE['s3h'], ARM), ('s3h', PIPE['s3h'], REF)]
    for g, s, w in pipes:
        jobs += pipe_job(g, s, w)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'step 0 episodes failed: {errs}')

    def pipe_rec(g, seed, who):
        st, d, _, _ = STAGES[g]
        m112.apply(g, 'cp1')
        pre = pipe_pre(g, seed, who)
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        lp = pathlib.Path(f'{pre}.learned.json')
        learned = json.loads(lp.read_text()) if lp.exists() else None
        obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
        x = {'prefix': pre, 'ep': e, 'obs': obs}
        stg = m104._stage_rec(pre)
        return {'group': g, 'who': who, 'seed': seed, 'frames': e['report']['frames'],
                'cleared': bool(e['report'].get('cleared')), 'deaths': e['report']['deaths'],
                'bombs_used': e['report'].get('bombs_used'), 'difficulty': e['difficulty'],
                'difficulty_values': e['difficulty_values'], 'stage': stg, 'stage_ok': m104.stage_ok(stg, obs, st),
                'cap': e['cap'], 'bombs_by_source': m112.bomb_sources(bomb, learned),
                'rule_requests': len(bomb['requests']),
                'clear_flags_present': all(k in obs.get('final', {}) for k in FLAG_KEYS),
                'm97obs_final': {k: obs.get('final', {}).get(k) for k in FLAG_KEYS + ('difficulty', 'stage_id')},
                'final_difficulty_stage_ok': [obs.get('final', {}).get(k) for k in ('difficulty', 'stage_id')]
                == [d, st],
                'learned': None if learned is None else {
                    k: learned[k] for k in ('decisions', 'trace_checked', 'mask_version', 'learned_bomb_decisions',
                                            'learned_special_decisions', 'learned_only_injected', 'both')},
                'learned_ok': learned is not None and learned['trace_checked'] == learned['decisions']
                == e['decisions'],
                'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}

    def confirmed(recs):
        lrn = sum(r['bombs_by_source']['learned']['confirmed'] + r['bombs_by_source']['both']['confirmed']
                  for r in recs)
        rul = sum(r['bombs_by_source']['rule']['confirmed'] + r['bombs_by_source']['both']['confirmed'] for r in recs)
        return lrn, rul

    for extra in PIPE_EXTRA_S3H:
        lrn, rul = confirmed([pipe_rec(g, s, w) for g, s, w in pipes if w == ARM])
        if lrn and rul:
            break
        errs = m93.pool_run(pipe_job('s3h', extra, ARM), 1)
        if errs:
            sys.exit(f'step 0 extra pipeline failed: {errs}')
        pipes.append(('s3h', extra, ARM))
    rjobs = []
    for g, s, w in pipes:
        rp = out / 'replay' / g / w / str(s) / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}_{w}_{s}', cm=ME + ['replay', *lib, '--episode-prefix',
                                                                  str(pipe_pre(g, s, w)), '--out-prefix', str(rp)],
                         p=rp: run(k, cm, p, EP_WORST))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'step 0 replays failed: {errs}')
    res['identity'] = {}
    for g, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, ref))
        eq = {k: mine[k] == theirs[k] for k in ('report', 'decisions', 'value20', 'cap', 'model_sha256')}
        eq['trace'] = m98.read_gz(f'{pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz')
        eq['shield'] = m98.read_gz(f'{pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')
        for suf in ('bomb', 'm97obs', 'learned', 'stage'):
            eq[f'{suf}_record'] = json.loads(pathlib.Path(f'{pre}.{suf}.json').read_text()) == json.loads(
                pathlib.Path(f'{ref}.{suf}.json').read_text())
        res['identity'][g] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'digest': mine['report'].get('digest')}
    res['pipeline'] = {f'{g}/{w}/{s}': pipe_rec(g, s, w) for g, s, w in pipes}
    res['replay'] = {}
    for g, s, w in pipes:
        r = json.loads((out / 'replay' / g / w / str(s) / 'replay.json').read_text())
        res['replay'][f'{g}/{w}/{s}'] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths',
                                                                'won', 'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['learned_bombs_confirmed'], res['rule_bombs_confirmed'] = confirmed([v for v in pl.values() if v['who'] == ARM])
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok'] and v['clear_flags_present']
                               and v['final_difficulty_stage_ok']
                               and v['difficulty'] == STAGES[v['group']][1]
                               and v['difficulty_values'] == [STAGES[v['group']][1]] for v in pl.values())
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    res['bombs_confirmed_both_sources'] = bool(res['learned_bombs_confirmed'] and res['rule_bombs_confirmed'])
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'learned_bombs_confirmed', 'rule_bombs_confirmed')}))
    print(json.dumps({'identity': {g: v['equal'] for g, v in res['identity'].items()},
                      'pipeline': pl, 'replay': res['replay']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return m112.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m116-cp1', CP1_JOB_WORST), ('m116-cp2', CP2_JOB_WORST)):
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
        return m112.cmd_replay(a)
    if a.mode in ('m116-cp1', 'm116-cp2'):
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
