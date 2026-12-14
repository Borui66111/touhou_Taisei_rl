#!/usr/bin/env python3
"""M113 (lane B): ARM-B-89 (M106, learned Bombs) vs M75 index-107 as the BOMB-stack base on Stage 1 Lunatic and
Stage 4 Normal -- eval only.

Brief claude/taisei-rsi-worker-brief-20261212-b.md task M113 (rank 4, lane B; supervisor Cycle 73).
H113: B89's Stage 3 Normal gain (M112 CP1: 16 vs 5 genuine clears) carries to the other frontier settings where the
BOMB stack still fails a third of games: S1 Lunatic (M99 dev 31/48) and S4 Normal (M107 dev 29/48).

THIN WRAPPER over the M112 driver, pinned by sha256 at its CP2 commit (m112_b89_combo.py, Amendment A); no pinned file
is edited and no episode / replay / learned-request code is copied:
  * Episode and replay children = m112.cmd_episode / m112.cmd_replay unchanged (-> the pinned M98 child: M93's child,
    M97's read-only observer, tti_shield_bomb BombGuard(ExtGuard h 30 fallback) + make_bomb_env, M104's stage
    observer; B89 = M112's learned-request layer, own skill head unforced, executed Bomb = rule OR learned).
  * Only M112 module constants are rebound in every process (task id / marks, out dir, stage groups, seeds, identities,
    seed-scan block, job names, per-job stops, ME = this file): `bind()`.
  * New code here (no episode code): the clears-based CP1 / final rules (brief, verbatim), compute over M112's
    `load` / `arm_report`, the runner loop (M112's, with this task's first group), step 0, collect (manifests checked;
    replays of the lowest-seed B89 dev clear per stage) and the seed scan (M112's rule; own dirs skipped).
Arms (per lineage 48500 / 48600 / 48700): REF = M75 index-107 + S30F + M98 rule, skill forced 0 (= the M99 / M107 BOMB
  episodes); B89 = M106 ARM-B index-89 (sha-pinned in M112) + the same S30F + M98 rule, skill head unforced.
Groups (cap 20k for both; value = 20,000 on a clear else alive frames):
  s1l = Stage 1 Lunatic (difficulty 4), val 140000-140007;  s4n = Stage 4 Normal (difficulty 2), val 140100-140107.
  Pipeline 140990-140999 (step 0 only, never counted). Dev 42152-42167 only in CP2, only after a succeeded M113 CP1
  measurement with cp1_unambiguous true (M112's gate with M113's marks). Sealed never; lane A's 137000-139999 never.
Genuine clear = M112's genuine (pinned m98.genuine at 20k: M97's native checks, Bombs allowed, difficulty == [d]; AND
  M104's stage check).
Criteria (brief 2026-12-12-b, verbatim):
  CP1 (val x 3 lineages, 24 eps per stage per arm, 20k cap): pooled genuine clears B89 - REF >= +5 of 48 AND each stage
    B89 >= REF - 1. Unambiguous iff >= +8 AND each stage B89 >= REF. A non-unambiguous pass stops for the supervisor.
  CP2 (dev 42152-42167 x 3, both arms, both stages, 48 per stage per arm).
  SUPPORTED iff CP2 pooled genuine clears B89 >= REF + 8 of 96 AND each stage B89 >= REF - 2 AND every reported clear
    genuine AND the lowest-seed B89 dev clear per stage replays digest-equal. FALSIFIED iff CP1 or CP2 pooled B89 clears
    <= REF. Else INDETERMINATE. Report: 20k means, deaths, Bombs by source, override rate, stay share.
Amendment A (supervisor Cycle 74, brief 2026-12-12-c rank 1): CP1 T-20261128-370 passed, not unambiguous -> CP2 opens
  through M112's gate (rebound mark 'M113 Amendment A' citing T-370); CP2 and criteria unchanged; per-job stop 1,280,960.
Budget: <= 5.5M, hard stop 6.5M = step 0 <= 200,000 + CP1 3 x 640,480 (worst; 96 eps) + CP2 3 x 1,280,960 (worst; 192
  eps) + replays 2 x 20,015 = 6.0M worst; per-job stops = worst case, so no episode can be cut.

Modes: episode / replay (children, M112's), step0, m113-cp1 / m113-cp2 (runner entries), collect, recompute, seed-scan.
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
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M112_SHA = '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9'


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if _sha256(HERE / 'm112_b89_combo.py') != M112_SHA:
    raise SystemExit('m112_b89_combo.py differs from the pinned M112 driver (sha256)')
import m112_b89_combo as m112  # noqa: E402  (pinned above; imports the pinned m105 / m104 / m98 / m97 / tsb)

m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M113', 'M113 preregistration', 'M113 CP1'
AMEND_A_MARK = 'M113 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm113_b89_frontier_20261212'
RESULTS = m112.RESULTS
PARENTS = m112.PARENTS
REF, B89, BOMB = m112.REF, m112.B89, m112.BOMB
WHO = (REF, B89)
EASY, NORMAL, LUNATIC = 1, 2, 4
CAP20 = m112.CAP20
EP_WORST = m112.EP_WORST[CAP20]                                   # 20,015
# group -> (stage, difficulty, cap, val seeds)
STAGES = {'s1l': (1, LUNATIC, CAP20, list(range(140000, 140008))),
          's4n': (4, NORMAL, CAP20, list(range(140100, 140108)))}
GROUPS = ('s1l', 's4n')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(140990, 141000))
PIPE = {'s1l': 140990, 's4n': 140991}
SCAN_BLOCK = (140000, 140999)
LANE_B = (140000, 149999)
SEALED = set(range(43000, 43100))
USED = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125899),
        (126000, 126399), (127000, 127999), (128000, 128999), (129000, 129999), (42152, 42167), (43000, 43099),
        (104000, 109999), (130000, 139999)]
# identity: REF through this binding == committed BOMB episodes (S1 Lunatic M99 CP1, local Intel Xeon; S4 Normal M107
# CP1, Intel 6975P-C runner); both cleared with 1 rule Bomb
IDENTITIES = {
    's1l': ('m75_arm_of_48600', 1, LUNATIC, 135500,
            HERE / 'evidence' / 'm99_lunatic_bomb_20261211' / 'cp1' / 's1l' / 'm75_arm_of_48600' / 'bomb' / '135500'),
    's4n': ('m75_arm_of_48600', 4, NORMAL, 126301,
            RESULTS / 'm107-cp1-20261211' / 'cp1-48600' / 'cp1' / 's4n' / 'm75_arm_of_48600' / 'bomb' / '126301')}
STEP0_LIMIT = 200_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST for v in STAGES.values())           # 640,480
CP2_JOB_WORST = 2 * len(STAGES) * len(DEV_SEEDS) * EP_WORST                       # 1,280,960
REPLAY_RESERVE = len(STAGES) * EP_WORST                                          # 40,030
BUDGET, TOTAL_HARD_STOP = 5_500_000, 6_500_000
JOBS = {'cp1': 'm113-cp1-20261212', 'cp2': 'm113-cp2-20261212'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# ledger text hits in the block that are not seeds (classified by reading the events; reported, never ignored silently)
NON_SEED_LEDGER_HITS = {('T-20261128-122', 140832): 'metrics.c0_decisions (a decision count)',
                        ('T-20261128-203', 140000): 'metrics.demo_ceilings.s3e20 (a frame ceiling)'}
# criteria (brief 2026-12-12-b, verbatim)
CP1_MARGIN, CP1_STAGE_SLACK = 5, 1
UN_MARGIN, UN_STAGE_SLACK = 8, 0
CP2_MARGIN, CP2_STAGE_SLACK = 8, 2


def bind():
    """Rebind M112's module constants for M113 (M112's code is unchanged; children re-enter through this file)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=STEP0_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_WORST, CP2_JOB_WORST=CP2_JOB_WORST,
                     CP2_JOB_STOP_A=CP2_JOB_WORST, REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP).items():
        setattr(m112, k, v)
    m112.seed_scan = seed_scan
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(c):
    """c = {group: {'ref': genuine clears, 'b89': genuine clears}} (24 eps per stage per arm).
    PASS iff pooled B89 - REF >= +5 AND each stage B89 >= REF - 1; unambiguous iff >= +8 AND each stage B89 >= REF;
    FALSIFIED iff pooled B89 <= REF; any other non-pass is INDETERMINATE (stop); a non-unambiguous pass stops."""
    b = sum(c[g][B89] for g in GROUPS)
    r = sum(c[g][REF] for g in GROUPS)
    ok = b - r >= CP1_MARGIN and all(c[g][B89] >= c[g][REF] - CP1_STAGE_SLACK for g in GROUPS)
    un = bool(ok and b - r >= UN_MARGIN and all(c[g][B89] >= c[g][REF] - UN_STAGE_SLACK for g in GROUPS))
    verdict = ('PASS_UNAMBIGUOUS' if un else 'PASS_STOP') if ok else ('FALSIFIED' if b <= r else 'INDETERMINATE')
    return {'pooled': {B89: b, REF: r}, 'margin': b - r, 'per_stage': c, 'pass': bool(ok), 'unambiguous_pass': un,
            'verdict': verdict,
            'thresholds': {'margin': CP1_MARGIN, 'stage_slack': CP1_STAGE_SLACK, 'unambiguous_margin': UN_MARGIN,
                           'unambiguous_stage_slack': UN_STAGE_SLACK}}


def final_rule(c, all_clears_genuine, replay_ok):
    """CP2 (dev, 48 per stage per arm): SUPPORTED iff pooled B89 >= REF + 8 AND each stage B89 >= REF - 2 AND every
    reported clear genuine AND the lowest-seed B89 dev clear per stage replays digest-equal (replay_ok = {group: bool});
    FALSIFIED iff pooled B89 <= REF; else INDETERMINATE."""
    b = sum(c[g][B89] for g in GROUPS)
    r = sum(c[g][REF] for g in GROUPS)
    cond = {'pooled_margin': b - r >= CP2_MARGIN,
            'stage_slack': all(c[g][B89] >= c[g][REF] - CP2_STAGE_SLACK for g in GROUPS),
            'all_clears_genuine': bool(all_clears_genuine),
            'replays_digest_equal': all(bool(replay_ok.get(g)) for g in GROUPS)}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if b <= r else 'INDETERMINATE'
    return {'pooled': {B89: b, REF: r}, 'margin': b - r, 'per_stage': c, 'conditions': cond, 'verdict': verdict}


# ------------------------------------------------------------------ seed scan (M112's rule; own dirs skipped)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m113_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m113-')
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


bind()   # every process (runner, children) rebinds M112 before use


# ------------------------------------------------------------------ runner (M112's loop; this task's groups)
def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    if m112.prereg_id() is None:
        sys.exit('M113 needs its preregistration in the ledger')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M113 CP2 needs an unambiguous CP1 pass measurement event')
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
        rc, wall = m93._run(m93.episode_cmd(a, c, st, d, x, BOMB, prefix, dev=dev), f'{prefix}.log')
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
def compute(out_dir, cp):
    eps = m112.load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, c, all_gen = {}, {}, True
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
    out = {'report': rep, 'all_reported_clears_genuine': all_gen}
    if cp == 'cp1':
        out['rule'] = cp1_rule(c)
    else:
        rok, rr = {}, {}
        for g in GROUPS:
            low = rep[g][B89]['lowest_clear']
            rp = pathlib.Path(out_dir) / f'replay_{B89}_{g}' / 'replay.json'
            rj = json.loads(rp.read_text()) if rp.exists() else None
            rok[g] = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
                          and [int(rj['seed']), m112.lineage_of(rj['cand'])] == low and m112.who_of(rj['cand']) == B89)
            rr[g] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': rok[g],
                     'steps': None if rj is None else rj['steps']}
        out['replays'] = rr
        out['rule'] = final_rule(c, all_gen, rok)
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; for CP2 replay the lowest-seed genuine B89
    dev clear per stage (fresh process, open loop); write <cp>.json."""
    m93 = m112.apply(GROUPS[0], a.cp)
    res_root = pathlib.Path(a.results_dir) / JOBS[a.cp]
    out = pathlib.Path(a.out_dir) / a.cp
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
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
        for g in GROUPS if 'report' in r0 else ():
            low = r0['report'][g][B89]['lowest_clear']
            rd = pathlib.Path(a.out_dir) / f'replay_{B89}_{g}'
            if low is None or (rd / 'replay.json').exists():
                continue
            pre = out / g / m112.cand(low[1], B89) / BOMB / str(low[0])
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'replays')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    """Disclosed checks before the preregistration: pins, model gates, seed scan; REF identity with a committed M99
    (S1 Lunatic) and M107 (S4 Normal) BOMB episode; B89 on one pipeline seed per stage (lineage 48600): difficulty and
    stage reported at reset + every step, learned skill == evaluate's masked argmax at every decision, Bombs natively
    confirmed by source; REF on the same pipeline seeds; open-loop replay of each B89 pipeline episode."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m112_sha256': _sha256(HERE / 'm112_b89_combo.py'), 'seed_scan': seed_scan(),
           'models': {c: {'sha256': m112.sha256(m112.model_path(c)), 'committed': m112.committed_model_sha(c)}
                      for c in m112.ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free']):
        (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('step 0: model gates or seed scan failed')
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]
    jobs = []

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

    for g, (c, st, d, seed, _) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{g}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre: run(k, cm, p, EP_WORST))
    for g in GROUPS:
        st, d, _, _ = STAGES[g]
        for who in WHO:
            c = m112.cand(48600, who)
            pre = out / 'pipeline' / g / c / BOMB / str(PIPE[g])
            if not pathlib.Path(f'{pre}.json').exists():
                m93_ = m112.apply(g, 'cp1')
                jobs.append(lambda k=f'pipeline_{g}_{who}', cm=m93_.episode_cmd(a, c, st, d, PIPE[g], BOMB, pre,
                                                                                 check=True), p=pre: run(k, cm, p,
                                                                                                         EP_WORST))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'step 0 episodes failed: {errs}')
    rjobs = []
    for g in GROUPS:
        pre = out / 'pipeline' / g / m112.cand(48600, B89) / BOMB / str(PIPE[g])
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}', cm=ME + ['replay', *lib, '--episode-prefix', str(pre),
                                                          '--out-prefix', str(rp)], p=rp: run(k, cm, p, EP_WORST))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'step 0 replays failed: {errs}')
    res['identity'] = {}
    for g, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, ref))
        eq = {'report': mine['report'] == theirs['report'], 'decisions': mine['decisions'] == theirs['decisions'],
              'value20': mine['value20'] == theirs['value20'], 'cap': mine['cap'] == theirs['cap'],
              'trace': m98.read_gz(f'{pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz'),
              'shield': m98.read_gz(f'{pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')}
        bm, bt = (json.loads(pathlib.Path(f'{x}.bomb.json').read_text()) for x in (pre, ref))
        eq['bomb_record'] = bm == bt
        eq['m97obs'] = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text()) == json.loads(
            pathlib.Path(f'{ref}.m97obs.json').read_text())
        res['identity'][g] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'digest': mine['report'].get('digest')}
    res['pipeline'] = {}
    for g in GROUPS:
        st, d, _, _ = STAGES[g]
        m112.apply(g, 'cp1')
        for who in WHO:
            c = m112.cand(48600, who)
            pre = out / 'pipeline' / g / c / BOMB / str(PIPE[g])
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
            lp = pathlib.Path(f'{pre}.learned.json')
            learned = json.loads(lp.read_text()) if lp.exists() else None
            x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
            stg = m104._stage_rec(pre)
            res['pipeline'][f'{g}/{who}'] = {
                'seed': PIPE[g], 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
                'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
                'difficulty_values': e['difficulty_values'], 'stage': stg,
                'stage_ok': m104.stage_ok(stg, x['obs'], st), 'cap': e['cap'],
                'bombs_by_source': m112.bomb_sources(bomb, learned), 'rule_requests': len(bomb['requests']),
                'learned': None if learned is None else {
                    k: learned[k] for k in ('decisions', 'trace_checked', 'mask_version', 'learned_bomb_decisions',
                                            'learned_special_decisions', 'learned_only_injected', 'both')},
                'learned_ok': (learned is None) == (who == REF) and (
                    learned is None or learned['trace_checked'] == learned['decisions'] == e['decisions']),
                'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}
    res['replay'] = {}
    for g in GROUPS:
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                   'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['learned_bombs_confirmed'] = sum(v['bombs_by_source']['learned']['confirmed']
                                         + v['bombs_by_source']['both']['confirmed'] for v in pl.values())
    res['rule_bombs_confirmed'] = sum(v['bombs_by_source']['rule']['confirmed']
                                      + v['bombs_by_source']['both']['confirmed'] for v in pl.values())
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok']
                               and v['difficulty_values'] == [STAGES[k.split('/')[0]][1]] for k, v in pl.items())
                       and all(v['pass'] for v in res['replay'].values()))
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
    for name, stop in (('m113-cp1', CP1_JOB_WORST), ('m113-cp2', CP2_JOB_WORST)):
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
    if a.mode in ('m113-cp1', 'm113-cp2'):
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
