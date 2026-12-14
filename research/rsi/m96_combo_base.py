#!/usr/bin/env python3
"""M96 (lane B): COMBO base policy -- M87 ARM index-71 (C71) vs M75 index-107 (C107), both + S30F. No training.

Brief claude/taisei-rsi-worker-brief-20261210-e.md task M96 (rank 4, lane B; supervisor Cycle 60).
H96: the shield-distilled policy M87 ARM-71 is a better base for the S30F shield than M75 index-107 (learned-only
Normal 45/48 vs 41/48; S3 20k 1.19 x CONTROL), raising COMBO Stage 3 Easy and Stage 1 Hard.

THIN WRAPPER over research/rsi/m93_shield_sweep.py (sha256 pinned, M93_SHA256; its pins tti_shield 1ceaa6d4...,
m81 ac5913c9..., m56 7cfff759..., and pins.json tti_shield_ext 4690b012... / m85_combo_shield 656c17a5... stay in
force). M93's episode child (torch_ppo.evaluate deterministic argmax, wall mask on, skills NONE, TSKILL3 v1, M56
difficulty observer fail-closed, ExtGuard = tti_shield_ext.shield_action_ext(h = 30, fallback = True) = S30F) runs
unchanged; only its module constants are rebound (task, out dir, candidate models, arm list, seed gate, child path).
  * Arms (both S30F; models sha-gated): C107 = m75_arm_of_<p> = M75 cp3_model_phase107.pt (gate: M75 SHA256SUMS, as
    M85 / M93); C71 = m87_shield_of_<p> = M87 ARM index-71 cp1_model_phase71.pt in fanout/results/m87-cp1b-20261210
    (gate: file == committed cp1_state_phase71.json == runner manifest, as M90 / M92). M92 CP2 was not SUPPORTED
    before M96 started -> no C89 arm.
  * CP1 val (lane B, scanned): Stage 1 Hard 123000-123007, Stage 3 Easy 123100-123107 (x 3 lineages = 24 episodes
    per arm per stage), Stage 1 Normal guard 123200-123203 (12 per arm); 20k caps; check seed 123250 (pipeline only).
  * CP2 dev (42152-42167, C71 only, 3 lineages): S3 Easy, Stage 1 Hard, Normal, Easy, all 20k; only after an
    unambiguous CP1 pass recorded in the ledger.
Rules (brief verbatim; readings fixed before any data): value20 = 20,000 if cleared else alive frames; stage mean =
pooled mean over the arm's episodes of that stage (24 in CP1, 48 in CP2 = mean of the 3 lineage means).
  CP1: PASS iff C71 score (S3 + Hard 20k means) >= 1.04 x C107's AND C71 S3 >= 1.00 x C107's AND C71 Hard >= 1.00 x
       C107's AND C71 Normal clears >= C107's - 1 AND Bombs 0 (all CP1 episodes). Unambiguous: > 2 % relative margin
       on each ratio condition, Normal >= C107's (>= 1 count over), Bombs 0.
  CP2: SUPPORTED iff S3 dev 20k mean >= 1.03 x 13,680.4375 = 14,090.850625 AND Hard dev 20k mean >= 1.03 x
       15,956.333 = 16,435.0233 (M93 CP2 S30F on M75-107: 218,887 / 16 and 47,869 / 3) AND Normal >= 47/48 AND Easy
       >= 46/48 with <= 12 deaths AND Bombs 0. FALSIFIED: CP1 FAIL or both stages < 1.00 x the M93 values. Else
       INDETERMINATE.
Execution: GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded): one job per lineage, both arms in
the same job (same CPU); outputs committed back and collected with manifests.

Modes: episode (child, = m93 episode), checks, m96-cp1 / m96-cp2 (runner entries), collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))

TASK_ID = 'M96'
PREREG_MARK = 'M96 preregistration'
CP1_MARK = 'M96 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm96_combo_base_20261210'
RESULTS = HERE / 'fanout' / 'results'
M93_SHA256 = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'    # m93_shield_sweep.py @ 9c97b567
M87_RESULTS = RESULTS / 'm87-cp1b-20261210'
M93_DIR = HERE / 'evidence' / 'm93_shield_sweep_20261210'
PARENTS = [48500, 48600, 48700]
BASES = ('c107', 'c71')
CAND = {'c107': lambda p: f'm75_arm_of_{p}', 'c71': lambda p: f'm87_shield_of_{p}'}
ARM = 's30f'
EASY, NORMAL, HARD = 1, 2, 3
VAL = {'s1h': (1, HARD, list(range(123000, 123008))),
       's3e': (3, EASY, list(range(123100, 123108))),
       's1n': (1, NORMAL, list(range(123200, 123204)))}
DEV_SEEDS = list(range(42152, 42168))
DEV = {'s3e': (3, EASY), 's1h': (1, HARD), 's1n': (1, NORMAL), 's1e': (1, EASY)}
CHECK_SEED = 123250
SCAN_BLOCK = (123000, 123299)
LANE_B = (110000, 129999)
IDENTITY = ('m75_arm_of_48500', 1, HARD, 133100)    # M93 CP1 committed S30F episode (Intel 6975P-C runner)
CAP, EP_SLACK = 20_000, 15
EP_WORST = CAP + EP_SLACK
CHECKS_LIMIT = 60_000
CP1_JOB_HARD_STOP = 820_000          # 2 arms x (8 + 8 + 4) episodes x 20,015 = 800,600
CP2_JOB_MAX = 64 * EP_WORST          # 4 stages x 16 dev seeds, C71 only = 1,280,960
BUDGET, TOTAL_HARD_STOP = 4_000_000, 5_000_000
SCORE_RATIO, UNAMB = Fraction(104, 100), Fraction(102, 100)
M93_S3_DEV, M93_HARD_DEV = Fraction(218887, 16), Fraction(47869, 3)
CP2_RATIO = Fraction(103, 100)
NORMAL_MIN, EASY_MIN, EASY_MAX_DEATHS = 47, 46, 12
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
TRAIN_JOB, CP2_JOB = 'm96-cp1-20261210', 'm96-cp2-20261210'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def base_of(cand):
    for b in BASES:
        if any(cand == CAND[b](p) for p in PARENTS):
            return b
    raise KeyError(cand)


def lineage_of(cand):
    return int(cand.rsplit('_', 1)[1])


ALL_CANDS = [CAND[b](p) for p in PARENTS for b in BASES]


# ------------------------------------------------------------------ pure rules (tested)
def stage_stats(eps):
    """eps: [episode json] of one arm and one stage -> clears, pooled mean value20, deaths, bombs."""
    import m93_shield_sweep as m93
    n = len(eps)
    return {'episodes': n, 'clears': sum(1 for e in eps if e['report'].get('cleared')),
            'mean_value20': Fraction(sum(m93.value20(e['report']) for e in eps), n) if n else None,
            'deaths': sum(int(e['report']['deaths']) for e in eps), 'bombs': sum(m93.bombs(e['report']) for e in eps)}


def cp1_rule(st):
    """st[base][group] = stage_stats (groups s3e / s1h / s1n)."""
    score = {b: st[b]['s3e']['mean_value20'] + st[b]['s1h']['mean_value20'] for b in BASES}
    c, r = st['c71'], st['c107']
    bombs_all = sum(st[b][g]['bombs'] for b in BASES for g in st[b])
    cond = {'score': score['c71'] >= SCORE_RATIO * score['c107'],
            's3': c['s3e']['mean_value20'] >= r['s3e']['mean_value20'],
            'hard': c['s1h']['mean_value20'] >= r['s1h']['mean_value20'],
            'normal': c['s1n']['clears'] >= r['s1n']['clears'] - 1, 'bombs': bombs_all == 0}
    un = {'score': score['c71'] > SCORE_RATIO * UNAMB * score['c107'],
          's3': c['s3e']['mean_value20'] > UNAMB * r['s3e']['mean_value20'],
          'hard': c['s1h']['mean_value20'] > UNAMB * r['s1h']['mean_value20'],
          'normal': c['s1n']['clears'] >= r['s1n']['clears'], 'bombs': bombs_all == 0}
    ok = all(cond.values())
    return {'score': score, 'score_ratio': score['c71'] / score['c107'] if score['c107'] else None,
            's3_ratio': c['s3e']['mean_value20'] / r['s3e']['mean_value20'],
            'hard_ratio': c['s1h']['mean_value20'] / r['s1h']['mean_value20'],
            'conditions': cond, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'bombs_all_cp1': bombs_all}


def cp2_rule(st, cp1_pass=True):
    """st[group] = stage_stats of C71 on dev (groups s3e / s1h / s1n / s1e, 48 episodes each)."""
    if not cp1_pass:
        return {'verdict': 'FALSIFIED', 'reason': 'CP1 FAIL'}
    s3, hard = st['s3e']['mean_value20'], st['s1h']['mean_value20']
    bombs = sum(v['bombs'] for v in st.values())
    c = {'s3': s3 >= CP2_RATIO * M93_S3_DEV, 'hard': hard >= CP2_RATIO * M93_HARD_DEV,
         'normal': st['s1n']['clears'] >= NORMAL_MIN,
         'easy': st['s1e']['clears'] >= EASY_MIN and st['s1e']['deaths'] <= EASY_MAX_DEATHS, 'bombs': bombs == 0}
    v = 'SUPPORTED' if all(c.values()) else 'FALSIFIED' if (s3 < M93_S3_DEV and hard < M93_HARD_DEV) \
        else 'INDETERMINATE'
    return {'verdict': v, 'conditions': c, 's3_ratio_vs_m93': s3 / M93_S3_DEV, 'hard_ratio_vs_m93': hard / M93_HARD_DEV,
            'thresholds': {'s3': CP2_RATIO * M93_S3_DEV, 'hard': CP2_RATIO * M93_HARD_DEV}}


# ------------------------------------------------------------------ ledger gates
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_unambiguous_id():
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and \
                e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True:
            return e['event_id']
    return None


# ------------------------------------------------------------------ models
def model_path(cand):
    import m93_shield_sweep as m93
    p = lineage_of(cand)
    if base_of(cand) == 'c107':
        return m93.m85.model_path(cand)
    return M87_RESULTS / f'cp1-{p}' / f'm87_shield_of_{p}' / 'cp1_model_phase71.pt'


def committed_model_sha(cand):
    """C107: M75's committed SHA256SUMS line (as M85 / M93). C71: file == committed state == runner manifest."""
    import m93_shield_sweep as m93
    if base_of(cand) == 'c107':
        return m93.m85.committed_model_sha(cand)
    p = lineage_of(cand)
    d = M87_RESULTS / f'cp1-{p}'
    st = json.loads((d / f'm87_shield_of_{p}' / 'cp1_state_phase71.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = man.get(f'm87_shield_of_{p}/cp1_model_phase71.pt')
    if st.get('phase') != 71 or st.get('model_sha256') != h:
        raise SystemExit(f'M87 ARM index-71 committed sha gate failed for {p}')
    return h


# ------------------------------------------------------------------ binding into M93's child
def seed_allowed(a):
    seed = int(a.seed)
    if 43000 <= seed <= 43099 or a.arm != ARM or a.cand not in ALL_CANDS:
        return False
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY
    if a.dev:
        return seed in DEV_SEEDS and prereg_id() is not None and cp1_unambiguous_id() is not None and \
            base_of(a.cand) == 'c71'
    for st, diff, seeds in VAL.values():
        if (int(a.stage), int(a.difficulty)) == (st, diff) and seed in seeds:
            return prereg_id() is not None
    return bool(a.check) and seed == CHECK_SEED


def bind():
    import m93_shield_sweep as m93
    if sha256(HERE / 'm93_shield_sweep.py') != M93_SHA256:
        raise SystemExit('m93_shield_sweep.py differs from the pinned M93 driver (sha256)')
    m93.TASK_ID, m93.PREREG_MARK, m93.OUT_DIR = TASK_ID, PREREG_MARK, OUT_DIR
    m93.CANDS = list(ALL_CANDS)
    m93.ARMS = (ARM,)
    m93.model_path, m93.committed_model_sha = model_path, committed_model_sha
    m93.seed_allowed = seed_allowed
    m93.ME = list(ME)
    m93.check_pin()
    return m93


# ------------------------------------------------------------------ runners
def cp1_specs(p):
    """Per seed index: Hard then S3, both bases side by side; Normal guard last."""
    s = []
    for i in range(8):
        for g in ('s1h', 's3e'):
            st, diff, seeds = VAL[g]
            s += [(g, CAND[b](p), st, diff, seeds[i], ARM, False) for b in BASES]
    st, diff, seeds = VAL['s1n']
    s += [('s1n', CAND[b](p), st, diff, x, ARM, False) for x in seeds for b in BASES]
    return s


def cp2_specs(p):
    s = []
    for g in ('s3e', 's1h', 's1n', 's1e'):
        st, diff = DEV[g]
        s += [(g, CAND['c71'](p), st, diff, x, ARM, True) for x in DEV_SEEDS]
    return s


def cmd_runner(a, cp):
    m93 = bind()
    if prereg_id() is None:
        sys.exit('M96 needs the M96 preregistration in the ledger')
    if cp == 'cp2' and cp1_unambiguous_id() is None:
        sys.exit('M96 CP2 needs an unambiguous CP1 pass in the ledger')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    limit = int(a.hard_stop)
    if limit > (CP1_JOB_HARD_STOP if cp == 'cp1' else CP2_JOB_MAX):
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', limit)
    errs = m93.run_episodes(a, out, bud, cp1_specs(p) if cp == 'cp1' else cp2_specs(p))
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collection / compute
def _eps(out, group, cands, seeds):
    lst = []
    for c in cands:
        for s in seeds:
            f = out / group / c / ARM / f'{s}.json'
            if not f.exists():
                return None
            e = json.loads(f.read_text())
            if e['difficulty_values'] != [e['difficulty']] or e['guard_rows']['inconsistent'] or e['arm'] != ARM \
                    or e['cand'] != c or e['seed'] != s or e['task'] != TASK_ID:
                raise RuntimeError(f'integrity failure in {f}')
            lst.append(e)
    return lst


def _report(eps):
    import m93_shield_sweep as m93
    return m93._report({'all': eps}) | {'per_lineage_clears': {c: sum(1 for e in eps if e['cand'] == c and
                                                                    e['report'].get('cleared'))
                                                               for c in sorted({e['cand'] for e in eps})}}


def cp1_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / 'cp1'
    st, rep = {}, {}
    for b in BASES:
        st[b], rep[b] = {}, {}
        for g, (_, _, seeds) in VAL.items():
            eps = _eps(out, g, [CAND[b](p) for p in PARENTS], seeds)
            if eps is None:
                return {'verdict': 'INCOMPLETE'}
            st[b][g] = stage_stats(eps)
            rep[b][g] = _report(eps)
    rule = cp1_rule(st)
    return {'verdict': 'PASS' if rule['pass'] else 'FAIL', 'rule': rule, 'stats': st, 'report': rep}


def cp2_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / 'cp2'
    st, rep = {}, {}
    for g in DEV:
        eps = _eps(out, g, [CAND['c71'](p) for p in PARENTS], DEV_SEEDS)
        if eps is None:
            return {'verdict': 'INCOMPLETE'}
        st[g], rep[g] = stage_stats(eps), _report(eps)
    r = cp2_rule(st)
    return {'verdict': r['verdict'], 'rule': r, 'stats': st, 'report': rep,
            'reference_dev': {'m93_s30f_s3_mean': M93_S3_DEV, 'm93_s30f_hard_mean': M93_HARD_DEV,
                              'm93_s3_clears': 11, 'm93_hard_clears': 26}}


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked) into the evidence dir and compute."""
    m93 = bind()
    cp = a.cp
    res_root = pathlib.Path(a.results_dir) / a.job_id
    out = pathlib.Path(a.out_dir) / cp
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / cp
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
    out.mkdir(parents=True, exist_ok=True)
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    res = cp1_compute(a.out_dir) if cp == 'cp1' else cp2_compute(a.out_dir)
    res.update(runners=runners, decisions=sum(charged.values()))
    (out / f'{cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    if 'rule' in res:
        print(json.dumps(res['rule'], default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 / checks
def seed_scan():
    """M91 / M93 scan rule on M96's block 123000-123299: evidence + fan-out result seed-keyed integers (M96's own dirs
    skipped), ledger seed keys and raw 6-digit ledger text (M96's own events skipped), used ranges of other tasks."""
    import re
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m96_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m96-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if SCAN_BLOCK[0] <= int(x) <= SCAN_BLOCK[1]]
    used = [(120000, 120999), (121000, 121999), (122000, 122999), (42152, 42167), (43000, 43099)]
    lo, hi = SCAN_BLOCK
    mine = set(s for _, _, ss in VAL.values() for s in ss) | {CHECK_SEED}
    block_hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    hits = [[f, v] for f, v in block_hits if v in mine]
    # Block-level values that are not M96 seeds are classified: M92's m92_cfg records the torch-side request block
    # (lo, lo + 999) = (122300, 123299) of lineage 48600 (widened for torch_ppo's request check only; played seeds stay
    # in 122300-122599, enforced by m61's SpyEnv) -> 123299 is a range bound, never a played seed.
    classified = [[f, v] for f, v in block_hits if v not in mine and v == 123299 and '/m92_cfg/' in f]
    unclassified = [[f, v] for f, v in block_hits if v not in mine and [f, v] not in classified]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in used if u[0] <= hi and lo <= u[1]]
    return {'block': list(SCAN_BLOCK), 'm96_seeds': sorted(mine), 'm96_seed_overlaps': len(hits), 'first': hits[:5],
            'block_value_hits': len(block_hits), 'block_hits_classified_m92_request_bound': len(classified),
            'block_hits_unclassified': unclassified[:5], 'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10],
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not unclassified and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


def cmd_checks(a):
    """Before the preregistration (local, fail closed): pins (M93 + its pins.json), seed scan, model sha gates of all
    6 candidates, M93's fixture check (S30 = M81), the C107 S30F path through this binding reproduces M93's committed
    CP1 episode (m75_arm_of_48500, Hard 133100, Intel runner) exactly (report, trace, shield rows), and one C71 S30F
    pipeline episode per stage on the lane-B check seed 123250 (lineage 48500)."""
    m93 = bind()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m93_sha256': sha256(HERE / 'm93_shield_sweep.py'), 'pins': m93.pins(), 'seed_scan': seed_scan(),
           'fixture': m93.fixture_check(),
           'models': {c: {'sha256': sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = m93.Budget(out / 'budget.json', CHECKS_LIMIT)
    cand, st, diff, seed = IDENTITY
    jobs = []

    def episode(key, prefix, c, stg, dif, sd, **kw):
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, EP_WORST):
            raise RuntimeError(f'checks hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(m93.episode_cmd(a, c, stg, dif, sd, ARM, prefix, **kw), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else EP_WORST
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
    jobs.append(lambda: episode('identity', out / 'identity' / str(seed), cand, st, diff, seed, identity=True))
    pipe_specs = [('s1h', 1, HARD), ('s3e', 3, EASY)]
    for g, stg, dif in pipe_specs:
        jobs.append(lambda g=g, stg=stg, dif=dif: episode(f'pipe_{g}', out / 'pipeline' / g / str(CHECK_SEED),
                                                          CAND['c71'](48500), stg, dif, CHECK_SEED, check=True))
    errs = m93.pool_run(jobs, a.nproc)
    ip = out / 'identity' / str(seed)
    ref = M93_DIR / 'cp1' / 's1h' / cand / ARM / str(seed)
    ident = {'error': 'missing'}
    if pathlib.Path(f'{ip}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{ip}.json').read_text()), json.loads(pathlib.Path(f'{ref}.json').read_text())
        ident = {'reference': str(ref.relative_to(HERE)), 'report_identical': mine['report'] == theirs['report'],
                 'trace_identical': m93.read_gz(f'{ip}.trace.jsonl.gz') == m93.read_gz(f'{ref}.trace.jsonl.gz'),
                 'shield_identical': m93.read_gz(f'{ip}.shield.jsonl.gz') == m93.read_gz(f'{ref}.shield.jsonl.gz'),
                 'decisions': mine['decisions'], 'digest': mine['report'].get('digest')}
        ident['pass'] = all(ident[k] for k in ('report_identical', 'trace_identical', 'shield_identical'))
    pipe = {}
    for g, _, dif in pipe_specs:
        f = out / 'pipeline' / g / f'{CHECK_SEED}.json'
        if f.exists():
            e = json.loads(f.read_text())
            pipe[g] = {'difficulty_values': e['difficulty_values'], 'expected': [dif], 'decisions': e['decisions'],
                       'cleared': e['report'].get('cleared'), 'deaths': e['report']['deaths'],
                       'overrides': e['overrides'], 'fallbacks': e['fallbacks'], 'guard_rows': e['guard_rows'],
                       'bombs': e['bombs'], 'model_sha256': e['model_sha256']}
    res.update(identity=ident, pipeline=pipe, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and res['fixture']['pass'] and ident.get('pass')
                       and not errs and len(pipe) == 2 and all(
                           v['difficulty_values'] == v['expected'] and v['guard_rows']['inconsistent'] == 0
                           and v['bombs'] == 0 and v['model_sha256'] == res['models'][CAND['c71'](48500)]['committed']
                           for v in pipe.values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'models_ok', 'identity', 'pipeline', 'decisions')}, indent=1,
                     default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        m93 = bind()
        return m93.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m96-cp1', 'm96-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=CP1_JOB_HARD_STOP if name == 'm96-cp1' else CP2_JOB_MAX)
    s = sub.add_parser('checks')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s.add_argument('--job-id', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode in ('m96-cp1', 'm96-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: v for k, v in r.items() if k != 'first'}, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        bind()
        r = {}
        for cp, fn in (('cp1', cp1_compute), ('cp2', cp2_compute)):
            p = pathlib.Path(a.out_dir) / cp / f'{cp}.json'
            if p.exists():
                new = json.loads(json.dumps(fn(a.out_dir), sort_keys=True, default=str))
                old = json.loads(p.read_text())
                r[f'{cp}_reproduced'] = new.get('rule') == old.get('rule') and new.get('verdict') == old.get('verdict')
        print(json.dumps(r))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
