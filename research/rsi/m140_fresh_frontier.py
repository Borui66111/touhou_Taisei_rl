#!/usr/bin/env python3
"""M140 (lane B, LONG, eval only): do the Stage 3 Hard and Stage 4 Normal frontier rows hold on fresh seeds?

Brief claude/taisei-rsi-worker-brief-20261215.md, lane B, M140 (supervisor Cycle 99). Calibration task: it corrects the
scoreboard and is not itself a verified improvement.
H140: on fresh seeds the M121 ARM stack beats B89-COMBO on S3H; S4N is undecided (two-sided).

THIN WRAPPER around the pinned M137 driver (m137_frontier_b89_rows.py 0312b215..., never edited): K1 = B89-COMBO = M137's
REF (cand m106_bomb_of_<p>), K2 = M121 ARM = M137's ARM (cand m137_comb_of_<p>), same children, runner, loader, checks and
report code. This file only rebinds M137's module names (rows, seeds, job names, out dir, task ID, budget lines, seed
scan), replaces the CP1 rule / verdict roll-up by this brief's, builds the per-row job queue and adds the fresh-vs-dev
report. M137's bind() snapshot-restores the pinned M112 namespace first.
Rows (20k, Bombs allowed): s4n = Stage 4 Normal, fresh 168000-168031; s3h = Stage 3 Hard, fresh 168100-168131; x 3
  lineages x 2 stacks = 384 episodes (96 per stack and row). Pipelines 168990 (S4N) / 168991 (S3H), K2 lineage 48600
  (step 0 only; 168992-168993 reserved, unused). Identity-only groups s1l, s3n. No CP2, no new dev episode, no sealed.
STEP 0 (<= 300,000): M137's checks: seed scan; K1 identities S1L / S4N / S3H and K2 identity S3N vs the committed dev
  episodes 48600 / 42152; REF dev recount 39 / 8; K2 pipelines + open-loop replays.
CRITERIA (brief, verbatim in substance). One checkpoint (CP1 = final). Per row, D = genuine clears K2 - K1 of 96 and
  R = value ratio K2 / K1 (value = cap if cleared else alive frames):
    K2 holds the row: D >= +8 AND R >= 1.02. K1 holds the row: D <= -8 AND R <= 0.98. Otherwise tied.
    H140 SUPPORTED iff K2 holds S3H; FALSIFIED iff S3H D <= 0; else INDETERMINATE.
REPORT: clears per lineage; fresh vs dev clear rate per stack and row with 95 % Wilson intervals; seed-paired comparison.
BUDGET: <= 6.5M decisions, hard 7.8M = checks 300,000 + 6 jobs (lineage x row, 64 eps) x 1,250,000; jobs <= 330 min.
  A job's own worst case is 1,280,960; if the stop cut an episode the row would be INCOMPLETE (never silently dropped).
Modes: episode / replay (children), step0, m140-cp1 (runner entry, --row), collect, recompute, seed-scan.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M137_SHA = '0312b2150b16759e114ced052c5accde6e886f024ce51cb1b530c65315b3bac7'


def check_m137():
    if hashlib.sha256((HERE / 'm137_frontier_b89_rows.py').read_bytes()).hexdigest() != M137_SHA:
        raise SystemExit('M140: the pinned m137_frontier_b89_rows.py differs')


check_m137()
import m137_frontier_b89_rows as m137  # noqa: E402  (pinned; pins m112 / m113 / m117 / m115 / m121 / the forks itself)

m112, K1, K2, WHO, PARENTS = m137.m112, m137.REF, m137.ARM, m137.WHO, m137.PARENTS
NORMAL, HARD, LUNATIC, CAP20, EP = m137.NORMAL, m137.HARD, m137.LUNATIC, m137.CAP20, m137.EP_WORST
TASK_ID = 'M140'
OUT_DIR = HERE / 'evidence' / 'm140_fresh_frontier_20261215'
N_SEEDS = 32
STAGES = {'s4n': (4, NORMAL, CAP20, list(range(168000, 168000 + N_SEEDS))),
          's3h': (3, HARD, CAP20, list(range(168100, 168100 + N_SEEDS))),
          's1l': (1, LUNATIC, CAP20, []),                 # identity-only (K1 vs committed M113 CP2 B89)
          's3n': (3, NORMAL, CAP20, [])}                  # identity-only (K2 vs committed M121 CP2 ARM)
GROUPS = ('s4n', 's3h')
PIPE = {'s4n': 168990, 's3h': 168991}
SCAN_BLOCK = LANE_B = (168000, 168999)
USED = [(104000, 109999), (120000, 167999), (42152, 42167), (43000, 43099)]
DEV_CLEARS = {'s4n': {K1: 39, K2: 32}, 's3h': {K1: 8, K2: 12}}        # of 48 (M113 / M117 / M137 CP2)
CHECKS_LIMIT, JOB_STOP = 300_000, 1_250_000
JOB_WORST = 2 * N_SEEDS * EP                              # 1,280,960
BUDGET, TOTAL_HARD_STOP = 6_500_000, 7_800_000
JOBS = {'cp1': 'm140-cp1-20261215', 'cp2': 'm140-no-cp2'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
HOLD_D, K2_R, K1_R = 8, Fraction(102, 100), Fraction(98, 100)
ROW = {'row': None}                                       # set by the runner entry (--row)
_LOAD_REF_DEV, _COMPUTE = m137.load_ref_dev, m137.compute


# ------------------------------------------------------------------ pure rules (tested)
def row_rule(k2_vals, k1_vals, k2_clears, k1_clears):
    if len(k2_vals) != len(k1_vals):
        raise ValueError('unpaired row')
    r, d = m137.ratio(k2_vals, k1_vals), int(k2_clears) - int(k1_clears)
    v = 'K2_HOLDS' if d >= HOLD_D and r >= K2_R else 'K1_HOLDS' if d <= -HOLD_D and r <= K1_R else 'TIED'
    return {'ratio': r, 'D': d, 'k2_clears': int(k2_clears), 'k1_clears': int(k1_clears), 'verdict': v}


def cp1_rule(v, clears, all_clears_genuine):
    rows = {g: row_rule(v[g][K2], v[g][K1], clears[g][K2], clears[g][K1]) for g in GROUPS}
    return {'rows': rows, 'cp2_rows': [], 'self_continue': False, 'all_reported_clears_genuine': bool(all_clears_genuine),
            'verdict': h140(rows), 'thresholds': {'hold_D': HOLD_D, 'k2_ratio_min': K2_R, 'k1_ratio_max': K1_R}}


def h140(rows):
    s = rows['s3h']
    return 'SUPPORTED' if s['verdict'] == 'K2_HOLDS' else 'FALSIFIED' if s['D'] <= 0 else 'INDETERMINATE'


def final_verdicts(cp1, _cp2):
    return {'rows': {g: cp1['rows'][g]['verdict'] for g in GROUPS}, 'H140': cp1['verdict']}


def wilson(k, n, z=1.959964):
    p, zz = k / n, z * z
    mid, half = (p + zz / (2 * n)) / (1 + zz / n), z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / (1 + zz / n)
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def paired(k1, k2):
    """k1 / k2 = {(lineage, seed): (cleared, value)} on the same keys -> seed-paired counts."""
    if set(k1) != set(k2):
        raise ValueError('unpaired episodes')
    ks = sorted(k1)
    return {'pairs': len(ks), 'both_clear': sum(k1[k][0] and k2[k][0] for k in ks),
            'only_k1': sum(k1[k][0] and not k2[k][0] for k in ks), 'only_k2': sum(k2[k][0] and not k1[k][0] for k in ks),
            'neither': sum(not k1[k][0] and not k2[k][0] for k in ks),
            'k2_value_higher': sum(k2[k][1] > k1[k][1] for k in ks),
            'k1_value_higher': sum(k1[k][1] > k2[k][1] for k in ks),
            'mean_value_diff_k2_minus_k1': Fraction(sum(k2[k][1] - k1[k][1] for k in ks), len(ks))}


# ------------------------------------------------------------------ rebinds
def run_specs(cp, p, rows=None):
    """One job = one lineage x one row: for each fresh seed, K1 then K2."""
    g = ROW['row']
    if cp != 'cp1' or g not in GROUPS:
        raise SystemExit('M140: one CP1 job per lineage and row (--row s4n / s3h); there is no CP2')
    st, d, _, seeds = STAGES[g]
    return [(g, m137.cand(p, w), st, d, x, False, EP) for x in seeds for w in WHO]


def load_ref_dev():
    """M137's loader of the committed B89 dev files (it iterates S1L / S4N / S3H), under M137's three rows."""
    keep = m137.GROUPS
    m137.GROUPS = ('s1l', 's4n', 's3h')
    try:
        return _LOAD_REF_DEV()
    finally:
        m137.GROUPS = keep


def compute(out_dir, cp, rows=None):
    out = _COMPUTE(out_dir, cp, rows)
    if cp != 'cp1' or 'rule' not in out:
        return out
    eps, rep = m137.load(out_dir, 'cp1'), {}
    for g in GROUPS:
        m112.apply(g, 'cp1')
        by = {w: {(m137.lineage_of(x['cand']), int(x['ep']['seed'])):
                  (bool(x['ep']['report'].get('cleared') and m112.genuine(x, g)[0]), int(x['ep']['value20']))
                  for x in eps[g] if x['who'] == w} for w in WHO}
        n = len(by[K1])
        rep[g] = {'paired': paired(by[K1], by[K2]),
                  'rates': {w: {'fresh': [sum(v[0] for v in by[w].values()), n],
                                'fresh_wilson95': wilson(sum(v[0] for v in by[w].values()), n),
                                'dev': [DEV_CLEARS[g][w], 48], 'dev_wilson95': wilson(DEV_CLEARS[g][w], 48)}
                            for w in WHO}}
    out['fresh_vs_dev'] = rep
    return out


HEX = re.compile(r'(?<![0-9a-zA-Z])(?=[0-9a-f]*[a-f])[0-9a-f]{40,64}(?![0-9a-zA-Z])')


def seed_scan(block=SCAN_BLOCK):
    """M137's scan rule on this block, skipping only M140's own files / events. Digits inside a 40-64 character hex digest
    (a sha) are not seeds: digests are blanked before the 6-digit text scan and the affected events are listed."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m140_')
    rv, rf = m72.evidence_seed_values(root=m137.RESULTS, skip_prefix='m140-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    lo, hi = block
    lh = [[e['event_id'], v] for e in evs for v in m64._seed_values(e) if lo <= v <= hi]
    pat = r'(?<![\d.])\d{6}(?![\d.])'

    def found(s):
        return [int(x) for x in re.findall(pat, s) if lo <= int(x) <= hi]
    txt, resv, digest = [], [], []
    for e in evs:
        js = json.dumps({k: v for k, v in e.items() if k != 'next_action'})
        t = found(HEX.sub('', js))
        txt += [[e['event_id'], x] for x in t]
        if len(found(js)) > len(t):
            digest.append([e['event_id'], sorted(set(found(js)) - set(t))])
        resv += [[e['event_id'], x] for x in found(str(e.get('next_action', '')))]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    inb = LANE_B[0] <= lo and hi <= LANE_B[1]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'ledger_digits_inside_sha_digests': digest,
            'reservation_mentions_next_action': resv, 'used_overlaps': uo, 'files_scanned': files + rf,
            'seed_integers_scanned': len(vals) + len(rv), 'in_lane_b': inb,
            'free': not hits and not lh and not txt and not uo and inb}


REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK='M140 preregistration', CP1_MARK='M140 CP1', AMEND_A_MARK='M140 Amendment A',
              OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()),
              SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_B, USED=USED, TEXT_NOT_SEED={},
              REF_DEV_CLEARS={g: DEV_CLEARS[g][K1] for g in GROUPS}, CHECKS_LIMIT=CHECKS_LIMIT,
              CP1_JOB_WORST=JOB_WORST, CP1_JOB_STOP=JOB_STOP, CP2_JOB_LINE=0, BUDGET=BUDGET,
              TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, cp1_rule=cp1_rule, final_verdicts=final_verdicts,
              cp2_rows=lambda events: [], run_specs=run_specs, load_ref_dev=load_ref_dev, compute=compute,
              seed_scan=seed_scan)


def bind():
    missing = [k for k in REBIND if not hasattr(m137, k)]
    if missing:
        raise SystemExit(f'M140: names not in m137: {missing}')
    for k, v in REBIND.items():
        setattr(m137, k, v)
    return m137.bind()


bind()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and (argv[0].startswith('m137-') or argv[0] == 'cp2-launch' or 'cp2' in argv):
        sys.exit('M140: modes are episode / replay / step0 / m140-cp1 / collect / recompute / seed-scan; no CP2')
    if argv and argv[0] == 'm140-cp1':
        i = argv.index('--row')
        ROW['row'] = argv[i + 1]
        argv = ['m137-cp1'] + argv[1:i] + argv[i + 2:]
    return m137.main(argv)


if __name__ == '__main__':
    sys.exit(main())
