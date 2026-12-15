#!/usr/bin/env python3
"""M138 (lane B, LONG, eval only): first capabilities on the never-evaluated Lunatic rows Stage 2 / Stage 4 / Stage 3
(20k, with skills = Bombs) with the two unchanged pinned stacks.

Brief claude/taisei-rsi-worker-brief-20261215.md, lane B, M138 (supervisor Cycle 99; carried verbatim from -20261214-h).
H138: at least one never-evaluated Lunatic row among S2L, S4L, S3L has a first capability (>= 3/48 genuine dev clears)
  with one of the two pinned stacks K1 = B89-COMBO (pinned m112 4f580ac7 child, exactly as M136 K1) or K2 = M121 ARM
  (pinned m121 4c46d14c + tti_fork_comb 6711c4e3, exactly as M136 K2).

THIN WRAPPER around the pinned M136 driver (m136_new_rows.py, never edited): this file only rebinds M136's module names
(rows, seeds, job names, out dir, task ID, budget lines, identities, seed scan, final-verdict roll-up) and re-runs M136's
own bind(), which snapshot-restores the pinned M112 namespace first. Episode child, runner, loader, checks, collect and
recompute are M136's functions. Candidate names stay M136's (m106_bomb_of_<p>, m136_comb_of_<p>): same stacks.
Rows (difficulty code 4 = Lunatic, verified at reset and every step; deterministic, wall mask on, Bombs allowed):
  s2l val 167000-167007;  s4l val 167100-167107;  s3l val 167200-167207;  x 3 lineages x 2 stacks = 144 CP1 episodes.
  Pipelines 167990 (S2L) / 167991 (S4L) / 167992 (S3L), lineage 48600, both stacks (step 0 only, never counted;
  167993-167995 reserved by the brief, not used). Dev 42152-42167 only in CP2, rows opened at CP1, chosen stack only.
  Identity-only groups s1l (K1 vs committed M113 CP2 B89) and s5e (K2 vs committed M121 CP2 ARM), no seeds. Sealed never.
CRITERIA (brief, verbatim in substance):
  CP1 (val, both stacks): per row the chosen stack = more genuine val clears (tie -> higher mean value; tie -> K1). A row
    OPENS iff the chosen stack has >= 1/24 genuine val clears; else the row is FALSIFIED. Self-continue to CP2 iff >= 1
    row opens and every reported clear (both stacks) is genuine; otherwise END and wake the supervisor.
  CP2 (dev, chosen stack only, open rows only, 48 eps per row): SUPPORTED iff >= 3/48 genuine dev clears AND every
    reported clear genuine AND the lowest-seed clear replays open-loop digest-equal; FALSIFIED iff <= 2/48 (anything else
    INDETERMINATE). H138 SUPPORTED iff any row SUPPORTED; FALSIFIED iff every row FALSIFIED; else INDETERMINATE.
  Value = cap if cleared else alive frames.
BUDGET: <= 4.5M decisions, hard stop 5.4M; checks <= 350,000; CP1 3 jobs x 960,720 (48 eps, = worst); CP2 launch rule =
  M136's with the 5.4M total; jobs <= 330 min.
Modes: episode / replay (children), step0, m138-cp1 / m138-cp2 (runner entries), cp2-launch, collect, recompute, seed-scan.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M136_SHA = '7da7ab5961d4fcfe783ce8882a826aefb450896199d46c917afd21eacad9fef0'


def check_m136():
    if hashlib.sha256((HERE / 'm136_new_rows.py').read_bytes()).hexdigest() != M136_SHA:
        raise SystemExit('M138: the pinned m136_new_rows.py differs')


check_m136()
import m136_new_rows as m136  # noqa: E402  (pinned; pins m112 / m115 / m121 / the forks itself)

m112, K1, K2, WHO, PARENTS = m136.m112, m136.K1, m136.K2, m136.WHO, m136.PARENTS
LUNATIC, EASY, CAP20, CAP30 = 4, m136.EASY, m136.CAP20, m136.CAP30
TASK_ID = 'M138'
OUT_DIR = HERE / 'evidence' / 'm138_lunatic_rows_20261215'
STAGES = {'s2l': (2, LUNATIC, CAP20, list(range(167000, 167008))),
          's4l': (4, LUNATIC, CAP20, list(range(167100, 167108))),
          's3l': (3, LUNATIC, CAP20, list(range(167200, 167208))),
          's1l': (1, LUNATIC, CAP20, []),                 # identity-only (K1 vs committed M113 CP2 B89 S1L)
          's5e': (5, EASY, CAP30, [])}                    # identity-only (K2 vs committed M121 CP2 ARM S5E)
GROUPS = ('s2l', 's4l', 's3l')
PIPE = {'s2l': 167990, 's4l': 167991, 's3l': 167992}
SCAN_BLOCK = LANE_B = (167000, 167999)
USED = [(104000, 109999), (120000, 166999), (42152, 42167), (43000, 43099)]
# seed-scan text hit that is NOT a seed (checked by event id, value AND the dotted metrics key; disclosed): T-83
# metrics.decisions_per_candidate.v1_48900 = 167508 decisions (167508 is not used here).
TEXT_NOT_SEED = {('T-20261128-83', 167508): 'decisions_per_candidate.v1_48900'}
P0, S0 = m136.ID_LINEAGE, m136.ID_SEED
M113_JOB = m136.M113_CP2 / f'cp2-{P0}'
IDENTITIES = {'k1_s1l': (m136.cand(P0, K1), 1, LUNATIC, S0,
                         M113_JOB / 'cp2' / 's1l' / m136.cand(P0, K1) / m136.BOMB / str(S0)),
              'k2_s5e': m136.IDENTITIES['k2_s5e']}
ID_MANIFEST_DIRS = {'k1_s1l': M113_JOB, 'k2_s5e': m136.ID_MANIFEST_DIRS['k2_s5e']}
EP = m136.EPW[CAP20]                                      # 20,015
CP1_JOB_WORST = CP1_JOB_STOP = 2 * 8 * len(GROUPS) * EP   # 960,720
CP2_JOB_LINE = 16 * len(GROUPS) * EP                      # 960,720 (all rows open)
BUDGET, TOTAL_HARD_STOP = 4_500_000, 5_400_000
JOBS = {'cp1': 'm138-cp1-20261215', 'cp2': 'm138-cp2-20261215'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_M136_CP1_RULE = m136.cp1_rule


def cp1_rule(clears, means, all_clears_genuine):
    r = _M136_CP1_RULE(clears, means, all_clears_genuine)
    r['thresholds'] = {'open_min_clears': m136.OPEN_NEW}
    return r


def final_verdicts(cp1, cp2_by_row):
    """Per-row verdicts (CP1-closed rows keep theirs; opened rows take CP2's, INCOMPLETE if missing) and H138."""
    rows = {g: cp1['closed_row_verdicts'][g] if g in cp1['closed_row_verdicts']
            else (cp2_by_row.get(g) or {}).get('verdict', 'INCOMPLETE') for g in GROUPS}
    vals = list(rows.values())
    h = 'SUPPORTED' if 'SUPPORTED' in vals else 'FALSIFIED' if all(v == 'FALSIFIED' for v in vals) else \
        'INCOMPLETE' if 'INCOMPLETE' in vals else 'INDETERMINATE'
    return {'rows': rows, 'H138': h, 'first_capability_rows': [g for g in GROUPS if rows[g] == 'SUPPORTED']}


def seed_scan(block=SCAN_BLOCK):
    """M136's scan rule on this block, skipping only M138's own files / events."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m138_')
    rv, rf = m72.evidence_seed_values(root=m136.RESULTS, skip_prefix='m138-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    lo, hi = block
    lh = [[e['event_id'], v] for e in evs for v in m64._seed_values(e) if lo <= v <= hi]
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, resv, excused = [], [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        js = json.dumps(body)
        for x in re.findall(pat, js):
            if lo <= int(x) <= hi:
                key = TEXT_NOT_SEED.get((e['event_id'], int(x)))
                if key is not None and m136._dotted(e.get('metrics') or {}, key) == int(x) and js.count(x) == 1:
                    excused.append([e['event_id'], int(x), f'metrics.{key}'])
                else:
                    txt.append([e['event_id'], int(x)])
        resv += [[e['event_id'], int(x)] for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    inb = LANE_B[0] <= lo and hi <= LANE_B[1]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'ledger_text_not_seed': excused,
            'reservation_mentions_next_action': resv, 'used_overlaps': uo, 'files_scanned': files + rf,
            'seed_integers_scanned': len(vals) + len(rv), 'in_lane_b': inb,
            'free': not hits and not lh and not txt and not uo and inb}


REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK='M138 preregistration', CP1_MARK='M138 CP1', AMEND_A_MARK='M138 Amendment A',
              OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, NEW_ROWS=GROUPS, PIPE=PIPE,
              PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
              TEXT_NOT_SEED=TEXT_NOT_SEED, IDENTITIES=IDENTITIES, ID_MANIFEST_DIRS=ID_MANIFEST_DIRS,
              CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_LINE=CP2_JOB_LINE,
              REPLAY_RESERVE_ALL=len(GROUPS) * EP, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
              cp1_rule=cp1_rule, final_verdicts=final_verdicts, seed_scan=seed_scan)


def bind():
    """Point M136's (hence M112's) module names at M138. Every process runs this at import."""
    missing = [k for k in REBIND if not hasattr(m136, k)]
    if missing:
        raise SystemExit(f'M138: names not in m136: {missing}')
    for k, v in REBIND.items():
        setattr(m136, k, v)
    return m136.bind()


bind()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith('m136-'):
        sys.exit('M138: use m138-cp1 / m138-cp2')
    if argv and argv[0] in ('m138-cp1', 'm138-cp2'):
        argv[0] = argv[0].replace('m138', 'm136')         # M136's runner modes on the rebound names
    return m136.main(argv)


if __name__ == '__main__':
    sys.exit(main())
