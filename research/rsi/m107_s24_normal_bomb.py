#!/usr/bin/env python3
"""M107 (lane B): Stage 2 + Stage 4 Normal first-capability probe with the fixed M98 Bomb rule -- no training.

Brief claude/taisei-rsi-worker-brief-20261211-c.md task M107 (rank 3, lane B, same session after M105; supervisor
Cycle 65 / dispatch Cycle 66): "Same design as M103 (BOMB vs NONE report, 20k cap) with difficulty 2".
H107: the COMBO + Bomb-rule agent clears Stage 2 and Stage 4 on Normal (difficulty 2), never trained on.

THIN WRAPPER over the pinned M103 driver (m103_new_stages_bomb.py d87ef01e..., lane A's, never edited), which itself
wraps the pinned M98 driver (f40ef906...; tti_shield_bomb.py c3c14a5b..., M93 child 3e2b8383..., M97 observer
dfb0df97...) for BOMB and the pinned m89_hard_probe.py (8235d43c...) for NONE (policy alone, report only), with M103's
read-only fail-closed stage observer. Only module constants are rebound: task / prereg mark / out dir / child path;
the difficulty constant (M103's `EASY`, used for every difficulty in its code) -> 2 (Normal); groups s2n / s4n; seeds;
scan block / used ranges; job names. M103's seed scan hard-codes its own task prefix, so the scan is re-implemented
here with the same rule on M107's block (own dirs / events skipped). Nothing else differs from M103.
Genuine clear = M98's reading of M97's checks (Bombs allowed for BOMB; difficulty values == [2]) AND stage values ==
[stage] AND M97 final stage_id == stage. 20k cap; value20 = 20,000 if cleared else alive frames.

Seeds (lane B; block 126200-126399 scanned before the preregistration): Stage 2 val 126200-126207, pipeline 126290;
Stage 4 val 126300-126307, pipeline 126390; dev 42152-42167 only in CP2 of a stage whose CP1 passed unambiguously.
Step 0 = M103's checks (per stage, pipeline seed, lineage 48500, BOMB): stage + difficulty [2] reported at reset and
  every step; a clear reads WON / stage_clear natively or, if none clears, the flags are present and read 0
  (disclosed); replay digest-equal. A stage whose step 0 fails is dropped.
CP1 per stage (runners, one job per lineage; BOMB both stages first, then NONE): BOMB 24 + NONE 24. Pass iff BOMB
  genuine clears >= 1/24 (>= 2 unambiguous -> CP2; exactly 1 borderline -> stop, wake the supervisor).
CP2 per unambiguously passing stage: dev 42152-42167, BOMB 48. SUPPORTED per stage iff dev >= 3/48 genuine AND the
  lowest-seed dev clear (ties: lowest lineage) replays digest-equal. FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 20k
  mean < 1.20 x NONE CP1 20k mean. Else INDETERMINATE. Results M107-S2, M107-S4.
Budget: <= 3.0M expected, hard stop 3.5M = checks 100,000 + CP1 3 x 520,000 + CP2 3 x 590,000 + replays 2 x 25,000
  (M103's lines, unchanged).
Modes: M103's (episode / replay children, seed-scan, checks, m107-cp1 / m107-cp2 runner entries, collect, compute,
replay-dev, recompute).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m103_new_stages_bomb as m103  # noqa: E402  (pinned below)

M103_SHA = 'd87ef01e6b5c8c041f3b5dbdc1a920aa5a7a29fba59b1118d4615d9d81f357e8'
TASK_ID, PREREG_MARK = 'M107', 'M107 preregistration'
NORMAL = 2
OUT_DIR = HERE / 'evidence' / 'm107_s24_normal_bomb_20261211'
GROUP = {2: 's2n', 4: 's4n'}
VAL = {2: list(range(126200, 126208)), 4: list(range(126300, 126308))}
PIPE = {2: 126290, 4: 126390}
SCAN_BLOCK = (126200, 126399)
USED = [(120000, 125999), (126000, 126199), (130000, 139999), (42152, 42167), (43000, 43099)]
JOB = {'cp1': 'm107-cp1-20261211', 'cp2': 'm107-cp2-20261211'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def check_pin():
    if m103.m98.sha256(HERE / 'm103_new_stages_bomb.py') != M103_SHA:
        raise SystemExit('m103_new_stages_bomb.py differs from the pinned M103 driver (sha256)')


def seed_scan():
    """M103's scan rule on M107's block (own dirs and M107 events skipped)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m107_')
    rv, rf = m72.evidence_seed_values(root=m103.RESULTS, skip_prefix='m107-')
    evs = [e for e in m103._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = SCAN_BLOCK
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:5], 'ledger_seed_key_hits': lh,
            'ledger_text_hits': txt[:10], 'used_overlaps': uo, 'files_scanned': files + rf,
            'seed_integers_scanned': len(vals) + len(rv), 'free': not hits and not lh and not txt and not uo}


def bind():
    check_pin()
    m103.TASK_ID, m103.PREREG_MARK, m103.OUT_DIR, m103.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m103.EASY = NORMAL                    # M103's difficulty constant (named for its Easy task) -> Normal
    m103.GROUP, m103.VAL, m103.PIPE = dict(GROUP), {k: list(v) for k, v in VAL.items()}, dict(PIPE)
    m103.SCAN_BLOCK, m103.USED, m103.JOB = SCAN_BLOCK, list(USED), dict(JOB)
    m103.seed_scan = seed_scan
    return m103


bind()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('m107-cp1', 'm107-cp2'):          # M103's runner modes under M107's names
        argv[0] = 'm103-' + argv[0].split('-')[1]
    return m103.main(argv)


if __name__ == '__main__':
    sys.exit(main())
