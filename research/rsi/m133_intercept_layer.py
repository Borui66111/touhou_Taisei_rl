#!/usr/bin/env python3
"""M133 (lane A, LONG): lower-band horizontal intercept layer on the M81 Stage 1 Easy shield stack (P2; eval only).

Brief claude/taisei-rsi-worker-brief-20261214-d.md, lane A, M133 (supervisor Cycle 93).
H133: an observation-only layer that only changes the HORIZONTAL component of the policy action toward a falling item
  the player can reach, never climbing, placed before the unchanged M81 ShieldGuard, raises Stage 1 Easy pickups
  without losing clears.

THIN WRAPPER over lane A's M130 driver (m130_poc_layer.py, pinned by sha256 1db53a91...; never edited), whose episode /
replay children, guard composition, meter / observer / recorder stack, runner, collect, summaries and CP1 / CP2 rules
run unchanged. Only module names are rebound (the M103 -> M107 binding pattern):
  * the layer: m130.poc_layer -> intercept_layer (pure, imports only math; research/rsi/intercept_layer.py), and
    m130.PocShieldGuard -> InterceptShieldGuard = M130's PocShieldGuard with gate_fn = intercept_layer.select_target
    (no other change). PocShieldGuard rebuilds the policy's masked logits exactly as M81's ShieldGuard, keeps its
    fail-closed argmax check, asks the layer for a proposal and hands it to tti_shield.shield_action(x, masked logits,
    proposal, h* = 30) -- the exact call ShieldGuard makes with the policy action. With the layer off ('armoff') it was
    checked equal to ShieldGuard in M130 and is re-checked here (step 0).
  * task / marks / out dir / child path / job names, seeds (lane A block 157000-157999), identity (48600 / 42152 only,
    brief), budget lines, and the brief's M133 thresholds (CP1_PASS / CP1_UNAMB / FALSIFY_PICK / CP2_*); the seed scan
    (M130's rule; own dirs 'm133_' skipped).
  * step 0 (`checks`) = M130's checks unchanged, then M133's additions on the same files: per ARM pipeline, 0 decisions
    whose layer proposal changes the vertical component or the focus flag of the policy action (from the committed
    shield / layer rows), and replay digest_equal.
REF = the M81 SHIELD stack exactly (m81_tti_shield.ShieldGuard, h* 30; E28r children, sha-gated on M63's SHA256SUMS).
ARM = REF + intercept layer. Skills none, Bombs 0. Meter = pinned pickup_meter.py dfb37ae8... on both arms.
Seeds: CP1 val 157000-157015 x 3 lineages x 2 arms (96 episodes); ARM pipelines 157990 / 157991 / 157992 (48500 /
  48600 / 48700); dev 42152-42167 only for the step-0 identity / layer-off episodes (48600 / 42152, recomputing the
  committed M81 CP3 file) and CP2 (code-gated on a committed unambiguous M133 CP1).
CRITERIA (brief 2026-12-14-d, M133, verbatim; share = pickups / (pickups + lost), pooled):
  CP1 (val, both arms, S1 Easy 20k, 48 per arm): PASS iff ARM pickups >= 1.05 x REF AND share >= REF + 0.04 AND clears
    >= REF - 1 AND deaths <= REF + 4 AND Bombs 0. Unambiguous (self-continue) iff pickups >= 1.08 x AND share >= REF +
    0.06 AND clears >= REF AND deaths <= REF + 2. FALSIFIED iff pickups < 1.02 x REF OR clears <= REF - 4 (final). Else
    stop and wake the supervisor.
  CP2 (dev 42152-42167 x 3, both arms; REF must reproduce the committed M81 CP3 dev clears / deaths per episode, fail
    closed): SUPPORTED iff ARM pickups >= 1.05 x REF pooled AND ARM > REF on 3/3 lineages AND share >= REF + 0.04 AND
    ARM clears >= 47/48 AND deaths <= REF + 4 AND Bombs 0 AND every ARM clear genuine AND the lowest-seed ARM clear
    replays digest-equal. FALSIFIED iff pickups < 1.02 x OR clears <= 44/48; else INDETERMINATE.
BUDGET: <= 2.0M decisions, hard stop 2.4M; checks <= 200,000; CP1 3 jobs x 641,000 (32 eps worst 640,480).
Modes: M130's (episode / replay children, checks, m133-cp1 / m133-cp2 runner entries, collect, replay-cp2,
  recompute) + seed-scan.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
M130_SHA = '1db53a91819c5bbe08e59ea5c176a95b78dca22c2ebb440ef124c0c15f43c0ed'


def _sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


if _sha256(HERE / 'm130_poc_layer.py') != M130_SHA:
    raise SystemExit('m130_poc_layer.py differs from the pinned M130 driver (sha256)')
import m130_poc_layer as m130  # noqa: E402  (pinned)
import intercept_layer  # noqa: E402  (pure)

TASK_ID, PREREG_MARK, CP1_MARK = 'M133', 'M133 preregistration', 'M133 CP1'
OUT_DIR = HERE / 'evidence' / 'm133_intercept_layer_20261214'
VAL = list(range(157000, 157016))
PIPE = {48500: 157990, 48600: 157991, 48700: 157992}
IDENTITY = [(48600, 42152)]
LAYEROFF = (48600, 42152)
BLOCK = (157000, 157999)
USED = [(104000, 109999), (120000, 149999), (150000, 156999), (160000, 169999), (42152, 42167), (43000, 43099)]
TEXT_NOT_SEED = {}
TEXT_IN_SHA = {}
CHECKS_LIMIT = 200_000
BUDGET, HARD_STOP = 2_000_000, 2_400_000
JOBS = {'cp1': 'm133-cp1-20261214', 'cp2': 'm133-cp2-20261214'}
CP1_PASS = {'pick': Fraction(105, 100), 'share': Fraction(4, 100), 'clear_slack': 1, 'death_slack': 4}
CP1_UNAMB = {'pick': Fraction(108, 100), 'share': Fraction(6, 100), 'clear_slack': 0, 'death_slack': 2}
FALSIFY_PICK, FALSIFY_CLEAR_DROP = Fraction(102, 100), 4
CP2_PICK, CP2_SHARE, CP2_MIN_CLEARS, CP2_DEATH_SLACK, CP2_FALSIFY_CLEARS = (Fraction(105, 100), Fraction(4, 100), 47, 4,
                                                                            44)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_ORIG_CHECKS = m130.cmd_checks


class InterceptShieldGuard(m130.PocShieldGuard):
    """M130's PocShieldGuard with the M133 gate (intercept_layer.select_target); the layer module is rebound below."""

    def __init__(self, cap, h, layer=True, gate_fn=None):
        super().__init__(cap, h, layer=layer, gate_fn=intercept_layer.select_target if gate_fn is None else gate_fn)


def seed_scan(block=BLOCK):
    """M130's scan rule on the M133 block (own dirs 'm133_' / 'm133-' and M133 events skipped)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m133_')
    rv, rf = m72.evidence_seed_values(root=m130.RESULTS, skip_prefix='m133-')
    evs = [e for e in m130._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, excused = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        for x in re.findall(pat, json.dumps(body)):
            if lo <= int(x) <= hi:
                key = TEXT_NOT_SEED.get((e['event_id'], int(x)))
                hk = TEXT_IN_SHA.get((e['event_id'], int(x)))
                hv = str((e.get('metrics') or {}).get(hk, '')) if hk else ''
                if key is not None and (e.get('metrics') or {}).get(key) == int(x):
                    excused.append([e['event_id'], int(x), f'metrics.{key}'])
                elif hk and re.fullmatch(r'[0-9a-f]{64}', hv) and x in hv:
                    excused.append([e['event_id'], int(x), f'inside sha256 metrics.{hk}'])
                else:
                    txt.append((e['event_id'], int(x)))
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'ledger_text_not_seed': excused,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_a': m130.LANE_A[0] <= lo and hi <= m130.LANE_A[1],
            'free': not hits and not lh and not txt and not uo and m130.LANE_A[0] <= lo and hi <= m130.LANE_A[1]}


def vertical_changes(shield_rows, layer_rows):
    """Decisions whose layer proposal changes the policy action's vertical component or focus flag (must be 0)."""
    n = 0
    for s, r in zip(shield_rows, layer_rows):
        move, prop = int(s[0]), int(r[1])
        if intercept_layer.DIRECTIONS[move % 9][1] != intercept_layer.DIRECTIONS[prop % 9][1] or \
                (move >= 9) != (prop >= 9):
            n += 1
    return n


def cmd_checks(a):
    """M130's step 0 unchanged (pins, models, M81 manifests, seed scan, REF identity, layer-off == REF, ARM pipelines +
    replays, meter consistency), then M133's additions on the committed rows: 0 layer-made vertical / focus changes per
    pipeline and replay digest_equal."""
    rc = _ORIG_CHECKS(a)
    out = pathlib.Path(a.out_dir) / 'checks'
    res = json.loads((out / 'checks.json').read_text())
    if 'pipelines' not in res:
        return rc
    extra = {}
    for p, s in PIPE.items():
        prefix = m130._ep_prefix(out / 'pipeline', 'arm', m130.cand_of(p), s)
        sh = m130.read_gz(f'{prefix}.shield.jsonl.gz')
        ly = m130.read_gz(f'{prefix}.layer.jsonl.gz')
        extra[f'{p}/{s}'] = {'layer_vertical_or_focus_changes': vertical_changes(sh, ly),
                             'replay_digest_equal': bool(res['replays'][f'{p}/{s}'].get('digest_equal'))}
    res['m130_checks_pass'] = res['pass']
    res['m133_pipeline_extra'] = extra
    res['intercept_layer_sha256'] = _sha256(HERE / 'intercept_layer.py')
    res['m133_driver_sha256'] = _sha256(pathlib.Path(__file__))
    res['pass'] = bool(res['pass'] and all(v['layer_vertical_or_focus_changes'] == 0 and v['replay_digest_equal']
                                           for v in extra.values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'm133_pipeline_extra': extra}))
    return 0 if res['pass'] else 1


def bind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, VAL=list(VAL),
                     PIPE=dict(PIPE), IDENTITY=list(IDENTITY), LAYEROFF=LAYEROFF, BLOCK=BLOCK, USED=list(USED),
                     TEXT_NOT_SEED=dict(TEXT_NOT_SEED), TEXT_IN_SHA=dict(TEXT_IN_SHA), CHECKS_LIMIT=CHECKS_LIMIT,
                     BUDGET=BUDGET, HARD_STOP=HARD_STOP, JOBS=dict(JOBS), CP1_PASS=dict(CP1_PASS),
                     CP1_UNAMB=dict(CP1_UNAMB), FALSIFY_PICK=FALSIFY_PICK, FALSIFY_CLEAR_DROP=FALSIFY_CLEAR_DROP,
                     CP2_PICK=CP2_PICK, CP2_SHARE=CP2_SHARE, CP2_MIN_CLEARS=CP2_MIN_CLEARS,
                     CP2_DEATH_SLACK=CP2_DEATH_SLACK, CP2_FALSIFY_CLEARS=CP2_FALSIFY_CLEARS, ME=list(ME),
                     poc_layer=intercept_layer, PocShieldGuard=InterceptShieldGuard, seed_scan=seed_scan,
                     cmd_checks=cmd_checks).items():
        setattr(m130, k, v)
    return m130


bind()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('m133-cp1', 'm133-cp2'):          # M130's runner modes under M133's names
        argv[0] = 'm130-' + argv[0].split('-')[1]
    if argv and argv[0] == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return m130.main(argv)


if __name__ == '__main__':
    sys.exit(main())
