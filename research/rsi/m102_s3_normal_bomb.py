#!/usr/bin/env python3
"""M102 (lane B): Stage 3 Normal with the fixed M98 Bomb rule -- no training, no tuning.

Brief claude/taisei-rsi-worker-brief-20261211-b.md task M102 (rank 1, lane B; supervisor Cycle 64).
H102: the Bomb rule turns M101's Stage 3 Normal mid-boss deaths into the first Stage 3 Normal clears.

THIN WRAPPER, no new episode code and no copy of the rule:
  * the Bomb rule = research/rsi/tti_shield_bomb.py, pinned by sha256 (TSB_SHA c3c14a5b..., never edited);
  * the driver = research/rsi/m98_shield_bomb.py, pinned by sha256 (M98_SHA f40ef906...), whose episode child, replay
    child, load / arm_report / genuine / lowest_clear code runs unchanged; only its module constants are rebound here
    (task, prereg mark, out dir, child path, Stage 3 / Normal / group 's3n', seeds, pipeline seed, identity episode,
    checkpoint dir) plus its seed gate and seed scan (lane-B block, lane-B rule) -- the binding pattern of M99 / M100.
    Through it: M93's pinned episode child (3e2b8383..., deterministic argmax, wall mask on, TSKILL3 v1, M56 difficulty
    observer fail closed), M97's read-only observer + genuine_clear (pinned dfb0df97...), tti_shield_bomb.make_bomb_env
    and BombGuard(M93 ExtGuard(h 30, fallback on)). m100_s3_bomb.py (648205c6...) is pinned as the reference binding
    (not imported for episodes).
Arms: base COMBO = M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated) + S30F. BOMB = Bomb iff shield reason
  'fallback' AND the fallback action's predicted first hit t <= 10 AND stock > 0 AND no Bomb active (movement = the
  fallback action); CONTROL = S30F unchanged (0 Bombs, fail closed; report-only here).
Stage 3, Normal (2), Reimu A, deterministic, 20k cap; value20 = 20,000 if cleared else alive frames (QA-15).
Genuine clear = m98.genuine (M97's checks; difficulty values == [2] at reset and every step; 'no_bombs' waived for
  the BOMB arm only).

Seeds (lane B; block 125600-125699 scanned before the preregistration): CP1 val 125600-125607 x 3 lineages; pipeline
  125690 (step 0, not counted); CP2 dev 42152-42167 x 3 lineages, BOMB only. No sealed seed.
Step 0 (before the preregistration, fail closed): seed scan of 125600-125699; pins + model gates; identity = the
  committed M100 BOMB episode 48700 / Stage 3 Easy 125001 (Intel runner; one rule Bomb at step 9,424, cleared)
  reproduced exactly through this binding with Stage 3 Easy constants (report, trace, shield rows, Bomb record);
  pipeline 125690 (Normal, lineage 48500, BOMB): Normal [2] reported at reset and every step, >= 1 rule Bomb confirmed
  natively if a fallback with t <= 10 occurs (else disclosed), replay digest-equal (fresh process, open loop).
CP1 (runners, one job per lineage; per seed BOMB then CONTROL): PASS iff BOMB >= 1/24 genuine clears. Unambiguous
  (self-continue into CP2) iff >= 2/24; exactly 1/24 = borderline -> stop, wake the supervisor.
CP2 (dev 42152-42167, BOMB only, 48 episodes; only after a succeeded CP1 measurement event with cp1_pass and
  cp1_unambiguous true): SUPPORTED iff dev >= 3/48 genuine clears AND the lowest-seed dev clear (ties: lowest lineage)
  replays digest-equal.
FALSIFIED iff CP1 0/24 AND BOMB CP1 20k mean < 1.05 x CONTROL CP1 20k mean. Else INDETERMINATE.
Budget: <= 2.0M expected (~1.2M), hard stop 2.5M: step 0 <= 80,000; CP1 3 jobs x 330,000 (16 x 20,015 = 320,240);
  CP2 3 jobs x 330,000 (16 x 20,015), launched only if decisions so far + 3 x 330,000 + 25,000 (replay) <= 2,500,000.

Modes: episode / replay (children), step0, m102-cp1 / m102-cp2 (runner entries, one lineage per job), collect,
compute, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import m98_shield_bomb as m98  # noqa: E402  (pinned below)

M98_SHA = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'   # @ 1229f79f (lane A)
TSB_SHA = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'   # tti_shield_bomb.py @ 1229f79f
M100_SHA = '648205c6fac23381c34329753e78e918db0e095269a281ef78eeeb828b2a2afc'  # m100_s3_bomb.py @ 31a3a93a
M97_SHA = 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'
M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
TASK_ID, PREREG_MARK = 'M102', 'M102 preregistration'
OUT_DIR = HERE / 'evidence' / 'm102_s3_normal_bomb_20261211'
RESULTS = HERE / 'fanout' / 'results'
STAGE, EASY, NORMAL, GROUP = 3, 1, 2, 's3n'
VAL_SEEDS = list(range(125600, 125608))
DEV_SEEDS = list(range(42152, 42168))
CHECK_SEED = 125690
SCAN_BLOCK = (125600, 125699)
LANE_B = (120000, 129999)
SEALED = set(range(43000, 43100))
# identity: M100's committed BOMB Stage 3 Easy episode, Intel runner, lineage 48700, seed 125001 (one rule Bomb)
IDENTITY_REF = HERE / 'evidence' / 'm100_s3_bomb_20261211' / 'final' / 's3e' / 'm75_arm_of_48700' / 'bomb' / '125001'
IDENTITY = ('m75_arm_of_48700', 3, EASY, 125001)
CAP, EP_SLACK = 20_000, 15
EP_WORST = CAP + EP_SLACK
STEP0_LIMIT, JOB_HARD_STOP, REPLAY_LIMIT = 80_000, 330_000, 25_000
BUDGET, TOTAL_HARD_STOP = 2_000_000, 2_500_000
CP1_MIN, CP1_UNAMBIGUOUS, CP2_MIN = 1, 2, 3
RATIO_FALSIFY = Fraction(105, 100)
JOBS = {'cp1': 'm102-cp1-20261211', 'cp2': 'm102-cp2-20261211'}
REFERENCE = {'m101_cp1_combo_s30_no_bombs': {'genuine_clears_of_24': 0, 'mean_value20': '6013.58'},
             'm101_cp1_none': {'genuine_clears_of_24': 0, 'mean_value20': '4248.00'}}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def check_drivers():
    bad = [f for f, h in (('m98_shield_bomb.py', M98_SHA), ('tti_shield_bomb.py', TSB_SHA),
                          ('m97_s3_clear_confirm.py', M97_SHA), ('m93_shield_sweep.py', M93_SHA),
                          ('m100_s3_bomb.py', M100_SHA))
           if m98.sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'pinned files changed: {bad}')


def pins_doc():
    return {'m93_shield_sweep.py': M93_SHA, 'm97_s3_clear_confirm.py': M97_SHA, 'tti_shield_bomb.py': TSB_SHA}


# ------------------------------------------------------------------ ledger gates
def _events():
    return m98._events()


def cp1_unambiguous_pass():
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded' and m.get('cp1_pass') is True and m.get('cp1_unambiguous') is True:
            return True
    return False


# ------------------------------------------------------------------ seed gate (tested)
def seed_allowed(a):
    seed = int(a.seed)
    if seed in SEALED or a.arm not in m98.ARMS or a.cand not in m98.CANDS:
        return False
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and a.arm == m98.BOMB \
            and not a.dev and not a.check
    if (int(a.stage), int(a.difficulty)) != (STAGE, NORMAL):
        return False
    if a.check:
        return seed == CHECK_SEED and not a.dev
    if a.dev:
        return seed in DEV_SEEDS and a.arm == m98.BOMB and m98.prereg_id() is not None and cp1_unambiguous_pass()
    return seed in VAL_SEEDS and m98.prereg_id() is not None


def seed_scan(block=SCAN_BLOCK):
    """M97 / M100 scan rule on M102's block: evidence + fan-out result seed-keyed integers (own dirs skipped), ledger
    seed keys and raw 6-digit ledger text (own events skipped), used ranges of other tasks."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m102_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m102-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    used = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125599),
            (42152, 42167), (43000, 43099), (104000, 109999), (130000, 139999)]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in used if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'used_overlaps': uo,
            'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


def apply(cp='cp1'):
    """Rebind module constants of the pinned M98 driver (none of its code changes)."""
    check_drivers()
    m98.TASK_ID, m98.PREREG_MARK, m98.OUT_DIR, m98.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m98.STAGE, m98.DIFF, m98.GROUP = STAGE, NORMAL, GROUP
    m98.SEEDS = list(DEV_SEEDS if cp == 'cp2' else VAL_SEEDS)
    m98.DEV_SEEDS = list(DEV_SEEDS)
    m98.CHECK_SEED, m98.SCAN_BLOCKS = CHECK_SEED, [SCAN_BLOCK]
    m98.IDENTITY, m98.IDENTITY_REF = IDENTITY, IDENTITY_REF
    m98.RESULTS, m98.CP = RESULTS, cp
    m98.seed_allowed = seed_allowed
    m98.seed_scan = seed_scan
    return m98


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(bomb_genuine, bomb_reported, bomb_mean, ctrl_mean):
    ratio = bomb_mean / ctrl_mean if ctrl_mean else None
    return {'cp1_pass': bomb_genuine >= CP1_MIN, 'cp1_unambiguous': bomb_genuine >= CP1_UNAMBIGUOUS,
            'bomb_genuine_clears': bomb_genuine, 'bomb_reported_clears': bomb_reported,
            'bomb_mean_value20': bomb_mean, 'control_mean_value20': ctrl_mean, 'mean_ratio': ratio,
            'falsified': bomb_genuine == 0 and ratio is not None and ratio < RATIO_FALSIFY,
            'thresholds': {'cp1_min': CP1_MIN, 'unambiguous': CP1_UNAMBIGUOUS, 'ratio_falsify': RATIO_FALSIFY}}


def final_rule(cp1, dev_genuine=None, replay_ok=False):
    if cp1['falsified']:
        return 'FALSIFIED'
    if dev_genuine is not None and dev_genuine >= CP2_MIN and replay_ok:
        return 'SUPPORTED'
    return 'INDETERMINATE'


def cp2_launch_ok(used_so_far):
    return used_so_far + 3 * JOB_HARD_STOP + REPLAY_LIMIT <= TOTAL_HARD_STOP


def specs(cp, p):
    cand = f'm75_arm_of_{p}'
    if cp == 'cp1':
        s = []
        for x in VAL_SEEDS:
            s += [(GROUP, cand, STAGE, NORMAL, x, arm, False) for arm in (m98.BOMB, m98.CONTROL)]
        return s
    return [(GROUP, cand, STAGE, NORMAL, x, m98.BOMB, True) for x in DEV_SEEDS]


# ------------------------------------------------------------------ runner
def cmd_runner(a, cp):
    apply(cp)
    m93 = m98.bind()
    if m98.prereg_id() is None:
        sys.exit('M102 needs its preregistration in the ledger')
    if cp == 'cp2' and not cp1_unambiguous_pass():
        sys.exit('CP2 needs an unambiguous CP1 pass measurement event')
    p = int(a.parent)
    if p not in m98.PARENTS:
        sys.exit('unknown lineage')
    if int(a.hard_stop) > JOB_HARD_STOP:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', int(a.hard_stop))
    errs = m93.run_episodes(a, out, bud, specs(cp, p))
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collect / compute
def _deaths(eps):
    return {f"{x['cand']}/{x['seed']}": [d['step'] for d in x['bomb']['life_losses']] for x in eps}


def _boss(eps):
    """Report only: per life loss, the M56 boss row (active, phase index) at the fatal decision."""
    out = {}
    for x in eps:
        pre = x['prefix']
        rows = m98.read_gz(f'{pre}.m56obs.jsonl.gz')
        out[f"{x['cand']}/{x['seed']}"] = [[i, rows[i][0], rows[i][1]] if i < len(rows) else [i, None, None]
                                           for i in m98.life_loss_indices(m98.read_gz(f'{pre}.trace.jsonl.gz'))]
    return out


def _charged(out_dir, cp):
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    return sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None


def cp1_compute(out_dir=OUT_DIR):
    apply('cp1')
    eps = m98.load_episodes(out_dir, cp='cp1', seeds=VAL_SEEDS)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rb, gb = m98.arm_report(eps, m98.BOMB, out_dir)
    rc, _ = m98.arm_report(eps, m98.CONTROL, out_dir)
    if rc['native_bombs_used'] + rc['bomb_requests']:
        raise RuntimeError('CONTROL used a Bomb (integrity, fail closed)')
    rule = cp1_rule(rb['genuine_clears'], rb['reported_clears'], rb['mean_value20'], rc['mean_value20'])
    eb = [x for x in eps if x['arm'] == m98.BOMB]
    return {'rule': rule, 'bomb': rb, 'control_report_only': rc, 'death_steps_bomb': _deaths(eb),
            'boss_at_death_bomb': _boss(eb), 'reference': dict(REFERENCE),
            'lowest_bomb_clear': m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in gb.items()]),
            'decisions': _charged(out_dir, 'cp1')}


def cp2_compute(out_dir=OUT_DIR):
    c1 = cp1_compute(out_dir)
    if 'rule' not in c1:
        return {'verdict': 'INCOMPLETE'}
    apply('cp2')
    eps = m98.load_episodes(out_dir, cp='cp2', seeds=DEV_SEEDS, arms=(m98.BOMB,))
    if eps is None:
        return {'verdict': 'INCOMPLETE', 'cp1_rule': c1['rule']}
    rep, g = m98.arm_report(eps, m98.BOMB, out_dir)
    low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g.items()])
    rp = pathlib.Path(out_dir) / 'replay' / 'replay.json'
    rj = json.loads(rp.read_text()) if rp.exists() else None
    replay_ok = bool(rj and rj.get('pass') and low is not None and rj.get('arm') == m98.BOMB
                     and [int(rj['seed']), m98.lineage_of(rj['cand'])] == low)
    v = final_rule(c1['rule'], rep['genuine_clears'], replay_ok)
    return {'verdict': v, 'rule': {'cp1': c1['rule'], 'dev_bomb_genuine': rep['genuine_clears'],
                                   'dev_bomb_reported': rep['reported_clears'], 'lowest_dev_clear': low,
                                   'replay_ok': replay_ok, 'cp2_min': CP2_MIN},
            'bomb': rep, 'replay': rj, 'death_steps_bomb': _deaths(eps), 'boss_at_death_bomb': _boss(eps),
            'decisions': _charged(out_dir, 'cp2')}


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked) into OUT_DIR/<cp>; for CP2 replay the lowest-seed genuine
    dev clear locally (fresh process); write <cp>.json."""
    apply(a.cp)
    m93 = m98.bind()
    res_root = pathlib.Path(a.results_dir) / JOBS[a.cp]
    out = pathlib.Path(a.out_dir) / a.cp
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if m98.sha256(d / rel) != hsh:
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
        eps = m98.load_episodes(a.out_dir, cp='cp2', seeds=DEV_SEEDS, arms=(m98.BOMB,))
        if eps is None:
            sys.exit('incomplete CP2 outputs')
        g = {(x['cand'], x['seed']): m98.genuine(x['ep'], x['obs'], m98.BOMB, NORMAL) for x in eps
             if x['ep']['report'].get('cleared')}
        low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g.items()])
        rd = pathlib.Path(a.out_dir) / 'replay'
        if low is not None and not (rd / 'replay.json').exists():
            pre = out / GROUP / f'm75_arm_of_{low[1]}' / m98.BOMB / str(low[0])
            rd.mkdir(parents=True, exist_ok=True)
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                                   '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')],
                             str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = json.loads((rd / 'replay.json').read_text())['steps'] if (rd / 'replay.json').exists() else 0
    res = cp1_compute(a.out_dir) if a.cp == 'cp1' else cp2_compute(a.out_dir)
    res.update(runners=runners, replay_decisions=rdec)
    (pathlib.Path(a.out_dir) / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res.get('rule'), default=str, indent=1))
    print(json.dumps({'verdict': res.get('verdict'), 'decisions': res.get('decisions'), 'replay_decisions': rdec,
                      'runners': runners}, default=str))
    return 0


# ------------------------------------------------------------------ step 0 (before the preregistration)
def cmd_step0(a):
    """Fail closed: pins, models, seed scan; identity (BOMB, Stage 3 Easy, M100 48700 / 125001) through this binding;
    pipeline 125690 (BOMB, Normal, 48500) + its open-loop replay."""
    apply('cp1')
    m93 = m98.bind()
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': m98.pins(), 'pinned_m98_sha256': M98_SHA, 'pinned_m100_sha256': M100_SHA,
           'seed_scan': seed_scan(),
           'source_sha256': {f: m98.sha256(ROOT / 'my_test' / 'native_rl' / f) for f in ('taisei_ffi.py', 'env.py',
                                                                                        'torch_ppo.py')},
           'models': {c: {'sha256': m98.sha256(m93.model_path(c)), 'committed': m93.committed_model_sha(c)}
                      for c in m98.CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix, worst=EP_WORST):
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            raise RuntimeError(f'step 0 hard stop at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        j = pathlib.Path(f'{prefix}.json')
        d = json.loads(j.read_text()) if rc == 0 and j.exists() else {}
        bud.settle(key, d.get('decisions') or d.get('steps') or worst, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    cand, st, diff, seed = IDENTITY
    ip, bp = out / 'identity' / str(seed), out / 'pipeline' / str(CHECK_SEED)
    errs = m93.pool_run([
        lambda: run('identity', m93.episode_cmd(a, cand, st, diff, seed, m98.BOMB, ip, identity=True), ip),
        lambda: run('pipeline', m93.episode_cmd(a, m98.CANDS[0], STAGE, NORMAL, CHECK_SEED, m98.BOMB, bp,
                                                check=True), bp)], a.nproc)
    if not errs:
        errs += m93.pool_run([lambda: run('replay', ME + ['replay', *lib, '--episode-prefix', str(bp),
                                                          '--out-prefix', str(out / 'replay_pipeline')],
                                          out / 'replay_pipeline', REPLAY_LIMIT)], 1)
    ident = {'error': 'missing'}
    if pathlib.Path(f'{ip}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{ip}.json').read_text()), \
            json.loads(pathlib.Path(f'{IDENTITY_REF}.json').read_text())
        mb, tb = json.loads(pathlib.Path(f'{ip}.bomb.json').read_text()), \
            json.loads(pathlib.Path(f'{IDENTITY_REF}.bomb.json').read_text())
        ident = {'reference': str(IDENTITY_REF.relative_to(HERE)),
                 'report_identical': mine['report'] == theirs['report'],
                 'trace_identical': m98.read_gz(f'{ip}.trace.jsonl.gz') == m98.read_gz(f'{IDENTITY_REF}.trace.jsonl.gz'),
                 'shield_identical': m98.read_gz(f'{ip}.shield.jsonl.gz') ==
                 m98.read_gz(f'{IDENTITY_REF}.shield.jsonl.gz'),
                 'bomb_record_identical': mb == tb, 'decisions': mine['decisions'],
                 'digest': mine['report'].get('digest'), 'bomb_steps': mb['bomb_steps'],
                 'cleared': mine['report'].get('cleared')}
        ident['pass'] = all(ident[k] for k in ('report_identical', 'trace_identical', 'shield_identical',
                                               'bomb_record_identical'))
    pipe = {}
    if pathlib.Path(f'{bp}.json').exists():
        e = json.loads(pathlib.Path(f'{bp}.json').read_text())
        b = json.loads(pathlib.Path(f'{bp}.bomb.json').read_text())
        o = json.loads(pathlib.Path(f'{bp}.m97obs.json').read_text())
        rows = m98.read_gz(f'{bp}.shield.jsonl.gz')
        fb10 = sum(1 for r in rows if int(r[5]) and r[4] is not None and int(r[4]) <= m98.tsb.T_BOMB)
        conf = [x for x in b['bombs'] if x['bombs_used_delta'] > 0]
        pipe = {'decisions': e['decisions'], 'cleared': e['report'].get('cleared'), 'deaths': e['report']['deaths'],
                'frames': e['report']['frames'], 'difficulty_values': e['difficulty_values'],
                'observer_final_difficulty': o['final'].get('difficulty'), 'guard_rows': e['guard_rows'],
                'fallbacks': e['fallbacks'], 'fallbacks_t_le_10': fb10, 'requests': b['requests'],
                'bombs': b['bombs'][:10], 'confirmed_bombs': len(conf),
                'report_bombs_used': e['report'].get('bombs_used'),
                'observer_final_bombs_used': o['final']['bombs_used'],
                'bomb_active_alive_frames': b['bomb_active_alive_frames'],
                'invulnerable_alive_frames': b['invulnerable_alive_frames'],
                'observer_invulnerable_unexplained_alive_frames': o['invulnerable_unexplained_alive_frames'],
                'genuine_if_cleared': m98.genuine(e, o, m98.BOMB, NORMAL) if e['report'].get('cleared') else None}
        bombs_ok = (int(e['report'].get('bombs_used', 0)) == len(conf) == o['final']['bombs_used']
                    and all(x['bombs_after'] < x['bombs_before'] for x in conf)
                    and (not conf or b['bomb_active_alive_frames'] > 0))
        # a fallback with t <= 10 at stock > 0 and no Bomb active must yield a request; a request a confirmed Bomb
        pipe['rule_bomb_seen'] = bool(conf)
        pipe['ok'] = bool(e['difficulty_values'] == [NORMAL] and e['guard_rows']['inconsistent'] == 0 and bombs_ok
                          and (conf or not b['requests']) and (conf or fb10 == 0))
    rp = out / 'replay_pipeline.json'
    replay = json.loads(rp.read_text()) if rp.exists() else None
    res.update(identity=ident, pipeline=pipe, replay=replay, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and ident.get('pass') and not errs
                       and pipe.get('ok') and replay and replay.get('pass'))
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'models_ok', 'decisions')}, default=str))
    print(json.dumps({'identity': ident, 'seed_scan_free': res['seed_scan']['free'], 'pipeline': pipe,
                      'replay': replay}, indent=1, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        apply('cp2' if '--dev' in argv else 'cp1')
        return m98.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m102-cp1', 'm102-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP)
    s = sub.add_parser('step0')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    for k in ('library', 'resource-path', 'cp'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        apply('cp2')
        return m98.cmd_replay(a)
    if a.mode in ('m102-cp1', 'm102-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        apply('cp1')
        pf = pathlib.Path(a.out_dir) / m98.PIN_FILE_NAME
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(json.dumps(pins_doc(), indent=1, sort_keys=True) + '\n')
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        res = {}
        for cp, fn in (('cp1', cp1_compute), ('cp2', cp2_compute)):
            p = pathlib.Path(a.out_dir) / f'{cp}.json'
            if p.exists():
                new = json.loads(json.dumps(fn(a.out_dir), sort_keys=True, default=str))
                old = json.loads(p.read_text())
                res[f'{cp}_reproduced'] = all(new.get(k) == old.get(k) for k in ('rule', 'verdict'))
        print(json.dumps(res))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
