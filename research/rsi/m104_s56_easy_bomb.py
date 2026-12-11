#!/usr/bin/env python3
"""M104 (lane B): Stage 5 + Stage 6 Easy first-capability probe with the fixed M98 Bomb rule -- no training.

Brief claude/taisei-rsi-worker-brief-20261211-b.md task M104 (rank 3, lane B, after M102; supervisor Cycle 64; same
design as M103 with stages 5 and 6). H104: the COMBO + Bomb rule agent clears stages it has never trained on (Stage 5,
Stage 6; Easy). One result per stage (M104-S5, M104-S6).

THIN WRAPPER, no new episode code and no copy of the rule:
  * BOMB episodes = the pinned M98 driver's episode child (m98_shield_bomb.py f40ef906...; M93's pinned child
    3e2b8383... + M97's read-only observer dfb0df97... + tti_shield_bomb.py c3c14a5b... Bomb env + BombGuard(ExtGuard
    h 30, fallback on)); base COMBO = M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated) + S30F; Bomb iff
    shield reason 'fallback' AND predicted first hit t <= 10 AND stock > 0 AND no Bomb active. Only module constants
    are rebound (task, out dir, child path, stage, Easy, group, seeds, checkpoint dir, seed gate) -- the M99 / M100 /
    M102 binding pattern.
  * NONE episodes (report-only reference; policy alone, no shield, no Bombs) = the pinned m89_hard_probe.py child
    (8235d43c...) with its stage / difficulty / seed constants rebound, M97's observer underneath (the M101 pattern).
  * Stage observer (new, read-only, fail closed): a TaiseiEnv subclass that records the native stage_id at reset and at
    every observed snapshot and raises if it is not the configured stage. It is slotted in by rebinding
    m97.make_obs_class inside the child process (the pinned file is not edited), so it sits directly under M97's
    observer in BOMB, NONE and replay children.
Stage 5 / Stage 6, Easy (1), Reimu A, deterministic, 20k cap; value20 = 20,000 if cleared else alive frames (QA-15).
Genuine clear = m98.genuine (M97's checks; difficulty values == [1]; 'no_bombs' waived for BOMB only) AND stage
  values == [stage] at reset and every step AND M97 observer final stage_id == stage.

Seeds (lane B; block 125700-125899 scanned in step 0): CP1 val Stage 5 125700-125707, Stage 6 125800-125807 (x 3
  lineages); pipelines 125790 (S5) / 125890 (S6) (step 0, not counted); CP2 dev 42152-42167 x 3 lineages, BOMB only,
  per passing stage. No sealed seed.
Step 0 per stage (before the preregistration; a stage whose step 0 fails is dropped, with the reason written): stage
  accepted; stage observer reports the stage at reset and every step for BOMB and NONE on the pipeline seed (lineage
  48500); a stage clear reads WON / stage_clear 1 natively on the pipeline seed or, if none clears, the flags are
  present and read 0 (disclosed); BOMB pipeline replays digest-equal (fresh process, open loop).
CP1 per stage (runners, one job per lineage, both stages; BOMB episodes first, then NONE, cut first): PASS iff BOMB
  >= 1/24 genuine clears; >= 2/24 unambiguous (self-continue into CP2); exactly 1/24 borderline (stop, wake the
  supervisor).
CP2 per passing stage (dev 42152-42167, BOMB 48; only after a succeeded CP1 measurement event for that stage with
  cp1_pass and cp1_unambiguous true): SUPPORTED per stage iff dev >= 3/48 genuine AND the lowest-seed dev clear (ties:
  lowest lineage) replays digest-equal. FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 20k mean < 1.20 x NONE CP1 20k
  mean. Else INDETERMINATE.
Budget: <= 3.0M expected, hard stop 3.5M: step 0 <= 130,000; CP1 3 jobs x 650,000 (32 x 20,015 = 640,480 worst; NONE
  queued last); CP2 3 jobs x 330,000 per passing stage, launched only if decisions so far + its worst + 25,000 per
  replay <= 3,500,000.

Modes: episode / replay (children), step0, m104-cp1 / m104-cp2 (runner entries), collect, recompute, seed-scan.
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
import m89_hard_probe as m89  # noqa: E402  (pinned below)
import m97_s3_clear_confirm as m97  # noqa: E402  (pinned below)

M98_SHA = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'
TSB_SHA = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'
M97_SHA = 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'
M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
M89_SHA = '8235d43cd9c731927272ebb2b859fe6d150d2c4c82da9eb2756e9ff558b913bd'
TASK_ID, PREREG_MARK = 'M104', 'M104 preregistration'
OUT_DIR = HERE / 'evidence' / 'm104_s56_easy_bomb_20261211'
RESULTS = HERE / 'fanout' / 'results'
EASY, NONE = 1, 'none'
STAGES = {5: {'group': 's5e', 'val': list(range(125700, 125708)), 'check': 125790},
          6: {'group': 's6e', 'val': list(range(125800, 125808)), 'check': 125890}}
DEV_SEEDS = list(range(42152, 42168))
SCAN_BLOCK = (125700, 125899)
LANE_B = (120000, 129999)
SEALED = set(range(43000, 43100))
CAP, EP_SLACK = 20_000, 15
EP_WORST = CAP + EP_SLACK
STEP0_LIMIT, CP1_JOB_STOP, CP2_JOB_STOP, REPLAY_LIMIT = 130_000, 650_000, 330_000, 25_000
BUDGET, TOTAL_HARD_STOP = 3_000_000, 3_500_000
CP1_MIN, CP1_UNAMBIGUOUS, CP2_MIN = 1, 2, 3
RATIO_FALSIFY = Fraction(120, 100)
JOBS = {'cp1': 'm104-cp1-20261211', 'cp2': 'm104-cp2-20261211'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def check_drivers():
    bad = [f for f, h in (('m98_shield_bomb.py', M98_SHA), ('tti_shield_bomb.py', TSB_SHA),
                          ('m97_s3_clear_confirm.py', M97_SHA), ('m93_shield_sweep.py', M93_SHA),
                          ('m89_hard_probe.py', M89_SHA))
           if m98.sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'pinned files changed: {bad}')


def pins_doc():
    return {'m93_shield_sweep.py': M93_SHA, 'm97_s3_clear_confirm.py': M97_SHA, 'tti_shield_bomb.py': TSB_SHA}


# ------------------------------------------------------------------ stage observer (read-only, fail closed)
def make_stage_obs(base, stage, out_path):
    rec = {'configured_stage': int(stage), 'at_reset': None, 'values': [], 'snapshots': 0}

    class StageObs(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            v = int(self.prev[0].stage_id)
            rec['at_reset'] = v
            if v != int(stage):
                raise RuntimeError(f'simulator reports stage {v}, configured {stage}')
            return out

        def _observe(self, snapshot):
            v = int(snapshot[0].stage_id)
            rec['snapshots'] += 1
            if v not in rec['values']:
                rec['values'].append(v)
            if v != int(stage):
                raise RuntimeError(f'simulator reports stage {v} during the episode, configured {stage}')
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            pathlib.Path(out_path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    return StageObs


def install_stage_obs(stage):
    """Slot the stage observer directly under M97's observer (rebinding m97.make_obs_class in this process only)."""
    orig = m97.make_obs_class

    def make_obs_class(base, out_path):
        sp = str(out_path)[:-len('.m97obs.json')] + '.stage.json' if str(out_path).endswith('.m97obs.json') \
            else f'{out_path}.stage.json'
        return orig(make_stage_obs(base, stage, sp), out_path)
    m97.make_obs_class = make_obs_class


# ------------------------------------------------------------------ ledger gates
def _events():
    return m98._events()


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_unambiguous_pass(stage):
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == f'CP1-S{stage}' \
                and e.get('status') == 'succeeded' and m.get('cp1_pass') is True and m.get('cp1_unambiguous') is True:
            return True
    return False


# ------------------------------------------------------------------ seed gates (tested)
def seed_allowed(a):
    """BOMB (m98 / M93 child) and NONE (m89 child) gate."""
    seed, stage = int(a.seed), int(a.stage)
    if seed in SEALED or a.cand not in m98.CANDS or a.arm not in (m98.BOMB, NONE) or a.identity:
        return False
    if stage not in STAGES or int(a.difficulty) != EASY:
        return False
    if a.check:
        return seed == STAGES[stage]['check'] and not a.dev
    if a.dev:
        return seed in DEV_SEEDS and a.arm == m98.BOMB and prereg_id() is not None and cp1_unambiguous_pass(stage)
    return seed in STAGES[stage]['val'] and prereg_id() is not None


def seed_scan(block=SCAN_BLOCK):
    """M97 / M100 scan rule on M104's block (own dirs and events skipped)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m104_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m104-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    used = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125699),
            (42152, 42167), (43000, 43099), (104000, 109999), (130000, 139999)]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in used if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'used_overlaps': uo,
            'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


def apply(stage=5, cp='cp1'):
    """Rebind module constants of the pinned drivers (none of their code changes)."""
    check_drivers()
    st = STAGES[stage]
    m98.TASK_ID, m98.PREREG_MARK, m98.OUT_DIR, m98.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m98.STAGE, m98.DIFF, m98.GROUP = stage, EASY, st['group']
    m98.SEEDS = list(DEV_SEEDS if cp == 'cp2' else st['val'])
    m98.DEV_SEEDS, m98.CHECK_SEED, m98.SCAN_BLOCKS = list(DEV_SEEDS), st['check'], [SCAN_BLOCK]
    m98.RESULTS, m98.CP = RESULTS, cp
    m98.seed_allowed = seed_allowed
    m98.seed_scan = seed_scan
    m89.TASK_ID, m89.PREREG_MARK, m89.ME, m89.OUT_DIR = TASK_ID, PREREG_MARK, list(ME), OUT_DIR
    m89.STAGE, m89.HARD = stage, EASY
    m89.CP1_SEEDS, m89.CHECK_SEED, m89.DEV_SEEDS = list(st['val']), st['check'], []
    return m98


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(bomb_genuine, bomb_reported, bomb_mean, none_mean):
    ratio = bomb_mean / none_mean if none_mean else None
    return {'cp1_pass': bomb_genuine >= CP1_MIN, 'cp1_unambiguous': bomb_genuine >= CP1_UNAMBIGUOUS,
            'bomb_genuine_clears': bomb_genuine, 'bomb_reported_clears': bomb_reported,
            'bomb_mean_value20': bomb_mean, 'none_mean_value20': none_mean, 'mean_ratio': ratio,
            'falsified': bomb_genuine == 0 and ratio is not None and ratio < RATIO_FALSIFY,
            'thresholds': {'cp1_min': CP1_MIN, 'unambiguous': CP1_UNAMBIGUOUS, 'ratio_falsify': RATIO_FALSIFY}}


def final_rule(cp1, dev_genuine=None, replay_ok=False):
    if cp1['falsified']:
        return 'FALSIFIED'
    if dev_genuine is not None and dev_genuine >= CP2_MIN and replay_ok:
        return 'SUPPORTED'
    return 'INDETERMINATE'


def cp2_launch_ok(used_so_far, n_stages):
    return used_so_far + n_stages * (3 * CP2_JOB_STOP + REPLAY_LIMIT) <= TOTAL_HARD_STOP


def stage_ok(stage_rec, obs, stage):
    return bool(stage_rec and stage_rec['at_reset'] == stage and stage_rec['values'] == [stage]
                and stage_rec['snapshots'] > 0 and obs.get('final', {}).get('stage_id') == stage)


def specs(cp, p, stages=(5, 6)):
    cand = f'm75_arm_of_{p}'
    s = []
    if cp == 'cp1':
        for arm in (m98.BOMB, NONE):                           # NONE (report-only) queued last, cut first
            for st in stages:
                s += [(STAGES[st]['group'], cand, st, EASY, x, arm, False) for x in STAGES[st]['val']]
        return s
    for st in stages:
        s += [(STAGES[st]['group'], cand, st, EASY, x, m98.BOMB, True) for x in DEV_SEEDS]
    return s


# ------------------------------------------------------------------ children
def _episode_ns(argv):
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        ap.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        ap.add_argument(f'--{k}', action='store_true')
    return ap.parse_args(argv)


def cmd_episode(argv):
    a = _episode_ns(argv[1:])
    if a.stage not in STAGES:
        sys.exit('M104: stages 5 and 6 only')
    apply(a.stage, 'cp2' if a.dev else 'cp1')
    install_stage_obs(a.stage)
    if a.arm == NONE:
        if not seed_allowed(a):
            sys.exit('M104 NONE: pipeline seed / CP1 val seeds after the prereg only')
        import m54_stage3_curriculum as m54
        from native_rl import torch_ppo
        m89.check_pins()
        pathlib.Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
        m54._install()
        torch_ppo.TaiseiEnv = m97.make_obs_class(torch_ppo.TaiseiEnv, f'{a.out_prefix}.m97obs.json')
        return m89.cmd_episode(a)
    return m98.cmd_episode(argv)


def cmd_replay(a):
    ep = json.loads(pathlib.Path(f'{a.episode_prefix}.json').read_text())
    apply(int(ep['stage']), 'cp1')
    install_stage_obs(int(ep['stage']))
    return m98.cmd_replay(a)


# ------------------------------------------------------------------ runner
def cmd_runner(a, cp):
    apply(5, cp)
    m93 = m98.bind()
    if prereg_id() is None:
        sys.exit('M104 needs its preregistration in the ledger')
    stages = (5, 6) if cp == 'cp1' else tuple(s for s in (5, 6) if cp1_unambiguous_pass(s))
    if not stages:
        sys.exit('CP2 needs an unambiguous CP1 pass measurement event for a stage')
    p = int(a.parent)
    if p not in m98.PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else len(stages) * CP2_JOB_STOP
    if int(a.hard_stop) > line:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', int(a.hard_stop))
    errs = m93.run_episodes(a, out, bud, specs(cp, p, stages))
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'stages': stages, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collect / compute
def _stage_rec(pre):
    p = pathlib.Path(f'{pre}.stage.json')
    return json.loads(p.read_text()) if p.exists() else None


def genuine(x, stage):
    ok, fails = m98.genuine(x['ep'], x['obs'], x['arm'], EASY)
    if not stage_ok(_stage_rec(x['prefix']), x['obs'], stage):
        fails = sorted(set(fails) | {'stage_values'})
    return not fails, fails


def load_none(out_dir, cp, stage):
    st, eps = STAGES[stage], []
    for c in m98.CANDS:
        for s in st['val']:
            pre = pathlib.Path(out_dir) / cp / st['group'] / c / NONE / str(s)
            if not pathlib.Path(f'{pre}.json').exists():
                return None
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != NONE or e['stage'] != stage \
                    or e['difficulty'] != EASY or e['difficulty_values'] != [EASY]:
                raise RuntimeError(f'integrity failure in {pre}')
            eps.append({'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text()),
                        'arm': NONE, 'cand': c, 'seed': s})
    return eps


def _boss(eps):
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


def _arm(eps, stage):
    """BOMB arm report via m98.arm_report + the stage check on every reported clear."""
    rep, g = m98.arm_report(eps, m98.BOMB, OUT_DIR)
    st_fail = {f"{x['cand']}/{x['seed']}": 'stage_values' for x in eps if x['ep']['report'].get('cleared')
               and not stage_ok(_stage_rec(x['prefix']), x['obs'], stage)}
    g = {k: (ok and f'{k[0]}/{k[1]}' not in st_fail, f) for k, (ok, f) in g.items()}
    rep['genuine_clears'] = sum(1 for ok, _ in g.values() if ok)
    rep['stage_check_failures'] = st_fail
    rep['all_episodes_stage_ok'] = all(stage_ok(_stage_rec(x['prefix']), x['obs'], stage) for x in eps)
    rep['boss_first_active_frames'] = sorted({x['obs'].get('boss_first_active_frame') for x in eps},
                                             key=lambda v: (v is None, v))[:5]
    rep['boss_max_phase_index'] = max(int(x['obs'].get('boss_max_phase_index', -1)) for x in eps)
    return rep, g


def cp1_compute(out_dir=OUT_DIR, stage=5):
    apply(stage, 'cp1')
    eb = m98.load_episodes(out_dir, cp='cp1', seeds=STAGES[stage]['val'], arms=(m98.BOMB,))
    if eb is None:
        return {'verdict': 'INCOMPLETE'}
    rb, gb = _arm(eb, stage)
    en = load_none(out_dir, 'cp1', stage)
    rn = None
    if en is not None:
        gn = [genuine(x, stage) for x in en if x['ep']['report'].get('cleared')]
        rn = {'episodes': len(en), 'genuine_clears': sum(1 for ok, _ in gn if ok),
              'reported_clears': sum(1 for x in en if x['ep']['report'].get('cleared')),
              'mean_value20': m98._mean(x['ep']['value20'] for x in en),
              'deaths': sum(int(x['ep']['report']['deaths']) for x in en),
              'native_bombs_used': sum(int(x['ep']['report'].get('bombs_used', 0)) for x in en),
              'all_episodes_stage_ok': all(stage_ok(_stage_rec(x['prefix']), x['obs'], stage) for x in en),
              'per_lineage_mean_value20': {str(m98.lineage_of(c)): m98._mean(x['ep']['value20'] for x in en
                                                                             if x['cand'] == c) for c in m98.CANDS}}
        if rn['native_bombs_used']:
            raise RuntimeError('NONE used a Bomb (integrity, fail closed)')
    rule = cp1_rule(rb['genuine_clears'], rb['reported_clears'], rb['mean_value20'],
                    rn['mean_value20'] if rn else None)
    return {'stage': stage, 'rule': rule, 'bomb': rb, 'none_report_only': rn, 'death_steps_bomb': {
        f"{x['cand']}/{x['seed']}": [d['step'] for d in x['bomb']['life_losses']] for x in eb},
        'boss_at_death_bomb': _boss(eb),
        'lowest_bomb_clear': m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in gb.items()]),
        'decisions': _charged(out_dir, 'cp1')}


def cp2_compute(out_dir=OUT_DIR, stage=5):
    c1 = cp1_compute(out_dir, stage)
    if 'rule' not in c1:
        return {'verdict': 'INCOMPLETE'}
    apply(stage, 'cp2')
    eps = m98.load_episodes(out_dir, cp='cp2', seeds=DEV_SEEDS, arms=(m98.BOMB,))
    if eps is None:
        return {'verdict': final_rule(c1['rule']) if c1['rule']['falsified'] else 'INCOMPLETE', 'cp1_rule': c1['rule']}
    rep, g = _arm(eps, stage)
    low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g.items()])
    rp = pathlib.Path(out_dir) / f'replay_s{stage}' / 'replay.json'
    rj = json.loads(rp.read_text()) if rp.exists() else None
    replay_ok = bool(rj and rj.get('pass') and low is not None and rj.get('arm') == m98.BOMB
                     and [int(rj['seed']), m98.lineage_of(rj['cand'])] == low)
    return {'stage': stage, 'verdict': final_rule(c1['rule'], rep['genuine_clears'], replay_ok),
            'rule': {'cp1': c1['rule'], 'dev_bomb_genuine': rep['genuine_clears'],
                     'dev_bomb_reported': rep['reported_clears'], 'lowest_dev_clear': low, 'replay_ok': replay_ok,
                     'cp2_min': CP2_MIN},
            'bomb': rep, 'replay': rj, 'boss_at_death_bomb': _boss(eps), 'decisions': _charged(out_dir, 'cp2')}


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; for CP2 replay the lowest-seed genuine dev
    clear per stage locally (fresh process); write <cp>.json."""
    apply(5, a.cp)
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
    res, rdec = {'runners': runners}, 0
    for stage in (5, 6):
        if a.cp == 'cp2':
            apply(stage, 'cp2')
            eps = m98.load_episodes(a.out_dir, cp='cp2', seeds=DEV_SEEDS, arms=(m98.BOMB,))
            if eps is None:
                continue
            g = {(x['cand'], x['seed']): genuine(x, stage) for x in eps if x['ep']['report'].get('cleared')}
            low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g.items()])
            rd = pathlib.Path(a.out_dir) / f'replay_s{stage}'
            if low is not None and not (rd / 'replay.json').exists():
                pre = out / STAGES[stage]['group'] / f'm75_arm_of_{low[1]}' / m98.BOMB / str(low[0])
                rd.mkdir(parents=True, exist_ok=True)
                rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                                       '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')],
                                 str(rd / 'replay.log'))
                if rc != 0:
                    sys.exit(f'replay child rc {rc}')
                (rd / 'replay.log').unlink(missing_ok=True)
            if (rd / 'replay.json').exists():
                rdec += json.loads((rd / 'replay.json').read_text())['steps']
            res[f's{stage}'] = cp2_compute(a.out_dir, stage)
        else:
            res[f's{stage}'] = cp1_compute(a.out_dir, stage)
    res['replay_decisions'] = rdec
    res['decisions'] = _charged(a.out_dir, a.cp)
    (pathlib.Path(a.out_dir) / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    for k in ('s5', 's6'):
        if k in res:
            print(k, json.dumps({'verdict': res[k].get('verdict'), 'rule': res[k].get('rule')}, default=str))
    print(json.dumps({'decisions': res['decisions'], 'replay_decisions': rdec, 'runners': runners}, default=str))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    apply(5, 'cp1')
    m93 = m98.bind()
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': m98.pins(), 'pinned_m98_sha256': M98_SHA, 'pinned_m89_sha256': M89_SHA, 'seed_scan': seed_scan(),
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
    jobs = []
    for st, cfg in STAGES.items():
        for arm in (m98.BOMB, NONE):
            p = out / f's{st}' / arm / str(cfg['check'])
            jobs.append(lambda st=st, arm=arm, p=p, s=cfg['check']: run(
                f's{st}_{arm}', m93.episode_cmd(a, m98.CANDS[0], st, EASY, s, arm, p, check=True), p))
    errs = m93.pool_run(jobs, a.nproc)
    for st, cfg in STAGES.items():
        bp = out / f's{st}' / m98.BOMB / str(cfg['check'])
        if pathlib.Path(f'{bp}.json').exists():
            errs += m93.pool_run([lambda bp=bp, st=st: run(
                f's{st}_replay', ME + ['replay', *lib, '--episode-prefix', str(bp), '--out-prefix',
                                       str(out / f's{st}' / 'replay')], out / f's{st}' / 'replay', REPLAY_LIMIT)], 1)
    per = {}
    for st, cfg in STAGES.items():
        r = {}
        for arm in (m98.BOMB, NONE):
            p = out / f's{st}' / arm / str(cfg['check'])
            if not pathlib.Path(f'{p}.json').exists():
                r[arm] = {'error': 'missing'}
                continue
            e = json.loads(pathlib.Path(f'{p}.json').read_text())
            o = json.loads(pathlib.Path(f'{p}.m97obs.json').read_text())
            srec = _stage_rec(p)
            fin = o.get('final') or {}
            r[arm] = {'decisions': e['decisions'], 'cleared': e['report'].get('cleared'),
                      'deaths': e['report']['deaths'], 'frames': e['report']['frames'],
                      'difficulty_values': e['difficulty_values'], 'stage_record': srec,
                      'stage_ok': stage_ok(srec, o, st), 'native_final': fin,
                      'boss_first_active_frame': o.get('boss_first_active_frame'),
                      'boss_max_phase_index': o.get('boss_max_phase_index'),
                      'flags_present': all(k in fin for k in ('episode_status', 'stage_clear', 'game_over')),
                      'bombs_used': e['report'].get('bombs_used')}
            if arm == m98.BOMB:
                b = json.loads(pathlib.Path(f'{p}.bomb.json').read_text())
                conf = [x for x in b['bombs'] if x['bombs_used_delta'] > 0]
                r[arm].update(requests=len(b['requests']), confirmed_bombs=len(conf), fallbacks=e['fallbacks'],
                              guard_rows=e['guard_rows'],
                              bombs_consistent=int(e['report'].get('bombs_used', 0)) == len(conf)
                              == int(fin.get('bombs_used', -1)))
            if e['report'].get('cleared'):
                r[arm]['genuine'] = genuine({'ep': e, 'obs': o, 'arm': arm, 'prefix': p}, st)
                r[arm]['clear_flags_ok'] = fin.get('episode_status') == m97.STATUS_WON and fin.get('stage_clear') == 1
            else:
                r[arm]['clear_flags_ok'] = r[arm]['flags_present'] and fin.get('stage_clear') == 0 \
                    and fin.get('episode_status') != m97.STATUS_WON
        rp = out / f's{st}' / 'replay.json'
        r['replay'] = json.loads(rp.read_text()) if rp.exists() else None
        r['pass'] = bool(all(isinstance(r.get(arm), dict) and r[arm].get('stage_ok') and r[arm].get('clear_flags_ok')
                             and r[arm].get('difficulty_values') == [EASY] for arm in (m98.BOMB, NONE))
                         and r[m98.BOMB].get('bombs_consistent') and r[m98.BOMB]['guard_rows']['inconsistent'] == 0
                         and r['replay'] and r['replay'].get('pass'))
        per[f's{st}'] = r
    res.update(stages=per, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['pass_common'] = bool(res['models_ok'] and res['seed_scan']['free'])
    res['stages_passing'] = [st for st in STAGES if res['pass_common'] and per[f's{st}']['pass']]
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass_common': res['pass_common'], 'stages_passing': res['stages_passing'],
                      'decisions': res['decisions'], 'errors': errs}, default=str))
    print(json.dumps(per, indent=1, default=str))
    return 0 if res['stages_passing'] else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m104-cp1', CP1_JOB_STOP), ('m104-cp2', 2 * CP2_JOB_STOP)):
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
        return cmd_replay(a)
    if a.mode in ('m104-cp1', 'm104-cp2'):
        if a.mode == 'm104-cp2':
            apply(5, 'cp2')
            n = sum(1 for st in STAGES if cp1_unambiguous_pass(st))
            a.hard_stop = min(int(a.hard_stop), n * CP2_JOB_STOP)
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        apply(5, 'cp1')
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
                old = json.loads(p.read_text())
                for st in (5, 6):
                    if f's{st}' in old:
                        new = json.loads(json.dumps(fn(a.out_dir, st), sort_keys=True, default=str))
                        res[f'{cp}_s{st}_reproduced'] = all(new.get(k) == old[f's{st}'].get(k)
                                                            for k in ('rule', 'verdict'))
        print(json.dumps(res))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
