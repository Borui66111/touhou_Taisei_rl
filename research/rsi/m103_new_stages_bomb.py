#!/usr/bin/env python3
"""M103 (lane A): Stage 2 + Stage 4 Easy first-capability probe with the M98 Bomb rule -- no training, no tuning.

Brief claude/taisei-rsi-worker-brief-20261211-b.md task M103 (rank 2, lane A; supervisor Cycle 64).
H103: the COMBO + Bomb-rule agent clears stages it has never trained on (Stage 2, Stage 4; Easy).

THIN WRAPPER, constants only:
  * BOMB episodes = m98_shield_bomb.cmd_episode (pinned M98_SHA f40ef906...; its own pins m93 3e2b8383..., m97
    dfb0df97..., tti_shield_bomb c3c14a5b...) with stage / difficulty / seeds / seed gate rebound: COMBO = M75 index-107
    per lineage (sha-gated) + S30F + the fixed M98 rule (Bomb iff shield fallback AND t_new <= 10 AND stock > 0 AND no
    Bomb active); M97's read-only observer and tti_shield_bomb's Bomb env underneath.
  * NONE episodes (report-only) = m89_hard_probe.cmd_episode (pinned M89_SHA 8235d43c...; the policy alone, no shield,
    no Bombs) with stage / difficulty / seeds rebound, M97's observer underneath.
  * One addition, read-only: a stage observer under both (records native stage_id at reset and every observed state;
    fails closed on any other stage) -> <prefix>.stageobs.json.
Difficulty Easy (1); 20k cap; deterministic. Genuine clear = M98's reading of M97's checks (Bombs allowed for BOMB;
difficulty [1]) AND stage values == [stage] AND the M97 observer's final stage_id == stage.

Seeds (lane A, scanned before the preregistration): Stage 2 val 135600-135607, pipeline 135690; Stage 4 val
135700-135707, pipeline 135790; dev 42152-42167 only in CP2 of a stage whose CP1 passed unambiguously.
Step 0 (before the prereg, per stage, pipeline seed, lineage 48500, BOMB): stage accepted and reported at reset and every
step, difficulty [1], a clear reads WON / stage_clear != 0 natively or, if none clears, the flags are present and read
0 (disclosed), replay digest-equal (open loop, movement + Bomb steps). A stage whose step 0 fails is dropped.
CP1 per stage (runners, one job per lineage; BOMB both stages first, then NONE): BOMB 24 + NONE 24.
  Pass iff BOMB genuine clears >= 1 / 24 (>= 2 unambiguous -> CP2 in this session; exactly 1 = borderline -> stop,
  wake the supervisor).
CP2 per unambiguously passing stage: dev 42152-42167, BOMB only, 48 episodes.
SUPPORTED per stage iff dev BOMB genuine clears >= 3 / 48 AND the lowest-seed dev clear (ties: lowest lineage) replays
  digest-equal. FALSIFIED per stage iff CP1 BOMB 0 / 24 AND BOMB CP1 20k mean < 1.20 x NONE CP1 20k mean.
  Else INDETERMINATE. One result event per stage (M103-S2, M103-S4).
Budget: <= 3.0M expected, hard stop 3.5M = checks 100,000 + CP1 3 x 520,000 + CP2 3 x 590,000 + replays 2 x 25,000.
Modes: episode / replay (children), seed-scan, checks, m103-cp1 / m103-cp2 (runner entries), collect, compute,
replay-dev, recompute.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m98_shield_bomb as m98  # noqa: E402

M98_SHA = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'
M89_SHA = '8235d43cd9c731927272ebb2b859fe6d150d2c4c82da9eb2756e9ff558b913bd'
TASK_ID = 'M103'
PREREG_MARK = 'M103 preregistration'
OUT_DIR = HERE / 'evidence' / 'm103_new_stages_bomb_20261211'
RESULTS = HERE / 'fanout' / 'results'
EASY = 1
STAGES = (2, 4)
GROUP = {2: 's2e', 4: 's4e'}
VAL = {2: list(range(135600, 135608)), 4: list(range(135700, 135708))}
PIPE = {2: 135690, 4: 135790}
DEV_SEEDS = list(range(42152, 42168))
SCAN_BLOCK = (135600, 135799)
USED = [(130000, 135599), (42152, 42167), (43000, 43099), (120000, 129999)]
BOMB, NONE = 'bomb', 'none'
CAP, EP_WORST = 20_000, 20_015
CHECKS_LIMIT, CP1_JOB, CP2_JOB, REPLAY_LIMIT = 100_000, 520_000, 590_000, 25_000
BUDGET, TOTAL_HARD_STOP = 3_000_000, 3_500_000
CP1_MIN, CP1_UNAMB, CP2_MIN, FALSIFY_RATIO = 1, 2, 3, Fraction(120, 100)
JOB = {'cp1': 'm103-cp1-20261211', 'cp2': 'm103-cp2-20261211'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ ledger gates
def _events():
    return m98._events()


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp2_stages():
    """Stages opened for CP2 by a succeeded M103 CP1 measurement event (metrics.cp2_stages)."""
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded':
            return [int(s) for s in m.get('cp2_stages') or []]
    return []


# ------------------------------------------------------------------ pure rules (tested)
def stage_of(group):
    return {v: k for k, v in GROUP.items()}[group]


def cp1_rule(genuine, reported):
    return {'pass': genuine >= CP1_MIN and genuine == reported,
            'unambiguous': genuine >= CP1_UNAMB and genuine == reported, 'genuine': genuine, 'reported': reported}


def stage_verdict(cp1_genuine, bomb_mean, none_mean, dev_genuine=None, replay_ok=False):
    if dev_genuine is not None and dev_genuine >= CP2_MIN and replay_ok:
        return 'SUPPORTED'
    if cp1_genuine == 0 and none_mean is not None and bomb_mean < FALSIFY_RATIO * none_mean:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def seed_ok(stage, seed, arm, dev=False, check=False, prereg=None, opened=()):
    """Seed gate (pure): pipeline before the prereg; val after it; dev only for opened stages, BOMB only."""
    seed, stage = int(seed), int(stage)
    if stage not in STAGES or 43000 <= seed <= 43099 or arm not in (BOMB, NONE):
        return False
    if check:
        return seed == PIPE[stage] and arm == BOMB and not dev
    if prereg is None:
        return False
    if dev:
        return seed in DEV_SEEDS and arm == BOMB and stage in opened
    return seed in VAL[stage]


# ------------------------------------------------------------------ binding
def _gate(a):
    return seed_ok(a.stage, a.seed, a.arm, a.dev, a.check, prereg_id(), cp2_stages()) and not a.identity \
        and int(a.difficulty) == EASY and a.cand in m98.CANDS


def rebind(stage):
    if m98.sha256(HERE / 'm98_shield_bomb.py') != M98_SHA:
        raise SystemExit('m98_shield_bomb.py differs from the pinned M98 driver (sha256)')
    stage = int(stage)
    m98.TASK_ID, m98.PREREG_MARK, m98.OUT_DIR, m98.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m98.STAGE, m98.DIFF, m98.GROUP = stage, EASY, GROUP[stage]
    m98.SEEDS, m98.CHECK_SEED = list(VAL[stage]), PIPE[stage]
    m98.seed_allowed = lambda a: a.arm == BOMB and _gate(a)
    return m98


def rebind_m89(stage):
    import m89_hard_probe as m89
    if m98.sha256(HERE / 'm89_hard_probe.py') != M89_SHA:
        raise SystemExit('m89_hard_probe.py differs from the pinned M89 driver (sha256)')
    m89.TASK_ID, m89.PREREG_MARK, m89.ME = TASK_ID, PREREG_MARK, list(ME)
    m89.STAGE, m89.HARD = int(stage), EASY
    m89.CP1_SEEDS, m89.CHECK_SEED, m89.DEV_SEEDS = list(VAL[int(stage)]), PIPE[int(stage)], []
    return m89


def make_stage_obs(base, stage, out_path):
    rec = {'configured_stage': int(stage), 'stage_values': [], 'snapshots': 0}
    seen = set()

    class StageObs(base):
        def _observe(self, snapshot):
            st = snapshot[0]
            seen.add(int(st.stage_id))
            rec['snapshots'] += 1
            if int(st.stage_id) != int(stage):
                raise RuntimeError(f'simulator reports stage {st.stage_id}, configured {stage} (fail closed)')
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            rec['stage_values'] = sorted(seen)
            pathlib.Path(out_path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    return StageObs


def _ns(argv):
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        ap.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        ap.add_argument(f'--{k}', action='store_true')
    return ap.parse_args(argv)


def cmd_episode(argv):
    from native_rl import torch_ppo
    a = _ns(argv[1:])
    if not _gate(a):
        sys.exit('M103 episodes: pipeline seeds before the prereg (BOMB); val after it; dev only for CP2-opened '
                 'stages (BOMB)')
    import m54_stage3_curriculum as m54
    pathlib.Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    m54._install()                     # TSKILL3 first (it refuses an already-wrapped TaiseiEnv); idempotent after
    torch_ppo.TaiseiEnv = make_stage_obs(torch_ppo.TaiseiEnv, a.stage, f'{a.out_prefix}.stageobs.json')
    if a.arm == NONE:
        import m97_s3_clear_confirm as m97
        m89 = rebind_m89(a.stage)
        m89.check_pins()
        torch_ppo.TaiseiEnv = m97.make_obs_class(torch_ppo.TaiseiEnv, f'{a.out_prefix}.m97obs.json')
        return m89.cmd_episode(a)
    rebind(a.stage)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ orchestration
def specs(p, cp):
    c = f'm75_arm_of_{p}'
    if cp == 'cp1':
        s = [(GROUP[st], c, st, EASY, x, BOMB, False) for st in STAGES for x in VAL[st]]
        return s + [(GROUP[st], c, st, EASY, x, NONE, False) for st in STAGES for x in VAL[st]]   # NONE cut first
    return [(GROUP[st], c, st, EASY, x, BOMB, True) for st in cp2_stages() for x in DEV_SEEDS]


def cmd_runner(a, cp):
    m93 = rebind(STAGES[0]).bind()
    if prereg_id() is None:
        sys.exit('M103 needs its preregistration')
    if cp == 'cp2' and not cp2_stages():
        sys.exit('CP2 needs a succeeded CP1 measurement with cp2_stages')
    p = int(a.parent)
    if p not in m98.PARENTS:
        sys.exit('unknown lineage')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', CP1_JOB if cp == 'cp1' else CP2_JOB)
    errs = m93.run_episodes(a, out, bud, specs(p, cp))
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


def _load(cp, stage, arm, seeds):
    run = OUT_DIR / cp / GROUP[stage]
    eps = []
    for c in m98.CANDS:
        for s in seeds:
            pre = run / c / arm / str(s)
            if not pathlib.Path(f'{pre}.json').exists():
                return None
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
            so = json.loads(pathlib.Path(f'{pre}.stageobs.json').read_text())
            if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != arm or int(e['stage']) != stage \
                    or e['difficulty_values'] != [EASY] or so['stage_values'] != [stage] \
                    or obs['final']['stage_id'] != stage:
                raise RuntimeError(f'integrity failure in {pre}')
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text()) if arm == BOMB else None
            if arm == BOMB and (bomb['forced_step'] is not None or bomb['steps'] != e['decisions']):
                raise RuntimeError(f'bomb-record integrity failure in {pre}')
            if arm == NONE and int(e.get('bombs', 0)):
                raise RuntimeError(f'NONE used a Bomb in {pre}')
            eps.append({'prefix': pre, 'ep': e, 'obs': obs, 'bomb': bomb, 'cand': c, 'seed': s, 'arm': arm})
    return eps


def _gen(x, stage):
    ok, f = m98.genuine(x['ep'], x['obs'], BOMB if x['arm'] == BOMB else 's30f', EASY)
    return ok and x['obs']['final']['stage_id'] == stage, f


def _stats(eps, stage):
    gen = {(x['cand'], x['seed']): _gen(x, stage) for x in eps if x['ep']['report'].get('cleared')}
    g = sum(1 for ok, _ in gen.values() if ok)
    deaths = {f"{x['cand']}/{x['seed']}": [k for k, r in enumerate(m98.read_gz(f"{x['prefix']}.trace.jsonl.gz"))
                                           if int(r[3]) == 1 and int(r[4]) == 0] for x in eps}
    return {'episodes': len(eps), 'reported_clears': len(gen), 'genuine_clears': g,
            'per_lineage_genuine': {str(m98.lineage_of(c)): sum(1 for (cc, _), (ok, _) in gen.items() if cc == c and ok)
                                    for c in m98.CANDS},
            'mean_value20': Fraction(sum(int(x['ep']['value20']) for x in eps), len(eps)),
            'deaths': sum(int(x['ep']['report']['deaths']) for x in eps),
            'native_bombs_used': sum(int(x['ep']['report'].get('bombs_used', 0)) for x in eps),
            'clear_frames': sorted(int(x['ep']['report']['frames']) for x in eps if x['ep']['report'].get('cleared')),
            'boss_reached': sum(1 for x in eps if x['obs'].get('boss_first_active_frame') is not None),
            'genuine_check_failures': {f'{c}/{s}': f for (c, s), (ok, f) in gen.items() if not ok},
            'death_steps': deaths}, gen


def compute_cp1():
    out = {}
    for st in STAGES:
        b, n = _load('cp1', st, BOMB, VAL[st]), _load('cp1', st, NONE, VAL[st])
        if b is None:
            out[str(st)] = {'verdict': 'INCOMPLETE'}
            continue
        sb, _ = _stats(b, st)
        sn = _stats(n, st)[0] if n is not None else None
        r = cp1_rule(sb['genuine_clears'], sb['reported_clears'])
        out[str(st)] = {'rule': r, 'bomb': sb, 'none_report': sn,
                        'bomb_over_none': sb['mean_value20'] / sn['mean_value20'] if sn and sn['mean_value20'] else None}
    out['cp2_stages'] = [st for st in STAGES if out[str(st)].get('rule', {}).get('unambiguous')]
    out['borderline_stages'] = [st for st in STAGES if out[str(st)].get('rule', {}).get('pass')
                                and not out[str(st)]['rule']['unambiguous']]
    out['decisions'] = _charged('cp1')
    return out


def compute_final():
    c1 = compute_cp1()
    res = {'cp1': c1, 'stages': {}}
    for st in STAGES:
        s1 = c1[str(st)]
        if 'rule' not in s1:
            res['stages'][str(st)] = {'verdict': 'INCOMPLETE'}
            continue
        dev, low, rp, ok = None, None, None, False
        if st in cp2_stages():
            e2 = _load('cp2', st, BOMB, DEV_SEEDS)
            if e2 is not None:
                dev, g2 = _stats(e2, st)
                low = m98.lowest_clear([(c, s, okk) for (c, s), (okk, _) in g2.items()])
                p = OUT_DIR / 'replay' / f'dev_s{st}.json'
                rp = json.loads(p.read_text()) if p.exists() else None
                ok = bool(rp and rp.get('pass') and low and [int(rp['seed']), m98.lineage_of(rp['cand'])] == low)
        nm = s1['none_report']['mean_value20'] if s1['none_report'] else None
        v = stage_verdict(s1['bomb']['genuine_clears'], s1['bomb']['mean_value20'], nm,
                          dev['genuine_clears'] if dev else None, ok)
        res['stages'][str(st)] = {'verdict': v, 'cp2': dev, 'lowest_dev_clear': low, 'replay': rp, 'replay_ok': ok}
    res['decisions'] = {'cp1': _charged('cp1'), 'cp2': _charged('cp2')}
    return res


def _charged(cp):
    b = OUT_DIR / cp / 'budget.json'
    return sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; compute."""
    cp = a.cp
    res_root = RESULTS / JOB[cp]
    out = OUT_DIR / cp
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if m98.sha256(d / rel) != hsh:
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
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1, sort_keys=True)
                                     + '\n')
    return 0


def cmd_replay_dev(a):
    m93 = rebind(STAGES[0]).bind()
    for st in cp2_stages():
        e2 = _load('cp2', st, BOMB, DEV_SEEDS)
        if e2 is None:
            sys.exit(f'CP2 stage {st} incomplete')
        g2 = {(x['cand'], x['seed']): _gen(x, st) for x in e2 if x['ep']['report'].get('cleared')}
        low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g2.items()])
        rd = OUT_DIR / 'replay'
        if low is None or (rd / f'dev_s{st}.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        pre = OUT_DIR / 'cp2' / GROUP[st] / f'm75_arm_of_{low[1]}' / BOMB / str(low[0])
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                               '--episode-prefix', str(pre), '--out-prefix', str(rd / f'dev_s{st}')],
                         str(rd / f'dev_s{st}.log'))
        (rd / f'dev_s{st}.log').unlink(missing_ok=True)
        if rc != 0:
            sys.exit(f'replay rc {rc}')
    return 0


# ------------------------------------------------------------------ step 0
def seed_scan():
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m103_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m103-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith('M103')]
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


def cmd_checks(a):
    m93 = rebind(STAGES[0]).bind()
    out = OUT_DIR / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'drivers': {'m98': m98.sha256(HERE / 'm98_shield_bomb.py'), 'm89': m98.sha256(HERE / 'm89_hard_probe.py')},
           'pins': m98.pins(), 'seed_scan': json.loads((out / 'seed_scan.json').read_text())}
    bud = m93.Budget(out / 'budget.json', CHECKS_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix):
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, EP_WORST):
            raise RuntimeError(f'checks hard stop at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        j = pathlib.Path(f'{prefix}.json')
        d = json.loads(j.read_text()) if rc == 0 and j.exists() else {}
        bud.settle(key, d.get('decisions') or d.get('steps') or EP_WORST, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    pre = {st: out / f's{st}' / str(PIPE[st]) for st in STAGES}
    errs = m93.pool_run([lambda st=st: run(f'pipe_s{st}', m93.episode_cmd(a, m98.CANDS[0], st, EASY, PIPE[st], BOMB,
                                                                            pre[st], check=True), pre[st])
                         for st in STAGES], a.nproc)
    errs += m93.pool_run([lambda st=st: run(f'replay_s{st}', ME + ['replay', *lib, '--episode-prefix', str(pre[st]),
                                                                    '--out-prefix', str(out / f'replay_s{st}')],
                                            out / f'replay_s{st}') for st in STAGES
                          if pathlib.Path(f'{pre[st]}.json').exists()], a.nproc)
    stages = {}
    for st in STAGES:
        p = pre[st]
        if not pathlib.Path(f'{p}.json').exists():
            stages[str(st)] = {'pass': False, 'error': 'episode missing'}
            continue
        e = json.loads(pathlib.Path(f'{p}.json').read_text())
        o = json.loads(pathlib.Path(f'{p}.m97obs.json').read_text())
        so = json.loads(pathlib.Path(f'{p}.stageobs.json').read_text())
        b = json.loads(pathlib.Path(f'{p}.bomb.json').read_text())
        rpf = out / f'replay_s{st}.json'
        rp = json.loads(rpf.read_text()) if rpf.exists() else None
        fin = o['final']
        flags_present = all(k in fin for k in ('stage_clear', 'episode_status', 'game_over'))
        cleared = bool(e['report'].get('cleared'))
        clear_ok = (fin['episode_status'] == 2 and fin['stage_clear'] != 0) if cleared else \
            (flags_present and fin['stage_clear'] == 0)
        stages[str(st)] = {'decisions': e['decisions'], 'cleared': cleared, 'deaths': e['report']['deaths'],
                           'frames': e['report']['frames'], 'stage_values': so['stage_values'],
                           'stage_snapshots': so['snapshots'], 'observer_final': fin,
                           'difficulty_values': e['difficulty_values'], 'fallbacks': e['fallbacks'],
                           'bomb_requests': b['requests'], 'bombs_confirmed': b['confirmed'],
                           'genuine_if_cleared': _gen({'ep': e, 'obs': o, 'arm': BOMB}, st) if cleared else None,
                           'boss_first_active_frame': o.get('boss_first_active_frame'),
                           'replay': rp, 'clear_flags_ok': clear_ok}
        stages[str(st)]['pass'] = bool(so['stage_values'] == [st] and fin['stage_id'] == st
                                       and e['difficulty_values'] == [EASY] and clear_ok and rp and rp.get('pass')
                                       and e['guard_rows']['inconsistent'] == 0)
    res.update(stages=stages, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['stages_passed'] = [st for st in STAGES if stages[str(st)]['pass']]
    res['pass'] = bool(res['seed_scan']['free'] and res['stages_passed'] and not errs)
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'stages_passed', 'decisions', 'errors')}, default=str))
    print(json.dumps({s: {k: v for k, v in d.items() if k not in ('replay',)} for s, d in stages.items()}, default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('checks', 'replay-dev'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nproc', type=int, default=2)
    for name in ('m103-cp1', 'm103-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('collect')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s = sub.add_parser('compute')
    s.add_argument('--cp1-only', action='store_true')
    sub.add_parser('seed-scan')
    sub.add_parser('recompute')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        rebind(STAGES[0])
        return m98.cmd_replay(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'replay-dev':
        return cmd_replay_dev(a)
    if a.mode in ('m103-cp1', 'm103-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        (OUT_DIR / 'step0').mkdir(parents=True, exist_ok=True)
        (OUT_DIR / 'step0' / 'seed_scan.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
        print(json.dumps({k: v for k, v in r.items()}, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'compute':
        rebind(STAGES[0])
        r = compute_cp1() if a.cp1_only else compute_final()
        name = 'cp1.json' if a.cp1_only else 'final.json'
        (OUT_DIR / name).write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
        print(json.dumps(r, default=str)[:3000])
        return 0
    if a.mode == 'recompute':
        rebind(STAGES[0])
        res = {}
        for name, fn in (('cp1.json', compute_cp1), ('final.json', compute_final)):
            p = OUT_DIR / name
            if p.exists():
                res[name] = json.loads(json.dumps(fn(), sort_keys=True, default=str)) == json.loads(p.read_text())
        print(json.dumps(res))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
