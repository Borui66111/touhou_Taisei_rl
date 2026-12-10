#!/usr/bin/env python3
"""M97 (lane B): Stage 3 Easy clear-capability confirmation of COMBO on unseen seeds. No training.

Brief claude/taisei-rsi-worker-brief-20261210-f.md task M97 (rank 4, lane B; supervisor Cycle 61).
H97: COMBO (M75 index-107 per lineage 48500 / 48600 / 48700, sha-gated, + the default shield) clears Stage 3 Easy on
unseen seeds at a non-trivial rate -- a first verified Stage 3 capability.

Shield (fixed before any episode): M94's committed result (T-20261128-301) is INDETERMINATE, so by the brief's rule the
default stays **S30** = m81_tti_shield.ShieldGuard(h* = 30) unchanged = the M85 / M89 COMBO agent.

THIN WRAPPER over research/rsi/m93_shield_sweep.py (sha256 pinned, M93_SHA256; its pins tti_shield 1ceaa6d4...,
m81 ac5913c9..., m56 7cfff759... and pins.json tti_shield_ext / m85_combo_shield stay in force). M93's episode child
(torch_ppo.evaluate deterministic argmax, wall mask on, skills NONE, TSKILL3 v1, M56 difficulty observer fail-closed,
arm 's30') runs unchanged; only module constants are rebound (task, out dir, arm list, seed gate, child path). One
addition, read-only: a native-state observer UNDER M93's wrappers (as VID-2) that records, per episode, the final
native flags (stage_clear, episode_status, game_over, practice_mode, continues_used, bombs_used, logical_frame) and
the count of alive frames that are invulnerable with no recovery and no bomb active -> <prefix>.m97obs.json.

Seeds (lane B, scanned before the preregistration): Stage 3 Easy 124000-124031, each played by all 3 lineages
(96 episodes), 20k cap, deterministic; pipeline check seed 124050 (not counted). No dev seed, no other arm.
Rule (single checkpoint = final; brief verbatim, readings fixed here):
  genuine clear = report cleared true AND native final episode_status WON (2) AND stage_clear != 0 AND game_over 0
    AND report frames < 20,000 AND practice_mode 0 AND continues_used 0 AND bombs_used 0 AND difficulty [1] every step
    (the native ABI exposes no cheat / invulnerability switch: GlobalConfig / SimConfig flags 0 and EpisodeConfig
    DEFAULT initial values in every episode -- code fact recorded in checks). Every reported clear is checked.
  SUPPORTED iff genuine clears >= 12 / 96 AND >= 1 genuine clear in each of >= 2 lineages AND Bombs 0 (all 96) AND
    every reported clear is genuine AND the lowest-seed clear (ties: lowest lineage) replays digest-equal through the
    open-loop replay path (fresh process, TaiseiEnv, executed movement actions, skill 0: final digest, frames, deaths,
    won equal). FALSIFIED iff genuine clears <= 3 / 96. Else INDETERMINATE.
Budget: <= 1.8M expected (~1.35M), hard stop 2.3M: checks <= 0.1M, runs 3 jobs x 650,000 (32 x 20,015 = 640,480),
replay <= 0.02M.

Modes: episode (child), replay (child), checks, m97-run (runner entry, one lineage per job), collect, recompute,
seed-scan.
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
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))

TASK_ID = 'M97'
PREREG_MARK = 'M97 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm97_s3_clear_confirm_20261210'
RESULTS = HERE / 'fanout' / 'results'
M93_SHA256 = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'    # m93_shield_sweep.py @ 9c97b567
PARENTS = [48500, 48600, 48700]
CANDS = [f'm75_arm_of_{p}' for p in PARENTS]
ARM = 's30'
STAGE, EASY = 3, 1
SEEDS = list(range(124000, 124032))
CHECK_SEED = 124050
SCAN_BLOCK = (124000, 124099)
LANE_B = (120000, 129999)
CAP, EP_SLACK = 20_000, 15
EP_WORST = CAP + EP_SLACK
CHECKS_LIMIT = 100_000
JOB_HARD_STOP = 650_000                       # 32 x 20,015 = 640,480
REPLAY_LIMIT = 25_000
BUDGET, TOTAL_HARD_STOP = 1_800_000, 2_300_000
CLEARS_MIN, LINEAGES_MIN, FALSIFY_MAX = 12, 2, 3
STATUS_WON = 2
RUN_JOB = 'm97-run-20261210'
# committed cleared S3 Easy S30 episode used to check the replay path and the observer on a clear (CPU-independent
# open-loop re-simulation; M94 final, lane A evidence, read only)
CLEAR_REF = HERE / 'evidence' / 'm94_s30f_confirm_20261210' / 'final' / 's3e' / 'm75_arm_of_48600' / 's30' / '134101'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def lineage_of(cand):
    return int(cand.rsplit('_', 1)[1])


# ------------------------------------------------------------------ pure rules (tested)
def genuine_clear(ep, obs):
    """ep = M93 episode json (report, difficulty_values, bombs); obs = m97obs.json. -> (bool, failed checks)."""
    rep = ep['report']
    checks = {'report_cleared': bool(rep.get('cleared')),
              'status_won': obs.get('final', {}).get('episode_status') == STATUS_WON,
              'stage_clear_flag': int(obs.get('final', {}).get('stage_clear', 0)) != 0,
              'no_game_over': int(obs.get('final', {}).get('game_over', 1)) == 0,
              'before_cap': int(rep['frames']) < CAP,
              'not_practice': int(obs.get('final', {}).get('practice_mode', 1)) == 0,
              'no_continues': int(obs.get('final', {}).get('continues_used', 1)) == 0,
              'no_bombs': int(obs.get('final', {}).get('bombs_used', 1)) == 0 and int(ep.get('bombs', 1)) == 0,
              'difficulty_easy': ep.get('difficulty_values') == [EASY],
              'stock_config': obs.get('config_stock') is True}
    return all(checks.values()), sorted(k for k, v in checks.items() if not v)


def lowest_clear(eps):
    """eps: [(cand, seed, cleared)] -> (seed, lineage) of the lowest-seed clear (ties: lowest lineage) or None."""
    c = sorted((s, lineage_of(cand)) for cand, s, cl in eps if cl)
    return c[0] if c else None


def verdict(n_episodes, reported_clears, genuine, per_lineage_genuine, bombs, replay_ok):
    """Brief verbatim (readings in the module doc)."""
    cond = {'clears': genuine >= CLEARS_MIN, 'lineages': sum(1 for v in per_lineage_genuine.values() if v >= 1)
            >= LINEAGES_MIN, 'bombs': bombs == 0, 'all_clears_genuine': genuine == reported_clears,
            'replay_digest_equal': bool(replay_ok), 'episodes': n_episodes == len(SEEDS) * len(PARENTS)}
    v = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if genuine <= FALSIFY_MAX else 'INDETERMINATE'
    return {'verdict': v, 'conditions': cond, 'genuine_clears': genuine, 'reported_clears': reported_clears,
            'per_lineage_genuine': per_lineage_genuine, 'thresholds': {'supported_clears_min': CLEARS_MIN,
                                                                       'lineages_min': LINEAGES_MIN,
                                                                       'falsified_clears_max': FALSIFY_MAX}}


# ------------------------------------------------------------------ ledger gate
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


# ------------------------------------------------------------------ binding into M93's child
def seed_allowed(a):
    import m93_shield_sweep as m93
    seed = int(a.seed)
    if 43000 <= seed <= 43099 or a.arm != ARM or a.cand not in CANDS or a.dev:
        return False
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == m93.IDENTITY
    if (int(a.stage), int(a.difficulty)) != (STAGE, EASY):
        return False
    if seed in SEEDS:
        return prereg_id() is not None
    return bool(a.check) and seed == CHECK_SEED


def bind():
    import m93_shield_sweep as m93
    if sha256(HERE / 'm93_shield_sweep.py') != M93_SHA256:
        raise SystemExit('m93_shield_sweep.py differs from the pinned M93 driver (sha256)')
    m93.TASK_ID, m93.PREREG_MARK, m93.OUT_DIR = TASK_ID, PREREG_MARK, OUT_DIR
    m93.CANDS = list(CANDS)
    m93.ARMS = (ARM,)
    m93.seed_allowed = seed_allowed
    m93.ME = list(ME)
    m93.check_pin()
    return m93


def make_obs_class(base, out_path):
    """Read-only native-state observer (sits under M93's / M56's wrappers)."""
    rec = {'final': None, 'snapshots': 0, 'invulnerable_unexplained_alive_frames': 0, 'config_stock': None,
           'boss_first_active_frame': None, 'boss_max_phase_index': -1, 'boss_spell_captured_frames': 0}

    class M97Obs(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            rec['config_stock'] = _config_stock(self)
            return out

        def _observe(self, snapshot):
            st, _ = snapshot
            p, b = st.player, st.boss
            rec['snapshots'] += 1
            if int(p.alive) and int(p.invulnerable) and not int(p.recovering) and not int(p.bomb_active):
                rec['invulnerable_unexplained_alive_frames'] += 1
            if int(b.active):
                if rec['boss_first_active_frame'] is None:
                    rec['boss_first_active_frame'] = int(st.logical_frame)
                rec['boss_max_phase_index'] = max(rec['boss_max_phase_index'], int(b.phase_index))
                rec['boss_spell_captured_frames'] += int(b.spell_captured)
            rec['final'] = {'logical_frame': int(st.logical_frame), 'episode_status': int(st.episode_status),
                            'stage_clear': int(st.stage_clear), 'game_over': int(st.game_over),
                            'practice_mode': int(st.practice_mode), 'continues_used': int(st.continues_used),
                            'bombs_used': int(st.bombs_used), 'deaths': int(st.deaths), 'stage_id': int(st.stage_id),
                            'difficulty': int(st.difficulty), 'digest': str(int(st.gameplay_digest)),
                            'lives': int(p.lives)}
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            pathlib.Path(out_path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    return M97Obs


def _config_stock(env):
    """The episode ran with the stock native configuration: practice off in the EnvConfig and no cheat switch in the
    ABI (GlobalConfig / SimConfig are constructed with flags 0 and EpisodeConfig with DEFAULT initial values by
    taisei_ffi, unchanged; checked by source hash in checks)."""
    return not bool(getattr(env.cfg, 'practice', True))


def cmd_episode(argv):
    """M93's episode child with the read-only M97 observer underneath (TSKILL3 installed first, as VID-2)."""
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    m93 = bind()
    prefix = argv[argv.index('--out-prefix') + 1]
    pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    m54._install()
    torch_ppo.TaiseiEnv = make_obs_class(torch_ppo.TaiseiEnv, f'{prefix}.m97obs.json')
    return m93.main(argv)


def cmd_replay(a):
    """Open-loop replay: fresh process, TaiseiEnv with the episode's config, executed movement actions (trace col 0),
    skill 0; compares final digest, frames, deaths and won with the committed report; observer flags recorded."""
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = pathlib.Path(a.episode_prefix)
    ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
    import m93_shield_sweep as m93
    trace = m93.read_gz(f'{pre}.trace.jsonl.gz')
    rep = ep['report']
    if len(trace) > REPLAY_LIMIT:
        sys.exit('replay longer than its limit')
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    cls = make_obs_class(TaiseiEnv, f'{out}.m97obs.json')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']),
                    difficulty=int(ep['difficulty']), practice=False, max_frames=int(ep['cap']),
                    **REWARD_PRESETS['v2.1'])
    t0, steps, info, term = time.time(), 0, {}, False
    with cls(cfg) as env:
        obs, info = env.reset(seed=int(ep['seed']))
        for row in trace:
            obs, _, term, trunc, info = env.step((int(row[0]), 0))
            steps += 1
            if term or trunc:
                break
        deaths = int(obs['deaths'])
    res = {'episode': str(pre), 'seed': ep['seed'], 'cand': ep['cand'], 'trace_rows': len(trace), 'steps': steps,
           'final_digest': str(int(info['digest'])), 'committed_digest': str(rep.get('digest')),
           'frames': int(info['frames']), 'committed_frames': int(rep['frames']), 'deaths': deaths,
           'committed_deaths': int(rep['deaths']), 'won': bool(info.get('won')), 'committed_won': bool(rep.get('won')),
           'terminated': bool(term), 'wall_s': round(time.time() - t0, 1),
           'trace_sha256': sha256(f'{pre}.trace.jsonl.gz'), 'episode_json_sha256': sha256(f'{pre}.json')}
    res['digest_equal'] = res['final_digest'] == res['committed_digest']
    res['pass'] = bool(res['digest_equal'] and res['frames'] == res['committed_frames'] and steps == len(trace)
                       and deaths == res['committed_deaths'] and res['won'] == res['committed_won'])
    pathlib.Path(f'{out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ runner
def run_specs(p):
    return [('s3e', f'm75_arm_of_{p}', STAGE, EASY, s, ARM, False) for s in SEEDS]


def cmd_runner(a):
    m93 = bind()
    if prereg_id() is None:
        sys.exit('M97 needs the M97 preregistration in the ledger')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    if int(a.hard_stop) > JOB_HARD_STOP:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / 'run'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', int(a.hard_stop))
    errs = m93.run_episodes(a, out, bud, run_specs(p))
    (pathlib.Path(a.out_dir) / 'run_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collection / compute
def _boss_reached(prefix):
    """From the committed M56 rows [boss.active, phase_index, attack_id, n_enemy, difficulty]: boss reached, max phase."""
    import m93_shield_sweep as m93
    f = pathlib.Path(f'{prefix}.m56obs.jsonl.gz')
    if not f.exists():
        return None
    rows = m93.read_gz(f)
    act = [r for r in rows if r[0]]
    return {'boss_reached': bool(act), 'max_phase_index': max((r[1] for r in act), default=-1),
            'first_boss_decision': next((i for i, r in enumerate(rows) if r[0]), None)}


def load_episodes(out_dir=OUT_DIR):
    run = pathlib.Path(out_dir) / 'run'
    eps = []
    for c in CANDS:
        for s in SEEDS:
            pre = run / 's3e' / c / ARM / str(s)
            if not pathlib.Path(f'{pre}.json').exists():
                return None
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != ARM or e['stage'] != STAGE \
                    or e['difficulty'] != EASY or e['guard_rows']['inconsistent']:
                raise RuntimeError(f'integrity failure in {pre}')
            obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
            eps.append({'prefix': pre, 'ep': e, 'obs': obs, 'boss': _boss_reached(pre)})
    return eps


def compute(out_dir=OUT_DIR):
    import m93_shield_sweep as m93
    eps = load_episodes(out_dir)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    gen = {}
    for x in eps:
        if x['ep']['report'].get('cleared'):
            gen[(x['ep']['cand'], x['ep']['seed'])] = genuine_clear(x['ep'], x['obs'])
    reported = len(gen)
    genuine = sum(1 for ok, _ in gen.values() if ok)
    per_lin = {str(lineage_of(c)): sum(1 for (cc, _), (ok, _) in gen.items() if cc == c and ok) for c in CANDS}
    bombs = sum(int(x['ep']['bombs']) for x in eps)
    low = lowest_clear([(x['ep']['cand'], x['ep']['seed'], x['ep']['report'].get('cleared')) for x in eps])
    rp = pathlib.Path(out_dir) / 'replay' / 'replay.json'
    replay = json.loads(rp.read_text()) if rp.exists() else None
    replay_ok = bool(replay and replay.get('pass') and low is not None and
                     [replay.get('seed'), lineage_of(replay.get('cand'))] == list(low))
    r = verdict(len(eps), reported, genuine, per_lin, bombs, replay_ok)
    if low is None:
        r['conditions']['replay_digest_equal'] = False
    # ---- report (no criterion)
    cl = [x for x in eps if x['ep']['report'].get('cleared')]
    fail = [x for x in eps if not x['ep']['report'].get('cleared')]

    def ovr(lst):
        a = sum(x['ep']['mechanism']['alive_decisions'] for x in lst)
        return Fraction(sum(x['ep']['mechanism']['alive_overrides'] for x in lst), a) if a else None
    rep = m93._report({'s3e': [x['ep'] for x in eps]})
    rep.update({
        'per_lineage_reported_clears': {str(lineage_of(c)): sum(1 for x in cl if x['ep']['cand'] == c) for c in CANDS},
        'mean_value20': Fraction(sum(x['ep']['value20'] for x in eps), len(eps)),
        'per_lineage_mean_value20': {str(lineage_of(c)): Fraction(sum(x['ep']['value20'] for x in eps
                                                                      if x['ep']['cand'] == c), len(SEEDS))
                                     for c in CANDS},
        'deaths_per_clear': Fraction(sum(int(x['ep']['report']['deaths']) for x in cl), len(cl)) if cl else None,
        'deaths_per_game_over': Fraction(sum(int(x['ep']['report']['deaths']) for x in fail), len(fail))
        if fail else None,
        'clears_with_ge1_death': sum(1 for x in cl if int(x['ep']['report']['deaths']) >= 1),
        'override_rate_cleared': ovr(cl), 'override_rate_failed': ovr(fail),
        'non_clears_boss_reached': sum(1 for x in fail if x['boss'] and x['boss']['boss_reached']),
        'non_clears_max_phase_hist': _hist(x['boss']['max_phase_index'] for x in fail if x['boss']),
        'clears_frames': sorted(int(x['ep']['report']['frames']) for x in cl),
        'invulnerable_unexplained_alive_frames_total': sum(x['obs']['invulnerable_unexplained_alive_frames']
                                                           for x in eps),
        'genuine_check_failures': {f'{c}/{s}': f for (c, s), (ok, f) in gen.items() if not ok}})
    return {'verdict': r['verdict'], 'rule': r, 'lowest_clear': low, 'replay': replay, 'report': rep}


def _hist(vals):
    h = {}
    for v in vals:
        h[str(v)] = h.get(str(v), 0) + 1
    return dict(sorted(h.items()))


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked) into the evidence dir; then replay the lowest-seed clear
    locally (CPU-independent open-loop native re-simulation) and compute."""
    bind()
    res_root = pathlib.Path(a.results_dir) / a.job_id
    out = pathlib.Path(a.out_dir) / 'run'
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / 'run'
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
    eps = load_episodes(a.out_dir)
    if eps is None:
        sys.exit('incomplete run outputs')
    low = lowest_clear([(x['ep']['cand'], x['ep']['seed'], x['ep']['report'].get('cleared')) for x in eps])
    rd = pathlib.Path(a.out_dir) / 'replay'
    rdec = 0
    if low is not None and not (rd / 'replay.json').exists():
        import m93_shield_sweep as m93
        pre = out / 's3e' / f'm75_arm_of_{low[1]}' / ARM / str(low[0])
        rd.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                                  '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')],
                            str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        pathlib.Path(rd / 'replay.log').unlink(missing_ok=True)
    if (rd / 'replay.json').exists():
        rdec = json.loads((rd / 'replay.json').read_text())['steps']
    res = compute(a.out_dir)
    res.update(runners=runners, decisions={'run': sum(charged.values()), 'replay': rdec})
    (pathlib.Path(a.out_dir) / 'final.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions', 'lowest_clear')}, default=str))
    print(json.dumps(res.get('rule'), default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 / checks
def seed_scan():
    """M96 scan rule on M97's block 124000-124099: evidence + fan-out result seed-keyed integers (M97's own dirs
    skipped), ledger seed keys and raw 6-digit ledger text (M97's own events skipped), used ranges of other tasks."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m97_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m97-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = SCAN_BLOCK
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    used = [(120000, 120999), (121000, 121999), (122000, 122999), (123000, 123299), (42152, 42167), (43000, 43099)]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in used if u[0] <= hi and lo <= u[1]]
    return {'block': list(SCAN_BLOCK), 'm97_seeds': [SEEDS[0], SEEDS[-1], CHECK_SEED], 'block_value_hits': hits[:5],
            'n_block_value_hits': len(hits), 'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10],
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


def cmd_checks(a):
    """Before the preregistration (local, fail closed): pins (M93 + its pins.json), taisei_ffi / env source hashes
    (stock config fact), seed scan, model gates, M93's fixture check; the S30 identity episode (M85 CP1 COMBO,
    m75_arm_of_48600, S3 Easy 108000, Intel runner) through this binding WITH the M97 observer reproduces the committed
    report / trace / shield rows; replay path on the identity episode and on a committed cleared S3 Easy S30 episode
    (M94 final, 48600 / 134101): digest-equal, observer flags on a clear; one pipeline episode on check seed 124050
    (lineage 48500)."""
    m93 = bind()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m93_sha256': sha256(HERE / 'm93_shield_sweep.py'), 'pins': m93.pins(), 'seed_scan': seed_scan(),
           'fixture': m93.fixture_check(),
           'source_sha256': {f: sha256(ROOT / 'my_test' / 'native_rl' / f) for f in ('taisei_ffi.py', 'env.py')},
           'models': {c: {'sha256': sha256(m93.model_path(c)), 'committed': m93.committed_model_sha(c)} for c in CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = m93.Budget(out / 'budget.json', CHECKS_LIMIT)
    cand, st, diff, seed = m93.IDENTITY

    def run(key, cmd, prefix, worst=EP_WORST):
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            raise RuntimeError(f'checks hard stop at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        j = pathlib.Path(f'{prefix}.json')
        used = (json.loads(j.read_text()).get('decisions') or json.loads(j.read_text()).get('steps')) \
            if rc == 0 and j.exists() else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
    ip, pp = out / 'identity' / str(seed), out / 'pipeline' / str(CHECK_SEED)
    lib = ['--library', a.library, '--resource-path', a.resource_path]
    jobs = [lambda: run('identity', m93.episode_cmd(a, cand, st, diff, seed, ARM, ip, identity=True), ip),
            lambda: run('pipeline', m93.episode_cmd(a, CANDS[0], STAGE, EASY, CHECK_SEED, ARM, pp, check=True), pp),
            lambda: run('replay_clear', ME + ['replay', *lib, '--episode-prefix', str(CLEAR_REF), '--out-prefix',
                                              str(out / 'replay_clear')], out / 'replay_clear', 20_000)]
    errs = m93.pool_run(jobs, a.nproc)
    # replay of the (re-simulated) identity episode, after it exists
    if not errs:
        errs += m93.pool_run([lambda: run('replay_identity', ME + ['replay', *lib, '--episode-prefix', str(ip),
                                                                   '--out-prefix', str(out / 'replay_identity')],
                                          out / 'replay_identity', 20_000)], 1)
    ref = m93.M85_DIR / 'cp1' / 's3' / cand / 'combo' / str(seed)
    ident = {'error': 'missing'}
    if pathlib.Path(f'{ip}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{ip}.json').read_text()), json.loads(pathlib.Path(f'{ref}.json').read_text())
        ident = {'reference': str(ref.relative_to(HERE)), 'report_identical': mine['report'] == theirs['report'],
                 'trace_identical': m93.read_gz(f'{ip}.trace.jsonl.gz') == m93.read_gz(f'{ref}.trace.jsonl.gz'),
                 'shield_identical': m93.read_gz(f'{ip}.shield.jsonl.gz') == m93.read_gz(f'{ref}.shield.jsonl.gz'),
                 'decisions': mine['decisions'], 'digest': mine['report'].get('digest'),
                 'observer': json.loads(pathlib.Path(f'{ip}.m97obs.json').read_text())}
        ident['pass'] = all(ident[k] for k in ('report_identical', 'trace_identical', 'shield_identical'))
    rpl = {k: json.loads((out / f'{k}.json').read_text()) if (out / f'{k}.json').exists() else None
           for k in ('replay_identity', 'replay_clear')}
    obs_clear = json.loads((out / 'replay_clear.m97obs.json').read_text()) \
        if (out / 'replay_clear.m97obs.json').exists() else None
    ref_ep = json.loads(pathlib.Path(f'{CLEAR_REF}.json').read_text())
    clear_flags = genuine_clear(ref_ep, obs_clear) if obs_clear else (False, ['missing'])
    pipe = None
    if pathlib.Path(f'{pp}.json').exists():
        e = json.loads(pathlib.Path(f'{pp}.json').read_text())
        o = json.loads(pathlib.Path(f'{pp}.m97obs.json').read_text())
        pipe = {'difficulty_values': e['difficulty_values'], 'decisions': e['decisions'],
                'cleared': e['report'].get('cleared'), 'deaths': e['report']['deaths'], 'overrides': e['overrides'],
                'guard_rows': e['guard_rows'], 'bombs': e['bombs'], 'observer': o,
                'genuine_if_cleared': genuine_clear(e, o) if e['report'].get('cleared') else None}
    res.update(identity=ident, replay=rpl, replay_clear_genuine=list(clear_flags), replay_clear_observer=obs_clear,
               pipeline=pipe, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and res['fixture']['pass'] and ident.get('pass')
                       and not errs and all(v and v['pass'] for v in rpl.values()) and clear_flags[0]
                       and pipe and pipe['difficulty_values'] == [EASY] and pipe['guard_rows']['inconsistent'] == 0
                       and pipe['bombs'] == 0)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'models_ok', 'replay', 'replay_clear_genuine', 'decisions')},
                     indent=1, default=str))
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
    s = sub.add_parser('m97-run')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP)
    s = sub.add_parser('checks')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--job-id', default=RUN_JOB)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return cmd_replay(a)
    if a.mode == 'm97-run':
        return cmd_runner(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'seed-scan':
        bind()
        r = seed_scan()
        print(json.dumps(r, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        bind()
        p = pathlib.Path(a.out_dir) / 'final.json'
        new = json.loads(json.dumps(compute(a.out_dir), sort_keys=True, default=str))
        old = json.loads(p.read_text()) if p.exists() else {}
        print(json.dumps({'final_reproduced': new.get('rule') == old.get('rule') and
                          new.get('verdict') == old.get('verdict')}))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
