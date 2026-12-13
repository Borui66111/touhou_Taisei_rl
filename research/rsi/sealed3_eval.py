#!/usr/bin/env python3
"""SEALED-3 (brief claude/taisei-rsi-worker-brief-20261213.md lane A §2 = brief 20261212-f "SEALED-3 + VID-3";
governance G2): sealed-seed generalisation check of milestone 3 = the first verified Stage 3 Easy clears (M97 H97
SUPPORTED, audited).

User approval (governance G2, 2026-12-01 12:15 SGT): "Sealed-seed milestone checks (governance G2), approved by the
user 2026-12-01 12:15 SGT: one pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only,
<= 1 per 72 h."  Dispatch: supervisor Cycle 82 (2026-12-13), brief 2026-12-13 lane A §2; sealed episodes only at
>= 2026-12-13 15:00 SGT (72 h after SEALED-2), on block 3 = 43032-43047 only, with the agent fixed below.

Milestone agent (pre-chosen by the supervisor on dev only in Cycle 63, before any later result; no other agent may be
sealed-evaluated here): COMBO-48700 = M75 evidence/m75_scale_ppo_20261209/m75_arm_of_48700/cp3_model_phase107.pt
(sha256 29329b3d..., = M75's SHA256SUMS line, the M97 sha gate) + the M81 test-time shield h* = 30 ("S30";
tti_shield.py 1ceaa6d4..., m81_tti_shield.py ac5913c9..., pinned), **no Bombs** (skills forced NONE), exactly M85's
COMBO episode path (m85_combo_shield.cmd_episode, arm 'combo'): TSKILL3 v1 (m54._install), torch_ppo.evaluate
deterministic argmax, wall mask on, Stage 3, difficulty Easy (1), Reimu A, 20k cap.
Dev reference (stated per the brief): M85 CP2's committed COMBO-48700 dev episodes on Stage 3 Easy 20k
(evidence/m85_combo_shield_20261210/cp2/s3/m75_arm_of_48700/combo/42152-42167; 4/16 clears) -- same agent, same
shield, same harness, same cap.
Reference: teacher v3-m3 (M37 path, margin 3, wall mask off as committed) on the same 16 seeds, Stage 3 Easy, 20k cap.
Its committed dev runs (M37 eval/s3_m3, 42152-42159) used a 10k cap, so there is no 20k teacher dev reference
(reported sealed only, as SEALED-2).

Read-only observers on every episode (fail closed): M56's difficulty observer (difficulty 1 at reset and every
pre-step state), a stage guard (stage_id 3 at reset and every pre-step state), M97's native-state observer (final
stage_clear / game_over / practice / continues / bombs / invulnerability) -> genuine clear = M97's genuine_clear.

REPORT-ONLY: nothing downstream may use these numbers for training, tuning, early stopping, checkpoint selection or
method choice. There is no verdict; the generalisation gap = dev - sealed is reported for the agent.

Guards (tested in test_sealed3_eval.py):
  * a sealed episode refuses any seed outside BLOCK_3 and any stage / difficulty but Stage 3 / Easy; check episodes
    accept only their fixed dev check seeds (agent: dev 42152 and the dev clear 42158 = committed M85 CP2 episodes
    re-simulated; teacher: dev 42152 Stage 3 Easy at the 10k cap = the committed M37 s3_m3 episode re-simulated);
  * `run` refuses before 2026-12-13 15:00 SGT (07:00Z), without passing checks or the ledger records (human_review +
    SEALED-3 experiment_plan), or if any evidence/sealed_3_*/result.json exists; a child refuses to overwrite a
    per-seed report;
  * the agent model sha256 must equal AGENT_SHA256 and M75's SHA256SUMS line; the shield modules are sha256-pinned;
  * budget: an episode is launched only if actual + reserved + 20,015 <= 500,000 sealed decisions; the 16 agent
    episodes run first, then the teacher (cut first); teacher seeds not run are reported, not imputed;
  * fatal outward (survival_dodge_audit) is measured with sealed_task='SEALED-3' (QA-17 opt-in, fail closed QA-18).
The sealed seed list lives only in this module (no training code imports it). The SEALED-2 driver is not edited.

Modes: checks (no sealed episode), run (sealed block 3), episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
EVID = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'SEALED-3'
BLOCK_3 = tuple(range(43032, 43048))
SEALED_ALL = range(43000, 43100)
DEV_SEEDS = tuple(range(42152, 42168))
AGENT_CHECK_SEEDS = (42152, 42158)       # dev; M85 CP2 committed COMBO-48700 S3E episodes (42158 = lowest dev clear)
TEACHER_CHECK_SEED = 42152               # dev; M37 committed eval/s3_m3/42152 (Stage 3 Easy, 10k cap; identity)
STAGE, EASY, CAP, EP_SLACK = 3, 1, 20_000, 15
TEACHER_CHECK_CAP = 10_000
SEALED_BUDGET = 500_000
CHECK_BUDGET = 80_000
JOB_TIMEOUT_S = 2 * 3600
EARLIEST_UTC = datetime.datetime(2026, 12, 13, 7, 0, 0, tzinfo=datetime.timezone.utc)   # 15:00 SGT
H_STAR = 30
TEACHER_MARGIN = 3.0
WHO = ('agent', 'teacher')
M75_DIR = EVID / 'm75_scale_ppo_20261209'
AGENT_CAND = 'm75_arm_of_48700'
AGENT_NAME = 'COMBO-48700'
AGENT_REL = f'{AGENT_CAND}/cp3_model_phase107.pt'
AGENT_MODEL = M75_DIR / AGENT_REL
AGENT_SHA256 = '29329b3d486e7cccf810a2585b3f32b38b71dbffe6eef5a05b419b5ee55bebfb'
M85_DIR = EVID / 'm85_combo_shield_20261210'
AGENT_DEV_DIR = M85_DIR / 'cp2' / 's3' / AGENT_CAND / 'combo'      # <seed>.json / .trace / .shield
M37_DIR = EVID / 'm37_teacher_policy_20261130'
TEACHER_S3_REF = M37_DIR / 'eval' / 's3_m3'                        # <seed>.* (Stage 3 Easy, 10k cap)
PINS = {'tti_shield.py': '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd',
        'm81_tti_shield.py': 'ac5913c9b63656b18f6237b7eb5bbc184b5e2224f9942ed30586583d14450ea0',
        'm56_normal_gate.py': '7cfff7599295c0401f3e1ee7f5d279164fccb5264a2791b13fd028a74698f00b'}
HUMAN_REVIEW_MARK = 'SEALED-3 (worker lane A): record'
PLAN_MARK = 'SEALED-3 preregistration'
APPROVAL_QUOTE = ('Sealed-seed milestone checks (governance G2), approved by the user 2026-12-01 12:15 SGT: one '
                  'pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only, <= 1 per 72 h.')


# ------------------------------------------------------------------ guards (pure, tested)
def check_episode_seed(seed, who, sealed, stage=STAGE, difficulty=EASY, cap=CAP):
    """sealed=True: only block 3 on Stage 3 Easy at 20k. Check episodes: agent dev 42152 / 42158 (S3E 20k); teacher
    dev 42152 (S3E 10k)."""
    seed = int(seed)
    if int(stage) != STAGE or int(difficulty) != EASY:
        raise SystemExit(f'stage {stage} / difficulty {difficulty}: SEALED-3 plays Stage 3 Easy only')
    if sealed:
        if seed not in BLOCK_3 or int(cap) != CAP:
            raise SystemExit(f'seed {seed} / cap {cap}: sealed episodes are block 3 (43032-43047) at the 20k cap')
        return seed
    if seed in SEALED_ALL:
        raise SystemExit('check episodes never use sealed seeds')
    ok = ((who == 'agent' and seed in AGENT_CHECK_SEEDS and int(cap) == CAP)
          or (who == 'teacher' and seed == TEACHER_CHECK_SEED and int(cap) == TEACHER_CHECK_CAP))
    if not ok:
        raise SystemExit(f'check episode {who}/{seed}/cap {cap} not allowed')
    return seed


def time_ok(now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now >= EARLIEST_UTC


def existing_results(evid=EVID):
    return sorted(str(p) for p in pathlib.Path(evid).glob('sealed_3_*/result.json'))


def refuse_if_done(evid=EVID):
    done = existing_results(evid)
    if done:
        raise SystemExit(f'SEALED-3 already has a result ({done[0]}); each sealed seed is played once')


def ledger_records(events):
    """-> (human_review id, plan id) recorded for SEALED-3, human_review first (both needed before a sealed run)."""
    hr = plan = None
    for e in events:
        iv = str(e.get('intervention', ''))
        if hr is None and e.get('kind') == 'human_review' and iv.startswith(HUMAN_REVIEW_MARK) \
                and APPROVAL_QUOTE in str(e.get('observation', '')):
            hr = e['event_id']
        elif hr is not None and plan is None and e.get('kind') == 'experiment_plan' and iv.startswith(PLAN_MARK):
            plan = e['event_id']
    return hr, plan


def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def committed_sha(sums, rel):
    for line in pathlib.Path(sums).read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[1].strip().lstrip('*').removeprefix('./') == rel:
            return parts[0]
    return None


def check_model(path):
    got = sha256(path)
    if got != AGENT_SHA256:
        raise SystemExit(f'model sha256 {got} != milestone agent {AGENT_SHA256}')
    if committed_sha(M75_DIR / 'SHA256SUMS', AGENT_REL) != AGENT_SHA256:
        raise SystemExit('M75 SHA256SUMS does not list the milestone agent sha256')
    if pathlib.Path(path).resolve() != AGENT_MODEL.resolve():
        raise SystemExit('only the committed milestone model path is accepted')
    return got


def check_pins():
    bad = sorted(f for f, h in PINS.items() if sha256(HERE / f) != h)
    if bad:
        raise SystemExit(f'pinned file changed: {bad}')


def can_launch(actual, reserved, budget=SEALED_BUDGET, worst=CAP + EP_SLACK):
    return actual + reserved + worst <= budget


# ------------------------------------------------------------------ pure analysis (tested)
def value20(rep):
    """Clear-as-cap at the 20k cap (QA-15): 20,000 if cleared, else alive frames."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def bombs(rep):
    return int(rep.get('bomb_attempts') or 0) + int(rep.get('bomb_uses_confirmed') or 0) + int(rep.get('bombs_used') or 0)


def summarize(per):
    """per: [{'seed', 'cleared', 'deaths', 'bombs', 'alive', 'frames', 'value20', 'genuine'?...} | {'seed', 'status'}]."""
    import math
    from sealed_eval import wilson
    ok = [r for r in per if 'alive' in r]
    n = len(ok)
    clears = sum(bool(r['cleared']) for r in ok)
    fo = [r.get('fatal_outward') for r in ok]
    fh = [r['first_hit'] for r in ok if r.get('first_hit') is not None]
    gen = [r.get('genuine_clear') for r in ok if r['cleared']]
    return {'episodes': n, 'not_run': [r['seed'] for r in per if 'alive' not in r], 'clears': clears,
            'genuine_clears': sum(1 for g in gen if g is True) if all(g is not None for g in gen) else None,
            'deaths': sum(r['deaths'] for r in ok), 'bombs': sum(r['bombs'] for r in ok),
            'mean_value20': (math.fsum(r['value20'] for r in ok) / n) if n else None,
            'mean_alive_report_only': (math.fsum(r['alive'] for r in ok) / n) if n else None,
            'fatal_outward': sum(fo) if n and all(v is not None for v in fo) else None,
            'distinct_first_hit_decisions': len(set(fh)) if n and all('first_hit' in r for r in ok) else None,
            'clear_rate_wilson95': wilson(clears, n), 'decisions': sum(r['frames'] for r in ok)}


def gap(dev, sealed):
    g = {}
    for k in ('clears', 'deaths', 'mean_value20', 'mean_alive_report_only'):
        g[k] = None if dev.get(k) is None or sealed.get(k) is None else round(dev[k] - sealed[k], 4)
    return g


# ------------------------------------------------------------------ io helpers
def write_gz(path, rows):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_manifest(root, name='SHA256SUMS'):
    root = pathlib.Path(root)
    lines = [f'{sha256(p)}  {p.relative_to(root)}' for p in sorted(root.rglob('*'))
             if p.is_file() and not p.name.startswith('SHA256SUMS')]
    (root / name).write_text('\n'.join(lines) + '\n')


# ------------------------------------------------------------------ native children
def make_stage_guard(base, meta):
    """Fail closed unless the simulator reports Stage 3 and Easy at reset and at every pre-step state (read-only)."""
    class StageGuard(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            st = self.prev[0]
            meta['stage_at_reset'], meta['difficulty_at_reset'] = int(st.stage_id), int(st.difficulty)
            if (int(st.stage_id), int(st.difficulty)) != (STAGE, EASY):
                raise RuntimeError(f'simulator reports stage {st.stage_id} / difficulty {st.difficulty} at reset')
            return out

        def step(self, action):
            st = self.prev[0]
            if (int(st.stage_id), int(st.difficulty)) != (STAGE, EASY):
                raise RuntimeError(f'stage {st.stage_id} / difficulty {st.difficulty} during the episode')
            meta['steps_checked'] = meta.get('steps_checked', 0) + 1
            return super().step(action)
    return StageGuard


def _wrap_env(torch_ppo, prefix, save_tsr):
    """TSKILL3-installed TaiseiEnv -> M97 observer -> stage guard -> (replay save) -> M56 difficulty observer.
    All read-only; returns the stage-guard meta dict."""
    import m56_normal_gate as m56
    import m97_s3_clear_confirm as m97
    meta = {}
    base = m97.make_obs_class(torch_ppo.TaiseiEnv, f'{prefix}.m97obs.json')
    base = make_stage_guard(base, meta)
    if save_tsr:
        class Save(base):
            def __exit__(self, *exc):
                self.native.save_replay(f'{prefix}.tsr')
                return super().__exit__(*exc)
        base = Save
    torch_ppo.TaiseiEnv = m56.make_observer(base, prefix, EASY, {})
    return meta


def cmd_episode(a):
    seed = check_episode_seed(a.seed, a.who, a.sealed, STAGE, EASY, a.cap)
    prefix = pathlib.Path(a.out_prefix)
    if pathlib.Path(f'{prefix}.report.jsonl.gz').exists():
        sys.exit('per-seed report already exists; each seed is played once')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if a.who == 'agent':
        return _agent_episode(a, seed, prefix)
    return _teacher_episode(a, seed, prefix)


def _agent_episode(a, seed, prefix):
    """Exactly m85_combo_shield.cmd_episode for arm 'combo' (M75 index-107 + M81 shield h* = 30, Stage 3 Easy 20k,
    skills NONE), with the sealed-block guard instead of M85's seed guard. Adds (read-only) the full per-step trace rows
    (e12.compact_row) for fatal outward / first hit, the observers above, and the replay save."""
    import e12_ppo_warmstart as e12
    import m54_stage3_curriculum as m54
    import m7_stage3_lasers as m7
    import m81_tti_shield as m81
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pins()
    m81._single_thread()
    check_model(a.model)
    m54._install()                                          # TSKILL3 v1 (the model's input schema)
    smeta = _wrap_env(torch_ppo, prefix, save_tsr=True)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                    practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])
    holder = {'g': None}
    orig = torch_ppo.load_policy

    def load(path, device):
        model, meta = orig(path, device)
        holder['cap'] = m81.Capture(model)
        return model, meta
    torch_ppo.load_policy = load

    class G:
        def __call__(self, obs, move):
            if holder['g'] is None:
                holder['g'] = m81.ShieldGuard(holder['cap'], H_STAR)
            return holder['g'](obs, move)
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append(e12.compact_row(r))
    reps = torch_ppo.evaluate(cfg, str(a.model), episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=G())
    rep = dict(reps[0])
    fatal = m7.classify_fatal(full)
    events = fatal.pop('events', [])
    rows = holder['g'].rows if holder['g'] is not None else []
    meta = json.loads(pathlib.Path(f'{prefix}.m56meta.json').read_text())
    if [t[0] for t in trace] != [r[1] for r in rows] or len(full) != len(trace):
        raise RuntimeError('shield rows / trace rows != executed actions (fail closed)')
    if meta['reported_difficulty_values'] != [EASY] or smeta.get('steps_checked') != len(trace):
        raise RuntimeError(f'difficulty values {meta["reported_difficulty_values"]} / stage checks (fail closed)')
    res = {'task': TASK_ID, 'who': 'agent', 'cand': AGENT_CAND, 'arm': 'combo', 'h': H_STAR, 'stage': STAGE,
           'difficulty': EASY, 'difficulty_values': meta['reported_difficulty_values'], 'stage_guard': smeta,
           'seed': seed, 'cap': CAP, 'report': rep, 'decisions': len(trace), 'overrides': sum(t[2] for t in trace),
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal,
           'death_decisions': [e['action_index'] for e in events], 'model_sha256': sha256(a.model),
           'value20': value20(rep), 'bombs': bombs(rep)}
    write_gz(f'{prefix}.trace.jsonl.gz', full)              # full rows (sealed_eval._per_seed format)
    write_gz(f'{prefix}.m85trace.jsonl.gz', trace)          # M85's compact trace format (identity check)
    write_gz(f'{prefix}.shield.jsonl.gz', rows)
    write_gz(f'{prefix}.report.jsonl.gz', [rep])
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    tsr = pathlib.Path(f'{prefix}.tsr')
    if tsr.exists() and not rep.get('won'):
        tsr.unlink()
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}, default=str))
    sys.stdout.flush()
    os._exit(0)


def _teacher_episode(a, seed, prefix):
    """Exactly m37_teacher_policy.cmd_episode for variant m3, part s3 (wall mask off as committed), at the given cap,
    with the observers above on top."""
    import m36_teacher_geom as m36
    import m7_stage3_lasers as m7
    from risk_aware_teacher import risk_aware_scores_geom
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    check_pins()
    lasers, holder = [], {}

    class SpyEnv(torch_ppo.TaiseiEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active),
                           sum(int(l.point_count) for l in active)])
            return super()._observe(snapshot)

    def planner(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), TEACHER_MARGIN)
        return m36.label_of([float(x) for x in sc])

    torch_ppo.TaiseiEnv = SpyEnv
    smeta = _wrap_env(torch_ppo, prefix, save_tsr=True)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                    practice=False, max_frames=int(a.cap))
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=seed, planner=planner,
                                 trace_callback=trace.append, trace_scores=True)
    meta = json.loads(pathlib.Path(f'{prefix}.m56meta.json').read_text())
    if meta['reported_difficulty_values'] != [EASY] or smeta.get('steps_checked') != len(trace):
        raise RuntimeError(f'difficulty values {meta["reported_difficulty_values"]} / stage checks (fail closed)')
    pathlib.Path(f'{prefix}.stage.json').write_text(json.dumps(smeta, sort_keys=True) + '\n')
    m7.write_gz(f'{prefix}.trace.jsonl.gz', trace)
    m7.write_gz(f'{prefix}.report.jsonl.gz', reports)
    m7.write_gz(f'{prefix}.lasercount.jsonl.gz', lasers)
    tsr = pathlib.Path(f'{prefix}.tsr')
    if tsr.exists() and not reports[0].get('won'):
        tsr.unlink()
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}


def _run(cmd, err_path, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    with open(err_path, 'w') as ef:
        try:
            rc = subprocess.run(cmd, stdout=ef, stderr=subprocess.STDOUT, env=_env(), timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return rc, round(time.time() - t0, 1)


def _episode_cmd(a, who, seed, prefix, sealed, cap=CAP):
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'episode', *_lib(a), '--who', who,
           '--seed', str(seed), '--cap', str(cap), '--out-prefix', str(prefix), '--model', str(AGENT_MODEL)]
    return cmd + (['--sealed'] if sealed else [])


def _cmp(mine, theirs):
    x, y = read_gz(mine), read_gz(theirs)
    return {'rows': len(x), 'ref_rows': len(y), 'identical': x == y,
            'first_difference': next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)}


def genuine(ep, obs):
    """M97's genuine clear (pinned semantics: report cleared AND native status won, stage_clear, no game over, before
    the cap, not practice, no continues, no Bombs, difficulty Easy, stock config); plus final stage_id 3 and
    invulnerable_unexplained_alive_frames 0 (brief 2026-12-13 common rules)."""
    import m97_s3_clear_confirm as m97
    ok, failed = m97.genuine_clear(ep, obs)
    extra = {'stage_3': int(obs.get('final', {}).get('stage_id', -1)) == STAGE,
             'no_unexplained_invulnerability': int(obs.get('invulnerable_unexplained_alive_frames', 1)) == 0}
    return bool(ok and all(extra.values())), sorted(failed + [k for k, v in extra.items() if not v])


def cmd_checks(a):
    """Pipeline checks (no sealed episode):
      agent  dev 42152 and 42158 (S3E 20k): report / M85-format trace / shield rows == M85 CP2 committed
             cp2/s3/m75_arm_of_48700/combo/<seed>.*; difficulty 1 and stage 3 at every step; 42158 (a committed
             clear) must be a genuine clear under the M97 observer;
      teacher dev 42152 S3E at the 10k cap: trace / report / lasercount == M37 committed eval/s3_m3/42152.*."""
    check_pins()
    out = pathlib.Path(a.out_dir)
    cdir = out / 'checks'
    cdir.mkdir(parents=True, exist_ok=False)
    res = {'task': TASK_ID, 'library_sha256': sha256(a.library), 'agent_model_sha256': check_model(AGENT_MODEL),
           'pins': {f: sha256(HERE / f) for f in PINS}, 'cpu': _cpu(), 'decisions': {},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}
    jobs = {f'agent_{s}_s3e': ('agent', s, CAP) for s in AGENT_CHECK_SEEDS}
    jobs['teacher_42152_s3e_10k'] = ('teacher', TEACHER_CHECK_SEED, TEACHER_CHECK_CAP)
    with ThreadPoolExecutor(a.nproc) as ex:
        futs = {k: ex.submit(_run, _episode_cmd(a, w, s, cdir / k, False, c), str(cdir / k) + '.stderr.txt')
                for k, (w, s, c) in jobs.items()}
        rcs = {k: f.result() for k, f in futs.items()}
    for k, (who, seed, cap) in jobs.items():
        p = cdir / k
        rc, wall = rcs[k]
        rec = {'rc': rc, 'wall_s': wall, 'seed': seed, 'cap': cap}
        if rc == 0:
            meta = json.loads(pathlib.Path(f'{p}.m56meta.json').read_text())
            rec['difficulty_values'] = meta['reported_difficulty_values']
            rep = read_gz(f'{p}.report.jsonl.gz')[0]
            rec.update(frames=rep['frames'], won=rep.get('won'), cleared=rep.get('cleared'), deaths=rep['deaths'],
                       alive=rep['alive_frames'])
            res['decisions'][k] = rep['frames']
            obs = json.loads(pathlib.Path(f'{p}.m97obs.json').read_text())
            rec['m97obs_final'] = obs.get('final')
            if who == 'agent':
                ref = AGENT_DEV_DIR / f'{seed}'
                committed = json.loads(pathlib.Path(f'{ref}.json').read_text())
                mine = json.loads(pathlib.Path(f'{p}.json').read_text())
                rec['report_identical'] = mine['report'] == committed['report']
                rec['overrides_identical'] = mine['overrides'] == committed['overrides']
                rec['trace'] = _cmp(f'{p}.m85trace.jsonl.gz', f'{ref}.trace.jsonl.gz')
                rec['shield'] = _cmp(f'{p}.shield.jsonl.gz', f'{ref}.shield.jsonl.gz')
                rec['stage_guard'] = mine['stage_guard']
                g, failed = genuine(mine, obs)
                rec['genuine_clear'], rec['genuine_failed'] = g, failed
                rec['pass'] = bool(rec['report_identical'] and rec['overrides_identical']
                                   and rec['trace']['identical'] and rec['shield']['identical']
                                   and rec['difficulty_values'] == [EASY]
                                   and mine['stage_guard'].get('steps_checked') == mine['decisions']
                                   and (g if committed['report'].get('cleared') else not rep.get('cleared')))
            else:
                ref = TEACHER_S3_REF / f'{seed}'
                for s in ('trace', 'report', 'lasercount'):
                    rec[s] = _cmp(f'{p}.{s}.jsonl.gz', f'{ref}.{s}.jsonl.gz')
                rec['stage_guard'] = json.loads(pathlib.Path(f'{p}.stage.json').read_text())
                rec['pass'] = bool(all(rec[s]['identical'] for s in ('trace', 'report', 'lasercount'))
                                   and rec['difficulty_values'] == [EASY]
                                   and rec['stage_guard'].get('steps_checked') == rep['frames'])
            pathlib.Path(str(p) + '.stderr.txt').unlink()
        else:
            rec['pass'] = False
        res[k] = rec
    res['decisions']['total'] = sum(res['decisions'].values())
    res['all_pass'] = bool(all(res[k]['pass'] for k in jobs) and res['decisions']['total'] <= CHECK_BUDGET)
    (cdir / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res['all_pass'] else 1


def _cpu():
    try:
        for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def run_preconditions(out, events, now=None):
    """All must hold before any sealed episode (tested)."""
    refuse_if_done()
    if not time_ok(now):
        raise SystemExit('SEALED-3 sealed episodes only at >= 2026-12-13 15:00 SGT (07:00Z)')
    if not pathlib.Path(out).name.startswith('sealed_3_'):
        raise SystemExit('output dir must be evidence/sealed_3_<date>')
    hr, plan = ledger_records(events)
    if hr is None or plan is None:
        raise SystemExit('ledger needs the SEALED-3 human_review event and then its experiment_plan')
    chk = json.loads((pathlib.Path(out) / 'checks' / 'checks.json').read_text())
    if not chk.get('all_pass'):
        raise SystemExit('pipeline checks did not pass; no sealed episode is run')
    return hr, plan


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    hr, plan = run_preconditions(out, _events())
    check_model(AGENT_MODEL)
    check_pins()
    for w in WHO:
        (out / w).mkdir(parents=True, exist_ok=True)
    state = {'actual': 0, 'reserved': 0, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'library_sha256': sha256(a.library), 'budget': SEALED_BUDGET, 'nproc': a.nproc, 'cpu': _cpu(),
             'ledger': {'human_review': hr, 'plan': plan},
             'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}
    lock = threading.Lock()
    meta_path = out / 'run_meta.json'
    worst = CAP + EP_SLACK

    def dump():
        meta_path.write_text(json.dumps(state, indent=1, sort_keys=True) + '\n')

    def one(who, seed):
        with lock:
            if not can_launch(state['actual'], state['reserved']):
                state['jobs'].append({'who': who, 'seed': seed, 'skipped': 'budget'})
                dump()
                return
            state['reserved'] += worst
        prefix = out / who / f's3_{seed}'
        rc, wall = _run(_episode_cmd(a, who, seed, prefix, True), str(prefix) + '.stderr.txt')
        dec = read_gz(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else worst
        with lock:
            state['reserved'] -= worst
            state['actual'] += dec
            state['jobs'].append({'who': who, 'seed': seed, 'rc': rc, 'wall_s': wall, 'decisions': dec})
            if rc == 0:
                pathlib.Path(str(prefix) + '.stderr.txt').unlink()
            dump()

    for who in WHO:              # all agent episodes first, then the teacher (cut first)
        with ThreadPoolExecutor(a.nproc) as ex:
            list(ex.map(lambda s: one(who, s), BLOCK_3))
    state['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    dump()
    finalize(out)
    write_manifest(out)
    return 0


def _per_seed_sealed(d, who, seeds):
    """Sealed rows: sealed_eval._per_seed with sealed_task='SEALED-3' (fatal outward + first hit) + value20 /
    difficulty values / genuine clear (M97 observer) / fatal classes."""
    import sealed_eval as se
    per = se._per_seed(pathlib.Path(d), who, seeds, lambda s: f's3_{s}', sealed_task=TASK_ID)
    for r in per:
        if 'alive' not in r:
            continue
        pre = pathlib.Path(d) / f's3_{r["seed"]}'
        rep = read_gz(f'{pre}.report.jsonl.gz')[0]
        r['value20'] = value20(rep)
        r['bombs'] = bombs(rep)
        r['difficulty_values'] = json.loads(pathlib.Path(f'{pre}.m56meta.json').read_text())['reported_difficulty_values']
        if r['difficulty_values'] != [EASY]:
            raise RuntimeError(f'{pre}: difficulty {r["difficulty_values"]}')
        obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
        if int(obs['final']['stage_id']) != STAGE:
            raise RuntimeError(f'{pre}: stage {obs["final"]["stage_id"]}')
        ep = {'report': rep, 'difficulty_values': r['difficulty_values'], 'bombs': r['bombs']}
        r['genuine_clear'], r['genuine_failed'] = genuine(ep, obs) if rep.get('cleared') else (None, [])
        r['boss_max_phase_index'] = obs.get('boss_max_phase_index')
        if who == 'agent':
            j = json.loads(pathlib.Path(f'{pre}.json').read_text())
            r['overrides'] = j['overrides']
            r['fatal_classes'] = {k: j['fatal'].get(k) for k in ('bullet_only', 'both', 'neither', 'laser_proximate',
                                                                  'fatal_transitions')}
    return per


def _per_seed_dev_agent():
    """Dev reference: M85 CP2's committed COMBO-48700 dev episodes (Stage 3 Easy, 20k)."""
    per = []
    for s in DEV_SEEDS:
        j = json.loads((AGENT_DEV_DIR / f'{s}.json').read_text())
        rep = j['report']
        if (j['stage'], j['difficulty'], j['cap'], j['cand'], j['arm']) != (STAGE, EASY, CAP, AGENT_CAND, 'combo') \
                or j['model_sha256'] != AGENT_SHA256:
            raise RuntimeError(f'unexpected M85 dev row {s}')
        per.append({'seed': s, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')),
                    'deaths': rep['deaths'], 'bombs': bombs(rep), 'alive': rep['alive_frames'],
                    'frames': rep['frames'], 'value20': value20(rep), 'overrides': j['overrides']})
    return per


def finalize(out):
    out = pathlib.Path(out)
    meta = json.loads((out / 'run_meta.json').read_text())
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    sealed = {w: _per_seed_sealed(out / w, w, BLOCK_3) for w in WHO}
    dev = {'agent': _per_seed_dev_agent()}
    summ = {'dev': {'agent': summarize(dev['agent']), 'teacher': None},
            'sealed': {w: summarize(sealed[w]) for w in WHO}}
    ov = [r['overrides'] for r in sealed['agent'] if 'overrides' in r]
    res = {'task': TASK_ID, 'report_only': True,
           'note': 'report-only (G2): never used for training, tuning, early stopping, checkpoint selection or method choice',
           'agent': {'name': AGENT_NAME, 'model': str(AGENT_MODEL.relative_to(ROOT)), 'sha256': AGENT_SHA256,
                     'shield': {'h': H_STAR, 'pins': PINS}, 'bombs': 'none (skills forced NONE)'},
           'dev_reference': 'M85 CP2 committed COMBO-48700 dev episodes, Stage 3 Easy 20k '
                            '(evidence/m85_combo_shield_20261210/cp2/s3/m75_arm_of_48700/combo/42152-42167)',
           'reference': 'teacher v3-m3 (M37 path, margin 3, wall mask off as committed, 20k cap), Stage 3 Easy; '
                        'no committed v3-m3 Stage 3 dev run at the 20k cap (M37 s3_m3 used 10k; sealed only)',
           'task_spec': {'stage': STAGE, 'difficulty': EASY, 'character': 'Reimu A', 'skills': 'NONE', 'cap': CAP,
                         'deterministic': True, 'agent_wall_mask': True, 'teacher_wall_mask': False,
                         'value20': '20,000 if cleared else alive frames (QA-15)'},
           'sealed_block': [BLOCK_3[0], BLOCK_3[-1]], 'dev_seed_range': [DEV_SEEDS[0], DEV_SEEDS[-1]],
           'summary': summ,
           'generalisation_gap_dev_minus_sealed': {'agent': gap(summ['dev']['agent'], summ['sealed']['agent']),
                                                   'teacher': None},
           'agent_sealed_overrides': sum(ov) if ov else None,
           'per_seed_sealed': sealed, 'per_seed_dev': dev,
           'decisions': {'sealed_actual': meta['actual'], 'sealed_budget': SEALED_BUDGET,
                         'checks': chk['decisions']['total']},
           'ledger': meta.get('ledger'),
           'skipped_or_failed_jobs': [j for j in meta['jobs'] if j.get('skipped') or j.get('rc') != 0],
           'library_sha256': meta['library_sha256'], 'cpu': meta.get('cpu')}
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    p = out / 'result.json'
    saved = p.read_text()
    old = json.loads(saved)
    try:
        new = finalize(out)
    finally:
        p.write_text(saved)
    same = json.loads(json.dumps(new, sort_keys=True)) == old
    bad = []
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        h, rel = line.split(None, 1)
        if sha256(out / rel) != h:
            bad.append(rel)
    print(json.dumps({'result_reproduced': same, 'manifest_mismatches': bad}))
    return 0 if same and not bad else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
    s = sub.add_parser('checks'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('episode'); lib(s)
    s.add_argument('--who', choices=WHO, required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--cap', type=int, default=CAP)
    s.add_argument('--out-prefix', required=True); s.add_argument('--model', default=str(AGENT_MODEL))
    s.add_argument('--sealed', action='store_true')
    s = sub.add_parser('recompute'); s.add_argument('evidence_dir')
    s = sub.add_parser('finalize'); s.add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        finalize(a.evidence_dir)
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
