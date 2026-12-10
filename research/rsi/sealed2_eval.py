#!/usr/bin/env python3
"""SEALED-2 (brief claude/taisei-rsi-worker-brief-20261210-d.md rank 1; governance G2): sealed-seed generalisation
check of milestone 2 = the first Stage 1 Hard clears (M89, audited PASS in auditor run 17).

User approval (governance G2, 2026-12-01 12:15 SGT): "Sealed-seed milestone checks (governance G2), approved by the
user 2026-12-01 12:15 SGT: one pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only,
<= 1 per 72 h."  Dispatch: supervisor Cycle 57 (2026-12-10 ~11:35 SGT) authorised SEALED-2 for this session only, on
block 2 = 43016-43031, with the agent fixed below.

Milestone agent (chosen by the supervisor on dev only, brief 2026-12-10-c/-d; no other agent may be sealed-evaluated
here): COMBO-48500 = M75 evidence/m75_scale_ppo_20261209/m75_arm_of_48500/cp3_model_phase107.pt (sha256 57a8e07c...)
+ the M81 test-time shield h* = 30 (tti_shield.py 1ceaa6d4..., m81_tti_shield.py ac5913c9..., pinned), exactly
M89's COMBO path (m89_hard_probe.cmd_episode, arm 'combo'): TSKILL3 v1 (m54._install), torch_ppo.evaluate
deterministic argmax, wall mask on, skills NONE, Stage 1, difficulty Hard (3), Reimu A, 20k cap, M56 difficulty
observer (fails closed at reset and at every pre-step state). Dev reference = M89 CP2's committed COMBO-48500 dev
episodes (7/16 clears, 35 deaths).
Reference: teacher v3-m3 (M37 path, margin 3, wall mask off as committed, 20k cap) on the same 16 seeds, Stage 1
Hard, under the same M56 observer. No committed v3-m3 Hard dev run exists (report sealed only for it).

REPORT-ONLY: nothing downstream may use these numbers for training, tuning, early stopping, checkpoint selection or
method choice. There is no verdict; the generalisation gap = dev - sealed is reported for the agent.

Guards (tested in test_sealed2_eval.py):
  * a sealed episode refuses any seed outside BLOCK_2; check episodes accept only their fixed check seeds
    (agent: dev 42152 = a committed M89 CP2 episode re-simulated; teacher: dev 42152 Easy = the committed M37 episode
    re-simulated, and the lane-A check seed 133900 on Hard for the difficulty observer);
  * `run` refuses if any evidence/sealed_2_*/result.json exists; a child refuses to overwrite a per-seed report;
  * the agent model sha256 must equal AGENT_SHA256 and M75's SHA256SUMS line; the shield modules are sha256-pinned;
  * budget: an episode is launched only if actual + reserved + 20,015 <= 500,000 sealed decisions; the 16 agent
    episodes run first, then the teacher; teacher seeds not run are reported, not imputed;
  * fatal outward (survival_dodge_audit) is measured with sealed_task='SEALED-2' (QA-17 opt-in, fail closed QA-18).
The sealed seed list lives only in this module (no training code imports it).

Modes: checks (no sealed episode), run (sealed block 2), episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'SEALED-2'
BLOCK_2 = tuple(range(43016, 43032))
SEALED_ALL = range(43000, 43100)
DEV_SEEDS = tuple(range(42152, 42168))
AGENT_CHECK_SEED = 42152                 # dev; M89 CP2 committed COMBO-48500 episode (re-simulated, identity)
TEACHER_CHECK_EASY = 42152               # dev; M37 committed eval/s1_m3/42152 (re-simulated, identity; as SEALED-1)
TEACHER_CHECK_HARD = 133900              # lane-A check seed (scanned free) -- difficulty observer on the teacher path
HARD, STAGE, CAP, EP_SLACK = 3, 1, 20_000, 15
SEALED_BUDGET = 500_000
CHECK_BUDGET = 80_000
JOB_TIMEOUT_S = 2 * 3600
H_STAR = 30
TEACHER_MARGIN = 3.0
WHO = ('agent', 'teacher')
M75_DIR = EVID / 'm75_scale_ppo_20261209'
AGENT_CAND = 'm75_arm_of_48500'
AGENT_REL = f'{AGENT_CAND}/cp3_model_phase107.pt'
AGENT_MODEL = M75_DIR / AGENT_REL
AGENT_SHA256 = '57a8e07ca2e37e7c1334eaa1d69f10e281cd64ce0a79b3e94ce0a5f44e507030'
M89_DIR = EVID / 'm89_hard_probe_20261210'
AGENT_DEV_DIR = M89_DIR / 'cp2' / 'combo' / AGENT_CAND           # <seed>.json / .trace / .shield / .m56obs
M37_DIR = EVID / 'm37_teacher_policy_20261130'
TEACHER_EASY_REF = M37_DIR / 'eval' / 's1_m3'                      # <seed>.*
PINS = {'tti_shield.py': '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd',
        'm81_tti_shield.py': 'ac5913c9b63656b18f6237b7eb5bbc184b5e2224f9942ed30586583d14450ea0',
        'm56_normal_gate.py': '7cfff7599295c0401f3e1ee7f5d279164fccb5264a2791b13fd028a74698f00b'}
APPROVAL_QUOTE = ('Sealed-seed milestone checks (governance G2), approved by the user 2026-12-01 12:15 SGT: one '
                  'pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only, <= 1 per 72 h.')


# ------------------------------------------------------------------ guards (pure, tested)
def check_episode_seed(seed, who, sealed, difficulty=HARD):
    """sealed=True: only block 2 on Hard. Check episodes: agent dev 42152 Hard; teacher dev 42152 Easy or 133900 Hard."""
    seed = int(seed)
    if sealed:
        if seed not in BLOCK_2 or int(difficulty) != HARD:
            raise SystemExit(f'seed {seed} / difficulty {difficulty}: sealed episodes are block 2 (43016-43031) on Hard')
        return seed
    if seed in SEALED_ALL:
        raise SystemExit('check episodes never use sealed seeds')
    ok = ((who == 'agent' and seed == AGENT_CHECK_SEED and int(difficulty) == HARD)
          or (who == 'teacher' and ((seed == TEACHER_CHECK_EASY and int(difficulty) == 1)
                                    or (seed == TEACHER_CHECK_HARD and int(difficulty) == HARD))))
    if not ok:
        raise SystemExit(f'check episode {who}/{seed}/difficulty {difficulty} not allowed')
    return seed


def existing_results(evid=EVID):
    return sorted(str(p) for p in pathlib.Path(evid).glob('sealed_2_*/result.json'))


def refuse_if_done(evid=EVID):
    done = existing_results(evid)
    if done:
        raise SystemExit(f'SEALED-2 already has a result ({done[0]}); each sealed seed is played once')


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
    """per: [{'seed', 'cleared', 'won', 'deaths', 'bombs', 'alive', 'frames', 'value20', ...} | {'seed', 'status'}]."""
    import math
    from sealed_eval import wilson
    ok = [r for r in per if 'alive' in r]
    n = len(ok)
    clears = sum(bool(r['cleared']) for r in ok)
    fo = [r.get('fatal_outward') for r in ok]
    fh = [r['first_hit'] for r in ok if r.get('first_hit') is not None]
    return {'episodes': n, 'not_run': [r['seed'] for r in per if 'alive' not in r], 'clears': clears,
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
def cmd_episode(a):
    seed = check_episode_seed(a.seed, a.who, a.sealed, a.difficulty)
    prefix = pathlib.Path(a.out_prefix)
    if pathlib.Path(f'{prefix}.report.jsonl.gz').exists():
        sys.exit('per-seed report already exists; each seed is played once')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if a.who == 'agent':
        return _agent_episode(a, seed, prefix)
    return _teacher_episode(a, seed, prefix)


def _agent_episode(a, seed, prefix):
    """Exactly m89_hard_probe.cmd_episode for arm 'combo' (M75 index-107 + M81 shield h* = 30, Stage 1 Hard 20k, M56
    observer), with the sealed-block guard instead of M89's seed guard. Adds (read-only) the full per-step trace rows
    (e12.compact_row) for fatal outward / first hit, and the replay save of won episodes."""
    import e12_ppo_warmstart as e12
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    import m7_stage3_lasers as m7
    import m81_tti_shield as m81
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pins()
    m81._single_thread()
    check_model(a.model)
    m54._install()                                          # TSKILL3 v1 (the model's input schema)

    class Save(torch_ppo.TaiseiEnv):                        # replay save only (read-only)
        def __exit__(self, *exc):
            self.native.save_replay(f'{prefix}.tsr')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = m56.make_observer(Save, prefix, HARD, {})
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=HARD,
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
    if meta['reported_difficulty_values'] != [HARD]:
        raise RuntimeError(f'difficulty values {meta["reported_difficulty_values"]} (fail closed)')
    res = {'task': TASK_ID, 'who': 'agent', 'cand': AGENT_CAND, 'arm': 'combo', 'h': H_STAR, 'stage': STAGE,
           'difficulty': HARD, 'difficulty_values': meta['reported_difficulty_values'], 'seed': seed, 'cap': CAP,
           'report': rep, 'decisions': len(trace), 'overrides': sum(t[2] for t in trace),
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal,
           'death_decisions': [e['action_index'] for e in events], 'model_sha256': sha256(a.model),
           'value20': value20(rep), 'bombs': bombs(rep)}
    write_gz(f'{prefix}.trace.jsonl.gz', full)              # full rows (sealed_eval._per_seed format)
    write_gz(f'{prefix}.m89trace.jsonl.gz', trace)          # M89's compact trace format (identity check)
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
    """Exactly m37_teacher_policy.cmd_episode for variant m3, part s1 (20k cap, wall mask off as committed), with the
    difficulty passed explicitly and M56's read-only difficulty observer on top."""
    import m36_teacher_geom as m36
    import m56_normal_gate as m56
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

        def __exit__(self, *exc):
            self.native.save_replay(f'{prefix}.tsr')
            return super().__exit__(*exc)

    def planner(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), TEACHER_MARGIN)
        return m36.label_of([float(x) for x in sc])

    diff = int(a.difficulty)
    torch_ppo.TaiseiEnv = m56.make_observer(SpyEnv, prefix, diff, {})
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=diff,
                    practice=False, max_frames=CAP)
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=seed, planner=planner,
                                 trace_callback=trace.append, trace_scores=True)
    meta = json.loads(pathlib.Path(f'{prefix}.m56meta.json').read_text())
    if meta['reported_difficulty_values'] != [diff]:
        raise RuntimeError(f'difficulty values {meta["reported_difficulty_values"]} (fail closed)')
    m7.write_gz(f'{prefix}.trace.jsonl.gz', trace)
    m7.write_gz(f'{prefix}.report.jsonl.gz', reports)
    m7.write_gz(f'{prefix}.lasercount.jsonl.gz', lasers)
    tsr = pathlib.Path(f'{prefix}.tsr')
    if a.sealed and tsr.exists() and not reports[0].get('won'):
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


def _episode_cmd(a, who, seed, prefix, sealed, difficulty=HARD):
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'episode', *_lib(a), '--who', who,
           '--seed', str(seed), '--difficulty', str(difficulty), '--out-prefix', str(prefix),
           '--model', str(AGENT_MODEL)]
    return cmd + (['--sealed'] if sealed else [])


def _cmp(mine, theirs):
    x, y = read_gz(mine), read_gz(theirs)
    return {'rows': len(x), 'ref_rows': len(y), 'identical': x == y,
            'first_difference': next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)}


def cmd_checks(a):
    """Pipeline checks (no sealed episode):
      agent  dev 42152 Hard: report / M89-format trace / shield rows / M56 observer rows == M89 CP2 committed
             cp2/combo/m75_arm_of_48500/42152.*;
      teacher dev 42152 Easy: trace / report / lasercount == M37 committed eval/s1_m3/42152.* (as SEALED-1);
      teacher 133900 Hard (lane-A check seed): difficulty 3 at reset and every step, rc 0."""
    check_pins()
    out = pathlib.Path(a.out_dir)
    cdir = out / 'checks'
    cdir.mkdir(parents=True, exist_ok=False)
    res = {'task': TASK_ID, 'library_sha256': sha256(a.library), 'agent_model_sha256': check_model(AGENT_MODEL),
           'pins': {f: sha256(HERE / f) for f in PINS}, 'cpu': _cpu(), 'decisions': {},
           'check_seed_scan': seed_scan_check()}
    if not res['check_seed_scan']['free']:
        (cdir / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
        sys.exit('check seed 133900 not free')
    jobs = {'agent_42152_hard': ('agent', AGENT_CHECK_SEED, HARD),
            'teacher_42152_easy': ('teacher', TEACHER_CHECK_EASY, 1),
            'teacher_133900_hard': ('teacher', TEACHER_CHECK_HARD, HARD)}
    with ThreadPoolExecutor(2) as ex:
        futs = {k: ex.submit(_run, _episode_cmd(a, w, s, cdir / k, False, d), str(cdir / k) + '.stderr.txt')
                for k, (w, s, d) in jobs.items()}
        rcs = {k: f.result() for k, f in futs.items()}
    for k, (who, seed, diff) in jobs.items():
        p = cdir / k
        rc, wall = rcs[k]
        rec = {'rc': rc, 'wall_s': wall, 'seed': seed, 'difficulty': diff}
        if rc == 0:
            meta = json.loads(pathlib.Path(f'{p}.m56meta.json').read_text())
            rec['difficulty_values'] = meta['reported_difficulty_values']
            rep = read_gz(f'{p}.report.jsonl.gz')[0]
            rec.update(frames=rep['frames'], won=rep.get('won'), cleared=rep.get('cleared'), deaths=rep['deaths'],
                       alive=rep['alive_frames'])
            res['decisions'][k] = rep['frames']
            if k == 'agent_42152_hard':
                ref = AGENT_DEV_DIR / f'{seed}'
                committed = json.loads(pathlib.Path(f'{ref}.json').read_text())
                mine = json.loads(pathlib.Path(f'{p}.json').read_text())
                rec['report_identical'] = mine['report'] == committed['report']
                rec['overrides_identical'] = mine['overrides'] == committed['overrides']
                rec['death_decisions_identical'] = mine['death_decisions'] == committed['death_decisions']
                rec['trace'] = _cmp(f'{p}.m89trace.jsonl.gz', f'{ref}.trace.jsonl.gz')
                rec['shield'] = _cmp(f'{p}.shield.jsonl.gz', f'{ref}.shield.jsonl.gz')
                rec['m56obs'] = _cmp(f'{p}.m56obs.jsonl.gz', f'{ref}.m56obs.jsonl.gz')
                rec['pass'] = bool(rec['report_identical'] and rec['overrides_identical']
                                   and rec['death_decisions_identical'] and rec['trace']['identical']
                                   and rec['shield']['identical'] and rec['m56obs']['identical']
                                   and rec['difficulty_values'] == [HARD])
            elif k == 'teacher_42152_easy':
                ref = TEACHER_EASY_REF / f'{seed}'
                for s in ('trace', 'report', 'lasercount'):
                    rec[s] = _cmp(f'{p}.{s}.jsonl.gz', f'{ref}.{s}.jsonl.gz')
                rec['pass'] = bool(all(rec[s]['identical'] for s in ('trace', 'report', 'lasercount'))
                                   and rec['difficulty_values'] == [1])
            else:
                rec['pass'] = rec['difficulty_values'] == [HARD]
            pathlib.Path(str(p) + '.stderr.txt').unlink()
        else:
            rec['pass'] = False
        res[k] = rec
    res['decisions']['total'] = sum(res['decisions'].values())
    res['all_pass'] = bool(all(res[k]['pass'] for k in jobs) and res['decisions']['total'] <= CHECK_BUDGET)
    (cdir / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res['all_pass'] else 1


def seed_scan_check():
    """M91 scan rule on the lane-A check seed 133900: evidence + fan-out result seed-keyed integers (m72 rule), ledger
    seed keys, M91's used / forbidden ranges (M91 used 130000-132999 and 133500)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m91_hard_curriculum as m91
    s = TEACHER_CHECK_HARD
    vals, files = m72.evidence_seed_values(skip_prefix='sealed_2_')
    rv, rf = m72.evidence_seed_values(root=HERE / 'fanout' / 'results', skip_prefix='sealed-2')
    evs = [json.loads(l) for l in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    hits = [[f, v] for f, v in vals + rv if v == s]
    lh = [[i, v] for i, v in led if v == s]
    uo = [u for u in m91.used_ranges() + [(130000, 132999), (133500, 133500)] if u[0] <= s <= u[1]]
    return {'seed': s, 'evidence_hits': hits[:5], 'ledger_hits': lh[:5], 'used_overlaps': uo,
            'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_a': 130000 <= s <= 139999, 'free': not hits and not lh and not uo}


def _cpu():
    try:
        for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def cmd_run(a):
    refuse_if_done()
    out = pathlib.Path(a.out_dir)
    if not out.name.startswith('sealed_2_'):
        sys.exit('output dir must be evidence/sealed_2_<date>')
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    if not chk.get('all_pass'):
        sys.exit('pipeline checks did not pass; no sealed episode is run')
    check_model(AGENT_MODEL)
    check_pins()
    for w in WHO:
        (out / w).mkdir(parents=True, exist_ok=True)
    state = {'actual': 0, 'reserved': 0, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'library_sha256': sha256(a.library), 'budget': SEALED_BUDGET, 'nproc': a.nproc, 'cpu': _cpu()}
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
        prefix = out / who / f'h_{seed}'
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
            list(ex.map(lambda s: one(who, s), BLOCK_2))
    state['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    dump()
    finalize(out)
    write_manifest(out)
    return 0


def _per_seed_sealed(d, who, seeds):
    """Sealed rows: sealed_eval._per_seed with sealed_task='SEALED-2' (fatal outward + first hit) + value20 /
    difficulty values / fatal classes."""
    import sealed_eval as se
    per = se._per_seed(pathlib.Path(d), who, seeds, lambda s: f'h_{s}', sealed_task=TASK_ID)
    for r in per:
        if 'alive' not in r:
            continue
        pre = pathlib.Path(d) / f'h_{r["seed"]}'
        rep = read_gz(f'{pre}.report.jsonl.gz')[0]
        r['value20'] = value20(rep)
        r['bombs'] = bombs(rep)
        r['difficulty_values'] = json.loads(pathlib.Path(f'{pre}.m56meta.json').read_text())['reported_difficulty_values']
        if r['difficulty_values'] != [HARD]:
            raise RuntimeError(f'{pre}: difficulty {r["difficulty_values"]}')
        if who == 'agent':
            j = json.loads(pathlib.Path(f'{pre}.json').read_text())
            r['overrides'] = j['overrides']
            r['fatal_classes'] = {k: j['fatal'].get(k) for k in ('bullet_only', 'both', 'neither', 'laser_proximate',
                                                                  'fatal_transitions')}
    return per


def _per_seed_dev_agent():
    """Dev reference: M89 CP2's committed COMBO-48500 dev episodes (Hard, 20k)."""
    per = []
    for s in DEV_SEEDS:
        j = json.loads((AGENT_DEV_DIR / f'{s}.json').read_text())
        rep = j['report']
        if j['difficulty_values'] != [HARD] or j['cand'] != AGENT_CAND or j['arm'] != 'combo':
            raise RuntimeError(f'unexpected M89 dev row {s}')
        per.append({'seed': s, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')),
                    'deaths': rep['deaths'], 'bombs': bombs(rep), 'alive': rep['alive_frames'],
                    'frames': rep['frames'], 'value20': value20(rep), 'overrides': j['overrides']})
    return per


def finalize(out):
    out = pathlib.Path(out)
    meta = json.loads((out / 'run_meta.json').read_text())
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    sealed = {w: _per_seed_sealed(out / w, w, BLOCK_2) for w in WHO}
    dev = {'agent': _per_seed_dev_agent()}
    summ = {'dev': {'agent': summarize(dev['agent']), 'teacher': None},
            'sealed': {w: summarize(sealed[w]) for w in WHO}}
    ov = [r['overrides'] for r in sealed['agent'] if 'overrides' in r]
    res = {'task': TASK_ID, 'report_only': True,
           'note': 'report-only (G2): never used for training, tuning, early stopping, checkpoint selection or method choice',
           'agent': {'name': 'COMBO-48500', 'model': str(AGENT_MODEL.relative_to(ROOT)), 'sha256': AGENT_SHA256,
                     'shield': {'h': H_STAR, 'pins': PINS}},
           'reference': 'teacher v3-m3 (M37 path, margin 3, wall mask off as committed, 20k cap), Stage 1 Hard; '
                        'no committed v3-m3 Hard dev run (sealed only)',
           'task_spec': {'stage': STAGE, 'difficulty': HARD, 'character': 'Reimu A', 'skills': 'NONE', 'cap': CAP,
                         'deterministic': True, 'agent_wall_mask': True, 'teacher_wall_mask': False,
                         'value20': '20,000 if cleared else alive frames (QA-15)'},
           'sealed_block': [BLOCK_2[0], BLOCK_2[-1]], 'dev_seed_range': [DEV_SEEDS[0], DEV_SEEDS[-1]],
           'summary': summ,
           'generalisation_gap_dev_minus_sealed': {'agent': gap(summ['dev']['agent'], summ['sealed']['agent']),
                                                   'teacher': None},
           'agent_sealed_overrides': sum(ov) if ov else None,
           'per_seed_sealed': sealed, 'per_seed_dev': dev,
           'decisions': {'sealed_actual': meta['actual'], 'sealed_budget': SEALED_BUDGET,
                         'checks': chk['decisions']['total']},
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
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('episode'); lib(s)
    s.add_argument('--who', choices=WHO, required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--difficulty', type=int, default=HARD)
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
