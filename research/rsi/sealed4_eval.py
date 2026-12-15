#!/usr/bin/env python3
"""SEALED-4 (brief claude/taisei-rsi-worker-brief-20261215.md lane A 3; driver written under brief 20261216 lane A 4;
governance G2): sealed-seed generalisation check of milestone 4 = the first Stage 2 Hard clears (M136, counted Cycle 99).

User approval (governance G2, 2026-12-01 12:15 SGT): "Sealed-seed milestone checks (governance G2), approved by the
user 2026-12-01 12:15 SGT: one pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only,
<= 1 per 72 h."  Sealed episodes only inside a supervisor-dispatched SEALED-4 run, only at >= 2026-12-16 15:16 SGT (72 h
after the previous sealed check), on block 4 = 43048-43063 only, with the agent fixed below.

Milestone agent (pre-chosen by the supervisor on dev only in Cycle 98; no other agent may be sealed-evaluated here):
B89-COMBO lineage 48600 = M106 ARM-B index-89 (sha256 49891ff2..., M112's gate) in M136's K1 stack: S30F shield + M98 Bomb
rule + M112 learned-request layer, Bombs allowed. The episode is M136's K1 child sequence (m136_new_rows.cmd_episode for a B89
candidate: m112.apply, M104 stage observer, m112.install_learned, m98.cmd_episode) with ONE difference: M136's seed gate is
replaced by this module's gate. Stage 2, Hard (3), Reimu A, deterministic argmax, wall mask on, 20k cap.
Dev reference: the committed M136 CP2 S2H episodes of the same lineage (42152-42167; 12/16 genuine clears).
Reference: teacher v3-m3 (M37 path, margin 3, wall mask off as committed, no Bombs) on the same 16 seeds, Stage 2 Hard, 20k.
It has no committed Stage 2 Hard dev run (reported sealed only, as SEALED-2 / -3).

Read-only observers on every episode (fail closed): difficulty 3 and stage 2 at reset and at every pre-step state, M97's
native-state observer. Genuine clear: agent = M112's rule (M98 genuine with Bombs allowed + M104's stage check); teacher =
M98's rule without Bombs; both also need final stage 2 and 0 unexplained invulnerable frames.

REPORT-ONLY: nothing downstream may use these numbers for training, tuning, early stopping, checkpoint selection or
method choice. There is no verdict; the generalisation gap = dev - sealed is reported for the agent.

Guards (tested in test_sealed4_eval.py):
  * a sealed episode refuses any seed outside BLOCK_4, any stage / difficulty but Stage 2 / Hard, any cap but 20k, and any time
    before the gate (checked in `run` AND in every sealed child);
  * check episodes accept only: agent dev 42152 and the dev clear 42153 (= committed M136 CP2 episodes), teacher dev 42152 on
    Stage 3 Easy at the 10k cap (= the committed M37 s3_m3 episode; plumbing identity of the teacher path);
  * `run` refuses without passing checks or the ledger records (human_review, then the SEALED-4 experiment_plan), or if any
    evidence/sealed_4_*/result.json exists; a child refuses to overwrite a per-seed report;
  * model sha256 = AGENT_SHA256 = M112's committed gate; m136_new_rows.py is sha256-pinned (it pins m112 / m98 / the shield);
  * budget: an episode is launched only if actual + reserved + 20,015 <= 500,000 sealed decisions; the 16 agent
    episodes run first, then the teacher (cut first); teacher seeds not run are reported, not imputed;
  * fatal outward (survival_dodge_audit) is measured with sealed_task='SEALED-4' (fail closed).
The sealed seed list lives only in this module (no training code imports it). The older sealed drivers are not edited.

Modes: checks (no sealed episode), run (sealed block 4), episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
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

TASK_ID = 'SEALED-4'
BLOCK_4 = tuple(range(43048, 43064))
SEALED_ALL = range(43000, 43100)
DEV_SEEDS = tuple(range(42152, 42168))
AGENT_CHECK_SEEDS = (42152, 42153)       # dev; committed M136 CP2 S2H 48600 episodes (42153 = lowest dev clear, VID-4)
TEACHER_CHECK = (42152, 3, 1, 10_000)    # dev; committed M37 eval/s3_m3/42152 (Stage 3 Easy, 10k cap; identity)
STAGE, HARD, CAP, EP_SLACK = 2, 3, 20_000, 15
ROW = 's2h'
SEALED_BUDGET, CHECK_BUDGET = 500_000, 60_000
JOB_TIMEOUT_S = 2 * 3600
EARLIEST_UTC = datetime.datetime(2026, 12, 16, 7, 16, 0, tzinfo=datetime.timezone.utc)   # 15:16 SGT
TEACHER_MARGIN = 3.0
WHO = ('agent', 'teacher')
LINEAGE = 48600
AGENT_NAME, AGENT_CAND, ARM = 'B89-COMBO-48600', f'm106_bomb_of_{LINEAGE}', 'bomb'
AGENT_SHA256 = '49891ff2a5fede53699e4c7460ffffd5b6ef0eb2b917c29a266a03ae5b9f148a'
AGENT_DEV_DIR = HERE / 'fanout' / 'results' / 'm136-cp2-20261214' / f'cp2-{LINEAGE}' / 'cp2' / ROW / AGENT_CAND / ARM
TEACHER_S3_REF = EVID / 'm37_teacher_policy_20261130' / 'eval' / 's3_m3'
PINS = {'m136_new_rows.py': '7da7ab5961d4fcfe783ce8882a826aefb450896199d46c917afd21eacad9fef0'}
HUMAN_REVIEW_MARK = 'SEALED-4 (worker lane A): record'
PLAN_MARK = 'SEALED-4 preregistration'
APPROVAL_QUOTE = ('Sealed-seed milestone checks (governance G2), approved by the user 2026-12-01 12:15 SGT: one '
                  'pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only, <= 1 per 72 h.')


# ------------------------------------------------------------------ guards (pure, tested)
def check_episode_seed(seed, who, sealed, stage=STAGE, difficulty=HARD, cap=CAP):
    """sealed=True: only block 4 on Stage 2 Hard at 20k. Check episodes: the fixed dev identities."""
    seed, stage, difficulty, cap = int(seed), int(stage), int(difficulty), int(cap)
    if who not in WHO:
        raise SystemExit(f'unknown player {who}')
    if sealed:
        if seed not in BLOCK_4 or (stage, difficulty, cap) != (STAGE, HARD, CAP):
            raise SystemExit(f'seed {seed} / stage {stage} / difficulty {difficulty} / cap {cap}: sealed episodes are block 4 '
                             '(43048-43063) on Stage 2 Hard at the 20k cap')
        return seed
    if seed in SEALED_ALL:
        raise SystemExit('check episodes never use sealed seeds')
    ok = ((who == 'agent' and seed in AGENT_CHECK_SEEDS and (stage, difficulty, cap) == (STAGE, HARD, CAP))
          or (who == 'teacher' and (seed, stage, difficulty, cap) == TEACHER_CHECK))
    if not ok:
        raise SystemExit(f'check episode {who}/{seed}/stage {stage}/difficulty {difficulty}/cap {cap} not allowed')
    return seed


def time_ok(now=None):
    return (now or datetime.datetime.now(datetime.timezone.utc)) >= EARLIEST_UTC


def require_time(now=None):
    if not time_ok(now):
        raise SystemExit('SEALED-4 sealed episodes only at >= 2026-12-16 15:16 SGT (07:16Z)')


def refuse_if_done(evid=EVID):
    done = sorted(str(p) for p in pathlib.Path(evid).glob('sealed_4_*/result.json'))
    if done:
        raise SystemExit(f'SEALED-4 already has a result ({done[0]}); each sealed seed is played once')


def ledger_records(events):
    """-> (human_review id, plan id) recorded for SEALED-4, human_review first (both needed before a sealed run)."""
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


def check_pins():
    bad = sorted(f for f, h in PINS.items() if sha256(HERE / f) != h)
    if bad:
        raise SystemExit(f'pinned file changed: {bad}')


def m136mod():
    check_pins()
    import m136_new_rows as m136
    return m136


def agent_model():
    """The committed milestone model path, gated by AGENT_SHA256 and M112's own committed-sha gate."""
    m136 = m136mod()
    p = pathlib.Path(m136.model_path(AGENT_CAND))
    got = sha256(p)
    if got != AGENT_SHA256 or m136.committed_model_sha(AGENT_CAND) != AGENT_SHA256:
        raise SystemExit(f'model sha256 {got} is not the committed milestone agent {AGENT_SHA256}')
    return p


def can_launch(actual, reserved, budget=SEALED_BUDGET, worst=CAP + EP_SLACK):
    return actual + reserved + worst <= budget


# ------------------------------------------------------------------ pure analysis (tested)
def value20(rep):
    """20,000 if cleared, else alive frames (QA-15)."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def summarize(per):
    from sealed_eval import wilson
    ok = [r for r in per if 'alive' in r]
    n, clears = len(ok), sum(bool(r['cleared']) for r in ok)
    fo = [r.get('fatal_outward') for r in ok]
    gen = [r.get('genuine_clear') for r in ok if r['cleared']]
    fh = [r['first_hit'] for r in ok if r.get('first_hit') is not None]
    return {'episodes': n, 'not_run': [r['seed'] for r in per if 'alive' not in r], 'clears': clears,
            'genuine_clears': sum(1 for g in gen if g is True) if all(g is not None for g in gen) else None,
            'deaths': sum(r['deaths'] for r in ok), 'bombs': sum(r['bombs'] for r in ok),
            'mean_value20': (math.fsum(r['value20'] for r in ok) / n) if n else None,
            'mean_alive_report_only': (math.fsum(r['alive'] for r in ok) / n) if n else None,
            'fatal_outward': sum(fo) if n and all(v is not None for v in fo) else None,
            'distinct_first_hit_decisions': len(set(fh)) if n and all('first_hit' in r for r in ok) else None,
            'clear_rate_wilson95': wilson(clears, n), 'decisions': sum(r['frames'] for r in ok)}


def gap(dev, sealed):
    return {k: None if dev.get(k) is None or sealed.get(k) is None else round(dev[k] - sealed[k], 4)
            for k in ('clears', 'genuine_clears', 'deaths', 'mean_value20', 'mean_alive_report_only')}


def extra_genuine(obs):
    return {'stage_2': int(obs.get('final', {}).get('stage_id', -1)) == STAGE,
            'no_unexplained_invulnerability': int(obs.get('invulnerable_unexplained_alive_frames', 1)) == 0}


# ------------------------------------------------------------------ io helpers
def write_gz(path, rows):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def write_manifest(root, name='SHA256SUMS'):
    root = pathlib.Path(root)
    lines = [f'{sha256(p)}  {p.relative_to(root)}' for p in sorted(root.rglob('*'))
             if p.is_file() and not p.name.startswith('SHA256SUMS')]
    (root / name).write_text('\n'.join(lines) + '\n')


# ------------------------------------------------------------------ native children
def make_guarded_env(base, meta, stage, diff, tsr=None):
    """Fail closed unless the simulator reports the expected stage and difficulty at reset and at every pre-step state
    (read-only); optionally save the native replay at episode end."""
    class Guarded(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            st = self.prev[0]
            meta['stage_at_reset'], meta['difficulty_at_reset'] = int(st.stage_id), int(st.difficulty)
            if (int(st.stage_id), int(st.difficulty)) != (stage, diff):
                raise RuntimeError(f'simulator reports stage {st.stage_id} / difficulty {st.difficulty} at reset')
            return out

        def step(self, action):
            st = self.prev[0]
            if (int(st.stage_id), int(st.difficulty)) != (stage, diff):
                raise RuntimeError(f'stage {st.stage_id} / difficulty {st.difficulty} during the episode')
            meta['steps_checked'] = meta.get('steps_checked', 0) + 1
            return super().step(action)

        def __exit__(self, *exc):
            if tsr is not None:
                self.native.save_replay(str(tsr))
            return super().__exit__(*exc)
    return Guarded


def cmd_episode(a):
    seed = check_episode_seed(a.seed, a.who, a.sealed, a.stage, a.difficulty, a.cap)
    if a.sealed:
        require_time()
        hr, plan = ledger_records(_events())
        if hr is None or plan is None:
            sys.exit('ledger needs the SEALED-4 human_review event and then its experiment_plan')
    prefix = pathlib.Path(a.out_prefix)
    if pathlib.Path(f'{prefix}.full.report.jsonl.gz').exists():
        sys.exit('per-seed report already exists; each seed is played once')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return (_agent_episode if a.who == 'agent' else _teacher_episode)(a, seed, prefix)


def _agent_episode(a, seed, prefix):
    """M136's K1 child sequence with this module's seed gate. Added, read-only: the stage / difficulty guard, the full per-step
    rows (e12.compact_row; fatal outward and first hit) and the replay save."""
    m136 = m136mod()
    import e12_ppo_warmstart as e12
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    model = agent_model()
    m112, m98, m104 = m136.bind(), m136.m98, m136.m104
    m112.TASK_ID = TASK_ID

    def allowed(ns, events=None):
        check_episode_seed(ns.seed, 'agent', a.sealed, ns.stage, ns.difficulty, CAP)
        return ns.cand == AGENT_CAND and ns.arm == ARM and not (ns.dev or ns.check or ns.identity)
    m112.seed_allowed = allowed                              # the one difference to m136.cmd_episode
    m112.apply(ROW, 'cp1')
    m104.install_stage_obs(STAGE)
    m112.install_learned(str(prefix))
    m54._install()                                           # TSKILL3 first (idempotent), then the guard underneath
    smeta = {}
    torch_ppo.TaiseiEnv = make_guarded_env(torch_ppo.TaiseiEnv, smeta, STAGE, HARD, f'{prefix}.tsr')
    orig = torch_ppo.evaluate

    def evaluate(cfg, *args, trace_callback=None, **kw):
        full = []

        def cb(r):
            full.append(e12.compact_row(r))
            trace_callback(r)
        reps = orig(cfg, *args, trace_callback=cb, **kw)
        if smeta.get('steps_checked') != len(full) or int(cfg.max_frames) != CAP:
            raise RuntimeError('stage guard steps != decisions, or wrong cap (fail closed)')
        write_gz(f'{prefix}.full.trace.jsonl.gz', full)
        write_gz(f'{prefix}.full.report.jsonl.gz', [dict(reps[0])])
        pathlib.Path(f'{prefix}.guard.json').write_text(json.dumps(smeta, sort_keys=True) + '\n')
        tsr = pathlib.Path(f'{prefix}.tsr')
        if tsr.exists() and not reps[0].get('won'):
            tsr.unlink()
        return reps
    torch_ppo.evaluate = evaluate
    return m98.cmd_episode(['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', AGENT_CAND,
                            '--model', str(model), '--arm', ARM, '--out-prefix', str(prefix), '--stage', str(STAGE),
                            '--difficulty', str(HARD), '--seed', str(seed)])


def _teacher_episode(a, seed, prefix):
    """Exactly m37_teacher_policy.cmd_episode for variant m3 (wall mask off as committed) on the given stage / difficulty / cap,
    with M97's observer, M56's difficulty observer and the stage / difficulty guard on top."""
    check_pins()
    import m36_teacher_geom as m36
    import m56_normal_gate as m56
    import m7_stage3_lasers as m7
    import m97_s3_clear_confirm as m97
    from risk_aware_teacher import risk_aware_scores_geom
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    lasers, holder, smeta, trace = [], {}, {}, []
    stage, diff = int(a.stage), int(a.difficulty)

    class SpyEnv(torch_ppo.TaiseiEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active), sum(int(l.point_count) for l in active)])
            return super()._observe(snapshot)

    def planner(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), TEACHER_MARGIN)
        return m36.label_of([float(x) for x in sc])
    env = make_guarded_env(m97.make_obs_class(SpyEnv, f'{prefix}.m97obs.json'), smeta, stage, diff, f'{prefix}.tsr')
    torch_ppo.TaiseiEnv = m56.make_observer(env, prefix, diff, {})
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=diff, practice=False,
                    max_frames=int(a.cap))
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=seed, planner=planner, trace_callback=trace.append,
                                 trace_scores=True)
    meta = read_json(f'{prefix}.m56meta.json')
    if meta['reported_difficulty_values'] != [diff] or smeta.get('steps_checked') != len(trace):
        raise RuntimeError(f'difficulty values {meta["reported_difficulty_values"]} / stage checks (fail closed)')
    pathlib.Path(f'{prefix}.guard.json').write_text(json.dumps(smeta, sort_keys=True) + '\n')
    m7.write_gz(f'{prefix}.lasercount.jsonl.gz', lasers)
    m7.write_gz(f'{prefix}.full.trace.jsonl.gz', trace)
    m7.write_gz(f'{prefix}.full.report.jsonl.gz', reports)
    tsr = pathlib.Path(f'{prefix}.tsr')
    if tsr.exists() and not reports[0].get('won'):
        tsr.unlink()
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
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


def _episode_cmd(a, who, seed, prefix, sealed, stage=STAGE, diff=HARD, cap=CAP):
    return [sys.executable, str(pathlib.Path(__file__).resolve()), 'episode', '--library', a.library, '--resource-path',
            a.resource_path, '--who', who, '--seed', str(seed), '--stage', str(stage), '--difficulty', str(diff), '--cap', str(cap),
            '--out-prefix', str(prefix)] + (['--sealed'] if sealed else [])


def _cmp(mine, theirs):
    x, y = read_gz(mine), read_gz(theirs)
    return {'rows': len(x), 'ref_rows': len(y), 'identical': x == y,
            'first_difference': next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)}


def genuine(who, prefix):
    """-> (bool, failed checks) for one committed episode."""
    m136 = m136mod()
    m112 = m136.bind()
    m112.apply(ROW, 'cp1')
    obs = read_json(f'{prefix}.m97obs.json')
    if who == 'agent':
        _, failed = m112.genuine({'prefix': pathlib.Path(prefix), 'ep': read_json(f'{prefix}.json'), 'obs': obs}, ROW)
    else:
        rep = read_gz(f'{prefix}.full.report.jsonl.gz')[0]
        ep = {'report': rep, 'difficulty_values': read_json(f'{prefix}.m56meta.json')['reported_difficulty_values'],
              'bombs': int(rep.get('bombs_used') or 0)}
        _, failed = m136.m98.genuine(ep, obs, 'teacher', HARD)
    failed = sorted(set(failed) | {k for k, v in extra_genuine(obs).items() if not v})
    return not failed, failed


def _cpu():
    try:
        for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def _math_env():
    return {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}


def cmd_checks(a):
    """Pipeline checks, dev seeds only: agent 42152 + 42153 (S2H 20k) == the committed M136 CP2 episodes on every field M136 compares,
    and 42153 is a genuine clear; teacher 42152 (S3E 10k) trace / report / laser counts == the committed M37 episode."""
    cdir = pathlib.Path(a.out_dir) / 'checks'
    cdir.mkdir(parents=True, exist_ok=False)
    m136 = m136mod()
    res = {'task': TASK_ID, 'library_sha256': sha256(a.library), 'agent_model_sha256': sha256(agent_model()), 'pins': dict(PINS),
           'cpu': _cpu(), 'math_env': _math_env(), 'decisions': {}, 'driver_sha256': sha256(__file__)}
    jobs = {f'agent_{s}_s2h': ('agent', s, STAGE, HARD, CAP) for s in AGENT_CHECK_SEEDS}
    jobs['teacher_42152_s3e_10k'] = ('teacher', *TEACHER_CHECK)
    with ThreadPoolExecutor(a.nproc) as ex:
        futs = {k: ex.submit(_run, _episode_cmd(a, w, s, cdir / k, False, st, d, c), f'{cdir / k}.stderr.txt')
                for k, (w, s, st, d, c) in jobs.items()}
        rcs = {k: f.result() for k, f in futs.items()}
    for k, (who, seed, st, d, cap) in jobs.items():
        p, (rc, wall) = cdir / k, rcs[k]
        rec = {'rc': rc, 'wall_s': wall, 'seed': seed, 'stage': st, 'difficulty': d, 'cap': cap, 'pass': False}
        if rc == 0:
            rep = read_gz(f'{p}.full.report.jsonl.gz')[0]
            guard = read_json(f'{p}.guard.json')
            rec.update(frames=rep['frames'], cleared=rep.get('cleared'), deaths=rep['deaths'], alive=rep['alive_frames'], guard=guard)
            res['decisions'][k] = rep['frames']
            ok = guard.get('steps_checked') == rep['frames'] and guard['stage_at_reset'] == st and guard['difficulty_at_reset'] == d
            if who == 'agent':
                ref = AGENT_DEV_DIR / str(seed)
                rec['identity'] = m136.k1_identity_compare(str(p), str(ref))
                want = bool(read_json(f'{ref}.json')['report'].get('cleared'))
                rec['genuine_clear'], rec['genuine_failed'] = genuine('agent', p) if want else (None, [])
                rec['pass'] = bool(ok and all(rec['identity'].values()) and (rec['genuine_clear'] if want else not rep.get('cleared')))
            else:
                ref = TEACHER_S3_REF / str(seed)
                rec['identity'] = {s: _cmp(f'{p}.{m}.jsonl.gz', f'{ref}.{s}.jsonl.gz') for s, m in (
                    ('trace', 'full.trace'), ('report', 'full.report'), ('lasercount', 'lasercount'))}
                rec['pass'] = bool(ok and all(x['identical'] for x in rec['identity'].values()))
            pathlib.Path(f'{p}.stderr.txt').unlink()
        res[k] = rec
    res['decisions']['total'] = sum(res['decisions'].values())
    res['all_pass'] = bool(all(res[k]['pass'] for k in jobs) and res['decisions']['total'] <= CHECK_BUDGET)
    (cdir / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, indent=1, sort_keys=True, default=str))
    return 0 if res['all_pass'] else 1


def run_preconditions(out, events, now=None):
    """All must hold before any sealed episode (tested)."""
    refuse_if_done()
    require_time(now)
    if not pathlib.Path(out).name.startswith('sealed_4_'):
        raise SystemExit('output dir must be evidence/sealed_4_<date>')
    hr, plan = ledger_records(events)
    if hr is None or plan is None:
        raise SystemExit('ledger needs the SEALED-4 human_review event and then its experiment_plan')
    if not read_json(pathlib.Path(out) / 'checks' / 'checks.json').get('all_pass'):
        raise SystemExit('pipeline checks did not pass; no sealed episode is run')
    return hr, plan


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    hr, plan = run_preconditions(out, _events())
    agent_model()
    for w in WHO:
        (out / w).mkdir(parents=True, exist_ok=True)
    state = {'actual': 0, 'reserved': 0, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'library_sha256': sha256(a.library), 'driver_sha256': sha256(__file__), 'budget': SEALED_BUDGET, 'nproc': a.nproc,
             'cpu': _cpu(), 'ledger': {'human_review': hr, 'plan': plan}, 'math_env': _math_env()}
    lock, worst = threading.Lock(), CAP + EP_SLACK

    def dump():
        (out / 'run_meta.json').write_text(json.dumps(state, indent=1, sort_keys=True) + '\n')

    def one(who, seed):
        with lock:
            if not can_launch(state['actual'], state['reserved']):
                state['jobs'].append({'who': who, 'seed': seed, 'skipped': 'budget'})
                dump()
                return
            state['reserved'] += worst
        prefix = out / who / f'{ROW}_{seed}'
        rc, wall = _run(_episode_cmd(a, who, seed, prefix, True), f'{prefix}.stderr.txt')
        dec = read_gz(f'{prefix}.full.report.jsonl.gz')[0]['frames'] if rc == 0 else worst
        with lock:
            state['reserved'] -= worst
            state['actual'] += dec
            state['jobs'].append({'who': who, 'seed': seed, 'rc': rc, 'wall_s': wall, 'decisions': dec})
            if rc == 0:
                pathlib.Path(f'{prefix}.stderr.txt').unlink()
            dump()
    for who in WHO:              # all agent episodes first, then the teacher (cut first)
        with ThreadPoolExecutor(a.nproc) as ex:
            list(ex.map(lambda s: one(who, s), BLOCK_4))
    state['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    dump()
    finalize(out)
    write_manifest(out)
    return 0


def _per_seed_sealed(d, who):
    import sealed_eval as se
    per = se._per_seed(pathlib.Path(d), who, BLOCK_4, lambda s: f'{ROW}_{s}.full', sealed_task=TASK_ID)
    for r in per:
        if 'alive' not in r:
            continue
        pre = pathlib.Path(d) / f'{ROW}_{r["seed"]}'
        rep, guard, obs = read_gz(f'{pre}.full.report.jsonl.gz')[0], read_json(f'{pre}.guard.json'), read_json(f'{pre}.m97obs.json')
        if (guard['stage_at_reset'], guard['difficulty_at_reset'], guard['steps_checked']) != (STAGE, HARD, rep['frames']) \
                or int(obs['final']['stage_id']) != STAGE:
            raise RuntimeError(f'{pre}: stage / difficulty record')
        r['value20'] = value20(rep)
        r['genuine_clear'], r['genuine_failed'] = genuine(who, pre) if rep.get('cleared') else (None, [])
        r['boss_max_phase_index'] = obs.get('boss_max_phase_index')
        if who == 'agent':
            j = read_json(f'{pre}.json')
            if (j['task'], j['cand'], j['seed'], j['model_sha256']) != (TASK_ID, AGENT_CAND, r['seed'], AGENT_SHA256) \
                    or j['report'] != rep:
                raise RuntimeError(f'{pre}: episode record mismatch')
            r['overrides'], r['fallbacks'] = j['overrides'], j['fallbacks']
    return per


def _per_seed_dev_agent():
    """Dev reference: the committed M136 CP2 S2H episodes of the same lineage."""
    per = []
    for s in DEV_SEEDS:
        j = read_json(AGENT_DEV_DIR / f'{s}.json')
        rep = j['report']
        if (j['stage'], j['difficulty'], j['cap'], j['cand'], j['arm'], j['seed'], j['model_sha256']) != (
                STAGE, HARD, CAP, AGENT_CAND, ARM, s, AGENT_SHA256):
            raise RuntimeError(f'unexpected M136 dev row {s}')
        g = genuine('agent', AGENT_DEV_DIR / str(s)) if rep.get('cleared') else (None, [])
        per.append({'seed': s, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')), 'deaths': rep['deaths'],
                    'bombs': rep['bombs_used'], 'alive': rep['alive_frames'], 'frames': rep['frames'], 'value20': value20(rep),
                    'overrides': j['overrides'], 'genuine_clear': g[0], 'genuine_failed': g[1]})
    return per


def finalize(out):
    out = pathlib.Path(out)
    meta, chk = read_json(out / 'run_meta.json'), read_json(out / 'checks' / 'checks.json')
    sealed = {w: _per_seed_sealed(out / w, w) for w in WHO}
    dev = _per_seed_dev_agent()
    summ = {'dev': {'agent': summarize(dev), 'teacher': None}, 'sealed': {w: summarize(sealed[w]) for w in WHO}}
    res = {'task': TASK_ID, 'report_only': True,
           'note': 'report-only (G2): never used for training, tuning, early stopping, checkpoint selection or method choice',
           'agent': {'name': AGENT_NAME, 'cand': AGENT_CAND, 'sha256': AGENT_SHA256, 'bombs': 'allowed',
                     'stack': 'M136 K1 = M112 B89 child (S30F shield + M98 Bomb rule + learned-request layer)', 'pins': dict(PINS)},
           'dev_reference': 'committed M136 CP2 S2H episodes of lineage 48600 (fanout/results/m136-cp2-20261214/cp2-48600)',
           'reference': 'teacher v3-m3 (M37 path, margin 3, wall mask off as committed, no Bombs), Stage 2 Hard 20k; no dev run',
           'task_spec': {'stage': STAGE, 'difficulty': HARD, 'character': 'Reimu A', 'cap': CAP, 'deterministic': True,
                         'agent_wall_mask': True, 'teacher_wall_mask': False, 'value20': '20,000 if cleared else alive frames'},
           'sealed_block': [BLOCK_4[0], BLOCK_4[-1]], 'dev_seed_range': [DEV_SEEDS[0], DEV_SEEDS[-1]], 'summary': summ,
           'generalisation_gap_dev_minus_sealed': {'agent': gap(summ['dev']['agent'], summ['sealed']['agent']), 'teacher': None},
           'per_seed_sealed': sealed, 'per_seed_dev': {'agent': dev},
           'decisions': {'sealed_actual': meta['actual'], 'sealed_budget': SEALED_BUDGET, 'checks': chk['decisions']['total']},
           'ledger': meta.get('ledger'),
           'skipped_or_failed_jobs': [j for j in meta['jobs'] if j.get('skipped') or j.get('rc') != 0],
           'library_sha256': meta['library_sha256'], 'cpu': meta.get('cpu')}
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    p = out / 'result.json'
    saved = p.read_text()
    try:
        new = finalize(out)
    finally:
        p.write_text(saved)
    same = json.loads(json.dumps(new, sort_keys=True)) == json.loads(saved)
    bad = [rel for h, _, rel in (x.partition('  ') for x in (out / 'SHA256SUMS').read_text().splitlines()) if sha256(out / rel) != h]
    print(json.dumps({'result_reproduced': same, 'manifest_mismatches': bad}))
    return 0 if same and not bad else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('checks', 'run', 'episode'):
        s = sub.add_parser(mode)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if mode != 'episode':
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nproc', type=int, default=2)
            continue
        s.add_argument('--who', choices=WHO, required=True)
        for k, d in (('seed', None), ('stage', STAGE), ('difficulty', HARD), ('cap', CAP)):
            s.add_argument(f'--{k}', type=int, default=d, required=d is None)
        s.add_argument('--out-prefix', required=True)
        s.add_argument('--sealed', action='store_true')
    for mode in ('recompute', 'finalize'):
        sub.add_parser(mode).add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        finalize(a.evidence_dir)
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
