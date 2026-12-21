#!/usr/bin/env python3
"""SEALED-5 driver (brief claude/taisei-rsi-worker-brief-20261218-c.md lane A 4; governance G2). CODE AND TESTS ONLY: written before any SEALED-5 task exists; nothing
is played by the worker who wrote it. The supervisor issues the SEALED-5 task itself in a later brief.

User approval (governance G2, 2026-12-01 12:15 SGT): "Sealed-seed milestone checks (governance G2), approved by the user 2026-12-01 12:15 SGT: one pre-chosen agent per
milestone, blocks of 16 sealed seeds used once, report-only, <= 1 per 72 h."

Milestone agent, fixed by the supervisor in Cycle 122 before any number of its DEV side existed: SHORT-143 lineage 48600 with the final stack (M167's counted stack =
FULL + LASER: DB + HOLD1 + LIFE5 + SWEPT+BODY + moving-laser contact 'ltc' + AIM), Stage 5 Lunatic (4), 30,000-frame cap, Reimu A, argmax, wall mask on, Bombs
allowed. The episode is M166's child (m166_full_lasers.cmd_episode: M161's installer order, the pinned layers, record checks) under the DEV driver's names
(sealed5_dev.py, pinned), with ONE difference: the seed gate is this module's. Dev reference: the committed DEV side of SEALED-5 (16 of 16, sealed5_dev.py).
Reference: teacher v3-m3 (M37 path, margin 3, wall mask off as committed, no Bombs) on the same 16 seeds, Stage 5 Lunatic, 30k (sealed4_eval's teacher child, pinned).
Block 5 = 43064-43079 only.

REFUSALS (each tested in test_sealed5_eval.py; checked in `run` AND in every sealed child):
  * any time before 2026-12-19 15:30 SGT (07:30Z);
  * no human_review event that starts with HUMAN_REVIEW_MARK and quotes the user's approval, or no SEALED-5 experiment_plan after it;
  * audit 34 not named in the ledger: an event before the SEALED-5 plan whose intervention, observation or decision names "audit 34" together with "PASS";
  * any seed outside block 5, any row but Stage 5 Lunatic at 30k, any agent but the fixed one (model sha256 pinned and M150's gate), a stack other than M167's;
  * a sealed result already on disk (each seed is played once); output dir not evidence/sealed_5_<date>; failed pipeline checks.
BUDGET: an episode starts only if played + reserved + 30,015 <= 500,000; the 16 agent episodes first, then the teacher (cut first; seeds not run are reported).
GENUINE (fail closed): agent = M112's rule through M166's loader (every layer's record check) + no unexplained invulnerability; teacher = M98's rule without Bombs at
difficulty 4 + final stage 5 + no unexplained invulnerability. REPORT-ONLY: no verdict; dev - sealed = the generalisation gap.
Modes: checks (dev only: an Intel-made M166 S5L episode of this agent reproduced, and the teacher's committed M37 episode), run (sealed), episode (child),
finalize, recompute."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
PINS = {'sealed5_dev.py': '37da1366', 'sealed4_eval.py': '72dff500', 'm167_hard_one_credit.py': '77df6510'}
TASK_ID = 'SEALED-5'
BLOCK_5 = tuple(range(43064, 43080))
SEALED_ALL = range(43000, 43100)
STAGE, LUNATIC, CAP, EP_SLACK, ROW = 5, 4, 30_000, 15, 's5l'
SEALED_BUDGET, CHECK_BUDGET = 500_000, 60_000
EARLIEST_UTC = datetime.datetime(2026, 12, 19, 7, 30, 0, tzinfo=datetime.timezone.utc)      # 15:30 SGT
LINEAGE, AGENT_NAME = 48600, 'SHORT-143-48600 + final stack (FULL + LASER)'
AGENT_SHA256 = 'bb66f088a85faed751b900f15518f1c68f3e17562f56a8b09b31da50486d3247'            # SHORT-143-48600 (M143's gate, M150's pin)
AGENT_CHECK = ('s5l', 182200, 'fanout/results/m166-main-20261217/main-s3/main/s5l/m166_laser_short143_of_48600/bomb/182200')   # Intel-made, M166 ARM
TEACHER_CHECK = (42152, 3, 1, 10_000)
HUMAN_REVIEW_MARK, PLAN_MARK = 'SEALED-5 (worker lane A): record', 'SEALED-5 preregistration'
APPROVAL_QUOTE = ('Sealed-seed milestone checks (governance G2), approved by the user 2026-12-01 12:15 SGT: one '
                  'pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only, <= 1 per 72 h.')
WHO = ('agent', 'teacher')
EVID = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_pins():
    bad = sorted(f for f, h in PINS.items() if not sha256(HERE / f).startswith(h))
    if bad:
        raise SystemExit(f'SEALED-5: pinned file changed: {bad}')


check_pins()
import sealed4_eval as s4  # noqa: E402  (pinned: teacher child, guarded env, summaries)
import sealed5_dev as dv  # noqa: E402  (pinned: M166's child under the DEV names; m167 owns the stack rule)

m167, m166, m112, fec, m150 = dv.m167, dv.m166, dv.m112, dv.fec, dv.m150


# ------------------------------------------------------------------ guards (pure, tested)
def check_episode_seed(seed, who, sealed, stage=STAGE, difficulty=LUNATIC, cap=CAP):
    seed, stage, difficulty, cap = int(seed), int(stage), int(difficulty), int(cap)
    if who not in WHO:
        raise SystemExit(f'unknown player {who}')
    if sealed:
        if seed not in BLOCK_5 or (stage, difficulty, cap) != (STAGE, LUNATIC, CAP):
            raise SystemExit(f'seed {seed} / stage {stage} / difficulty {difficulty} / cap {cap}: sealed episodes are block 5 (43064-43079) on Stage 5 Lunatic at 30k')
        return seed
    if seed in SEALED_ALL:
        raise SystemExit('check episodes never use sealed seeds')
    ok = (who == 'agent' and (seed, stage, difficulty, cap) == (AGENT_CHECK[1], STAGE, LUNATIC, CAP)) or (who == 'teacher' and (seed, stage, difficulty, cap) == TEACHER_CHECK)
    if not ok:
        raise SystemExit(f'check episode {who}/{seed}/stage {stage}/difficulty {difficulty}/cap {cap} not allowed')
    return seed


def time_ok(now=None):
    return (now or datetime.datetime.now(datetime.timezone.utc)) >= EARLIEST_UTC


def require_time(now=None):
    if not time_ok(now):
        raise SystemExit('SEALED-5 sealed episodes only at >= 2026-12-19 15:30 SGT (07:30Z)')


def _names_audit34(e):
    t = ' '.join(str(e.get(k, '')) for k in ('intervention', 'observation', 'decision')).lower()
    return 'audit 34' in t and 'pass' in t


def ledger_records(events):
    """-> (human_review id, audit-34 id, plan id). The plan counts only after the human_review event and after an event that names audit 34's PASS."""
    hr = audit = plan = None
    for e in events:
        iv = str(e.get('intervention', ''))
        if hr is None and e.get('kind') == 'human_review' and iv.startswith(HUMAN_REVIEW_MARK) and APPROVAL_QUOTE in str(e.get('observation', '')):
            hr = e['event_id']
        if audit is None and _names_audit34(e):
            audit = e['event_id']
        if hr is not None and audit is not None and plan is None and e.get('kind') == 'experiment_plan' and iv.startswith(PLAN_MARK):
            plan = e['event_id']
    return hr, audit, plan


def require_ledger(events):
    hr, audit, plan = ledger_records(events)
    if hr is None:
        raise SystemExit('SEALED-5 needs its human_review event quoting the user\'s approval')
    if audit is None:
        raise SystemExit('SEALED-5 needs audit 34 (PASS) named in the ledger')
    if plan is None:
        raise SystemExit('SEALED-5 needs its experiment_plan after the human_review event and the audit 34 record')
    return hr, audit, plan


def refuse_if_done(evid=EVID):
    done = sorted(str(p) for p in pathlib.Path(evid).glob('sealed_5_*/result.json'))
    if done:
        raise SystemExit(f'SEALED-5 already has a result ({done[0]}); each sealed seed is played once')


def can_launch(actual, reserved, budget=SEALED_BUDGET, worst=CAP + EP_SLACK):
    return actual + reserved + worst <= budget


def _events():
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()] if LEDGER.exists() else []


def run_preconditions(out, events, now=None, evid=EVID):
    """All must hold before any sealed episode (tested)."""
    refuse_if_done(evid)
    require_time(now)
    if not pathlib.Path(out).name.startswith('sealed_5_'):
        raise SystemExit('output dir must be evidence/sealed_5_<date>')
    ids = require_ledger(events)
    if not m167.stack_ok(events):
        raise SystemExit("the stack is not M167's counted stack (M166's result event)")
    f = pathlib.Path(out) / 'checks' / 'checks.json'
    if not f.exists() or not json.loads(f.read_text()).get('all_pass'):
        raise SystemExit('pipeline checks did not pass; no sealed episode is run')
    return ids


# ------------------------------------------------------------------ the agent's child (M166's, this module's gate)
def agent_cand():
    return m166.cand(LINEAGE, dv.who())


def agent_sha():
    """The committed SHORT-143-48600 model (M150's gate, which also checks the pinned sha256)."""
    h = m166.committed_model_sha(agent_cand())
    if h is None or h != AGENT_SHA256 or sha256(m166.model_path(agent_cand())) != h:
        raise SystemExit('SEALED-5: the agent model is not the committed SHORT-143-48600')
    return h


OUT = {'dir': None, 'sealed': False}


def seed_allowed(a, events=None):
    """The only gate of the agent's child: the fixed agent and row; sealed block 5 after every refusal is cleared, else the one dev check episode."""
    if a.arm != m166.BOMB or a.cand != agent_cand() or a.dev or a.identity or a.check or (int(a.stage), int(a.difficulty)) != (STAGE, LUNATIC):
        return False
    try:
        if OUT['sealed']:
            require_time()
            require_ledger(_events() if events is None else events)
        check_episode_seed(a.seed, 'agent', OUT['sealed'])
    except SystemExit:
        return False
    return m167.stack_ok(events)


def rebind(out_dir, sealed):
    """M166's module under SEALED-5's names (the DEV driver's binding, with this gate and folder)."""
    OUT.update(dir=pathlib.Path(out_dir), sealed=bool(sealed))
    m166.PREFIX = {w: f'sealed5_{w}_short143_of_' for w in m166.SWITCHES}
    new = dict(TASK_ID=TASK_ID, PREREG_MARK=PLAN_MARK, OUT_DIR=pathlib.Path(out_dir), seed_allowed=seed_allowed,
               ALL_CANDS=[m166.cand(p, w) for w in m166.WHO for p in m166.PARENTS], SEEDS={ROW: list(BLOCK_5 if sealed else [AGENT_CHECK[1]])},
               STAGES={g: (*m166.SD[g], list(BLOCK_5 if sealed else [AGENT_CHECK[1]]) if g == ROW else []) for g in m166.SD})
    vars(m166).update(new)
    m166.REBIND = {**m166.REBIND, **{k: v for k, v in new.items() if k != 'SEEDS'}}
    return m166.bind()


def cmd_episode(argv):
    """argv: episode --who agent|teacher --seed s --out-dir d --out-prefix p [--sealed] --library --resource-path."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'out-dir', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--who', choices=WHO, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--sealed', action='store_true')
    a = ap.parse_args(argv[1:])
    if a.sealed:
        require_time()
        require_ledger(_events())
    if pathlib.Path(f'{a.out_prefix}.json').exists() or pathlib.Path(f'{a.out_prefix}.full.report.jsonl.gz').exists():
        sys.exit('per-seed report already exists; each seed is played once')
    pathlib.Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    if a.who == 'teacher':
        st = (STAGE, LUNATIC, CAP) if a.sealed else TEACHER_CHECK[1:]
        check_episode_seed(a.seed, 'teacher', a.sealed, *st)
        return s4._teacher_episode(argparse.Namespace(library=a.library, resource_path=a.resource_path, stage=st[0], difficulty=st[1], cap=st[2]), a.seed,
                                   pathlib.Path(a.out_prefix))
    check_episode_seed(a.seed, 'agent', a.sealed)
    rebind(a.out_dir, a.sealed)
    agent_sha()
    m112.apply(ROW, 'cp1')
    cmd = m112.apply(ROW, 'cp1').episode_cmd(a, agent_cand(), STAGE, LUNATIC, a.seed, m166.BOMB, a.out_prefix)
    return m166.cmd_episode(cmd[cmd.index('episode'):])


def _episode_cmd(a, who, seed, prefix, out_dir, sealed):
    return [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve()), 'episode', '--library', a.library, '--resource-path', a.resource_path, '--who', who,
            '--seed', str(seed), '--out-dir', str(out_dir), '--out-prefix', str(prefix)] + (['--sealed'] if sealed else [])


def agent_prefix(out_dir, seed):
    return pathlib.Path(out_dir) / 'agent' / ROW / agent_cand() / m166.BOMB / str(seed)


# ------------------------------------------------------------------ genuineness (fail closed) and summaries
def agent_row(out_dir, cp, seed):
    """Through M166's loader (every layer's record check, fail closed) + M112's genuine rule."""
    eps = m166.load(out_dir, cp, ROW, dv.who(), parents=[LINEAGE], seeds=[seed])
    if not eps:
        raise RuntimeError(f'{seed}: no agent episode')
    x = eps[0]
    m112.apply(ROW, 'cp1')
    rep, obs = x['ep']['report'], x['obs']
    gen, failed = m112.genuine(x, ROW) if rep.get('cleared') else (None, [])
    if rep.get('cleared') and int(obs.get('invulnerable_unexplained_alive_frames', 1)) != 0:
        gen, failed = False, sorted(set(failed) | {'unexplained_invulnerability'})
    return {'seed': seed, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')), 'genuine_clear': gen, 'genuine_failed': failed, 'deaths': int(rep['deaths']),
            'bombs': int(rep['bombs_used']), 'alive': int(rep['alive_frames']), 'frames': int(rep['frames']), 'value30': CAP if rep.get('cleared') else int(rep['alive_frames'])}


def teacher_genuine(prefix):
    obs, rep = s4.read_json(f'{prefix}.m97obs.json'), s4.read_gz(f'{prefix}.full.report.jsonl.gz')[0]
    ep = {'report': rep, 'difficulty_values': s4.read_json(f'{prefix}.m56meta.json')['reported_difficulty_values'], 'bombs': int(rep.get('bombs_used') or 0)}
    _, failed = s4.m136mod().m98.genuine(ep, obs, 'teacher', LUNATIC)
    extra = {'stage_5': int(obs.get('final', {}).get('stage_id', -1)) == STAGE, 'no_unexplained_invulnerability': int(obs.get('invulnerable_unexplained_alive_frames', 1)) == 0}
    failed = sorted(set(failed) | {k for k, v in extra.items() if not v})
    return not failed, failed


def teacher_row(prefix, seed):
    rep, guard = s4.read_gz(f'{prefix}.full.report.jsonl.gz')[0], s4.read_json(f'{prefix}.guard.json')
    if (guard['stage_at_reset'], guard['difficulty_at_reset'], guard['steps_checked']) != (STAGE, LUNATIC, rep['frames']):
        raise RuntimeError(f'{prefix}: stage / difficulty record')
    g = teacher_genuine(prefix) if rep.get('cleared') else (None, [])
    return {'seed': seed, 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')), 'genuine_clear': g[0], 'genuine_failed': g[1], 'deaths': int(rep['deaths']),
            'bombs': int(rep.get('bombs_used') or 0), 'alive': int(rep['alive_frames']), 'frames': int(rep['frames']), 'value30': CAP if rep.get('cleared') else int(rep['alive_frames'])}


def summarize(per):
    ok = [r for r in per if 'alive' in r]
    n = len(ok)
    gen = [r['genuine_clear'] for r in ok if r['cleared']]
    return {'episodes': n, 'not_run': [r['seed'] for r in per if 'alive' not in r], 'clears': sum(r['cleared'] for r in ok),
            'genuine_clears': sum(1 for g in gen if g is True) if all(g is not None for g in gen) else None, 'deaths': sum(r['deaths'] for r in ok),
            'bombs': sum(r['bombs'] for r in ok), 'mean_value30': math.fsum(r['value30'] for r in ok) / n if n else None,
            'mean_alive_report_only': math.fsum(r['alive'] for r in ok) / n if n else None, 'decisions': sum(r['frames'] for r in ok)}


def gap(dev, sealed):
    return {k: None if dev.get(k) is None or sealed.get(k) is None else round(dev[k] - sealed[k], 4)
            for k in ('clears', 'genuine_clears', 'deaths', 'mean_value30', 'mean_alive_report_only')}


# ------------------------------------------------------------------ orchestration
def cmd_checks(a):
    """Dev only: the agent's child reproduces the Intel-made M166 S5L ARM episode 48600 / 182200 on every field M166 compares; the teacher's child reproduces the
    committed M37 episode (S3E 42152, 10k)."""
    out = pathlib.Path(a.out_dir)
    cdir = out / 'checks'
    cdir.mkdir(parents=True, exist_ok=False)
    rebind(cdir, False)                                              # before agent_prefix: the parent names the folder the child and the loader use
    res = {'task': TASK_ID, 'library_sha256': sha256(a.library), 'agent_model_sha256': agent_sha(), 'pins': {f: sha256(HERE / f) for f in PINS}, 'driver_sha256': sha256(__file__),
           'cpu': s4._cpu(), 'math_env': s4._math_env()}
    jobs = {'agent': (AGENT_CHECK[1], agent_prefix(cdir, AGENT_CHECK[1])), 'teacher': (TEACHER_CHECK[0], cdir / 'teacher_42152_s3e_10k')}
    with ThreadPoolExecutor(2) as ex:
        futs = {k: ex.submit(s4._run, _episode_cmd(a, k, s, p, cdir, False), f'{cdir}/{k}.stderr.txt') for k, (s, p) in jobs.items()}
        rcs = {k: f.result() for k, f in futs.items()}
    rec = {}
    if rcs['agent'][0] == 0:
        eq = m166.compare_identity(jobs['agent'][1], HERE / AGENT_CHECK[2], m166.ARM)
        rec['agent'] = {'rc': 0, 'identity': eq, 'decisions': s4.read_json(f"{jobs['agent'][1]}.json")['decisions'] if pathlib.Path(f"{jobs['agent'][1]}.json").exists() else None,
                        'pass': bool(eq) and all(eq.values())}
    else:
        rec['agent'] = {'rc': rcs['agent'][0], 'pass': False}
    if rcs['teacher'][0] == 0:
        p, ref = jobs['teacher'][1], s4.TEACHER_S3_REF / str(TEACHER_CHECK[0])
        idn = {s: s4._cmp(f'{p}.{m}.jsonl.gz', f'{ref}.{s}.jsonl.gz') for s, m in (('trace', 'full.trace'), ('report', 'full.report'), ('lasercount', 'lasercount'))}
        rec['teacher'] = {'rc': 0, 'identity': idn, 'decisions': s4.read_gz(f'{p}.full.report.jsonl.gz')[0]['frames'], 'pass': all(x['identical'] for x in idn.values())}
    else:
        rec['teacher'] = {'rc': rcs['teacher'][0], 'pass': False}
    res.update(rec, decisions=sum(r.get('decisions') or 0 for r in rec.values()))
    res['all_pass'] = bool(all(r['pass'] for r in rec.values()) and res['decisions'] <= CHECK_BUDGET)
    (cdir / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['all_pass'] else 1


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    hr, audit, plan = run_preconditions(out, _events())
    rebind(out, True)                                                # before agent_prefix, as in finalize
    agent_sha()
    state = {'actual': 0, 'reserved': 0, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'library_sha256': sha256(a.library),
             'driver_sha256': sha256(__file__), 'budget': SEALED_BUDGET, 'cpu': s4._cpu(), 'ledger': {'human_review': hr, 'audit_34': audit, 'plan': plan}, 'math_env': s4._math_env()}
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
        prefix = agent_prefix(out, seed) if who == 'agent' else out / 'teacher' / f'{ROW}_{seed}'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = s4._run(_episode_cmd(a, who, seed, prefix, out, True), f'{prefix}.stderr.txt')
        try:
            dec = (s4.read_json(f'{prefix}.json')['decisions'] if who == 'agent' else s4.read_gz(f'{prefix}.full.report.jsonl.gz')[0]['frames']) if rc == 0 else worst
        except (OSError, KeyError):
            dec = worst
        with lock:
            state['reserved'] -= worst
            state['actual'] += dec
            state['jobs'].append({'who': who, 'seed': seed, 'rc': rc, 'wall_s': wall, 'decisions': dec})
            dump()
    for who in WHO:                                                  # every agent episode first, then the teacher (cut first)
        with ThreadPoolExecutor(a.nproc) as ex:
            list(ex.map(lambda s: one(who, s), BLOCK_5))
    state['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    dump()
    finalize(out)
    s4.write_manifest(out)
    return 0


def finalize(out):
    out = pathlib.Path(out)
    rebind(out, True)
    meta = s4.read_json(out / 'run_meta.json')
    played = {(j['who'], j['seed']) for j in meta['jobs'] if j.get('rc') == 0}
    lost = sorted((w, s) for w, s in played if not pathlib.Path(f'{agent_prefix(out, s)}.json' if w == 'agent' else out / 'teacher' / f'{ROW}_{s}.full.report.jsonl.gz').exists())
    if lost:
        raise RuntimeError(f'SEALED-5: played episodes without a file where the report looks: {lost}')      # never reported as "not run"
    agent = []
    for s in BLOCK_5:
        try:
            agent.append(agent_row(out, 'agent', s))
        except (RuntimeError, SystemExit, OSError) as e:
            if pathlib.Path(f'{agent_prefix(out, s)}.json').exists():
                raise                                                # a played episode whose records fail their checks stops the report (fail closed)
            agent.append({'seed': s, 'not_run': str(e)[:200]})
    teacher = [teacher_row(out / 'teacher' / f'{ROW}_{s}', s) if pathlib.Path(out / 'teacher' / f'{ROW}_{s}.full.report.jsonl.gz').exists() else {'seed': s} for s in BLOCK_5]
    dev = json.loads((dv.OUT_DIR / 'dev.json').read_text())
    dev_sum = {'episodes': dev['n'], 'clears': dev['clears'], 'genuine_clears': dev['genuine_clears'], 'deaths': dev['deaths'], 'mean_value30': dev['mean_value30'],
               'mean_alive_report_only': dev['mean_alive_report_only']}
    summ = {'dev': {'agent': dev_sum, 'teacher': None}, 'sealed': {'agent': summarize(agent), 'teacher': summarize(teacher)}}
    res = {'task': TASK_ID, 'report_only': True, 'note': 'report-only (G2): never used for training, tuning, early stopping, checkpoint selection or method choice',
           'agent': {'name': AGENT_NAME, 'cand': agent_cand(), 'sha256': agent_sha(), 'stack': m167.COUNTED, 'switches': m167.SWITCHES[m167.COUNTED]},
           'dev_reference': 'committed DEV side of SEALED-5 (evidence/sealed5_dev_20261218/dev.json)',
           'reference': 'teacher v3-m3 (M37 path, margin 3, wall mask off as committed, no Bombs), Stage 5 Lunatic 30k; no dev run',
           'task_spec': {'stage': STAGE, 'difficulty': LUNATIC, 'cap': CAP, 'character': 'Reimu A', 'deterministic': True, 'value30': '30,000 if cleared else alive frames'},
           'sealed_block': [BLOCK_5[0], BLOCK_5[-1]], 'summary': summ, 'generalisation_gap_dev_minus_sealed': {'agent': gap(dev_sum, summ['sealed']['agent']), 'teacher': None},
           'per_seed_sealed': {'agent': agent, 'teacher': teacher}, 'decisions': {'sealed_actual': meta['actual'], 'sealed_budget': SEALED_BUDGET}, 'ledger': meta.get('ledger'),
           'skipped_or_failed_jobs': [j for j in meta['jobs'] if j.get('skipped') or j.get('rc') != 0], 'library_sha256': meta['library_sha256'], 'cpu': meta.get('cpu')}
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    p = out / 'result.json'
    saved = p.read_text()
    try:
        new = finalize(out)
    finally:
        p.write_text(saved)
    same = json.loads(json.dumps(new, sort_keys=True, default=str)) == json.loads(saved)
    print(json.dumps({'result_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('checks', 'run'):
        s = sub.add_parser(mode)
        for k in ('library', 'resource-path', 'out-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=2)
    for mode in ('recompute', 'finalize'):
        sub.add_parser(mode).add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        finalize(a.evidence_dir)
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
