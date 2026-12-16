#!/usr/bin/env python3
"""M163 (LONG, lane A): one policy trained with the death-bomb rule AND the swept contact inputs -- TRAINING driver (evaluation: m163_both_eval.py).

Brief claude/taisei-rsi-worker-brief-20261217-c.md, lane A 1 (supervisor Cycle 116).
H163: 36 more phases from DBT-179 with the death-bomb rule in the rollouts AND the swept contact test in the 18 time-to-impact inputs give a policy
that clears more ALONE than DBT-179.

THIN WRAPPER: every piece is imported from a pinned file, none is edited or copied.
  recipe    m149_long_scale.py (dd48799c...), SEGMENT 2 = indices 180..215: schedule, caps, torch seeds, rollout block 176000-178399, the parent's
            episode counter continues (m149.prepare149), so no rollout seed is used twice inside a chain;
  death-bomb rule in the rollouts   m153_teach_deathbomb.install_db_rollout (038a9431...);
  swept contact test in the inputs  m157_swept_inputs.install_swept (74ac9b78...), in rollouts, window replay and evaluation.
ARM = DBS-215, three lineages. Parent model + Adam = M153's committed index-179 models (DBT-179, sha pinned below); aux FIFO windows = M153's OWN indices
172..179 by digest-checked replay under the swept wrapper (the stored inputs are swept; the labels of these eight phases are the OLD shield's).
Segment sources: 1 = M153's chain 144..179, 2 = this task's chain 180..215, 3 = replay of this task's chain (audit only).

Order inside one phase process: install_swept (the feature block) -> install_db_rollout (BombGuard, optimize check) -> M106's rollout patch. The shield and
the M98 Bomb rule read the policy's input vector, hence the swept values; the death-bomb rule reads only alive / death timer / skill mask / pending.
Records per phase: db/phase<j>.json (M153's), swept/phase<j>.json (M157's, plus `rule`: the t values the M98 rule acted on).

Step 0 (`m163-checks`, before the preregistration; Intel only, lineage 48600, both committed phases were made on Intel):
  (a) each wrapper alone in THIS child = the committed phase 144 of its own task, rollouts, labels, rows and all update statistics: `identity_db` (death-bomb
      rule, old inputs) == M153; `identity_swept` (swept inputs, no rule) == M157. One window replay 136..143 (M157's pinned child, both input sets);
  (b) both on: plumbing phases at index 180 from DBT-179 (PLUMBING; standing smoke seeds, never counted) until one holds >= 1 accepted death-bomb; in every
      one labels = confirmed Bombs, stored log-probability = the executed skill's, stored inputs = M157's independent recomputation on every row;
  (c) the shield rows and the M98 rule's requests carry the swept frames, and some of them differ from the old test's;
  (d) the window replay 172..179 is digest-equal.
Modes: phase / restore (children), m163-checks, m163-train (runner), audit, train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))

PINS = {'m149_long_scale.py': 'dd48799c47cc1584deed813622473b222ac905003239e217c92e85c5ca840acb',
        'm153_teach_deathbomb.py': '038a9431d57f15c246493ca73d8e500720659a37886e58e8b6107de9a1ec8cfd',
        'm157_swept_inputs.py': '74ac9b78549b4bbaac4abe164126bf0517ad39b64d2878bfe65bc26adf53c3f0'}
for _f, _h in PINS.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M163: the pinned {_f} differs')
import m157_swept_inputs as m157  # noqa: E402  (pinned; pins m153, m155_contact_check, tti_fork_swept, obs_tskill3)

m153, m149, m143, m139 = m157.m153, m157.m149, m157.m143, m157.m139
TASK_ID, EXPERIMENT, PREREG_MARK = 'M163', 'E57teachboth', 'M163 preregistration'
OUT_DIR = HERE / 'evidence' / 'm163_teach_both_20261217'
RESULTS, PARENTS = m153.RESULTS, list(m153.PARENTS)
DBS = 'dbs'
SEGMENTS = {1: (143, 144, 179), 2: (179, 180, 215), 3: (215, 216, 251)}                  # 3: replay sources only
START, LO, HI = SEGMENTS[2]
JOBS = {'checks': 'm163-step0-20261217', 'train': 'm163-train-20261217'}
DBT_SHA = {48500: '1ae2a7934a0c608d5a94e81b329761949d3d0ad111938fa607f53cf47326f74d',    # M153's training report
           48600: '9c9a6a863c08dc0adc99e8df9fc84736139f202e20cc33c3dde787501fd4ad69',
           48700: 'e66eaff23a86375eacde0aaf3be9b6fa82b49a97855446d4266d6832773e9eda'}
IDENTITY_LINEAGE, IDENTITY_INDEX, IDENTITY_VENDOR = 48600, 144, 'Intel'
KINDS = ('identity_db', 'identity_swept')
M157_CHAIN, M157_ME = m157.chain_dir(IDENTITY_LINEAGE), list(m157.ME)                    # captured before any rebinding
PLUMBING = ((3, 3, 8_192), (3, 3, 25_088), (2, 3, 4_096))                                # (stage, difficulty, decisions); attempts 1 and 2 met no hit
CHECKS_STOP = 2 * 8 * 25_088 + 2 * 25_088 + sum(x[2] for x in PLUMBING)                  # 488,960
AUDIT = {48500: 183, 48600: 187, 48700: 188}                                             # S3L, S5N, S4L: fixed before training
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_wj, read_gz = m139._wj, m153.read_gz


def cand(p, arm=DBS):
    if arm != DBS:
        raise ValueError(arm)
    return f'm163_{arm}_of_{p}'


# ------------------------------------------------------------------ sources and gates (tested)
def dbt_dir(p):
    """M153's committed chain 144..179."""
    return RESULTS / m153.JOBS['train'] / f'train-{m153.DBT}-{p}' / f'm153_{m153.DBT}_of_{p}'


def chain_dir(p, results=RESULTS):
    """This task's chain 180..215."""
    return pathlib.Path(results) / JOBS['train'] / f'train-{DBS}-{p}' / cand(p)


def segment_dir(p, seg, results=RESULTS):
    return dbt_dir(p) if seg == 1 else chain_dir(p, results)


def parent_dir(p, seg):
    return {1: m149.short_dir, 2: dbt_dir, 3: chain_dir}[seg](p)


def parent_model(p, seg):
    """file == state == runner manifest; SHORT-143 and DBT-179 also == the pinned sha."""
    j = SEGMENTS[seg][0]
    mf = parent_dir(p, seg) / f'cp1_model_phase{j}.pt'
    h = m149._gated_sha(mf, j)
    want = {1: m149.SHORT_SHA, 2: DBT_SHA}.get(seg, {}).get(p, h)
    if h is None or m143.sha256(mf) != h or h != want:
        raise SystemExit(f'M163 parent model gate failed for {p}, segment {seg}')
    return mf, h


def wire(seg=2):
    """M149's wiring under M163's names with segment sources M153 -> M163. The same rebinding serves M157's generic restore / audit children."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, SCALE=DBS, cand=cand, SEGMENTS=dict(SEGMENTS),
                     CAPS={m143.SHORT: {s: m149.CAP10 for s in (2, 3, 4, 5, 6)}, DBS: {s: m149.CAP10 for s in (2, 3, 4, 5, 6)}},
                     JOBS={'checks': JOBS['checks'], 1: m153.JOBS['train'], 2: JOBS['train'], 3: 'm163-no-segment-3'}, ME=list(ME),
                     checks_passed=checks_passed, SMOKES=tuple(x[:2] for x in PLUMBING[1:]), FIRST=SEGMENTS[seg][1], segment_dir=segment_dir, parent_dir=parent_dir,
                     parent_model=parent_model).items():
        if not hasattr(m149, k):
            raise SystemExit(f'm149 has no {k}')
        setattr(m149, k, v)
    m = m149.wire(seg)
    if (m.START, m.LO, m.HI) != SEGMENTS[seg]:
        raise SystemExit('M163: unexpected segment')
    for k, v in dict(wire=lambda s=1: wire(3 if s == 2 else 2), START=START, LO=LO, HI=HI, AUDIT=AUDIT, OUT_DIR=OUT_DIR, ME=list(ME),
                     chain_dir=chain_dir).items():
        if not hasattr(m157, k):
            raise SystemExit(f'm157 has no {k}')
        setattr(m157, k, v)
    return m


# ------------------------------------------------------------------ pure rules (tested)
def rule_reads(rows, F, O, steps):
    """Pure. The M98 rule's own requests (alive; the death-bomb rule's are not) acted on the swept frame of the executed action; and how many shield rows /
    requests would have read another value from the old test (O None: not counted)."""
    req = [g for g, r in enumerate(rows) if r[6] and steps[g]['alive']]
    bad = [g for g in req if not (r_ok(rows[g]) and m157.decoded(F[g][rows[g][1]]) == rows[g][4])]
    out = {'m98_requests': len(req), 'm98_requests_not_on_swept': bad, 'ok': not bad}
    if O is not None:
        diff = [g for g, r in enumerate(rows) if m157.decoded(F[g][r[0]]) != m157.decoded(O[g][r[0]])]
        out.update(shield_rows_other_value_with_old_test=len(diff), m98_requests_other_value_with_old_test=sum(
            1 for g in req if m157.decoded(O[g][rows[g][1]]) != rows[g][4]))
    return out


def r_ok(r):
    """M98's rule on the recorded row: fallback and t_new <= T_BOMB (stock and Bomb-active are checked by the native acceptance)."""
    import tti_shield_bomb as tsb
    return bool(r[5]) and r[4] is not None and int(r[4]) <= tsb.T_BOMB


def train_part_ok(r):
    it, pl = r.get('identity') or {}, r.get('plumbing') or []
    keys = m143.IDENT_KEYS + ('update_stats_identical', 'record_identical')
    return bool((r.get('window_136_143') or {}).get('ok') and (r.get('window_172_179') or {}).get('ok') and r.get('same_vendor') is True
                and sorted(it) == sorted(KINDS) and all(it[k].get(x) is True for k in it for x in keys)
                and bool(pl) and all(x.get('pass') is True for x in pl) and sum(int(x['db']['accepted']) for x in pl) >= 1)


def checks_passed(out_dir=None):
    """Step 0 = checks/train (this file) and checks/eval (m163_both_eval.py)."""
    d, rec = pathlib.Path(out_dir or OUT_DIR) / 'checks', {}
    for k in ('train', 'eval'):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec['train']) and rec['eval'].get('pass') is True)


def new_seeds(prev, mine):
    """Pure. No rollout episode seed of the chain 144..179 appears again in 180..215."""
    a, b = ({int(e) for v in x.values() for e, _ in v} for x in (prev, mine))
    return not a & b


# ------------------------------------------------------------------ children
def cmd_phase(argv):
    """One M163 phase (180..215, after the preregistration; both wrappers), the step-0 plumbing phase, or --identity (index 144, ONE wrapper, named by the
    parent directory of --cdir)."""
    import numpy as np
    argv = list(argv)
    identity, smoke = '--identity' in argv, '--smoke-stage' in argv
    j, p = (int(argv[argv.index(k) + 1]) for k in ('--phase', '--parent'))
    cdir, work = (pathlib.Path(argv[argv.index(k) + 1]) for k in ('--cdir', '--work-dir'))
    kind = cdir.parent.name if identity else None
    wire(1 if identity else 2)
    if identity:
        argv.remove('--identity')
        if kind not in KINDS or j != IDENTITY_INDEX or p != IDENTITY_LINEAGE or smoke:
            sys.exit('identity: index 144 of lineage 48600, one wrapper only')
        argv[argv.index('--arm') + 1] = DBS
        m143.prereg_id, m143.checks_passed = (lambda events=None: 'checks'), (lambda out_dir=None: True)     # step 0 only
    elif not LO <= j <= HI or p not in PARENTS:
        sys.exit('M163 trains indices 180..215 of the three lineages')
    if any((cdir / k / f'phase{j}.json').exists() for k in ('db', 'swept')):
        sys.exit('phase already recorded')
    use_db, use_swept = kind != 'identity_swept', kind != 'identity_db'
    rec = m157.install_swept(compare=-1 if smoke else 0, independent=smoke) if use_swept else None
    import m67_v4_demo_ppo as m67
    m106 = m139.m106mod()
    real = m106.install106

    def install106(arm, pp, jj, w, cd):
        fin = m153.install_db_rollout(True, jj, cd)[1] if use_db else None
        r = real(arm, pp, jj, w, cd)
        if use_db:
            m67.EXIT_HOOKS.append(fin)
        if use_swept:
            m67.EXIT_HOOKS.append(finish)                           # after M106's own finish, which writes the rows
        return r

    def finish():
        steps, rows = read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz'), m157._rows_of(cdir, j)
        r, F = m157.phase_record(np.load(work / f'phase{j}.X.npy'), steps, rows, rec)
        O = np.stack(rec.old)[m157.call_index(steps)] if smoke else None
        r['rule'] = rule_reads(rows, F, O, steps)
        d = cdir / 'swept'
        d.mkdir(parents=True, exist_ok=True)
        if smoke:
            r['change'] = m157.change_stats(F, O, steps)
        if smoke or j == AUDIT[p]:
            np.savez_compressed(d / f'phase{j}.frames.npz', frames=F)
        (d / f'phase{j}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
        if not (r['ok'] and r['rule']['ok']):
            (work / f'state_phase{j}.json').unlink(missing_ok=True)  # the chain sees a failed phase
    m106.install106 = install106
    return m143.cmd_phase(argv)


def cmd_restore(argv, compare=False, audit=False):
    """M157's pinned digest-checked replay child on this task's sources (window 172..179 of M153's chain; audit: 180..215 of this chain)."""
    wire(2)
    return m157.cmd_restore(argv, compare=compare, audit=audit)


# ------------------------------------------------------------------ step 0, training part
def plumbing_result(cdir, s, d, steps):
    """One finished phase with both wrappers: stage / difficulty / cap / seeds / labels (M149's smoke conditions), death-bomb record, swept record."""
    sm, x, sk = m149.smoke_result(cdir), m153.load_phase(cdir, LO), json.loads((cdir / 'skill' / f'phase{LO}.json').read_text())
    w = json.loads((cdir / 'swept' / f'phase{LO}.json').read_text())
    sm.update(rc=0, sd=[s, d], db=m153.db_phase_check(x['db'], x['bomb'], x['labels'], x['masks'], x['steps'], True), hits=m153.hits_of(x['bomb']),
              logprob=x['db']['logprob'], p_bomb_window=x['db']['p_bomb'], swept=w, driver_sha256=m143.sha256(__file__))
    base = sm['decisions'] == steps and sm['stage_rows'] == [s] == sm['stage_ids'] and sm['reported_difficulty'] == [d] and sk.get('ok') \
        and sm['max_frames'] == m149.CAP10 and sk.get('force_skill_none') is False and sm['amended_label_check']['ok'] \
        and all(m139.SMOKE_BLOCK139[0] <= e <= m139.SMOKE_BLOCK139[1] for e, _ in sm['episodes'])
    sm['pass'] = bool(base and sm['db']['ok'] and w['ok'] and w['independent'] and w['independent_mismatches'] == 0 and w['shield_mismatches'] == 0
                      and w['shield_rows'] == steps and w['rule']['ok'] and w['rule']['shield_rows_other_value_with_old_test'] > 0)
    return sm


def cmd_checks(a):
    wire(1)
    m75 = m143.bind().apply87()
    m67, vendor, p = m75.m67, m149.vendor_of(m75.cpu_record()['model_name']), IDENTITY_LINEAGE
    src = {'identity_db': dbt_dir(p), 'identity_swept': M157_CHAIN}
    made = {k: json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name'] for k, d in src.items()}
    if vendor != IDENTITY_VENDOR or any(m149.vendor_of(x) != vendor for x in made.values()):
        sys.exit(f'like for like needs {IDENTITY_VENDOR}: {vendor}, {made}')
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'committed_phase_cpu': made, 'same_vendor': True,
           'parent_gates': {str(q): parent_model(q, 2)[1] for q in PARENTS}, 'driver_sha256': m143.sha256(__file__),
           'pins': dict(PINS, **m157.PINS, **{f: m143.sha256(HERE / f) for f in m149.PIN_FILES}), 'library_sha256': m143.sha256(a.library),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok), 'driver_sha256': m143.sha256(__file__)}, **({'failed': why} if why else {}))        # M149's prepare writes its own sha
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        _wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions')}, default=str))
        return 0 if ok else 1
    def plumbing():
        """Window 172..179 (this driver's child, both tests compared) -> the next phase of PLUMBING at index 180 with both wrappers."""
        n, old = len(rec['plumbing']), rec.pop('window_172_179', None)
        if n == len(PLUMBING):
            return done(False, 'no plumbing phase left')
        (s, d, steps), smoke = PLUMBING[n], f'm163_smoke{n + 1}_of_{p}'
        wire(2)
        m143.ME = ME + ['--compare']
        ws = m143.prepare143(a, R, bud, p, rec, [smoke])
        m143.ME = list(ME)
        rec['window_172_179'] = rec.pop('window', None)
        if ws is None or (old is not None and old['summaries'] != rec['window_172_179']['summaries']):
            return done(False, 'window restore 172..179 failed')
        shared = pathlib.Path(a.work_dir) / f'window_{p}_at{START}'
        sw = {i: json.loads((shared / f'phase{i}.swept.json').read_text()) for i in rec['window_172_179']['indices']}
        rec['window_hits'] = m157.gate_table([h for x in sw.values() for h in x['hits']])     # description of M153's own rollouts, no gate
        rec['window_hits'].pop('gate_pass'), rec['window_hits'].pop('gate')
        _wj(out / 'window_hits.json', {str(i): x['hits'] for i, x in sw.items()})
        scdir, m114 = out / 'smoke' / smoke, m143.wire114(DBS)
        cmd = m114._phase_cmd(a, p, LO, ws[smoke], scdir, DBS, ['--smoke-stage', str(s), '--smoke-difficulty', str(d), '--smoke-steps', str(steps),
                                                                '--smoke-warmup', '0'])
        rc = R.job(bud, smoke, steps, cmd, str(out / f'{smoke}.log'), 0)[0]
        rec['plumbing'].append(plumbing_result(scdir, s, d, steps) if rc == 0 else {'rc': rc, 'pass': False, 'db': {'accepted': 0}})
        (out / 'checks.partial.json').unlink(missing_ok=True)
        return done(train_part_ok(rec))
    prev = json.loads((out / 'checks.json').read_text()) if (out / 'checks.json').exists() else None
    if prev is not None:                                            # the next plumbing phase only; the rest of step 0 stands
        rec.update({k: prev[k] for k in ('window_136_143', 'identity', 'window_172_179', 'window_hits')},
                   plumbing=prev.get('plumbing') or [x for x in (prev.get('smoke_attempt_1'), prev.get('smoke')) if x],
                   driver_sha256_windows_and_identity=prev.get('driver_sha256_windows_and_identity', prev['driver_sha256']))
        for x in rec['plumbing']:
            x.setdefault('driver_sha256', prev['driver_sha256'])
        if prev['pass'] or not train_part_ok(dict(rec, plumbing=[dict(x, db=dict(x['db'], accepted=1)) for x in rec['plumbing']])):
            sys.exit('step 0 already passed or failed elsewhere')
        return plumbing()
    # window 136..143 (M157's pinned child, both input sets) -> the two identity work dirs
    names = {k: f'm163_{k}_of_{p}' for k in KINDS}
    m143.ME = M157_ME + ['--compare']
    ws = m143.prepare143(a, R, bud, p, rec, list(names.values()))
    rec['window_136_143'] = rec.pop('window', None)
    if ws is None:
        return done(False, 'window restore 136..143 failed')
    shared = pathlib.Path(a.work_dir) / f'window_{p}_at143'
    for i in rec['window_136_143']['indices']:
        f = ws[names['identity_db']] / f'phase{i}.X.npy'            # a hard link: replace the name, not the file
        f.unlink()
        os.link(shared / f'phase{i}.Xold.npy', f)
    m114, where, res = m143.wire114(DBS), threading.local(), {}
    m114.hn_src, m114.ME = (lambda q: where.src), list(ME)

    class Keyed:
        """The shared budget under one key per identity (M114 names both jobs identity_train_144)."""
        def __init__(self, k):
            self.k, self.note, self.total = k, bud.note, bud.total

        def reserve(self, key, worst):
            return bud.reserve(f'{self.k}_{key}', worst)

        def settle(self, key, used, job):
            return bud.settle(f'{self.k}_{key}', used, dict(job, job=f'{self.k}_{key}'))

    def run_identity(k):
        where.src = src[k]
        res[k] = m114.identity_phase(a, R, Keyed(k), out / k, p, IDENTITY_INDEX, ws[names[k]], out / k / names[k])
    for k in KINDS:
        (out / k).mkdir(parents=True, exist_ok=True)
    m75._threads([(run_identity, (k,)) for k in KINDS])
    rec['identity'] = {}
    for k, kk in (('identity_db', 'db'), ('identity_swept', 'swept')):
        r, c, j = res[k], out / k / names[k], IDENTITY_INDEX
        theirs = m149.update_stats(src[k] / 'train.jsonl', j)
        mine = m149.update_stats(c / 'train.jsonl', j) if (c / 'train.jsonl').exists() else None
        r.update(update_stats_identical=bool(theirs) and mine == theirs, updates_compared=len(theirs), record_identical=False)
        f, g = c / kk / f'phase{j}.json', src[k] / kk / f'phase{j}.json'
        if f.exists():
            x, y = json.loads(f.read_text()), json.loads(g.read_text())
            keys = ('requests', 'window', 'logprob', 'p_bomb') if kk == 'db' else ('rows', 'calls', 'inputs_sha256', 'tti_sha256')
            r['record_identical'] = all(x[q] == y[q] for q in keys)
            r['other_wrapper_absent'] = not (c / {'db': 'swept', 'swept': 'db'}[kk]).exists()
            r['record_identical'] = r['record_identical'] and r['other_wrapper_absent']
        rec['identity'][k] = r
    _wj(out / 'checks.partial.json', rec)
    rec['plumbing'] = []
    return plumbing()


# ------------------------------------------------------------------ worker side
def train_integrity(results=RESULTS):
    """M149's lineage report per chain, M153's and M157's per-phase conditions on every phase, no rollout seed of 144..179 again, the audit."""
    wire(2)
    m143.LATEH_SHA = {p: parent_model(p, 2)[1] for p in PARENTS}
    prev = json.loads((m153.OUT_DIR / 'train' / 'train.json').read_text())['per_lineage']
    per = {}
    for p in PARENTS:
        r = per[str(p)] = m143.lineage_report(p, DBS, results)
        c = chain_dir(p, results)
        r['progress'] = m149.progress(c, 2)
        db, sw, r['phase_stats'] = {}, {}, {}
        for j in range(LO, HI + 1):
            if not all((c / k / f'phase{j}.json').exists() for k in ('db', 'swept')):
                continue
            x = m153.load_phase(c, j)
            db[str(j)] = m153.db_phase_check(x['db'], x['bomb'], x['labels'], x['masks'], x['steps'], True)
            sw[str(j)] = json.loads((c / 'swept' / f'phase{j}.json').read_text())
            r['phase_stats'][str(j)] = m153.phase_stats(c, j)
        r['db_check'], r['swept'] = db, sw
        n = HI - LO + 1
        r['db_ok'] = len(db) == n and all(v['ok'] for v in db.values())
        r['swept_ok'] = len(sw) == n and all(x['ok'] and x['shield_mismatches'] == 0 and x['rule']['ok'] for x in sw.values())
        r['new_seeds_ok'] = new_seeds(prev[str(p)]['episodes_per_phase'], r['episodes_per_phase'])
        f = OUT_DIR / 'train' / 'audit' / f'{p}.json'
        r['audit'] = json.loads(f.read_text()) if f.exists() else {'pass': False, 'missing': True}
        r['pass'] = bool(r['pass'] and r['db_ok'] and r['swept_ok'] and r['new_seeds_ok'] and r['audit']['pass'])
    return {'per_lineage': per, 'pass': all(r['pass'] for r in per.values()), 'decisions': sum(r['decisions'] for r in per.values())}


def dataset_card(results=RESULTS):
    wire(2)
    c = m149.dataset_card(2, results)
    c.update(name='M163 DBS continuation training rollouts and labels (death-bomb rule in the rollouts, swept contact test in the 18 time-to-impact inputs)',
             task=TASK_ID, arm=DBS, created_by='lane A worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
             parents='M153 DBT index-179 (3 lineages), sha256 ' + json.dumps({str(p): h for p, h in DBT_SHA.items()}),
             inputs='x[552:570] = first-hit frames of the swept projectile test (tti_fork_swept 1cef4bff) on the exported velocity model + v1 lasers',
             aux_fifo_start='indices 172..179 of M153\'s chain (digest-checked replay; inputs recomputed with the swept test, labels made with the old shield)',
             seeds_note='rollout block of M149 / M153 / M157 on purpose; the parent chain\'s episode counter continues, no seed twice inside a chain',
             excluded='dev 42152-42167, the sealed range, M163 evaluation 175340-175435 and M153\'s CP2 blocks, pipelines 178896-178905')
    c['labels']['skill'] = ('1 on the M98 rule-Bomb decisions (swept inputs) and on the death-bomb rule decisions (request AND Bomb valid under the native '
                            'mask); the latter are listed in db/phase<j>.json')
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = {f: f in argv for f in ('--compare', '--audit')}
    argv = [x for x in argv if x not in flags]
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv, compare=flags['--compare'], audit=flags['--audit'])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m163-checks', 'm163-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm163-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[DBS], default=DBS)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode == 'm163-checks':
        return cmd_checks(a)
    if a.mode == 'm163-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        wire(2)
        return m143.cmd_train(a)
    if a.mode == 'audit':
        wire(2)
        return m157.cmd_audit(a)
    r = train_integrity()
    _wj(OUT_DIR / 'train' / 'train.json', r)
    _wj(OUT_DIR / 'train' / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'],
                      'per_lineage': {p: {**{k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}, 'audit': x['audit']}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
