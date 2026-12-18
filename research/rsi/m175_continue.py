#!/usr/bin/env python3
"""M175 continuation path (lane B; supervisor Cycle 133 pre-authorisation of "M175 Amendment A", used ONLY if a training job stopped before 251).

Brief claude/taisei-rsi-worker-brief-20261219.md lane B 4 + the Cycle 133 firing text: a lineage whose job m175-train-20261219 stopped at its
4.75 h wall limit (or crashed) after index k (rc 1, resume_model_phase<k>.pt + resume_state_phase<k>.json committed) is continued from that committed
state: model + Adam + skip layer + add_in (all inside the checkpoint, sha-gated: file == resume state == the job's SHA256SUMS), the recipe's aux FIFO =
the chain's indices k-7..k rebuilt by digest-checked replay, the episode counter = the resume state's next_episode_index (no reset, no new seeds), the
same indices k+1..251, the same phase child (m175_shield_inputs_train.py, unchanged), the same rules and CP1 bar.

THIN WRAPPER, nothing copied, nothing pinned edited. The training driver's own runner (m143.cmd_train under rebind175) runs the remaining phases; only
three names are rebound in the RUNNER process (`wire_cont`): m143.START / LO (k / k+1), m143.prepare143 (`prepare_cont`) and, during the window replay
only, the children's command prefix (this module). The phase children are M175's own (`m175_shield_inputs_train.py phase`), byte for byte.
  * prepare_cont = M143's original prepare143 (m149._M143_PREPARE) with: parent model = the gated resume checkpoint; parent state = the resume state;
    labels of 216..k = the stopped chain's committed labels; window k-7..k restored by `restore` below; then the work dir's state_phase<k>.json is a
    byte copy of the resume state (the uninterrupted chain's own file), and the stopped chain's committed per-phase outputs of 216..k (steps logs,
    labels, records; never a model or state file) are copied into the new chain dir, each checked against the old job's SHA256SUMS -- the phase child
    reads them (m168.buffer_alive reads the steps logs of its FIFO from the chain dir), and the new chain dir is then a whole chain 216..251.
  * restore (child): index <= 215 -> M175's window child unchanged (SAFE-215's chain, old block); index >= 216 -> M175's audit child (the stopped chain's
    own committed phase, new block, M157's independent recomputation on every row; the 18 new inputs recomputed as in the window).
Budget: the window replay costs 8 x 25,088 = 200,704 again. needed(k) = 200,704 + (251 - k) x 25,088; the firing text's per-lineage stop
  1,104,000 - charged leaves exactly 128 + (251 - k) x 25,088 (the first window is charged already), i.e. no room for the window: `stops` reports both.
CHECK (`m175-contcheck`, one runner job, lineage 48600, <= 480,000): chain A = the uninterrupted path (window 208..215, phase 216, resume checkpoint
  written exactly as m143.cmd_train writes it at a stop, then phase 217 in the same work dir); chain B = this continuation from A's committed state at
  k = 216 (window 209..216: 209..215 from SAFE-215, 216 from A's chain; then phase 217). PASS iff the two work dirs at 216 are equal (window arrays
  X / M / Y / S / K, every Y / S / K, model, state) AND phase 217 is equal on every committed file and record (M174's phase_equal, inputs175 without
  wall times) AND the two chain dirs are equal file for file (json records compared without wall-time keys).
Modes: restore (child), m175-cont (runner), m175-contcheck (runner), stops (worker: prints the stopped lineages, k, charged, needed).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))
M175_SHA256 = 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'   # m175_shield_inputs_train.py @ b1b94bd4 (phase / restore / model code = the prereg's 7a8a95f8)
if hashlib.sha256((HERE / 'm175_shield_inputs_train.py').read_bytes()).hexdigest() != M175_SHA256:
    raise SystemExit('M175 continuation: the pinned m175_shield_inputs_train.py differs')
TASK_ID = 'M175'
AMEND_MARK = 'M175 Amendment A'
PREREG_ID = 'T-20261128-584'
JOB_TRAIN = 'm175-train-20261219'
JOB_CONT = 'm175-train-cont-20261219'
JOB_CHECK = 'm175-contcheck-20261219'
SAFE = 'safe'
PARENTS = (48500, 48600, 48700)
START0, HI = 215, 251
PHASE = 25_088
WINDOW = 8 * PHASE                                                              # 200,704
LINE = 1_104_000                                                                # the training per-job line (m149.TRAIN_JOB_STOP)
CHECK_LINEAGE, CHECK_K = 48600, 216
CHECK_STOP = 2 * WINDOW + 3 * PHASE                                             # 476,672
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
OUT_DIR = HERE / 'evidence' / 'm175_shield_inputs_20261219'
RESULTS = HERE / 'fanout' / 'results'
_PER_PHASE = re.compile(r'phase(\d+)\b')
_NEVER_COPY = re.compile(r'(^|_)model_phase\d+\.pt$|(^|_)state_phase\d+\.json$|^model\.pt$|^failed_phase\d+\.log$')
WALL_KEYS = re.compile(r'wall|_ms$|ms_per|^final_s$|^t$|elapsed|_utc$|seconds|^cost_ratio$|per_s$')   # cost_ratio, decisions_per_s: wall-time ratios (added after the first check run, see cmd_recheck)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _wj(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


# ------------------------------------------------------------------ pure rules (tested)
def window_sources(k):
    """Pure. The FIFO window of a continuation after index k: [(i, 'safe215' | 'chain')] for i = k-7..k."""
    if not START0 + 1 <= k < HI:
        raise ValueError(f'a continuation starts after an index in 216..250, not {k}')
    return [(i, 'safe215' if i <= START0 else 'chain') for i in range(k - 7, k + 1)]


def needed(k):
    """Pure. Decisions a continuation after k charges: the window replay + the remaining phases."""
    return WINDOW + (HI - k) * PHASE


def stops(k, charged, line=LINE):
    """Pure. The firing text's per-lineage stop (line - charged) against what the continuation needs."""
    auth = line - charged
    return {'k': k, 'charged': charged, 'authorised_stop': auth, 'needed': needed(k), 'fits': auth >= needed(k),
            'short_by': max(0, needed(k) - auth), 'phases_left': HI - k}


def copy_rel(rel, k):
    """Pure. Whether a chain-dir file (path relative to the chain dir) is copied into the continuation's chain dir: per-phase outputs of 216..k
    and the chain's top-level logs; never a model or a state file."""
    name = pathlib.PurePosixPath(rel).name
    if _NEVER_COPY.search(name):
        return False
    m = _PER_PHASE.search(name)
    return int(m.group(1)) <= k if m else True


def write_manifest(out):
    """The fan-out runner's SHA256SUMS (fanout/run_job.write_manifest, same format)."""
    out = pathlib.Path(out)
    rows = [f'{sha256(x)}  {x.relative_to(out).as_posix()}' for x in sorted(out.rglob('*')) if x.is_file() and x.name != 'SHA256SUMS']
    (out / 'SHA256SUMS').write_text('\n'.join(rows) + '\n')
    return len(rows)


def manifest(path):
    """{relative path: sha256} of a job dir's SHA256SUMS."""
    return {rel: h for h, _, rel in (x.partition('  ') for x in pathlib.Path(path).read_text().splitlines() if x.strip())}


def resume_gate(job_dir, p, k, cand):
    """The resume checkpoint of lineage p at k: file sha == resume state's model_sha256 == the job's SHA256SUMS; None if any differs."""
    c = pathlib.Path(job_dir) / cand
    mf, sf = c / f'resume_model_phase{k}.pt', c / f'resume_state_phase{k}.json'
    if not (mf.exists() and sf.exists() and (pathlib.Path(job_dir) / 'SHA256SUMS').exists()):
        return None
    st, man = json.loads(sf.read_text()), manifest(pathlib.Path(job_dir) / 'SHA256SUMS')
    h = man.get(f'{cand}/{mf.name}')
    ok = st.get('phase') == k and h is not None and st.get('model_sha256') == h == sha256(mf) and man.get(f'{cand}/{sf.name}') == sha256(sf)
    return h if ok else None


def amendment(events, p):
    """Pure. The 'M175 Amendment A' experiment_plan event (parent T-...-584) and its entry for lineage p: {'k', 'hard_stop'} or None."""
    for e in events:
        if (e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(AMEND_MARK) and PREREG_ID in e.get('parent_ids', [])):
            x = ((e.get('metrics') or {}).get('continue') or {}).get(str(p))
            if x:
                return dict(x, event_id=e.get('event_id'))
    return None


def strip_wall(o):
    """A json value without wall-time keys (recursively)."""
    if isinstance(o, dict):
        return {k: strip_wall(v) for k, v in o.items() if not WALL_KEYS.search(str(k))}
    if isinstance(o, list):
        return [strip_wall(v) for v in o]
    return o


def _json_rows(path, subs=()):
    t = pathlib.Path(path).read_text()
    for x, tok in subs:
        t = t.replace(x, tok)
    if path.name.endswith('.jsonl'):
        return [json.loads(x) for x in t.splitlines() if x.strip()]
    return json.loads(t)


def tree_diff(a, b, skip=(), subs_a=(), subs_b=()):
    """Two directories file for file: equal bytes, or (json / jsonl) equal once each side's own directory paths are replaced by the same token and the
    wall-time keys are dropped. Returns {'only_a', 'only_b', 'differ', 'equal_wo_wall', 'equal'}."""
    def files(d):
        return {str(x.relative_to(d)): x for x in pathlib.Path(d).rglob('*') if x.is_file() and not any(s in str(x.relative_to(d)) for s in skip)}
    fa, fb = files(a), files(b)
    out = {'only_a': sorted(set(fa) - set(fb)), 'only_b': sorted(set(fb) - set(fa)), 'differ': [], 'equal_wo_wall': [], 'files': len(fa)}
    for r in sorted(set(fa) & set(fb)):
        if sha256(fa[r]) == sha256(fb[r]):
            continue
        if r.endswith(('.json', '.jsonl')) and strip_wall(_json_rows(fa[r], subs_a)) == strip_wall(_json_rows(fb[r], subs_b)):
            out['equal_wo_wall'].append(r)
        else:
            out['differ'].append(r)
    out['equal'] = not (out['only_a'] or out['only_b'] or out['differ'])
    return out


def check_pass(r):
    """Pure. The continuation check's verdict."""
    w, ph = r.get('workdir_216') or {}, r.get('phase217') or {}
    return bool(r.get('rc_ok') and w.get('window_arrays_equal') and w.get('model_equal') and w.get('state_equal') and w.get('labels_equal')
                and ph.get('phase_equal') and all(ph['phase_equal'].values()) and ph.get('inputs175_equal') and (r.get('chain_tree') or {}).get('equal'))


# ------------------------------------------------------------------ wiring (runner process)
_D = {'m175': None}


def m175():
    if _D['m175'] is None:
        import m175_shield_inputs_train as d
        _D['m175'] = d
    return _D['m175']


def stopped(p, results=RESULTS):
    """The committed outcome of lineage p's training job: None if complete, else {'k', 'charged', 'next_episode_index', 'model', 'sha256', 'job'}."""
    m = m175()
    job = pathlib.Path(results) / JOB_TRAIN / f'train-{SAFE}-{p}'
    rj = json.loads((job / 'runner_job.json').read_text())
    tr = json.loads((job / 'train' / f'runner_{SAFE}_{p}.json').read_text())
    ch = tr['chain']
    if ch.get('complete') and rj.get('rc') == 0:
        return None
    k = int(ch['last_completed_index'])
    h = resume_gate(job, p, k, m.cand(p))
    if h is None:
        raise SystemExit(f'M175 continuation: no gated resume checkpoint for {p} at {k}')
    st = json.loads((job / m.cand(p) / f'resume_state_phase{k}.json').read_text())
    charged = sum(json.loads((job / 'train' / f'budget_{SAFE}_{p}.json').read_text())['charged'].values())
    return {'k': k, 'charged': charged, 'next_episode_index': st['next_episode_index'], 'model': str((job / m.cand(p) / f'resume_model_phase{k}.pt').relative_to(ROOT)),
            'sha256': h, 'job': str(job.relative_to(ROOT)), 'runner_rc': rj.get('rc'), 'stops': stops(k, charged)}


def prepare_cont(a, R, bud, p, rec, names, k, src_job):
    """M143's original prepare143 at START = k from the gated resume state of `src_job` (a job dir holding the stopped chain 216..k)."""
    d = m175().m174()                                                            # already wired (rebind175) by the caller; no rebinding here
    m143, m149 = d.m143, d.m149
    cand = m175().cand(p)
    src_job = pathlib.Path(src_job)
    h = resume_gate(src_job, p, k, cand)
    if h is None:
        raise SystemExit(f'resume gate failed for {p} at {k} in {src_job}')
    src_c = src_job / cand
    stage = pathlib.Path(a.work_dir) / f'resume_src_{p}_at{k}'
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_c / f'resume_state_phase{k}.json', stage / f'cp1_state_phase{k}.json')
    mf = src_c / f'resume_model_phase{k}.pt'
    saved = {x: getattr(m143, x) for x in ('START', 'lateh_dir', 'lateh_model', 'ME', 'labels_source')}
    base_labels = saved['labels_source']
    m143.START = k
    m143.lateh_dir = lambda q: stage
    m143.lateh_model = lambda q: (mf, h)
    m143.ME = ME + ['--chain-root', str(src_job)]                               # restore children only (prepare builds no other command)
    m143.labels_source = lambda q, i: src_c if START0 < i <= k else base_labels(q, i)
    try:
        ws = m149._M143_PREPARE(a, R, bud, p, rec, names)                       # M143's original prepare143 (reads the m143 globals above)
    finally:
        for x, v in saved.items():
            setattr(m143, x, v)
    m143.START = k
    if ws is None:
        return None
    rs = src_c / f'resume_state_phase{k}.json'
    man = manifest(src_job / 'SHA256SUMS')
    copied = []
    for w in ws.values():
        shutil.copyfile(rs, w / f'state_phase{k}.json')
    for name in names:
        dst = pathlib.Path(a.out_dir) / name
        for f in sorted(src_c.rglob('*')):
            rel = f.relative_to(src_c).as_posix()
            if not f.is_file() or not copy_rel(rel, k):
                continue
            if man.get(f'{cand}/{rel}') != sha256(f):
                raise SystemExit(f'committed file differs from its manifest: {rel}')
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dst / rel)
            copied.append(rel)
    rec['continuation'] = {'amendment_mark': AMEND_MARK, 'from_job': str(src_job.relative_to(ROOT)) if src_job.is_relative_to(ROOT) else str(src_job),
                           'k': k, 'resume_model_sha256': h, 'next_episode_index': json.loads(rs.read_text())['next_episode_index'],
                           'window': window_sources(k), 'copied_files': len(copied), 'driver_sha256': sha256(__file__)}
    return ws


def wire_cont(p, k, src_job):
    d = m175().rebind175()
    d.m143.START, d.m143.LO = k, k + 1
    d.m143.prepare143 = lambda a, R, bud, q, rec, names: prepare_cont(a, R, bud, q, rec, names, k, src_job)
    if (d.m143.START, d.m143.LO, d.m143.HI) != (k, k + 1, HI):
        raise SystemExit('unexpected continuation wiring')
    return d


# ------------------------------------------------------------------ children
def cmd_restore(argv, root):
    """index <= 215: M175's window child (SAFE-215, old block); index >= 216: M175's audit child on the chain of `root` (new block)."""
    m = m175()
    i = int(argv[argv.index('--phase') + 1])
    if i <= START0:
        return m.cmd_restore(argv, audit=False)
    root = pathlib.Path(root)                                                    # the stopped chain's job dir: M157's audit child reads its steps logs
    import m149_long_scale as m149                                               # from m114.hn_src; pointed at <root>/<cand> (= M175's chain_dir for
    inner = m149.wire114                                                         # the real job, chain A's for the check)

    def wire114(arm=None):
        m114 = inner(arm)
        m114.hn_src = lambda q: root / m.cand(q)
        return m114
    m149.wire114 = wire114
    return m.cmd_restore(argv, audit=True)


# ------------------------------------------------------------------ runner modes
def cmd_cont(a):
    p = int(a.parent)
    st = stopped(p)
    if st is None:
        sys.exit(f'lineage {p} finished its training job; nothing to continue')
    events = [json.loads(x) for x in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines() if x.strip()]
    am = amendment(events, p)
    if am is None or int(am['k']) != st['k']:
        sys.exit(f'no "{AMEND_MARK}" event for lineage {p} at {st["k"]}')
    if a.hard_stop > int(am['hard_stop']) or a.hard_stop > LINE:
        sys.exit('hard stop above the amendment / the line')
    d = wire_cont(p, st['k'], ROOT / st['job'])
    return d.m143.cmd_train(a)


def _ns(a, **kw):
    b = copy.copy(a)
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def workdir_compare(wa, wb, k):
    import numpy as np
    win = [i for i, _ in window_sources(k)]
    arr = {}
    for i in win:
        for s in 'XMYSK':
            fa, fb = wa / f'phase{i}.{s}.npy', wb / f'phase{i}.{s}.npy'
            arr[f'{i}.{s}'] = bool(fa.exists() and fb.exists() and np.array_equal(np.load(fa), np.load(fb)) and np.load(fa).dtype == np.load(fb).dtype)
    lab = {}
    for i in range(k + 1):
        for s in 'YSK':
            fa, fb = wa / f'phase{i}.{s}.npy', wb / f'phase{i}.{s}.npy'
            if fa.exists() or fb.exists():
                lab[f'{i}.{s}'] = bool(fa.exists() and fb.exists() and np.array_equal(np.load(fa), np.load(fb)))
    return {'window': win, 'window_arrays': arr, 'window_arrays_equal': all(arr.values()), 'labels_equal': all(lab.values()), 'labels_checked': len(lab),
            'labels_differ': sorted(x for x, v in lab.items() if not v),
            'model_equal': sha256(wa / f'model_phase{k}.pt') == sha256(wb / f'model_phase{k}.pt'),
            'state_equal': (wa / f'state_phase{k}.json').read_bytes() == (wb / f'state_phase{k}.json').read_bytes(),
            'other_files': tree_diff(wa, wb, skip=('rebuild', '.log', 'window_', 'resume_src_'), subs_a=_subs(wa), subs_b=_subs(wb))}


def _subs(*dirs):
    """Each side's own paths (longest first) -> one token, so that records naming their work / chain / job dirs compare equal."""
    xs = sorted({str(pathlib.Path(x)) for x in dirs} | {str(pathlib.Path(x).parent) for x in dirs}, key=len, reverse=True)
    return [(x, '<DIR>') for x in xs]


def cmd_contcheck(a):
    """Chain A (uninterrupted 216, 217) v chain B (continuation from A's state at 216, then 217); lineage 48600; one runner job."""
    m = m175()
    d = m.rebind175()
    m143 = d.m143
    import m90_scale_distill as m90
    m75 = m143.bind().apply87()
    m67, p, k = m75.m67, CHECK_LINEAGE, CHECK_K
    out = pathlib.Path(a.out_dir) / 'contcheck'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECK_STOP + 4_000))
    bud.write()
    R = m75.Run(a)
    t0 = time.time()
    rec = {'task': TASK_ID, 'part': 'continuation check', 'cpu': m75.cpu_record(), 'lineage': p, 'k': k, 'driver_sha256': sha256(__file__),
           'm175_driver_sha256': sha256(HERE / 'm175_shield_inputs_train.py'), 'library_sha256': sha256(a.library),
           'math_env': {x: os.environ.get(x) for x in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA', 'LANG', 'PYTHONUTF8')}}
    name = m.cand(p)
    job_a, job_b = out / 'A', out / 'B'
    wroot = pathlib.Path(a.work_dir)

    def done(why=None):
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        rec['wall_s'] = round(time.time() - t0, 1)
        if why:
            rec['failed'] = why
        rec['pass'] = check_pass(rec) and not why
        _wj(out / 'contcheck.json', rec)
        print(json.dumps({x: rec.get(x) for x in ('pass', 'failed', 'decisions', 'wall_s', 'workdir_216', 'phase217', 'chain_tree')}, indent=1, default=str))
        return 0 if rec['pass'] else 1

    def phase(tag, aa, w, cdir, j):
        m114 = m143.wire114(SAFE)
        return R.job(bud, f'{tag}_phase{j}', PHASE, m114._phase_cmd(aa, p, j, w, cdir, SAFE), str(w / f'phase{j}.log'), 0)[0]

    # A: the uninterrupted path (M175's own prepare = M174's: window 208..215 of SAFE-215, start SAFE-215, counter 0)
    aa = _ns(a, out_dir=str(job_a), work_dir=str(wroot / 'A'))
    ra = {}
    ws = m143.prepare143(aa, R, bud, p, ra, [name])
    rec['A_window'] = (ra.get('window') or {}).get('ok')
    if ws is None:
        return done('A: window 208..215 failed')
    wa, ca = ws[name], job_a / name
    ca.mkdir(parents=True, exist_ok=True)
    rc = phase('A', aa, wa, ca, k)
    if rc != 0 or not (wa / f'state_phase{k}.json').exists():
        return done(f'A: phase {k} rc {rc}')
    m90._save_ckpt(wa, ca, k, 'resume')                                        # exactly what m143.cmd_train writes at a stop
    write_manifest(job_a)
    # B: the continuation from A's committed state at k
    ab = _ns(a, out_dir=str(job_b), work_dir=str(wroot / 'B'))
    rb = {}
    wsb = prepare_cont(ab, R, bud, p, rb, [name], k, job_a)
    d = m.rebind175()                                                            # back to M175's own wiring for the phase commands
    m143 = d.m143
    rec['B_window'] = (rb.get('window') or {}).get('ok')
    rec['B_continuation'] = rb.get('continuation')
    if wsb is None:
        return done(f'B: window {k - 7}..{k} failed')
    wb, cb = wsb[name], job_b / name
    rec['workdir_216'] = workdir_compare(wa, wb, k)
    rcs = {t: phase(t, aa_, w, c, k + 1) for t, aa_, w, c in (('A', aa, wa, ca), ('B', ab, wb, cb))}      # one after the other
    rec['rc'] = rcs
    rec['rc_ok'] = all(v == 0 for v in rcs.values())
    if not rec['rc_ok']:
        return done(f'phase {k + 1} rc {rcs}')
    j = k + 1
    rec['phase217'] = {'phase_equal': d.phase_equal(ca, cb, wa, wb, j),
                       'inputs175_equal': m.strip_wall(json.loads((ca / 'inputs175' / f'phase{j}.json').read_text()))
                       == m.strip_wall(json.loads((cb / 'inputs175' / f'phase{j}.json').read_text())),
                       'inputs175_ok': [json.loads((c / 'inputs175' / f'phase{j}.json').read_text())['ok'] for c in (ca, cb)]}
    rec['chain_tree'] = tree_diff(ca, cb, skip=('resume_', '.log'), subs_a=_subs(ca, wa, job_a), subs_b=_subs(cb, wb, job_b))
    return done()


def cmd_recheck(a):
    """The check's first run (runner, AMD EPYC 9V74) failed ONLY on `chain_tree`: two records differ in wall-time-derived fields the first key list
    missed (inputs175 `cost_ratio` = wall / (wall - Final's time), phases.jsonl `decisions_per_s`). Both are added to WALL_KEYS; the chain-dir
    comparison is recomputed from the committed chain dirs A and B (nothing is played again); the first verdict stays on record. The work-dir
    comparison and phase 217's comparison are the runner's (the work dirs are not committed)."""
    job = pathlib.Path(a.job_dir)
    r = json.loads((job / 'contcheck' / 'contcheck.json').read_text())
    name = m175().cand(CHECK_LINEAGE)
    first = {k: r.get(k) for k in ('pass', 'chain_tree')}
    r['chain_tree'] = tree_diff(job / 'contcheck' / 'A' / name, job / 'contcheck' / 'B' / name, skip=('resume_', '.log'))
    r['first_run'] = first
    r['recheck_note'] = cmd_recheck.__doc__.strip()
    r['recheck_driver_sha256'] = sha256(__file__)
    r['pass'] = check_pass(r) and not r.get('failed')
    out = OUT_DIR / 'contcheck' / 'contcheck_recheck.json'
    _wj(out, r)
    print(json.dumps({'pass': r['pass'], 'chain_tree': r['chain_tree'], 'first_pass': first['pass']}, indent=1))
    return 0 if r['pass'] else 1


def cmd_stops(a):
    out = {}
    for p in PARENTS:
        try:
            out[str(p)] = stopped(p)
        except FileNotFoundError as e:
            out[str(p)] = {'missing': str(e)}
    print(json.dumps(out, indent=1, default=str))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = None
    if argv[:1] == ['--chain-root']:
        root, argv = argv[1], argv[2:]
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'restore':
        if root is None:
            sys.exit('restore needs --chain-root <job dir of the stopped chain>')
        return cmd_restore(argv, root)
    if argv[0] == 'phase':
        return m175().cmd_phase(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m175-cont', 'm175-contcheck'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=LINE)
        s.add_argument('--wall-limit-s', type=float, default=4.75 * 3600)
        if name == 'm175-cont':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[SAFE], default=SAFE)
    sub.add_parser('stops')
    s = sub.add_parser('contcheck-recheck')
    s.add_argument('--job-dir', default=str(RESULTS / JOB_CHECK / 'contcheck-48600'))
    a = ap.parse_args(argv)
    if a.mode == 'stops':
        return cmd_stops(a)
    if a.mode == 'contcheck-recheck':
        return cmd_recheck(a)
    if a.mode == 'm175-contcheck':
        return cmd_contcheck(a)
    return cmd_cont(a)


if __name__ == '__main__':
    sys.exit(main())
